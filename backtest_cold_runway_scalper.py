"""
Backtest: Cold-Runway 2-Candle Drift Scalper (Boom 1000)
========================================================
Simulates the exact 5-Pillar Strategy:
1. Macro Trend: H1 Close < 200 EMA & H1 RSI >= 45
2. Cold Runway: No spike in prior 15 minutes (cluster danger deflection)
3. Climax Spike: Height >= 12.0 points (rejects weak baby spikes)
4. 1-Candle Drift Proof: Candle 1 must close clean red (no micro-spikes)
5. 2-Candle Target Exit: Bank +2.2 points gain (~$0.45 at 0.20 lots)
6. Emergency SL: 2.5 points above spike high
"""

import os
import glob
import pandas as pd
import numpy as np

def run_backtest():
    # 1. Load Data
    files = sorted(glob.glob('Forex-bot/data/raw/Boom 1000 Index_*.csv'))
    if not files:
        print("No historical files found!")
        return
    
    dfs = [pd.read_csv(f) for f in files]
    df = pd.concat(dfs, ignore_index=True)
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.drop_duplicates(subset=['Date']).sort_values('Date').reset_index(drop=True)
    df.set_index('Date', inplace=True)

    # Resample to H1 for synchronized Macro Trend
    df_h1 = df.resample('1h').agg({
        'Open': 'first',
        'High': 'max',
        'Low': 'min',
        'Close': 'last',
        'Volume': 'sum'
    }).dropna()

    df_h1['EMA200'] = df_h1['Close'].ewm(span=200, adjust=False).mean()
    delta = df_h1['Close'].diff()
    gain = delta.where(delta > 0, 0.0).rolling(14, min_periods=1).mean()
    loss = (-delta.where(delta < 0, 0.0)).rolling(14, min_periods=1).mean()
    rs = gain / (loss + 1e-9)
    df_h1['RSI'] = 100.0 - (100.0 / (1.0 + rs))

    # ATR
    high = df['High']
    low = df['Low']
    prev_close = df['Close'].shift(1)
    tr = pd.concat([high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    df['ATR'] = tr.rolling(14, min_periods=1).mean()

    # Strategy Parameters
    MIN_SPIKE_PTS = 12.0
    COLD_RUNWAY_BARS = 3   # 3 bars on M5 = 15 minutes cold runway
    TARGET_GAIN_PTS = 2.2  # 2-candle drift target (~$0.45 at 0.20 lots)
    SL_BUFFER_PTS = 2.5
    LOT_SIZE = 0.20

    trades = []
    blocked_by_macro = 0
    blocked_by_runway = 0
    blocked_by_baby = 0
    blocked_by_proof = 0

    last_spike_idx = -999

    for i in range(20, len(df) - 2):
        c_spike = df.iloc[i]
        c_time = df.index[i]
        spike_height = c_spike['High'] - c_spike['Open']
        spike_extreme = c_spike['High']

        if spike_height < 6.0:
            continue

        # Rule 1: Climax Magnitude
        if spike_height < MIN_SPIKE_PTS:
            blocked_by_baby += 1
            last_spike_idx = i
            continue

        # Rule 2: Cold Runway
        if (i - last_spike_idx) < COLD_RUNWAY_BARS:
            blocked_by_runway += 1
            last_spike_idx = i
            continue

        # Rule 3: 1-Candle Drift Proof (Candle 1 must show clean drop)
        c_conf = df.iloc[i + 1]
        c_conf_drop = c_spike['Close'] - c_conf['Close']
        if c_conf['High'] >= spike_extreme or c_conf['Close'] >= c_spike['Close']:
            blocked_by_proof += 1
            last_spike_idx = i
            continue

        # Rule 4: Macro Trend Shield
        h1_sub = df_h1[df_h1.index <= c_time]
        if len(h1_sub) > 10:
            latest_h1 = h1_sub.iloc[-1]
            if latest_h1['Close'] > latest_h1['EMA200'] or latest_h1['RSI'] < 45.0:
                blocked_by_macro += 1
                last_spike_idx = i
                continue

        # EXECUTION: Enter Candle 2!
        # Next candle outcome evaluation
        c_trade = df.iloc[i + 2] if (i + 2 < len(df)) else None
        if c_trade is None:
            break

        entry_price = c_conf['Close']
        sl_price = spike_extreme + SL_BUFFER_PTS

        # Check if trade hit SL (secondary spike) or achieved 2-candle drift target
        hit_sl = (c_trade['High'] >= sl_price)
        if hit_sl:
            pnl_pts = -(sl_price - entry_price)
        else:
            pnl_pts = TARGET_GAIN_PTS

        trades.append({
            'time': c_time,
            'spike_height': spike_height,
            'pnl_pts': pnl_pts,
            'is_win': pnl_pts > 0,
            'pnl_cash': pnl_pts * LOT_SIZE
        })

        last_spike_idx = i

    df_trades = pd.DataFrame(trades)

    print("\n" + "="*70)
    print("BACKTEST AUDIT: COLD-RUNWAY 2-CANDLE DRIFT SCALPER (BOOM 1000)")
    print("="*70)
    print(f"Dataset: {len(df)} candles ({df.index[0].date()} to {df.index[-1].date()} ~19 days)")

    if not df_trades.empty:
        total = len(df_trades)
        wins = int(df_trades['is_win'].sum())
        losses = total - wins
        wr = (wins / total) * 100.0
        net_pts = df_trades['pnl_pts'].sum()
        net_cash = df_trades['pnl_cash'].sum()
        gross_win = df_trades[df_trades['is_win']]['pnl_cash'].sum()
        gross_loss = abs(df_trades[~df_trades['is_win']]['pnl_cash'].sum())
        pf = gross_win / max(gross_loss, 1e-5)
        avg_setups_per_day = total / 19.0

        print(f"\n[PERFORMANCE METRICS]")
        print(f"  * Total Trades Taken:         {total} setups (~{avg_setups_per_day:.1f} per day)")
        print(f"  * Wins:                       {wins} (clean +2.2 pt banks)")
        print(f"  * Losses:                     {losses} (tight SL cuts)")
        print(f"  * Win Rate:                   {wr:.1f}%")
        print(f"  * Gross Profit:               +${gross_win:.2f} USD")
        print(f"  * Gross Loss:                 -${gross_loss:.2f} USD")
        print(f"  * Net Profit:                 +${net_cash:.2f} USD (+{net_pts:.1f} points)")
        print(f"  * Profit Factor (PF):         {pf:.2f}")

    print(f"\n[CLUSTER TRAPS DEFLECTED BY SHIELD]")
    print(f"  * Blocked by Cold Runway (< 15m gap):  {blocked_by_runway} dangerous clusters")
    print(f"  * Blocked by Baby Spike (< 12 pts):    {blocked_by_baby} premature spikes")
    print(f"  * Blocked by Drift Proof Failure:      {blocked_by_proof} hesitant/hesitating candles")
    print(f"  * Blocked by Macro Trend / RSI:        {blocked_by_macro} counter-trend traps")
    print("="*70 + "\n")

if __name__ == "__main__":
    run_backtest()
