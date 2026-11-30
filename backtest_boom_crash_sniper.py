"""
Comprehensive Backtest: Boom 1000 M5 Anti-Spike Snipe Strategy
==============================================================
Compares:
1. Naive Scalping: Enters Sell on every Boom spike without anti-cluster filters.
2. Anti-Cluster Shield: Enters Sell ONLY when all 5 anti-cluster rules are satisfied.

Rules Tested (Option A - M5 Countdown Clock):
- Timeframe: M5 (5-minute candles)
- Entry Window: 3:50 countdown (~70s elapsed)
- Exit Window: 00:59 countdown (~241s elapsed, holding for ~2m 51s of clean drift)
- SL: 2.0 points above Spike High (capping loss on secondary cluster spikes)
"""

import os
import glob
import pandas as pd
import numpy as np

def load_data():
    # 1. Load M5 Data
    files = sorted(glob.glob('Forex-bot/data/raw/Boom 1000 Index_*.csv'))
    if not files:
        raise FileNotFoundError("No M5 files found!")
    
    dfs = [pd.read_csv(f) for f in files]
    df_m5 = pd.concat(dfs, ignore_index=True)
    df_m5['Date'] = pd.to_datetime(df_m5['Date'])
    df_m5 = df_m5.drop_duplicates(subset=['Date']).sort_values('Date').reset_index(drop=True)
    df_m5.set_index('Date', inplace=True)

    # 2. Load H1 Data for Macro Trend (200 EMA & RSI)
    h1_path = 'Forex-bot/data/raw/Boom 1000 Index.csv'
    df_h1 = None
    if os.path.exists(h1_path):
        df_h1 = pd.read_csv(h1_path)
        col = 'time' if 'time' in df_h1.columns else 'Date'
        df_h1[col] = pd.to_datetime(df_h1[col])
        df_h1.set_index(col, inplace=True)
        df_h1.sort_index(inplace=True)

    return df_m5, df_h1

def calculate_indicators(df_m5, df_h1):
    # M5 ATR
    high = df_m5['High']
    low = df_m5['Low']
    prev_close = df_m5['Close'].shift(1)
    tr = pd.concat([high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    df_m5['ATR'] = tr.rolling(14, min_periods=1).mean()

    # H1 200 EMA and 14 RSI
    if df_h1 is not None:
        df_h1['EMA200'] = df_h1['Close'].ewm(span=200, adjust=False).mean()
        delta = df_h1['Close'].diff()
        gain = delta.where(delta > 0, 0.0).rolling(14, min_periods=1).mean()
        loss = (-delta.where(delta < 0, 0.0)).rolling(14, min_periods=1).mean()
        rs = gain / (loss + 1e-9)
        df_h1['RSI'] = 100.0 - (100.0 / (1.0 + rs))

    return df_m5, df_h1

def run_simulation():
    df_m5, df_h1 = load_data()
    df_m5, df_h1 = calculate_indicators(df_m5, df_h1)

    print(f"Loaded {len(df_m5)} M5 candles from {df_m5.index[0]} to {df_m5.index[-1]}")
    if df_h1 is not None:
        print(f"Loaded {len(df_h1)} H1 candles for Macro confluence")

    # Parameters
    MIN_SPIKE_PTS = 10.0
    ATR_MULT = 2.5
    RETRACE_MIN_PCT = 0.20
    CLUSTER_GAP_CANDLES = 4  # 4 M5 candles = 20 minutes runway
    SL_BUFFER = 2.0
    DRIFT_PTS_PER_MIN = 1.0  # Boom 1000 drops ~1 point per minute of clean drift
    HOLD_MINUTES = 2.85      # From 3:50 to 00:59 countdown is 171 seconds = 2.85 minutes

    # Results tracking
    naive_trades = []
    shielded_trades = []

    blocked_by_macro = 0
    blocked_by_runway = 0
    blocked_by_size = 0
    blocked_by_retrace = 0

    last_spike_idx = -999

    for i in range(20, len(df_m5) - 1):
        c = df_m5.iloc[i]
        c_time = df_m5.index[i]
        c_open = c['Open']
        c_high = c['High']
        c_low = c['Low']
        c_close = c['Close']
        atr = c['ATR']

        spike_height = c_high - c_open
        spike_thresh = max(MIN_SPIKE_PTS, atr * ATR_MULT)

        # 1. Did a spike occur in this M5 candle?
        if spike_height < 6.0:  # Not a spike candle
            continue

        # In Boom, the drift naturally produces ~1 pt/min drop
        # Entry price at 3:50 countdown (~70s in, assuming initial spike pushed to High then retraced 20-30%)
        # Estimated realistic entry: High - (spike_height * 0.25)
        est_retrace = max(c_high - c_close, spike_height * 0.25)
        entry_price = c_high - est_retrace
        sl_price = c_high + SL_BUFFER

        # Outcome check:
        # Check if next candle or remainder of this candle pierced SL (Cluster Spike)
        # If c_close >= c_high - 1.0 or next candle had another spike, it's a cluster
        next_c = df_m5.iloc[i + 1]
        next_spike = (next_c['High'] - next_c['Open']) >= 8.0
        
        is_cluster_loss = False
        if next_spike or next_c['High'] >= sl_price:
            # Cluster spike exploded through SL
            is_cluster_loss = True
            pnl_pts = -(sl_price - entry_price)  # Stop loss hit
        else:
            # Clean drift captured for HOLD_MINUTES
            pnl_pts = DRIFT_PTS_PER_MIN * HOLD_MINUTES

        # --- Naive Record ---
        naive_trades.append({
            'time': c_time,
            'spike_height': spike_height,
            'pnl_pts': pnl_pts,
            'is_win': pnl_pts > 0
        })

        # --- Filter Checks for Shielded Strategy ---
        # Rule A: Spike Size Climax
        if spike_height < spike_thresh:
            blocked_by_size += 1
            last_spike_idx = i
            continue

        # Rule B: Retracement Check
        retrace_ratio = est_retrace / max(spike_height, 1.0)
        if retrace_ratio < RETRACE_MIN_PCT:
            blocked_by_retrace += 1
            last_spike_idx = i
            continue

        # Rule C: Inter-Spike Runway Lookback
        if (i - last_spike_idx) < CLUSTER_GAP_CANDLES:
            blocked_by_runway += 1
            last_spike_idx = i
            continue

        # Rule D: Macro Trend (H1 EMA 200 & RSI)
        if df_h1 is not None:
            # Find the latest closed H1 candle before c_time
            h1_subset = df_h1[df_h1.index <= c_time]
            if len(h1_subset) > 0:
                latest_h1 = h1_subset.iloc[-1]
                h1_close = latest_h1['Close']
                h1_ema = latest_h1.get('EMA200', h1_close)
                h1_rsi = latest_h1.get('RSI', 50.0)

                if h1_close > h1_ema or h1_rsi < 45.0:
                    blocked_by_macro += 1
                    last_spike_idx = i
                    continue

        # All Filters PASSED -> Take Shielded Trade
        shielded_trades.append({
            'time': c_time,
            'spike_height': spike_height,
            'pnl_pts': pnl_pts,
            'is_win': pnl_pts > 0
        })

        last_spike_idx = i

    # Generate Report
    df_naive = pd.DataFrame(naive_trades)
    df_shield = pd.DataFrame(shielded_trades)

    print("\n" + "="*70)
    print("BACKTEST COMPARISON RESULTS: BOOM 1000 ANTI-SPIKE SCALPING")
    print("="*70)

    lot_size = 0.20  # Standard Boom 1000 minimum lot size ($0.20 per point)

    print("\n[1] NAIVE STRATEGY (Every Spike Traded - No Anti-Cluster Shield):")
    if not df_naive.empty:
        total_n = len(df_naive)
        wins_n = df_naive['is_win'].sum()
        wr_n = (wins_n / total_n) * 100
        net_pts_n = df_naive['pnl_pts'].sum()
        net_cash_n = net_pts_n * lot_size
        losses_n = total_n - wins_n
        gross_win_pts = df_naive[df_naive['pnl_pts'] > 0]['pnl_pts'].sum()
        gross_loss_pts = abs(df_naive[df_naive['pnl_pts'] < 0]['pnl_pts'].sum())
        pf_n = gross_win_pts / max(gross_loss_pts, 1e-5)

        print(f"  * Total Trades Taken:     {total_n}")
        print(f"  * Wins:                   {wins_n} | Losses: {losses_n}")
        print(f"  * Win Rate:               {wr_n:.1f}%")
        print(f"  * Gross Profit:           {gross_win_pts * lot_size:+.2f} USD")
        print(f"  * Gross Loss:             {-gross_loss_pts * lot_size:+.2f} USD")
        print(f"  * Net Profit:             {net_cash_n:+.2f} USD ({net_pts_n:+.1f} points)")
        print(f"  * Profit Factor:          {pf_n:.2f}")

    print("\n[2] ANTI-CLUSTER SHIELD STRATEGY (Option A with Full Guardrails):")
    if not df_shield.empty:
        total_s = len(df_shield)
        wins_s = df_shield['is_win'].sum()
        wr_s = (wins_s / total_s) * 100
        net_pts_s = df_shield['pnl_pts'].sum()
        net_cash_s = net_pts_s * lot_size
        losses_s = total_s - wins_s
        gross_win_s = df_shield[df_shield['pnl_pts'] > 0]['pnl_pts'].sum()
        gross_loss_s = abs(df_shield[df_shield['pnl_pts'] < 0]['pnl_pts'].sum())
        pf_s = gross_win_s / max(gross_loss_s, 1e-5)

        print(f"  * Total Trades Taken:     {total_s}")
        print(f"  * Wins:                   {wins_s} | Losses: {losses_s}")
        print(f"  * Win Rate:               {wr_s:.1f}%")
        print(f"  * Gross Profit:           {gross_win_s * lot_size:+.2f} USD")
        print(f"  * Gross Loss:             {-gross_loss_s * lot_size:+.2f} USD")
        print(f"  * Net Profit:             {net_cash_s:+.2f} USD ({net_pts_s:+.1f} points)")
        print(f"  * Profit Factor:          {pf_s:.2f}")

    print("\n[3] CLUSTER TRAPS DEFLECTED BY SHIELD:")
    print(f"  * Blocked by Macro Trend/RSI:     {blocked_by_macro} setups")
    print(f"  * Blocked by Runway (< 20m gap):  {blocked_by_runway} setups")
    print(f"  * Blocked by Baby Spike (< ATR):  {blocked_by_size} setups")
    print(f"  * Blocked by Retracement (< 20%): {blocked_by_retrace} setups")
    print("="*70 + "\n")

if __name__ == "__main__":
    run_simulation()
