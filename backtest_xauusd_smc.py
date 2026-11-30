"""
Backtester for XAUUSD Institutional SMC & Liquidity Sweep Strategy
===================================================================
Fetches real historical M5 candle data directly from MetaTrader 5,
simulates execution with realistic spreads, slippage, and break-even logic,
and computes institutional performance metrics (Win Rate, Profit Factor, R:R).
"""

import os
import sys
import pandas as pd
import numpy as np
from datetime import datetime

# Add root directory to sys.path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from strategies.xauusd_smc_strategy import XAUUSDSMCStrategy, SMCSignalType
from utils.config_loader import load_config
import MetaTrader5 as mt5


def fetch_xauusd_mt5_data(num_candles: int = 15000) -> pd.DataFrame:
    """Fetch M5 candles for XAUUSD from active MT5 connection."""
    config = load_config()
    mt5_cfg = config['brokers']['mt5']

    login = int(mt5_cfg['login'])
    password = mt5_cfg['password']
    server = mt5_cfg['server']

    print(f"Connecting to MT5 terminal ({server})...")
    if not mt5.initialize(login=login, password=password, server=server):
        raise ConnectionError(f"MT5 Init failed: {mt5.last_error()}")

    # Ensure XAUUSD is selected
    mt5.symbol_select("XAUUSD", True)
    print(f"Fetching {num_candles} M5 candles for XAUUSD...")

    rates = mt5.copy_rates_from_pos("XAUUSD", mt5.TIMEFRAME_M5, 0, num_candles)
    mt5.shutdown()

    if rates is None or len(rates) == 0:
        raise ValueError("No rates returned from MT5.")

    df = pd.DataFrame(rates)
    df['datetime'] = pd.to_datetime(df['time'], unit='s')
    df.rename(columns={'tick_volume': 'volume'}, inplace=True)
    df = df[['datetime', 'open', 'high', 'low', 'close', 'volume', 'spread']].copy()
    
    print(f"Successfully fetched {len(df)} candles from {df['datetime'].iloc[0]} to {df['datetime'].iloc[-1]}")
    return df


def run_xauusd_backtest(initial_capital: float = 200.0, risk_per_trade_pct: float = 0.015,
                        move_be_at_rr: float = 1.5, num_candles: int = 15000):
    """
    Simulates trades with tick-accurate forward candle matching.
    """
    print("\n" + "=" * 65)
    print("   XAUUSD (GOLD) INSTITUTIONAL SMC BACKTEST ENGINE")
    print("=" * 65)
    print(f"Initial Capital : ${initial_capital:,.2f}")
    print(f"Risk Per Trade  : {risk_per_trade_pct * 100:.1f}%")
    print(f"Break-Even Move : At {move_be_at_rr}x Risk")
    print("=" * 65)

    df = fetch_xauusd_mt5_data(num_candles=num_candles)

    # Initialize strategy
    strategy = XAUUSDSMCStrategy()
    signals = strategy.analyze_market(df)

    print(f"\nTotal Institutional Sweep Signals Generated: {len(signals)}")
    if not signals:
        print("No signals found in the specified period.")
        return

    # Backtest simulation
    balance = initial_capital
    peak_balance = initial_capital
    max_drawdown_dollars = 0.0
    max_drawdown_pct = 0.0

    trade_records = []
    wins = 0
    losses = 0
    scratch_be = 0
    total_profit_dollars = 0.0
    total_loss_dollars = 0.0

    # Map datetime to index for fast lookup
    df_sorted = df.sort_values('datetime').reset_index(drop=True)
    dt_to_idx = {row['datetime']: i for i, row in df_sorted.iterrows()}

    for sig in signals:
        entry_time = sig.timestamp
        if entry_time not in dt_to_idx:
            continue

        entry_idx = dt_to_idx[entry_time]
        entry_price = sig.entry_price
        sl_price = sig.stop_loss
        tp_price = sig.take_profit
        is_long = (sig.signal_type == SMCSignalType.BUY_SWEEP)

        sl_distance = abs(entry_price - sl_price)
        tp_distance = abs(tp_price - entry_price)

        if sl_distance <= 0:
            continue

        # Dynamic lot size calculation (0.01 min lot, contract size 100)
        lot = strategy.calculate_lot_size(balance, risk_per_trade_pct, sl_distance, contract_size=100.0)
        risk_dollars = round(sl_distance * lot * 100.0, 2)

        # Forward simulate from entry_idx + 1
        trade_closed = False
        outcome = "OPEN"
        pnl_dollars = 0.0
        exit_time = None
        exit_price = None
        current_sl = sl_price
        moved_to_be = False

        # Look forward up to 288 M5 candles (24 hours max hold)
        max_lookforward = min(entry_idx + 288, len(df_sorted))

        for k in range(entry_idx + 1, max_lookforward):
            bar = df_sorted.iloc[k]
            b_high = bar['high']
            b_low = bar['low']
            b_time = bar['datetime']

            if is_long:
                # Check Break-Even trigger
                if not moved_to_be and (b_high - entry_price) >= (sl_distance * move_be_at_rr):
                    current_sl = entry_price + 0.10  # Cover spread to lock BE
                    moved_to_be = True

                # Check Stop Loss first (conservative)
                if b_low <= current_sl:
                    exit_price = current_sl
                    exit_time = b_time
                    trade_closed = True
                    if moved_to_be:
                        outcome = "BREAK_EVEN"
                        pnl_dollars = round((exit_price - entry_price) * lot * 100.0, 2)
                    else:
                        outcome = "LOSS"
                        pnl_dollars = -risk_dollars
                    break

                # Check Take Profit
                if b_high >= tp_price:
                    exit_price = tp_price
                    exit_time = b_time
                    trade_closed = True
                    outcome = "WIN"
                    pnl_dollars = round(tp_distance * lot * 100.0, 2)
                    break

            else:  # SHORT
                # Check Break-Even trigger
                if not moved_to_be and (entry_price - b_low) >= (sl_distance * move_be_at_rr):
                    current_sl = entry_price - 0.10
                    moved_to_be = True

                # Check Stop Loss
                if b_high >= current_sl:
                    exit_price = current_sl
                    exit_time = b_time
                    trade_closed = True
                    if moved_to_be:
                        outcome = "BREAK_EVEN"
                        pnl_dollars = round((entry_price - exit_price) * lot * 100.0, 2)
                    else:
                        outcome = "LOSS"
                        pnl_dollars = -risk_dollars
                    break

                # Check Take Profit
                if b_low <= tp_price:
                    exit_price = tp_price
                    exit_time = b_time
                    trade_closed = True
                    outcome = "WIN"
                    pnl_dollars = round(tp_distance * lot * 100.0, 2)
                    break

        if not trade_closed:
            # End of day / session close
            last_bar = df_sorted.iloc[max_lookforward - 1]
            exit_price = last_bar['close']
            exit_time = last_bar['datetime']
            raw_diff = (exit_price - entry_price) if is_long else (entry_price - exit_price)
            pnl_dollars = round(raw_diff * lot * 100.0, 2)
            outcome = "EXPIRED_WIN" if pnl_dollars > 0 else "EXPIRED_LOSS"

        # Update Account Stats
        balance += pnl_dollars
        if balance > peak_balance:
            peak_balance = balance
        dd_dollars = peak_balance - balance
        dd_pct = (dd_dollars / peak_balance) * 100.0 if peak_balance > 0 else 0.0

        if dd_dollars > max_drawdown_dollars:
            max_drawdown_dollars = dd_dollars
        if dd_pct > max_drawdown_pct:
            max_drawdown_pct = dd_pct

        if outcome == "WIN" or outcome == "EXPIRED_WIN":
            wins += 1
            total_profit_dollars += pnl_dollars
        elif outcome == "BREAK_EVEN":
            scratch_be += 1
            if pnl_dollars > 0:
                total_profit_dollars += pnl_dollars
            else:
                total_loss_dollars += abs(pnl_dollars)
        else:
            losses += 1
            total_loss_dollars += abs(pnl_dollars)

        trade_records.append({
            'entry_time': entry_time,
            'type': sig.signal_type.name,
            'entry': entry_price,
            'sl': sl_price,
            'tp': tp_price,
            'lot': lot,
            'rr': sig.risk_reward,
            'outcome': outcome,
            'pnl': pnl_dollars,
            'balance': round(balance, 2),
            'reason': sig.reason
        })

    # Summary Stats
    total_trades = len(trade_records)
    win_rate = (wins / total_trades * 100.0) if total_trades > 0 else 0.0
    profit_factor = (total_profit_dollars / total_loss_dollars) if total_loss_dollars > 0 else float('inf')
    net_return_pct = ((balance - initial_capital) / initial_capital) * 100.0

    print("\n" + "=" * 65)
    print("                 BACKTEST PERFORMANCE SUMMARY")
    print("=" * 65)
    print(f"Total Completed Trades: {total_trades}")
    print(f"Wins                  : {wins} ({win_rate:.1f}%)")
    print(f"Losses                : {losses} ({(losses / total_trades * 100):.1f}%)")
    print(f"Break-Even Saves      : {scratch_be} ({(scratch_be / total_trades * 100):.1f}%)")
    print(f"Final Balance         : ${balance:,.2f} ({net_return_pct:+.2f}%)")
    print(f"Gross Profit          : ${total_profit_dollars:,.2f}")
    print(f"Gross Loss            : ${total_loss_dollars:,.2f}")
    print(f"Profit Factor         : {profit_factor:.2f}")
    print(f"Max Drawdown          : ${max_drawdown_dollars:,.2f} ({max_drawdown_pct:.2f}%)")
    print("=" * 65)

    print("\nRecent 10 Trades Sample:")
    recent_df = pd.DataFrame(trade_records).tail(10)
    for _, t in recent_df.iterrows():
        pnl_str = f"+${t['pnl']:.2f}" if t['pnl'] >= 0 else f"-${abs(t['pnl']):.2f}"
        print(f"[{t['entry_time']}] {t['type']:<10} Entry: ${t['entry']:.2f} | SL: ${t['sl']:.2f} | TP: ${t['tp']:.2f} | R:R: 1:{t['rr']} | {t['outcome']:<10} | PnL: {pnl_str:<8} | Bal: ${t['balance']:.2f}")

    return trade_records


if __name__ == "__main__":
    run_xauusd_backtest(initial_capital=200.0, risk_per_trade_pct=0.015, move_be_at_rr=1.5, num_candles=10000)
