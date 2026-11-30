"""
Backtest Engine for the Complete Institutional Strategy Suite
==============================================================
Tests all 3 strategies individually and as a unified confluence suite:
1. Kojo Forex: SMC Session Liquidity Sweeps & FVGs
2. Jeff Benson: Key Level Break & Retest
3. HabbyFX: Supply & Demand Order Blocks
"""

import os
import sys
import pandas as pd
import numpy as np
from datetime import datetime

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from strategies.xauusd_smc_strategy import XAUUSDSMCStrategy, SMCSignalType
from strategies.key_level_break_retest import KeyLevelBreakRetestStrategy, BreakRetestSignalType
from strategies.supply_demand_order_block import SupplyDemandOrderBlockStrategy, SDTradeAction
from strategies.institutional_suite import InstitutionalStrategySuite
from utils.config_loader import load_config
import MetaTrader5 as mt5


def fetch_xauusd_candles(n_candles: int = 15000) -> pd.DataFrame:
    config = load_config()
    mt5_cfg = config['brokers']['mt5']
    mt5.initialize(login=int(mt5_cfg['login']), password=mt5_cfg['password'], server=mt5_cfg['server'])
    mt5.symbol_select("XAUUSD", True)
    rates = mt5.copy_rates_from_pos("XAUUSD", mt5.TIMEFRAME_M5, 0, n_candles)
    mt5.shutdown()

    if rates is None or len(rates) == 0:
        raise ValueError("Failed to fetch MT5 rates.")

    df = pd.DataFrame(rates)
    df['datetime'] = pd.to_datetime(df['time'], unit='s')
    df.rename(columns={'tick_volume': 'volume'}, inplace=True)
    return df[['datetime', 'open', 'high', 'low', 'close', 'volume']].copy()


def simulate_signals(signals, df, initial_capital=200.0, risk_pct=0.015, strategy_name=""):
    balance = initial_capital
    peak_balance = initial_capital
    max_dd = 0.0
    wins = 0
    losses = 0
    be_saves = 0
    total_profit = 0.0
    total_loss = 0.0

    df_sorted = df.sort_values('datetime').reset_index(drop=True)
    dt_to_idx = {row['datetime']: i for i, row in df_sorted.iterrows()}

    for sig in signals:
        t = getattr(sig, 'timestamp', None)
        if t not in dt_to_idx:
            continue

        idx = dt_to_idx[t]
        entry = sig.entry_price
        sl = sig.stop_loss
        tp = sig.take_profit
        is_long = ("BUY" in getattr(sig, 'signal_type', getattr(sig, 'action', '')).name)

        sl_dist = abs(entry - sl)
        tp_dist = abs(tp - entry)
        if sl_dist <= 0:
            continue

        # Lot calculation (min 0.01, contract 100)
        risk_dollars = round(balance * risk_pct, 2)
        lot = max(0.01, round(risk_dollars / (sl_dist * 100.0), 2))
        actual_risk = round(sl_dist * lot * 100.0, 2)

        trade_done = False
        outcome = "OPEN"
        pnl = 0.0
        current_sl = sl
        moved_be = False

        for k in range(idx + 1, min(idx + 288, len(df_sorted))):
            bar = df_sorted.iloc[k]
            b_h, b_l = bar['high'], bar['low']

            if is_long:
                if not moved_be and (b_h - entry) >= (sl_dist * 1.5):
                    current_sl = entry + 0.10
                    moved_be = True

                if b_l <= current_sl:
                    trade_done = True
                    outcome = "BREAK_EVEN" if moved_be else "LOSS"
                    pnl = 0.10 if moved_be else -actual_risk
                    break

                if b_h >= tp:
                    trade_done = True
                    outcome = "WIN"
                    pnl = round(tp_dist * lot * 100.0, 2)
                    break
            else:
                if not moved_be and (entry - b_l) >= (sl_dist * 1.5):
                    current_sl = entry - 0.10
                    moved_be = True

                if b_h >= current_sl:
                    trade_done = True
                    outcome = "BREAK_EVEN" if moved_be else "LOSS"
                    pnl = 0.10 if moved_be else -actual_risk
                    break

                if b_l <= tp:
                    trade_done = True
                    outcome = "WIN"
                    pnl = round(tp_dist * lot * 100.0, 2)
                    break

        if not trade_done:
            continue

        balance += pnl
        if balance > peak_balance:
            peak_balance = balance
        dd = (peak_balance - balance) / peak_balance * 100.0 if peak_balance > 0 else 0.0
        if dd > max_dd:
            max_dd = dd

        if outcome == "WIN":
            wins += 1
            total_profit += pnl
        elif outcome == "BREAK_EVEN":
            be_saves += 1
        else:
            losses += 1
            total_loss += abs(pnl)

    total_trades = wins + losses + be_saves
    win_rate = (wins / total_trades * 100.0) if total_trades > 0 else 0.0
    pf = (total_profit / total_loss) if total_loss > 0 else (float('inf') if total_profit > 0 else 0.0)
    net_return = ((balance - initial_capital) / initial_capital) * 100.0

    print(f"\n--- {strategy_name.upper()} ---")
    print(f"Trades: {total_trades:<3} | Wins: {wins:<2} ({win_rate:4.1f}%) | Losses: {losses:<2} | BE Saves: {be_saves:<2}")
    print(f"Profit: +${total_profit:<6.2f} | Loss: -${total_loss:<6.2f} | Net: {net_return:+6.2f}% | PF: {pf:.2f} | Max DD: {max_dd:.1f}%")
    print(f"Final Balance: ${balance:,.2f}")
    return balance, pf, net_return


def run_full_suite_backtest(n_candles: int = 20000):
    print("=" * 70)
    print("       INSTITUTIONAL STRATEGY SUITE - MULTI-STRATEGY BACKTEST")
    print("=" * 70)
    print(f"Fetching {n_candles} M5 candles from MT5...")
    df = fetch_xauusd_candles(n_candles=n_candles)
    print(f"Data period: {df['datetime'].iloc[0]} to {df['datetime'].iloc[-1]} ({len(df)} candles)")

    # 1. Kojo Forex SMC Sweeps
    smc = XAUUSDSMCStrategy()
    smc_sigs = smc.analyze_market(df)
    simulate_signals(smc_sigs, df, strategy_name="1. Kojo Forex (SMC Liquidity Sweeps & FVG)")

    # 2. Jeff Benson Key Level Break & Retest
    br = KeyLevelBreakRetestStrategy()
    br_sigs = br.analyze_market(df)
    simulate_signals(br_sigs, df, strategy_name="2. Jeff Benson (Key Level Break & Retest)")

    # 3. HabbyFX Supply & Demand Order Blocks
    sd = SupplyDemandOrderBlockStrategy()
    sd_sigs = sd.analyze_market(df)
    simulate_signals(sd_sigs, df, strategy_name="3. HabbyFX (Supply & Demand Order Blocks)")
    print("\n" + "=" * 70)


if __name__ == "__main__":
    run_full_suite_backtest(n_candles=20000)
