"""
Confluence Suite Backtest Runner
================================
Tests the combined Confluence Engine (SMC Sweeps + Key Level + Order Block Confluence).
"""

import os
import sys
import pandas as pd
from datetime import datetime

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from strategies.institutional_suite import InstitutionalStrategySuite, SuiteAction
from backtest_institutional_suite import fetch_xauusd_candles, simulate_signals

def run_test():
    print("=" * 65)
    print("      INSTITUTIONAL CONFLUENCE ENGINE BACKTEST (GOLD)")
    print("=" * 65)
    df = fetch_xauusd_candles(n_candles=20000)
    print(f"Data period: {df['datetime'].iloc[0]} to {df['datetime'].iloc[-1]} ({len(df)} candles)")

    suite = InstitutionalStrategySuite()
    confluence_decisions = suite.analyze_confluence_market(df, require_confluence=False)
    print(f"Total Confluence Setups Generated: {len(confluence_decisions)}")

    for d in confluence_decisions[-5:]:
        print(f"[{d.timestamp}] {d.action.name:<10} Entry: ${d.entry_price:.2f} | SL: ${d.stop_loss:.2f} | TP: ${d.take_profit:.2f} | {d.confidence_tier}")

    simulate_signals(confluence_decisions, df, strategy_name="Unified Institutional Confluence Engine (Kojo + Jeff + Habby)")

if __name__ == "__main__":
    run_test()
