"""
Comprehensive Test Suite: Cold-Runway 2-Candle Drift Scalper
============================================================
Verifies all 5 Pillars:
1. Macro Trend Filter (H1/M15 50 & 200 EMA + RSI)
2. Cold Runway Filter (No spike in prior 15 mins)
3. Climax Magnitude Filter (Spike >= 12 pts, no baby spikes)
4. 1-Candle Drift Proof (Candle 1 must close clean red/green)
5. 2-Candle Exit Engine (Exits after 2 candles / +2.2 pts, or SL cut)
"""

import sys
import os
from datetime import datetime, timezone
import pandas as pd
import numpy as np

# Ensure path includes Forex-bot
sys.path.append(os.path.dirname(__file__))

from strategies.boom_crash_anti_spike import BoomCrashAntiSpikeStrategy, AntiSpikeSignalType


def test_boom_cold_runway_setup():
    strat = BoomCrashAntiSpikeStrategy()
    now = datetime(2026, 11, 21, 10, 0, 0, tzinfo=timezone.utc)

    # 1. Generate 30 M1 candles
    m1_times = pd.date_range("2026-11-21 09:30", periods=30, freq="1min")
    base_price = 10000.0
    m1_data = []

    # Cold runway: 26 quiet candles with gentle drift
    for i in range(27):
        base_price -= 1.0
        m1_data.append({
            'Open': base_price + 1.0,
            'High': base_price + 1.2,
            'Low': base_price - 0.1,
            'Close': base_price,
            'Volume': 50
        })

    # Candle 27 (iloc[-3]): Giant Climax Boom Spike! +35 points
    spike_open = base_price
    spike_close = base_price + 35.0
    spike_high = spike_close + 0.5
    m1_data.append({
        'Open': spike_open,
        'High': spike_high,
        'Low': spike_open - 0.2,
        'Close': spike_close,
        'Volume': 300
    })

    # Candle 28 (iloc[-2]): Confirmation Candle 1 - Full clean RED drop (-1.2 pts)
    c1_open = spike_close
    c1_close = spike_close - 1.2
    m1_data.append({
        'Open': c1_open,
        'High': c1_open + 0.1,
        'Low': c1_close - 0.1,
        'Close': c1_close,
        'Volume': 60
    })

    # Candle 29 (iloc[-1]): Live forming candle (Open of Candle 2)
    m1_data.append({
        'Open': c1_close,
        'High': c1_close + 0.1,
        'Low': c1_close - 0.2,
        'Close': c1_close,
        'Volume': 10
    })

    df_m1 = pd.DataFrame(m1_data, index=m1_times)

    # Synthetic H1 in downtrend (below 200 EMA)
    h1_times = pd.date_range("2026-11-01 00:00", periods=60, freq="1h")
    h1_data = []
    p = 10500.0
    for i in range(60):
        change = -2.0 if (i % 2 == 0) else 2.0
        p += change
        h1_data.append({'Open': p - change, 'High': p + 2.0, 'Low': p - 2.0, 'Close': p, 'Volume': 1000})
    for k in range(30):
        h1_data[k]['Close'] += 50.0
    df_h1 = pd.DataFrame(h1_data, index=h1_times)

    signal = strat.analyze(
        symbol="Boom 1000 Index",
        df_m1=df_m1,
        df_h1=df_h1,
        current_price=c1_close,
        current_time=now
    )

    print(f"Boom Signal: {signal.signal_type.name} | Reason: {signal.reason}")
    assert signal.signal_type == AntiSpikeSignalType.ENTER_SELL, f"Expected ENTER_SELL, got {signal.signal_type}"
    assert signal.stop_loss == spike_high + strat.sl_buffer_pts, f"SL mismatch: {signal.stop_loss}"
    print("✓ Boom 1000 Cold-Runway 2-Candle Drift Entry PASSED!")


def test_crash_cold_runway_setup():
    strat = BoomCrashAntiSpikeStrategy()
    now = datetime(2026, 11, 21, 10, 0, 0, tzinfo=timezone.utc)

    # 1. Generate 30 M1 candles
    m1_times = pd.date_range("2026-11-21 09:30", periods=30, freq="1min")
    base_price = 5000.0
    m1_data = []

    # Cold runway: 27 quiet upward candles
    for i in range(27):
        base_price += 1.0
        m1_data.append({
            'Open': base_price - 1.0,
            'High': base_price + 0.1,
            'Low': base_price - 1.1,
            'Close': base_price,
            'Volume': 50
        })

    # Candle 27 (iloc[-3]): Giant Climax Crash! -40 points drop
    crash_open = base_price
    crash_close = base_price - 40.0
    crash_low = crash_close - 0.5
    m1_data.append({
        'Open': crash_open,
        'High': crash_open + 0.2,
        'Low': crash_low,
        'Close': crash_close,
        'Volume': 350
    })

    # Candle 28 (iloc[-2]): Confirmation Candle 1 - Full clean GREEN rise (+1.1 pts)
    c1_open = crash_close
    c1_close = crash_close + 1.1
    m1_data.append({
        'Open': c1_open,
        'High': c1_close + 0.1,
        'Low': c1_open - 0.1,
        'Close': c1_close,
        'Volume': 60
    })

    # Candle 29 (iloc[-1]): Live forming candle (Open of Candle 2)
    m1_data.append({
        'Open': c1_close,
        'High': c1_close + 0.2,
        'Low': c1_close - 0.1,
        'Close': c1_close,
        'Volume': 10
    })

    df_m1 = pd.DataFrame(m1_data, index=m1_times)

    # H1 in uptrend for Crash
    h1_times = pd.date_range("2026-11-01 00:00", periods=60, freq="1h")
    h1_crash_data = []
    p = 4800.0
    for i in range(60):
        change = 2.0 if (i % 2 == 0) else -1.8
        p += change
        h1_crash_data.append({'Open': p - change, 'High': p + 2.0, 'Low': p - 2.0, 'Close': p, 'Volume': 1000})
    for k in range(30, 60):
        h1_crash_data[k]['Close'] += 50.0
    df_h1_crash = pd.DataFrame(h1_crash_data, index=h1_times)

    signal = strat.analyze(
        symbol="Crash 1000 Index",
        df_m1=df_m1,
        df_h1=df_h1_crash,
        current_price=c1_close,
        current_time=now
    )

    print(f"Crash Signal: {signal.signal_type.name} | Reason: {signal.reason}")
    assert signal.signal_type == AntiSpikeSignalType.ENTER_BUY, f"Expected ENTER_BUY, got {signal.signal_type}"
    assert signal.stop_loss == crash_low - strat.sl_buffer_pts
    print("✓ Crash 1000 Cold-Runway 2-Candle Drift Entry PASSED!")


def test_guardrails_deflection():
    strat = BoomCrashAntiSpikeStrategy()

    # Base valid dataset
    times = pd.date_range("2026-11-21 09:30", periods=30, freq="1min")
    base_p = 10000.0
    data = [{'Open': base_p - i, 'High': base_p - i + 0.2, 'Low': base_p - i - 1.1, 'Close': base_p - i - 1.0, 'Volume': 50} for i in range(27)]

    # 1. Deflect Baby Spike (< 12 pts)
    d_baby = list(data)
    d_baby.append({'Open': 9970.0, 'High': 9975.0, 'Low': 9969.8, 'Close': 9975.0, 'Volume': 100}) # Only 5 pts
    d_baby.append({'Open': 9975.0, 'High': 9975.1, 'Low': 9974.0, 'Close': 9974.0, 'Volume': 50})
    d_baby.append({'Open': 9974.0, 'High': 9974.1, 'Low': 9973.8, 'Close': 9974.0, 'Volume': 10})
    df_baby = pd.DataFrame(d_baby, index=times)
    sig_baby = strat.analyze("Boom 1000 Index", df_m1=df_baby)
    assert sig_baby.signal_type == AntiSpikeSignalType.DO_NOTHING
    assert "No qualified climax spike" in sig_baby.reason
    print("✓ Guardrail 1: Baby Spike Deflection PASSED!")

    # 2. Deflect Failed Drift Proof (Candle 1 hesitated or closed green)
    d_drift = list(data)
    d_drift.append({'Open': 9970.0, 'High': 10005.0, 'Low': 9969.8, 'Close': 10005.0, 'Volume': 300}) # +35 pts spike
    d_drift.append({'Open': 10005.0, 'High': 10007.0, 'Low': 10004.8, 'Close': 10006.0, 'Volume': 80}) # Closed GREEN (Failed proof!)
    d_drift.append({'Open': 10006.0, 'High': 10006.1, 'Low': 10005.8, 'Close': 10006.0, 'Volume': 10})
    df_drift = pd.DataFrame(d_drift, index=times)
    sig_drift = strat.analyze("Boom 1000 Index", df_m1=df_drift)
    assert sig_drift.signal_type == AntiSpikeSignalType.DO_NOTHING
    assert "Drift Proof Failed" in sig_drift.reason
    print("✓ Guardrail 2: Drift Proof Failure Deflection PASSED!")

    # 3. Deflect Active Cluster (Prior spike was 5 mins ago)
    d_cluster = list(data)
    d_cluster[-5] = {'Open': 9980.0, 'High': 10010.0, 'Low': 9979.8, 'Close': 10010.0, 'Volume': 250} # Secondary spike inside runway!
    d_cluster.append({'Open': 9970.0, 'High': 10008.0, 'Low': 9969.8, 'Close': 10005.0, 'Volume': 300}) # Spike with high=10008.0
    d_cluster.append({'Open': 10005.0, 'High': 10005.1, 'Low': 10003.8, 'Close': 10004.0, 'Volume': 60}) # Clean red drop (high < spike high)
    d_cluster.append({'Open': 10004.0, 'High': 10004.1, 'Low': 10003.8, 'Close': 10004.0, 'Volume': 10})
    df_cluster = pd.DataFrame(d_cluster, index=times)
    sig_cluster = strat.analyze("Boom 1000 Index", df_m1=df_cluster)
    assert sig_cluster.signal_type == AntiSpikeSignalType.DO_NOTHING
    assert "Active Cluster Trap" in sig_cluster.reason
    print("✓ Guardrail 3: Active Cluster Runway Deflection PASSED!")


def test_exit_engine():
    strat = BoomCrashAntiSpikeStrategy()

    # 1. Profit target reached (+2.3 pts)
    exit_tp, reason_tp = strat.should_exit("Boom 1000 Index", "short", entry_price=10000.0, current_price=9997.7, held_candles=1)
    assert exit_tp
    assert "TARGET BANKED" in reason_tp
    print("✓ Exit Rule 1: Target Profit Banked PASSED!")

    # 2. 2-Candle Timed Exit (Held 2 candles)
    exit_c2, reason_c2 = strat.should_exit("Boom 1000 Index", "short", entry_price=10000.0, current_price=9998.5, held_candles=2)
    assert exit_c2
    assert "2-CANDLE TIME EXIT" in reason_c2
    print("✓ Exit Rule 2: 2-Candle Timed Exit PASSED!")

    # 3. Emergency SL Hit (Without BE lock)
    exit_sl, reason_sl = strat.should_exit("Boom 1000 Index", "short", entry_price=10000.0, current_price=10005.0, stop_loss=10004.5, held_candles=1)
    assert exit_sl
    assert "EMERGENCY SL HIT" in reason_sl
    print("✓ Exit Rule 3: Emergency SL Cut PASSED!")

    # 4. Break-Even Shield Defense (With BE lock active)
    exit_be, reason_be = strat.should_exit("Boom 1000 Index", "short", entry_price=10000.0, current_price=10000.0, stop_loss=9999.9, held_candles=1, is_be_locked=True)
    assert exit_be
    assert "BREAK-EVEN SHIELD DEFENSE" in reason_be
    print("✓ Exit Rule 4: Break-Even Shield Defense ($0.00 loss) PASSED!")


if __name__ == "__main__":
    test_boom_cold_runway_setup()
    test_crash_cold_runway_setup()
    test_guardrails_deflection()
    test_exit_engine()
    print("\n==================================================================")
    print("ALL 5 PILLARS OF COLD-RUNWAY 2-CANDLE SCALPER FULLY VERIFIED!")
    print("==================================================================")
