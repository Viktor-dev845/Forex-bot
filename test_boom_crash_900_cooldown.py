"""
Unit tests for Crash 900 & Boom 900 M5 (and legacy M1) BB-Cooldown Engine.
"""
import pandas as pd
from strategies.boom_crash_900_cooldown import BoomCrash900CooldownStrategy, BC900SignalType


def _make_df(n_bars=60, base=17300.0, drift=+5.5, spikes=None, freq="5min"):
    spikes = spikes or {}
    idx = pd.date_range("2026-11-28 09:00", periods=n_bars, freq=freq)
    opens, highs, lows, closes = [], [], [], []
    p = base
    for i in range(n_bars):
        o = p
        chg = spikes.get(i, drift)
        c = o + chg
        h = max(o, c) + 0.1
        l = min(o, c) - 0.1
        opens.append(o); highs.append(h); lows.append(l); closes.append(c)
        p = c
    return pd.DataFrame({"Open": opens, "High": highs, "Low": lows, "Close": closes, "Volume": 100}, index=idx)


def test_m5_inside_bb_waits_20m_and_fires_on_25th_min_with_reset():
    strat = BoomCrash900CooldownStrategy({
        "boom_crash_900": {
            "enabled": True, "timeframe": "M5", "bb_period": 18, "bb_std": 2.0,
            "in_bb_wait_bars": 4, "out_bb_wait_bars": 2, "hold_candles": 1
        }
    })
    # Steady upward M5 drift (+5.5/bar) widens BB std -> a modest -8pt red bar stays INSIDE BB
    df = _make_df(50, base=17300.0, drift=+5.5, spikes={35: -8.0})
    # After 3 clean M5 bars (15m): last_closed = 38 -> df[:40] -> MUST WAIT (3/4 bars = 15/20m)
    sig_15m = strat.analyze("Crash 900 Index", df_m5=df.iloc[:40], current_price=df["Close"].iloc[39])
    assert sig_15m.signal_type == BC900SignalType.DO_NOTHING and "3/4" in sig_15m.reason, f"Got {sig_15m}"

    # After 4 clean M5 bars (20m): last_closed = 39 -> df[:41] -> FIRES BUY on 5th M5 bar (20m->25m)!
    sig_20m = strat.analyze("Crash 900 Index", df_m5=df.iloc[:41], current_price=df["Close"].iloc[40])
    assert sig_20m.signal_type == BC900SignalType.BUY, f"Expected BUY, got {sig_20m}"
    assert sig_20m.wait_type == "M5_InBB20m"
    assert sig_20m.hold_candles == 1 and sig_20m.hold_minutes == 5

    # Deduplication on same spike
    sig_dup = strat.analyze("Crash 900 Index", df_m5=df.iloc[:41], current_price=df["Close"].iloc[40])
    assert sig_dup.signal_type == BC900SignalType.DO_NOTHING

    # Reset test: another red M5 bar hits at idx 38 (bar 3 of waiting) -> timer MUST reset back to 1/4 at idx 39!
    strat_r = BoomCrash900CooldownStrategy({"boom_crash_900": {"enabled": True, "timeframe": "M5"}})
    df_r = _make_df(50, base=17300.0, drift=+5.5, spikes={35: -8.0, 38: -4.0})
    sig_reset = strat_r.analyze("Crash 900 Index", df_m5=df_r.iloc[:41], current_price=df_r["Close"].iloc[40])
    assert sig_reset.signal_type == BC900SignalType.DO_NOTHING and "1/4" in sig_reset.reason, f"Got {sig_reset}"
    print("[PASS] M5 Inside-BB 20m wait (fire 25th min, hold 1 M5) + spike reset verified")


def test_m5_crossed_lower_bb_waits_2_green_candles():
    strat = BoomCrash900CooldownStrategy({
        "boom_crash_900": {
            "enabled": True, "timeframe": "M5", "bb_period": 18, "bb_std": 2.0,
            "in_bb_wait_bars": 4, "out_bb_wait_bars": 2, "hold_candles": 1
        }
    })
    # Huge -80pt crash at idx 35 clearly pierces Lower BB(18, 2.0)
    df = _make_df(50, base=17300.0, drift=+1.5, spikes={35: -80.0})
    # After 1 green M5 candle: last_closed = 36 -> df[:38] -> MUST WAIT (1/2)
    sig_1g = strat.analyze("Crash 900 Index", df_m5=df.iloc[:38], current_price=df["Close"].iloc[37])
    assert sig_1g.signal_type == BC900SignalType.DO_NOTHING and "1/2" in sig_1g.reason, f"Got {sig_1g}"

    # After 2 consecutive clean green M5 candles: last_closed = 37 -> df[:39] -> FIRES BUY [M5_LoBB2g]!
    sig_2g = strat.analyze("Crash 900 Index", df_m5=df.iloc[:39], current_price=df["Close"].iloc[38])
    assert sig_2g.signal_type == BC900SignalType.BUY, f"Expected BUY, got {sig_2g}"
    assert sig_2g.wait_type == "M5_LoBB2g"
    assert sig_2g.hold_candles == 1 and sig_2g.hold_minutes == 5
    print("[PASS] M5 Crossed Lower-BB 2-green-candle wait (hold 1 M5) verified")


def test_m5_isolated_daily_limits():
    strat = BoomCrash900CooldownStrategy({
        "boom_crash_900": {"enabled": True, "timeframe": "M5", "daily_profit_target": 5.0, "daily_loss_limit": 6.0}
    })
    df = _make_df(50, base=17300.0, drift=+1.5, spikes={35: -80.0})
    strat.record_pnl(5.10)
    sig_tp = strat.analyze("Crash 900 Index", df_m5=df.iloc[:39], current_price=17250.0)
    assert sig_tp.signal_type == BC900SignalType.DO_NOTHING and "Profit Target" in sig_tp.reason

    strat2 = BoomCrash900CooldownStrategy({
        "boom_crash_900": {"enabled": True, "timeframe": "M5", "daily_profit_target": 5.0, "daily_loss_limit": 6.0}
    })
    strat2.record_pnl(-6.50)
    sig_sl = strat2.analyze("Crash 900 Index", df_m5=df.iloc[:39], current_price=17250.0)
    assert sig_sl.signal_type == BC900SignalType.DO_NOTHING and "Loss Limit" in sig_sl.reason
    print("[PASS] M5 Isolated daily +$5 target & -$6 loss stop verified")


if __name__ == "__main__":
    test_m5_inside_bb_waits_20m_and_fires_on_25th_min_with_reset()
    test_m5_crossed_lower_bb_waits_2_green_candles()
    test_m5_isolated_daily_limits()
    print("\nALL CRASH 900 M5 TESTS PASSED!")
