"""Unit tests for Forex-bot/forex_ict_radar.py (46-Symbol H1 Sweep+Engulf & Legacy ICT Mode)."""

import unittest
from datetime import datetime, timezone

from forex_ict_radar import (
    DEFAULT_SYMBOLS,
    ForexICTRadar,
    aggregate_daily_bars,
    detect_cisd_on_last_bar,
    detect_h1_3bar_sweep_engulf,
    evaluate_ict_pair,
    get_closed_bars,
    load_ict_config,
    parse_symbols,
    sanitize_bars,
)


def _bar(epoch: int, o: float, h: float, l: float, c: float) -> dict:
    return {"epoch": epoch, "open": o, "high": h, "low": l, "close": c}


class TestForexRadar46Symbols(unittest.TestCase):
    def test_all_46_requested_symbols_parse(self):
        raw = (
            "audcad,audchf,audjpy,audnzd,audusd,cadchf,cadjpy,chfjpy,"
            "euraud,eurcad,eurchf,eurgbp,eurjpy,eurnzd,eurusd,"
            "gbpaud,gbpcad,gbpchf,gbpjpy,gbpnzd,gbpusd,"
            "nzdcad,nzdchf,nzdjpy,nzdusd,"
            "usdbrl,usdcad,usddkk,usdhkd,usdjpy,usdmxn,usdpln,usdzar,"
            "btceur,btcusd,dogusd,etheur,ethusd,ltcusd,solusd,xrpusd,"
            "jpn225,nas100,sp500,uk100,us30"
        )
        parsed = parse_symbols(raw)
        self.assertEqual(len(parsed), 46)
        self.assertEqual(parsed, DEFAULT_SYMBOLS)

    def test_h1_bullish_3_bearish_sweep_and_engulf(self):
        # 3 consecutive bearish H1 bars followed by bullish bar sweeping C3 low & engulfing C3 open
        bars = [
            _bar(3600 * 1, 1.1060, 1.1065, 1.1045, 1.1050),  # bear 1
            _bar(3600 * 2, 1.1050, 1.1052, 1.1030, 1.1035),  # bear 2
            _bar(3600 * 3, 1.1035, 1.1040, 1.1018, 1.1020),  # bear 3 (low=1.1018, open=1.1035)
            _bar(3600 * 4, 1.1020, 1.1042, 1.1012, 1.1038),  # bull 4: sweeps 1.1012 < 1.1018 & closes 1.1038 > 1.1035
        ]
        sig = detect_h1_3bar_sweep_engulf("EURUSD", bars)
        self.assertIsNotNone(sig)
        self.assertEqual(sig.direction, "BULLISH")
        self.assertEqual(sig.engulf_type, "FULL_RANGE_ENGULF")
        self.assertAlmostEqual(sig.swept_level, 1.1018)
        self.assertAlmostEqual(sig.sweep_extreme, 1.1012)

        # Missing sweep (low=1.1019 > 1.1018) MUST be rejected
        no_sweep = list(bars[:-1]) + [_bar(3600 * 4, 1.1020, 1.1042, 1.1019, 1.1038)]
        self.assertIsNone(detect_h1_3bar_sweep_engulf("EURUSD", no_sweep))

        # Missing engulf (close=1.1033 < 1.1035 open) MUST be rejected
        no_engulf = list(bars[:-1]) + [_bar(3600 * 4, 1.1020, 1.1036, 1.1012, 1.1033)]
        self.assertIsNone(detect_h1_3bar_sweep_engulf("EURUSD", no_engulf))

        # Only 2 bearish bars (c1 was bullish) MUST be rejected
        only_two = [_bar(3600 * 1, 1.1045, 1.1060, 1.1040, 1.1055)] + bars[1:]
        self.assertIsNone(detect_h1_3bar_sweep_engulf("EURUSD", only_two))

    def test_h1_bearish_3_bullish_sweep_and_engulf(self):
        bars = [
            _bar(3600 * 1, 1.2950, 1.2965, 1.2948, 1.2960),  # bull 1
            _bar(3600 * 2, 1.2960, 1.2978, 1.2958, 1.2974),  # bull 2
            _bar(3600 * 3, 1.2974, 1.2990, 1.2970, 1.2986),  # bull 3 (high=1.2990, open=1.2974)
            _bar(3600 * 4, 1.2986, 1.2995, 1.2968, 1.2971),  # bear 4: sweeps 1.2995 > 1.2990 & closes 1.2971 < 1.2974
        ]
        sig = detect_h1_3bar_sweep_engulf("GBPUSD", bars)
        self.assertIsNotNone(sig)
        self.assertEqual(sig.direction, "BEARISH")
        self.assertEqual(sig.engulf_type, "FULL_RANGE_ENGULF")

        # Missing high sweep MUST be rejected
        no_sweep = list(bars[:-1]) + [_bar(3600 * 4, 1.2986, 1.2989, 1.2968, 1.2971)]
        self.assertIsNone(detect_h1_3bar_sweep_engulf("GBPUSD", no_sweep))

        # Missing engulf (close=1.2976 > 1.2974 open) MUST be rejected
        no_engulf = list(bars[:-1]) + [_bar(3600 * 4, 1.2986, 1.2995, 1.2975, 1.2976)]
        self.assertIsNone(detect_h1_3bar_sweep_engulf("GBPUSD", no_engulf))

    def test_sanitize_bars_and_radar_deduplication(self):
        raw = [
            {"epoch": 3600 * 2, "open": 1.1050, "high": 1.1052, "low": 1.1030, "close": 1.1035},
            {"epoch": 3600 * 1, "open": 1.1060, "high": 1.1065, "low": 1.1045, "close": 1.1050},
            {"epoch": 3600 * 9, "open": None, "high": 1.1, "low": 1.0, "close": 1.0},  # invalid Yahoo row
            {"epoch": 3600 * 3, "open": 1.1035, "high": 1.1040, "low": 1.1018, "close": 1.1020},
        ]
        clean = sanitize_bars(raw)
        self.assertEqual([b["epoch"] for b in clean], [3600, 7200, 10800])

        cfg = load_ict_config()
        cfg["strategy"] = "H1_3BAR_SWEEP_ENGULF"
        cfg["symbols"] = ["EURUSD"]
        radar = ForexICTRadar(cfg)
        radar.bars["EURUSD"]["H1"] = clean
        # Prime at end of bar 3 (now = 3600*4)
        radar.prime_eval_watermarks(now_ts=3600 * 4)
        # Re-evaluating same closed bar does NOT alert
        self.assertEqual(radar.evaluate_symbol_ltf("EURUSD", "H1", now_ts=3600 * 4), [])

        # Append closed bar 4 (bullish sweep + engulf) and move clock past bar 4 close (3600*5)
        radar.bars["EURUSD"]["H1"].append(
            _bar(3600 * 4, 1.1020, 1.1042, 1.1012, 1.1038)
        )
        fired = radar.evaluate_symbol_ltf("EURUSD", "H1", now_ts=3600 * 5 + 10)
        self.assertEqual(len(fired), 1)
        self.assertEqual(fired[0].direction, "BULLISH")

        # Calling again on the same bar does NOT duplicate alert
        self.assertEqual(radar.evaluate_symbol_ltf("EURUSD", "H1", now_ts=3600 * 5 + 20), [])

    def test_legacy_ict_functions_preserved(self):
        days = [
            _bar(int(datetime(2026, 11, 30, 0, 0, tzinfo=timezone.utc).timestamp()), 1.100, 1.105, 1.095, 1.102),
            _bar(int(datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc).timestamp()), 1.102, 1.110, 1.101, 1.108),
        ]
        self.assertEqual(len(aggregate_daily_bars(days, "W1")), 1)
        self.assertEqual(len(aggregate_daily_bars(days, "MN")), 2)
        bull_bars = [
            _bar(100, 1.1040, 1.1060, 1.1035, 1.1055),
            _bar(200, 1.1055, 1.1058, 1.1025, 1.1030),
            _bar(300, 1.1030, 1.1035, 1.1010, 1.1015),
            _bar(400, 1.1015, 1.1068, 1.1012, 1.1062),
        ]
        self.assertEqual(detect_cisd_on_last_bar(bull_bars)[0][0], "BULLISH")


if __name__ == "__main__":
    unittest.main()
