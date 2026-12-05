"""Unit tests for Forex-bot/forex_ict_radar.py (ICT PD-Array + CISD Radar)."""

import unittest
from datetime import datetime, timezone

from forex_ict_radar import (
    DEFAULT_TF_PAIRS,
    ForexICTRadar,
    aggregate_daily_bars,
    compute_dealing_range,
    detect_cisd_on_last_bar,
    detect_htf_pd_arrays,
    evaluate_ict_pair,
    load_ict_config,
    parse_symbols,
    parse_tf_pairs,
)


def _bar(epoch: int, o: float, h: float, l: float, c: float) -> dict:
    return {"epoch": epoch, "open": o, "high": h, "low": l, "close": c}


class TestForexICTRadar(unittest.TestCase):
    def test_symbol_and_tf_pair_parsing(self):
        syms = parse_symbols("EURUSD,GOLD,NAS100,SP500,USDJPY")
        self.assertEqual(syms, ["frxEURUSD", "frxXAUUSD", "OTC_NDX", "OTC_SPC", "frxUSDJPY"])

        pairs = parse_tf_pairs(None)
        self.assertEqual(pairs, [("H1", "M5"), ("H4", "M15"), ("D1", "H1"), ("W1", "H4"), ("MN", "D1")])
        self.assertEqual(DEFAULT_TF_PAIRS, pairs)

    def test_d1_to_w1_and_mn_aggregation(self):
        # Mon 2026-11-30 to Fri 2026-12-04 spans Nov & Dec AND is one ISO week
        days = [
            _bar(int(datetime(2026, 11, 30, 0, 0, tzinfo=timezone.utc).timestamp()), 1.100, 1.105, 1.095, 1.102),
            _bar(int(datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc).timestamp()), 1.102, 1.110, 1.101, 1.108),
            _bar(int(datetime(2026, 12, 2, 0, 0, tzinfo=timezone.utc).timestamp()), 1.108, 1.112, 1.104, 1.106),
        ]
        w1 = aggregate_daily_bars(days, "W1")
        mn = aggregate_daily_bars(days, "MN")
        self.assertEqual(len(w1), 1)
        self.assertAlmostEqual(w1[0]["open"], 1.100)
        self.assertAlmostEqual(w1[0]["high"], 1.112)
        self.assertAlmostEqual(w1[0]["low"], 1.095)
        self.assertAlmostEqual(w1[0]["close"], 1.106)
        self.assertEqual(len(mn), 2)
        self.assertAlmostEqual(mn[0]["close"], 1.102)
        self.assertAlmostEqual(mn[1]["open"], 1.102)
        self.assertAlmostEqual(mn[1]["close"], 1.106)

    def test_bullish_and_bearish_cisd_detection(self):
        # Bearish down-close series (opens: 1.1050, 1.1030) flipped by bullish bar closing > 1.1050
        bull_bars = [
            _bar(100, 1.1040, 1.1060, 1.1035, 1.1055),  # prior up bar
            _bar(200, 1.1055, 1.1058, 1.1025, 1.1030),  # down bar 1 (CISD open = 1.1055)
            _bar(300, 1.1030, 1.1035, 1.1010, 1.1015),  # down bar 2
            _bar(400, 1.1015, 1.1068, 1.1012, 1.1062),  # closes > 1.1055 -> Bullish CISD
        ]
        cisds = detect_cisd_on_last_bar(bull_bars)
        self.assertEqual(len(cisds), 1)
        self.assertEqual(cisds[0][0], "BULLISH")
        self.assertAlmostEqual(cisds[0][1], 1.1055)
        self.assertEqual(cisds[0][2], 2)

        # Bullish up-close series flipped by bearish bar closing < first up bar's open
        bear_bars = [
            _bar(100, 1.1060, 1.1065, 1.1035, 1.1040),  # prior down bar
            _bar(200, 1.1040, 1.1060, 1.1038, 1.1058),  # up bar 1 (CISD open = 1.1040)
            _bar(300, 1.1058, 1.1072, 1.1055, 1.1068),  # up bar 2
            _bar(400, 1.1068, 1.1070, 1.1025, 1.1032),  # closes < 1.1040 -> Bearish CISD
        ]
        cisds2 = detect_cisd_on_last_bar(bear_bars)
        self.assertEqual(len(cisds2), 1)
        self.assertEqual(cisds2[0][0], "BEARISH")
        self.assertAlmostEqual(cisds2[0][1], 1.1040)
        self.assertEqual(cisds2[0][2], 2)

    def test_end_to_end_discount_fvg_ob_bullish_cisd(self):
        # Construct an H4 context with a clean swing low -> rally -> swing high -> pullback into H4 Discount Bullish FVG/OB
        htf = [
            _bar(1000, 1.1100, 1.1120, 1.1080, 1.1090),
            _bar(2000, 1.1090, 1.1095, 1.1050, 1.1055),
            _bar(3000, 1.1055, 1.1060, 1.1010, 1.1020),
            _bar(4000, 1.1020, 1.1025, 1.1000, 1.1005),  # swing low @ 1.1000
            _bar(5000, 1.1005, 1.1020, 1.1002, 1.1010),  # b0: bullish low displacement start (high = 1.1020)
            _bar(6000, 1.1010, 1.1075, 1.1008, 1.1070),  # b1: strong expansion candle (creates FVG above 1.1020)
            _bar(7000, 1.1070, 1.1140, 1.1060, 1.1130),  # b2: low=1.1060 > b0.high=1.1020 => FVG [1.1020, 1.1060]
            _bar(8000, 1.1130, 1.1200, 1.1120, 1.1190),  # swing high area @ 1.1200 (Eq ~ 1.1100, FVG is in Discount!)
            _bar(9000, 1.1190, 1.1195, 1.1140, 1.1150),
            _bar(10000, 1.1150, 1.1160, 1.1110, 1.1120),
            _bar(11000, 1.1120, 1.1130, 1.1080, 1.1090),
        ]
        dr = compute_dealing_range(htf, "H4")
        self.assertIsNotNone(dr)
        r_lo, eq, r_hi = dr
        pois = detect_htf_pd_arrays(htf, "H4", r_lo, eq, r_hi)
        self.assertTrue(any(p.kind == "FVG" and p.side == "BULLISH" for p in pois))

        # Need >= 6 LTF bars (preceding green bar so down-close series cleanly starts at 10800 open=1.1075)
        ltf = [
            _bar(10500, 1.1070, 1.1080, 1.1068, 1.1076),
            _bar(10600, 1.1076, 1.1085, 1.1072, 1.1082),
            _bar(10700, 1.1072, 1.1082, 1.1070, 1.1075),  # bullish bar ending prior push
            _bar(10800, 1.1075, 1.1078, 1.1055, 1.1058),  # down candle 1 (open=1.1075)
            _bar(10900, 1.1058, 1.1060, 1.1035, 1.1042),  # down candle 2 taps H4 FVG [1.1020, 1.1060]
            _bar(11000, 1.1042, 1.1088, 1.1040, 1.1082),  # bullish close > 1.1075 => Bullish CISD!
        ]

        sig = evaluate_ict_pair("frxEURUSD", "H4", "M15", htf, ltf)
        self.assertIsNotNone(sig)
        self.assertEqual(sig.direction, "BULLISH")
        self.assertEqual(sig.pd_zone, "DISCOUNT")
        self.assertEqual(sig.htf, "H4")
        self.assertEqual(sig.ltf, "M15")

    def test_premium_blocks_bullish_and_deduplication_works(self):
        # High near 1.1200, price currently around 1.1180 (Premium) should NOT trigger Bullish signal
        htf = [
            _bar(1000, 1.1100, 1.1120, 1.1080, 1.1090),
            _bar(2000, 1.1090, 1.1095, 1.1050, 1.1055),
            _bar(3000, 1.1055, 1.1060, 1.1000, 1.1010),
            _bar(4000, 1.1010, 1.1020, 1.1000, 1.1005),
            _bar(5000, 1.1005, 1.1020, 1.1002, 1.1010),
            _bar(6000, 1.1010, 1.1080, 1.1008, 1.1075),
            _bar(7000, 1.1075, 1.1140, 1.1060, 1.1135),
            _bar(8000, 1.1135, 1.1200, 1.1120, 1.1190),
            _bar(9000, 1.1190, 1.1195, 1.1170, 1.1180),
        ]
        ltf = [
            _bar(8500, 1.1190, 1.1195, 1.1180, 1.1185),
            _bar(8600, 1.1185, 1.1190, 1.1175, 1.1180),
            _bar(8700, 1.1180, 1.1182, 1.1165, 1.1170),  # down bar (still >= Eq ~ 1.1100!)
            _bar(8800, 1.1170, 1.1172, 1.1160, 1.1162),
            _bar(8900, 1.1162, 1.1190, 1.1160, 1.1188),
        ]
        ltf = [_bar(8400, 1.1192, 1.1198, 1.1188, 1.1190)] + ltf
        sig = evaluate_ict_pair("frxEURUSD", "H4", "M15", htf, ltf)
        self.assertIsNone(sig)

        # Also test radar watermark priming prevents boot spam
        cfg = load_ict_config()
        radar = ForexICTRadar(cfg)
        radar.bars["frxEURUSD"]["H4"] = htf
        radar.bars["frxEURUSD"]["M15"] = [
            _bar(10500, 1.1095, 1.1100, 1.1090, 1.1092),
            _bar(10600, 1.1092, 1.1095, 1.1082, 1.1085),
            _bar(10700, 1.1085, 1.1090, 1.1070, 1.1075),
            _bar(10800, 1.1075, 1.1078, 1.1055, 1.1058),
            _bar(10900, 1.1058, 1.1060, 1.1035, 1.1042),
            _bar(11000, 1.1042, 1.1088, 1.1040, 1.1082),
        ]
        # Before priming, first evaluate call establishes watermark & does not alert
        fired = radar.evaluate_symbol_ltf("frxEURUSD", "M15", now_ts=12000)
        self.assertEqual(fired, [])


if __name__ == "__main__":
    unittest.main()
