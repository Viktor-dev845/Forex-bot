"""
Unit & Integration Tests for the 7-Pair / 12-Engine Verified Forex Portfolio,
Option B Risk Shields, and Live High-Impact Economic News Filter.
"""
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from strategies.forex_multi_engine import ForexMultiEngineStrategy, ForexSignalType
from utils.news_filter import EconomicNewsFilter


def _make_df(closes, highs=None, lows=None, opens=None, freq="1h"):
    n = len(closes)
    idx = pd.date_range("2026-01-01", periods=n, freq=freq)
    c = np.array(closes, dtype=float)
    o = np.array(opens, dtype=float) if opens is not None else np.roll(c, 1)
    if opens is None:
        o[0] = c[0]
    h = np.array(highs, dtype=float) if highs is not None else np.maximum(o, c) + 0.0006
    l = np.array(lows, dtype=float) if lows is not None else np.minimum(o, c) - 0.0006
    return pd.DataFrame({"Open": o, "High": h, "Low": l, "Close": c, "Volume": 100}, index=idx)


def test_supported_symbols_and_routing():
    expected = {"USDCAD", "USDJPY", "EURJPY", "EURUSD", "CADJPY", "GBPJPY", "EURCHF"}
    assert ForexMultiEngineStrategy.SUPPORTED_SYMBOLS == expected
    total_engines = sum(len(v) for v in ForexMultiEngineStrategy.PORTFOLIO_ROUTING.values())
    assert total_engines == 12, f"Expected 12 sub-engines, got {total_engines}"
    print("[PASS] 7 symbols / 12 sub-engines routing verified")


def test_usdcad_h1_ema_pullback_and_dedup():
    strat = ForexMultiEngineStrategy({"forex_portfolio": {"lot_size": 0.01, "max_sl_pips": 45.0}})
    # Build steady uptrend so EMA20 > EMA50 > EMA200, then shallow pullback + bounce
    closes = [1.3500 + i * 0.00018 for i in range(240)]
    # Pull back slightly over 3 bars to bring RSI into 45-68
    closes[-5] = closes[-6] - 0.0008
    closes[-4] = closes[-5] - 0.0008
    closes[-3] = closes[-4] - 0.0005
    e20_approx = pd.Series(closes[:-1]).ewm(span=20, adjust=False).mean().iloc[-1]
    opens = [closes[0]] + closes[:-1]
    highs = [max(o, c) + 0.0006 for o, c in zip(opens, closes)]
    lows = [min(o, c) - 0.0006 for o, c in zip(opens, closes)]
    # Bar -2 dips below EMA20 and closes bullish above EMA20
    opens[-2] = e20_approx - 0.0001
    lows[-2] = e20_approx - 0.0006
    closes[-2] = e20_approx + 0.0007
    highs[-2] = closes[-2] + 0.0002
    df = _make_df(closes, highs, lows, opens)

    sig = strat.analyze("USDCAD", df_h1=df, current_price=closes[-1], spread=0.0001)
    assert sig.signal_type == ForexSignalType.BUY, f"Expected USDCAD BUY, got {sig}"
    assert sig.engine_name == "USDCAD_H1_EMA_PULLBACK"
    assert sig.use_breakeven is True
    assert sig.stop_loss < sig.entry_price < sig.take_profit

    # Same closed bar must deduplicate
    sig2 = strat.analyze("USDCAD", df_h1=df, current_price=closes[-1], spread=0.0001)
    assert sig2.signal_type == ForexSignalType.DO_NOTHING
    print("[PASS] USDCAD H1 EMA Pullback + Deduplication verified")


def test_usdjpy_h1_liq_sweep():
    strat = ForexMultiEngineStrategy({"forex_portfolio": {"lot_size": 0.01}})
    closes = [155.0 + np.sin(i / 4.0) * 0.15 for i in range(60)]
    opens = [closes[0]] + closes[:-1]
    highs = [max(o, c) + 0.12 for o, c in zip(opens, closes)]
    lows = [min(o, c) - 0.12 for o, c in zip(opens, closes)]
    # Create dip in RSI (<42) and sweep below 20-bar low on bar -2, closing bullish inside
    for k in range(-6, -2):
        closes[k] = closes[k - 1] - 0.12
        opens[k] = closes[k - 1]
        lows[k] = closes[k] - 0.04
        highs[k] = opens[k] + 0.04
    lo20 = min(lows[-22:-2])
    opens[-2] = lo20 + 0.02
    lows[-2] = lo20 - 0.25
    closes[-2] = lo20 + 0.08
    highs[-2] = closes[-2] + 0.04
    df = _make_df(closes, highs, lows, opens)

    sig = strat.analyze("USDJPY", df_h1=df, current_price=closes[-1], spread=0.004)
    assert sig.signal_type == ForexSignalType.BUY, f"Expected USDJPY BUY, got {sig}"
    assert sig.engine_name == "USDJPY_H1_LIQ_SWEEP_20"
    print("[PASS] USDJPY H1 Liquidity Sweep verified")


def test_eurjpy_h1_keltner_snap():
    strat = ForexMultiEngineStrategy({"forex_portfolio": {"lot_size": 0.01}})
    closes = [170.0 + (0.05 if i % 2 == 0 else -0.05) for i in range(50)]
    opens = [closes[0]] + closes[:-1]
    highs = [max(o, c) + 0.08 for o, c in zip(opens, closes)]
    lows = [min(o, c) - 0.08 for o, c in zip(opens, closes)]
    # Push steadily up so bar -3 has RSI > 68 and wicks clearly above upper Keltner (EMA20 + 2*ATR)
    for k in range(-9, -2):
        closes[k] = closes[k - 1] + 0.22
        opens[k] = closes[k - 1]
        highs[k] = closes[k] + 0.05
        lows[k] = opens[k] - 0.02
    highs[-3] = closes[-3] + 0.70
    # Bar -2 rejects sharply back well inside the Keltner channel
    opens[-2] = closes[-3]
    closes[-2] = closes[-3] - 0.90
    highs[-2] = opens[-2] + 0.04
    lows[-2] = closes[-2] - 0.04
    df = _make_df(closes, highs, lows, opens)

    sig = strat.analyze("EURJPY", df_h1=df, current_price=closes[-1], spread=0.005)
    assert sig.signal_type == ForexSignalType.SELL, f"Expected EURJPY SELL, got {sig}"
    assert sig.engine_name == "EURJPY_H1_KELTNER_SNAP"
    print("[PASS] EURJPY H1 Keltner Snapback verified")


def test_eurusd_h1_bb_mid_scalp():
    strat = ForexMultiEngineStrategy({"forex_portfolio": {"lot_size": 0.01}})
    closes = [1.0800] * 50
    opens = [1.0800] * 50
    highs = [1.0806] * 50
    lows = [1.0794] * 50
    for k in range(-7, -2):
        closes[k] = closes[k - 1] - 0.0012
        opens[k] = closes[k - 1]
        lows[k] = closes[k] - 0.0005
        highs[k] = opens[k] + 0.0002
    lows[-3] -= 0.0035
    opens[-2] = closes[-3]
    closes[-2] = closes[-3] + 0.0018
    highs[-2] = closes[-2] + 0.0003
    lows[-2] = opens[-2] - 0.0002
    df = _make_df(closes, highs, lows, opens)

    sig = strat.analyze("EURUSD", df_h1=df, current_price=closes[-1], spread=0.00005)
    assert sig.signal_type == ForexSignalType.BUY, f"Expected EURUSD BUY, got {sig}"
    assert sig.engine_name in ("EURUSD_H1_BB_MID_SCALP", "EURUSD_H1_KELTNER_SNAP")
    print(f"[PASS] EURUSD H1 Snapback verified ({sig.engine_name})")


def test_cadjpy_gbpjpy_m30_bb22_and_spread_guard():
    strat = ForexMultiEngineStrategy({"forex_portfolio": {"lot_size": 0.01, "max_spread_pips": 3.5}})
    closes = [110.0 + (0.03 if i % 2 == 0 else -0.03) for i in range(50)]
    opens = [closes[0]] + closes[:-1]
    highs = [max(o, c) + 0.05 for o, c in zip(opens, closes)]
    lows = [min(o, c) - 0.05 for o, c in zip(opens, closes)]
    for k in range(-8, -2):
        closes[k] = closes[k - 1] + 0.25
        opens[k] = closes[k - 1]
        highs[k] = closes[k] + 0.08
        lows[k] = opens[k] - 0.02
    highs[-3] += 1.20
    opens[-2] = closes[-3]
    closes[-2] = closes[-3] - 0.90
    highs[-2] = opens[-2] + 0.04
    lows[-2] = closes[-2] - 0.04
    df = _make_df(closes, highs, lows, opens, freq="30min")

    # Spread guard must block > 3.5 pips
    blocked = strat.analyze("CADJPY", df_m30=df, current_price=closes[-1], spread=0.050)
    assert blocked.signal_type == ForexSignalType.DO_NOTHING and "Spread Guard" in blocked.reason

    sig_cad = strat.analyze("CADJPY", df_m30=df, current_price=closes[-1], spread=0.006)
    assert sig_cad.signal_type == ForexSignalType.SELL and sig_cad.engine_name == "CADJPY_M30_BB22_MEAN_REV", f"Got {sig_cad}"
    assert sig_cad.use_breakeven is False

    sig_gbp = strat.analyze("GBPJPY", df_m30=df, current_price=closes[-1], spread=0.008)
    assert sig_gbp.signal_type == ForexSignalType.SELL and sig_gbp.engine_name == "GBPJPY_M30_BB22_MEAN_REV", f"Got {sig_gbp}"
    print("[PASS] CADJPY & GBPJPY M30 BB(2.2) + Spread Guard verified")


def test_post_sl_stale_bar_reentry_blocked():
    strat = ForexMultiEngineStrategy({"forex_portfolio": {"lot_size": 0.01}})
    closes = [1.3500 + i * 0.00018 for i in range(240)]
    closes[-5] = closes[-6] - 0.0008
    closes[-4] = closes[-5] - 0.0008
    closes[-3] = closes[-4] - 0.0005
    e20_approx = pd.Series(closes[:-1]).ewm(span=20, adjust=False).mean().iloc[-1]
    opens = [closes[0]] + closes[:-1]
    highs = [max(o, c) + 0.0006 for o, c in zip(opens, closes)]
    lows = [min(o, c) - 0.0006 for o, c in zip(opens, closes)]
    opens[-2] = e20_approx - 0.0001
    lows[-2] = e20_approx - 0.0006
    closes[-2] = e20_approx + 0.0007
    highs[-2] = closes[-2] + 0.0002
    df = _make_df(closes, highs, lows, opens)

    # Simulate position open / SL hit during this candle -> mark_bars_evaluated blocks stale re-entry
    strat.mark_bars_evaluated("USDCAD", df_h1=df)
    sig_blocked = strat.analyze("USDCAD", df_h1=df, current_price=closes[-1], spread=0.0001)
    assert sig_blocked.signal_type == ForexSignalType.DO_NOTHING, f"Expected stale bar blocked, got {sig_blocked}"
    print("[PASS] Post-SL stale-bar re-entry block verified")


def test_option_b_portfolio_and_daily_shields():
    strat = ForexMultiEngineStrategy({
        "forex_portfolio": {
            "lot_size": 0.10,
            "max_open_positions": 3,
            "max_per_currency": 2,
            "daily_loss_limit": 40.0,
        }
    })
    # 1) Currency correlation shield: 2 JPY pairs open -> block 3rd JPY pair, allow non-JPY
    ok_3rd_jpy, r1 = strat.check_portfolio_limits("GBPJPY", ["USDJPY", "EURJPY"])
    assert not ok_3rd_jpy and "JPY" in r1, f"Expected JPY correlation block, got {(ok_3rd_jpy, r1)}"

    ok_non_jpy, _ = strat.check_portfolio_limits("EURCHF", ["USDJPY", "EURJPY"])
    assert ok_non_jpy, "Expected EURCHF allowed (EUR=1<2, CHF=0<2, total=2<3)"

    # 2) Max open positions = 3 -> block 4th trade even if uncorrelated
    ok_4th, r2 = strat.check_portfolio_limits("USDCAD", ["USDJPY", "EURCHF", "GBPJPY"])
    assert not ok_4th and "Max open" in r2, f"Expected max_open block, got {(ok_4th, r2)}"

    # 3) Option C single-currency toggle (max_per_currency=1)
    strat_c = ForexMultiEngineStrategy({"forex_portfolio": {"max_open_positions": 3, "max_per_currency": 1}})
    ok_2nd_usd, r3 = strat_c.check_portfolio_limits("EURUSD", ["USDCAD"])
    assert not ok_2nd_usd and "USD" in r3

    # 4) Isolated UTC daily loss shield + next-day auto-reset
    d1 = datetime(2026, 11, 20, 14, 0, tzinfo=timezone.utc)
    d2 = datetime(2026, 11, 21, 0, 5, tzinfo=timezone.utc)
    strat.record_pnl(-22.0, now_utc=d1)
    assert strat.check_daily_halt(now_utc=d1)[0] is False
    strat.record_pnl(-19.5, now_utc=d1)  # total -$41.5 <= -$40.0
    halted, msg = strat.check_daily_halt(now_utc=d1)
    assert halted is True and "Daily Loss Shield" in msg
    assert strat.should_notify_daily_halt(now_utc=d1) is True
    assert strat.should_notify_daily_halt(now_utc=d1) is False  # notify once per day
    assert strat.check_daily_halt(now_utc=d2)[0] is False  # auto-resets on next UTC day
    print("[PASS] Option B shields (Max 3, <=2/ccy, Option C toggle, Isolated Daily Loss Cap) verified")


def test_live_economic_news_shield():
    nf = EconomicNewsFilter({"news_filter": {"enabled": True, "before_minutes": 30, "after_minutes": 30}})
    nf.set_events_for_test([
        {"title": "Non-Farm Employment Change", "country": "USD", "date": "2026-12-04T13:30:00+00:00", "impact": "High", "forecast": "180K"},
        {"title": "Minor Speech", "country": "EUR", "date": "2026-12-04T13:30:00+00:00", "impact": "Medium"},
    ])
    # 15 mins before NFP -> USD pairs blocked, EURJPY allowed
    t_pre = datetime(2026, 12, 4, 13, 15, tzinfo=timezone.utc)
    blk_usd, r_usd, ev = nf.check_blackout("USDJPY", now_utc=t_pre)
    assert blk_usd and "Non-Farm" in r_usd and ev is not None
    blk_eurjpy, _, _ = nf.check_blackout("EURJPY", now_utc=t_pre)
    assert not blk_eurjpy, "Unaffected pair EURJPY must NOT be blocked during USD NFP"

    # 20 mins after NFP -> still inside 30m post-event window
    t_post_in = datetime(2026, 12, 4, 13, 50, tzinfo=timezone.utc)
    assert nf.check_blackout("USDCAD", now_utc=t_post_in)[0] is True

    # 35 mins after NFP -> window cleared
    t_post_out = datetime(2026, 12, 4, 14, 5, tzinfo=timezone.utc)
    assert nf.check_blackout("USDCAD", now_utc=t_post_out)[0] is False

    # Daily briefing contains only High-Impact tracked events
    brief = nf.get_today_briefing(["USDJPY", "EURJPY"], now_utc=t_pre, once_per_day=True)
    assert brief is not None and "Non-Farm" in brief and "Minor Speech" not in brief
    assert nf.get_today_briefing(["USDJPY"], now_utc=t_pre, once_per_day=True) is None  # once per day
    print("[PASS] High-Impact Economic News Shield & Daily Briefing verified")


if __name__ == "__main__":
    test_supported_symbols_and_routing()
    test_usdcad_h1_ema_pullback_and_dedup()
    test_usdjpy_h1_liq_sweep()
    test_eurjpy_h1_keltner_snap()
    test_eurusd_h1_bb_mid_scalp()
    test_cadjpy_gbpjpy_m30_bb22_and_spread_guard()
    test_post_sl_stale_bar_reentry_blocked()
    test_option_b_portfolio_and_daily_shields()
    test_live_economic_news_shield()
    print("\nALL 7-PAIR / 12-ENGINE + OPTION B + NEWS SHIELD TESTS PASSED!")
