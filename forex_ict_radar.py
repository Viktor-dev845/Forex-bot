"""
Forex, Gold & US Indices 24/7 ICT PD-Array + CISD Radar (Telegram + Render Cloud)
==================================================================================
Watches: EURUSD, GBPUSD, USDJPY, AUDUSD, GBPJPY, EURJPY, USDCHF, GOLD (XAUUSD),
         NAS100 (OTC_NDX), SP500 (OTC_SPC)

Exact Respective Multi-Timeframe ICT Logic:
  HTF POI Timeframe  ->  LTF CISD Confirmation Timeframe
    H1               ->    M5
    H4               ->    M15
    D1               ->    H1
    W1               ->    H4
    MN               ->    D1

Rule per (HTF -> LTF) pair:
  1. HTF Dealing Range splits price into:
       - PREMIUM (>= 50% equilibrium) -> Bearish PD Arrays only
       - DISCOUNT (<= 50% equilibrium) -> Bullish PD Arrays only
  2. Active Unmitigated HTF PD Arrays inside that zone:
       - Fair Value Gap (FVG)
       - Order Block (OB)
       - Old High / Old Low (Swing Liquidity tap or sweep)
  3. LTF Change in State of Delivery (CISD) on closed confirmation candle:
       - Bullish CISD (after entering Discount POI): LTF candle closes strictly above
         the opening price of the first candle in the preceding down-close series.
       - Bearish CISD (after entering Premium POI): LTF candle closes strictly below
         the opening price of the first candle in the preceding up-close series.

Usage:
  python forex_ict_radar.py          # Start 24/7 Cloud WebSocket Scanner
  python forex_ict_radar.py --test   # Send instant Telegram test message
  python forex_ict_radar.py --smoke  # Fetch live Deriv WS candles & verify 10 symbols
"""

import asyncio
import json
import logging
import os
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import requests
import websockets

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("forex_ict_radar")

DERIV_APP_ID = os.environ.get("DERIV_APP_ID", "1089").strip()
DERIV_WS_URLS = [
    "wss://api.derivws.com/trading/v1/options/ws/public",
    f"wss://ws.derivws.com/websockets/v3?app_id={DERIV_APP_ID}&l=EN&brand=deriv",
    f"wss://green.derivws.com/websockets/v3?app_id={DERIV_APP_ID}&l=EN&brand=deriv",
]
BROWSER_ORIGIN = "https://app.deriv.com"
BROWSER_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)

# Mapping from user-friendly ticker aliases to Deriv WS symbol codes
SYMBOL_ALIASES: Dict[str, str] = {
    "EURUSD": "frxEURUSD",
    "FRXEURUSD": "frxEURUSD",
    "GBPUSD": "frxGBPUSD",
    "FRXGBPUSD": "frxGBPUSD",
    "USDJPY": "frxUSDJPY",
    "FRXUSDJPY": "frxUSDJPY",
    "AUDUSD": "frxAUDUSD",
    "FRXAUDUSD": "frxAUDUSD",
    "GBPJPY": "frxGBPJPY",
    "FRXGBPJPY": "frxGBPJPY",
    "EURJPY": "frxEURJPY",
    "FRXEURJPY": "frxEURJPY",
    "USDCHF": "frxUSDCHF",
    "FRXUSDCHF": "frxUSDCHF",
    "GOLD": "frxXAUUSD",
    "XAUUSD": "frxXAUUSD",
    "FRXXAUUSD": "frxXAUUSD",
    "NAS100": "OTC_NDX",
    "US100": "OTC_NDX",
    "USTEC": "OTC_NDX",
    "OTC_NDX": "OTC_NDX",
    "SP500": "OTC_SPC",
    "US500": "OTC_SPC",
    "SPX500": "OTC_SPC",
    "OTC_SPC": "OTC_SPC",
}

DEFAULT_SYMBOLS: List[str] = [
    "frxEURUSD",
    "frxGBPUSD",
    "frxUSDJPY",
    "frxAUDUSD",
    "frxGBPJPY",
    "frxEURJPY",
    "frxUSDCHF",
    "frxXAUUSD",
    "OTC_NDX",
    "OTC_SPC",
]

SYMBOL_DISPLAY: Dict[str, str] = {
    "frxEURUSD": "EUR/USD",
    "frxGBPUSD": "GBP/USD",
    "frxUSDJPY": "USD/JPY",
    "frxAUDUSD": "AUD/USD",
    "frxGBPJPY": "GBP/JPY",
    "frxEURJPY": "EUR/JPY",
    "frxUSDCHF": "USD/CHF",
    "frxXAUUSD": "GOLD (XAU/USD)",
    "OTC_NDX": "NAS100 (US Tech 100)",
    "OTC_SPC": "SP500 (US 500)",
}

SYMBOL_DECIMALS: Dict[str, int] = {
    "frxEURUSD": 5,
    "frxGBPUSD": 5,
    "frxAUDUSD": 5,
    "frxUSDCHF": 5,
    "frxUSDJPY": 3,
    "frxGBPJPY": 3,
    "frxEURJPY": 3,
    "frxXAUUSD": 2,
    "OTC_NDX": 2,
    "OTC_SPC": 2,
}

# Exact respective (HTF POI, LTF CISD Confirmation) pairs
DEFAULT_TF_PAIRS: List[Tuple[str, str]] = [
    ("H1", "M5"),
    ("H4", "M15"),
    ("D1", "H1"),
    ("W1", "H4"),
    ("MN", "D1"),
]

GRANULARITY_MAP: Dict[str, int] = {
    "M5": 300,
    "M15": 900,
    "H1": 3600,
    "H4": 14400,
    "D1": 86400,
}

RAW_TIMEFRAMES: Tuple[str, ...] = ("M5", "M15", "H1", "H4", "D1")


@dataclass
class PDArray:
    """Represents a single unmitigated HTF Point of Interest (FVG, OB, or Old High/Low)."""

    kind: str       # "FVG", "OB", "OLD_HIGH", "OLD_LOW"
    side: str       # "BULLISH" (Discount) or "BEARISH" (Premium)
    low: float
    high: float
    ref_price: float
    created_epoch: int
    zone_tag: str   # "DISCOUNT" or "PREMIUM"

    @property
    def midpoint(self) -> float:
        return 0.5 * (self.low + self.high)


@dataclass
class ICTSetupSignal:
    """Validated HTF PD-Array + LTF CISD setup ready for Telegram notification."""

    symbol: str
    htf: str
    ltf: str
    direction: str          # "BULLISH" or "BEARISH"
    pd_zone: str            # "DISCOUNT" or "PREMIUM"
    pd_pct: float           # 0% = range low, 100% = range high
    range_low: float
    range_high: float
    equilibrium: float
    matched_pois: List[PDArray]
    cisd_level: float
    cisd_close: float
    cisd_bar_epoch: int
    series_bars: int
    poi_key: str


def fmt_price(symbol: str, price: float) -> str:
    dec = SYMBOL_DECIMALS.get(symbol, 5)
    return f"{price:.{dec}f}"


def parse_symbols(raw: Optional[str]) -> List[str]:
    if not raw:
        return list(DEFAULT_SYMBOLS)
    out: List[str] = []
    for item in raw.split(","):
        key = item.strip().upper().replace("/", "")
        mapped = SYMBOL_ALIASES.get(key)
        if not mapped and item.strip() in SYMBOL_DISPLAY:
            mapped = item.strip()
        if mapped and mapped not in out:
            out.append(mapped)
    return out or list(DEFAULT_SYMBOLS)


def parse_tf_pairs(raw: Optional[str]) -> List[Tuple[str, str]]:
    if not raw:
        return list(DEFAULT_TF_PAIRS)
    valid_map = dict(DEFAULT_TF_PAIRS)
    out: List[Tuple[str, str]] = []
    for item in raw.split(","):
        token = item.strip().upper()
        if ":" in token:
            htf, ltf = [p.strip() for p in token.split(":", 1)]
        elif "-" in token:
            htf, ltf = [p.strip() for p in token.split("-", 1)]
        else:
            htf = token
            ltf = valid_map.get(htf, "")
        if htf in valid_map and ltf in GRANULARITY_MAP and (htf, ltf) not in out:
            out.append((htf, ltf))
    return out or list(DEFAULT_TF_PAIRS)


def load_ict_config() -> dict:
    cfg = {
        "symbols": parse_symbols(os.environ.get("ICT_SYMBOLS")),
        "tf_pairs": parse_tf_pairs(os.environ.get("ICT_TF_PAIRS")),
        "telegram_bot_token": os.environ.get("TELEGRAM_BOT_TOKEN", "").strip().strip('"').strip("'"),
        "telegram_chat_id": os.environ.get("TELEGRAM_CHAT_ID", "").strip().strip('"').strip("'"),
        "ntfy_topic": os.environ.get("NTFY_TOPIC", "").strip(),
        "ntfy_server": os.environ.get("NTFY_SERVER", "https://ntfy.sh").strip().rstrip("/"),
        "poi_cooldown_seconds": int(os.environ.get("ICT_POI_COOLDOWN_SEC", "14400")),
        "history_count": int(os.environ.get("ICT_HISTORY_COUNT", "350")),
        "entry_lookback_ltf": int(os.environ.get("ICT_ENTRY_LOOKBACK_LTF", "8")),
    }
    return cfg


def compute_atr(bars: List[dict], period: int = 14) -> float:
    if len(bars) < 2:
        return 0.0
    trs: List[float] = []
    start = max(1, len(bars) - period)
    for i in range(start, len(bars)):
        hi = bars[i]["high"]
        lo = bars[i]["low"]
        pc = bars[i - 1]["close"]
        trs.append(max(hi - lo, abs(hi - pc), abs(lo - pc)))
    return sum(trs) / len(trs) if trs else 0.0


def aggregate_daily_bars(d1_bars: List[dict], mode: str) -> List[dict]:
    """Aggregate UTC D1 candles into W1 (ISO Monday-Sunday) or MN (YYYY-MM) bars."""
    if not d1_bars:
        return []
    grouped: Dict[Tuple[int, int], List[dict]] = {}
    order: List[Tuple[int, int]] = []
    for b in sorted(d1_bars, key=lambda x: x["epoch"]):
        dt = datetime.fromtimestamp(b["epoch"], tz=timezone.utc)
        if mode == "W1":
            iso = dt.isocalendar()
            key = (iso[0], iso[1])
        elif mode == "MN":
            key = (dt.year, dt.month)
        else:
            raise ValueError(f"Unsupported aggregation mode: {mode}")
        if key not in grouped:
            grouped[key] = []
            order.append(key)
        grouped[key].append(b)

    result: List[dict] = []
    for key in order:
        chunk = grouped[key]
        result.append(
            {
                "epoch": int(chunk[0]["epoch"]),
                "open": float(chunk[0]["open"]),
                "high": max(float(c["high"]) for c in chunk),
                "low": min(float(c["low"]) for c in chunk),
                "close": float(chunk[-1]["close"]),
            }
        )
    return result


def get_closed_bars(bars: List[dict], timeframe: str, now_utc: Optional[float] = None) -> List[dict]:
    """Return strictly closed candles for raw or aggregated timeframes."""
    if not bars:
        return []
    now_ts = time.time() if now_utc is None else float(now_utc)
    if timeframe in GRANULARITY_MAP:
        gran = GRANULARITY_MAP[timeframe]
        # Exclude the currently forming bar whose close time hasn't elapsed yet
        if bars[-1]["epoch"] + gran > now_ts + 1.0:
            return bars[:-1]
        return list(bars)

    # For W1 / MN derived from D1 bars, check if current UTC week/month has not finished
    now_dt = datetime.fromtimestamp(now_ts, tz=timezone.utc)
    last_dt = datetime.fromtimestamp(bars[-1]["epoch"], tz=timezone.utc)
    if timeframe == "W1":
        if (last_dt.isocalendar()[0], last_dt.isocalendar()[1]) >= (now_dt.isocalendar()[0], now_dt.isocalendar()[1]):
            return bars[:-1]
        return list(bars)
    if timeframe == "MN":
        if (last_dt.year, last_dt.month) >= (now_dt.year, now_dt.month):
            return bars[:-1]
        return list(bars)
    return list(bars)


def find_swings(bars: List[dict], left_right: int) -> Tuple[List[Tuple[int, float]], List[Tuple[int, float]]]:
    """Identify fractal swing highs and swing lows as (bar_index, price)."""
    highs: List[Tuple[int, float]] = []
    lows: List[Tuple[int, float]] = []
    n = len(bars)
    lr = max(1, left_right)
    if n < 2 * lr + 1:
        return highs, lows

    for i in range(lr, n - lr):
        hi = bars[i]["high"]
        lo = bars[i]["low"]
        is_hi = all(hi >= bars[j]["high"] for j in range(i - lr, i + lr + 1) if j != i)
        is_lo = all(lo <= bars[j]["low"] for j in range(i - lr, i + lr + 1) if j != i)
        # Break exact flat ties cleanly by requiring strict dominance on the right
        if is_hi and any(hi > bars[j]["high"] for j in range(i + 1, i + lr + 1)):
            highs.append((i, hi))
        if is_lo and any(lo < bars[j]["low"] for j in range(i + 1, i + lr + 1)):
            lows.append((i, lo))
    return highs, lows


def compute_dealing_range(htf_bars: List[dict], htf: str) -> Optional[Tuple[float, float, float]]:
    """
    Compute HTF Dealing Range (range_low, equilibrium, range_high).
    Uses recent confirmed swings + enclosing extreme so active price sits cleanly
    within an objective Premium (>= 50%) / Discount (<= 50%) structure.
    """
    if len(htf_bars) < 6:
        return None
    lookback_map = {"H1": 60, "H4": 50, "D1": 45, "W1": 26, "MN": 12}
    lr_map = {"H1": 3, "H4": 3, "D1": 3, "W1": 2, "MN": 1}

    win = htf_bars[-lookback_map.get(htf, 45):]
    sw_hi, sw_lo = find_swings(win, lr_map.get(htf, 3))

    if sw_hi and sw_lo:
        recent_hi = max(p for _, p in sw_hi[-2:])
        recent_lo = min(p for _, p in sw_lo[-2:])
        # If current candle broke beyond recent swing extreme, widen to active leg extreme
        last_close = win[-1]["close"]
        range_high = max(recent_hi, max(b["high"] for b in win[-lr_map.get(htf, 3) - 2:]))
        range_low = min(recent_lo, min(b["low"] for b in win[-lr_map.get(htf, 3) - 2:]))
        if last_close > range_high:
            range_high = last_close
        if last_close < range_low:
            range_low = last_close
    else:
        range_high = max(b["high"] for b in win)
        range_low = min(b["low"] for b in win)

    if range_high <= range_low:
        return None
    eq = 0.5 * (range_high + range_low)
    return range_low, eq, range_high


def detect_htf_pd_arrays(
    htf_bars: List[dict],
    htf: str,
    range_low: float,
    eq: float,
    range_high: float,
) -> List[PDArray]:
    """
    Extract active, unmitigated HTF PD Arrays positioned in the valid zone:
      - Premium (>= eq): Bearish FVG, Bearish OB, Old High (BSL)
      - Discount (<= eq): Bullish FVG, Bullish OB, Old Low (SSL)
    """
    if len(htf_bars) < 8:
        return []

    atr = compute_atr(htf_bars, 14)
    min_gap = atr * 0.05
    lr_map = {"H1": 3, "H4": 3, "D1": 3, "W1": 2, "MN": 1}
    lr = lr_map.get(htf, 3)

    # Search recent relevant HTF candles
    scan_len = min(len(htf_bars), 80 if htf in ("H1", "H4", "D1") else 52)
    bars = htf_bars[-scan_len:]
    n = len(bars)
    pois: List[PDArray] = []

    # 1. Fair Value Gaps (3-candle ICT imbalance)
    for i in range(2, n):
        b0, b2 = bars[i - 2], bars[i]
        # Bullish FVG -> only valid in Discount
        if b2["low"] - b0["high"] > min_gap:
            z_lo, z_hi = b0["high"], b2["low"]
            mid = 0.5 * (z_lo + z_hi)
            if mid <= eq:
                invalidated = any(bars[k]["close"] < z_lo for k in range(i + 1, n))
                if not invalidated:
                    pois.append(
                        PDArray(
                            kind="FVG",
                            side="BULLISH",
                            low=z_lo,
                            high=z_hi,
                            ref_price=mid,
                            created_epoch=b2["epoch"],
                            zone_tag="DISCOUNT",
                        )
                    )
        # Bearish FVG -> only valid in Premium
        if b0["low"] - b2["high"] > min_gap:
            z_lo, z_hi = b2["high"], b0["low"]
            mid = 0.5 * (z_lo + z_hi)
            if mid >= eq:
                invalidated = any(bars[k]["close"] > z_hi for k in range(i + 1, n))
                if not invalidated:
                    pois.append(
                        PDArray(
                            kind="FVG",
                            side="BEARISH",
                            low=z_lo,
                            high=z_hi,
                            ref_price=mid,
                            created_epoch=b2["epoch"],
                            zone_tag="PREMIUM",
                        )
                    )

    # 2. Order Blocks (last opposite candle before impulsive displacement / BOS)
    for i in range(2, n - 2):
        ob = bars[i]
        nxt1, nxt2 = bars[i + 1], bars[i + 2]
        prev_hi = max(bars[m]["high"] for m in range(max(0, i - 3), i))
        prev_lo = min(bars[m]["low"] for m in range(max(0, i - 3), i))

        # Bullish OB: bearish candle followed by bullish expansion closing above OB high & breaking short-term high or creating FVG
        if ob["close"] < ob["open"]:
            disp_close = max(nxt1["close"], nxt2["close"])
            has_fvg = nxt2["low"] > ob["high"]
            if disp_close > ob["high"] and (disp_close > prev_hi or has_fvg):
                z_lo, z_hi = ob["low"], ob["high"]
                mid = 0.5 * (z_lo + z_hi)
                if mid <= eq:
                    invalidated = any(bars[k]["close"] < z_lo for k in range(i + 2, n))
                    if not invalidated:
                        pois.append(
                            PDArray(
                                kind="OB",
                                side="BULLISH",
                                low=z_lo,
                                high=z_hi,
                                ref_price=z_hi,
                                created_epoch=ob["epoch"],
                                zone_tag="DISCOUNT",
                            )
                        )

        # Bearish OB: bullish candle followed by bearish expansion closing below OB low & breaking short-term low or creating FVG
        if ob["close"] > ob["open"]:
            disp_close = min(nxt1["close"], nxt2["close"])
            has_fvg = nxt2["high"] < ob["low"]
            if disp_close < ob["low"] and (disp_close < prev_lo or has_fvg):
                z_lo, z_hi = ob["low"], ob["high"]
                mid = 0.5 * (z_lo + z_hi)
                if mid >= eq:
                    invalidated = any(bars[k]["close"] > z_hi for k in range(i + 2, n))
                    if not invalidated:
                        pois.append(
                            PDArray(
                                kind="OB",
                                side="BEARISH",
                                low=z_lo,
                                high=z_hi,
                                ref_price=z_lo,
                                created_epoch=ob["epoch"],
                                zone_tag="PREMIUM",
                            )
                        )

    # 3. Old High / Old Low (Swing Liquidity inside Premium / Discount)
    sw_hi, sw_lo = find_swings(bars, lr)
    sweep_pad = atr * 0.75 if atr > 0 else (range_high - range_low) * 0.05
    touch_pad = atr * 0.12 if atr > 0 else (range_high - range_low) * 0.01

    for idx, level in sw_hi:
        if level < eq:
            continue
        # Still relevant if not left far behind by sustained closes well above sweep_pad
        deep_break = any(bars[k]["close"] > level + sweep_pad for k in range(idx + 1, n - 1))
        if not deep_break:
            pois.append(
                PDArray(
                    kind="OLD_HIGH",
                    side="BEARISH",
                    low=level - touch_pad,
                    high=level + sweep_pad,
                    ref_price=level,
                    created_epoch=bars[idx]["epoch"],
                    zone_tag="PREMIUM",
                )
            )

    for idx, level in sw_lo:
        if level > eq:
            continue
        deep_break = any(bars[k]["close"] < level - sweep_pad for k in range(idx + 1, n - 1))
        if not deep_break:
            pois.append(
                PDArray(
                    kind="OLD_LOW",
                    side="BULLISH",
                    low=level - sweep_pad,
                    high=level + touch_pad,
                    ref_price=level,
                    created_epoch=bars[idx]["epoch"],
                    zone_tag="DISCOUNT",
                )
            )

    return pois


def detect_cisd_on_last_bar(ltf_bars: List[dict]) -> List[Tuple[str, float, int, int]]:
    """
    Check ONLY the latest closed LTF bar for a Change in State of Delivery (CISD).

    Returns list of (direction, cisd_level, series_count, series_start_idx):
      - BULLISH CISD: latest bar is bullish (close > open) and closes STRICTLY ABOVE
        the open of the first candle in the immediately preceding bearish (close < open)
        candle series.
      - BEARISH CISD: latest bar is bearish (close < open) and closes STRICTLY BELOW
        the open of the first candle in the immediately preceding bullish (close > open)
        candle series.
    """
    if len(ltf_bars) < 4:
        return []

    last_idx = len(ltf_bars) - 1
    last = ltf_bars[last_idx]
    out: List[Tuple[str, float, int, int]] = []

    # Bearish CISD check
    if last["close"] < last["open"]:
        # Find contiguous up-close delivery series ending immediately before `last`
        # (allow at most 1 doji inside the push, or strict consecutive up-closes)
        i = last_idx - 1
        while i >= 0 and ltf_bars[i]["close"] == ltf_bars[i]["open"]:
            i -= 1
        series_end = i
        while i >= 0 and ltf_bars[i]["close"] > ltf_bars[i]["open"]:
            i -= 1
        series_start = i + 1
        if series_start <= series_end:
            series_len = series_end - series_start + 1
            cisd_level = ltf_bars[series_start]["open"]
            prev_close_confirmed = last_idx >= 1 and ltf_bars[last_idx - 1]["close"] >= cisd_level
            if last["close"] < cisd_level and prev_close_confirmed:
                out.append(("BEARISH", cisd_level, series_len, series_start))

    # Bullish CISD check
    if last["close"] > last["open"]:
        i = last_idx - 1
        while i >= 0 and ltf_bars[i]["close"] == ltf_bars[i]["open"]:
            i -= 1
        series_end = i
        while i >= 0 and ltf_bars[i]["close"] < ltf_bars[i]["open"]:
            i -= 1
        series_start = i + 1
        if series_start <= series_end:
            series_len = series_end - series_start + 1
            cisd_level = ltf_bars[series_start]["open"]
            prev_close_confirmed = last_idx >= 1 and ltf_bars[last_idx - 1]["close"] <= cisd_level
            if last["close"] > cisd_level and prev_close_confirmed:
                out.append(("BULLISH", cisd_level, series_len, series_start))

    return out


def evaluate_ict_pair(
    symbol: str,
    htf: str,
    ltf: str,
    htf_bars: List[dict],
    ltf_bars: List[dict],
    entry_lookback_ltf: int = 8,
) -> Optional[ICTSetupSignal]:
    """
    Evaluate one exact (HTF, LTF) pair for a valid ICT setup on the latest closed LTF bar.
    """
    if len(htf_bars) < 8 or len(ltf_bars) < 6:
        return None

    cisds = detect_cisd_on_last_bar(ltf_bars)
    if not cisds:
        return None

    dr = compute_dealing_range(htf_bars, htf)
    if dr is None:
        return None
    range_low, eq, range_high = dr
    pois = detect_htf_pd_arrays(htf_bars, htf, range_low, eq, range_high)
    if not pois:
        return None

    last_bar = ltf_bars[-1]
    span = range_high - range_low

    for direction, cisd_level, series_len, series_start in cisds:
        # Recent LTF price leg entering/sweeping the POI
        leg_start = min(series_start, max(0, len(ltf_bars) - entry_lookback_ltf))
        leg_bars = ltf_bars[leg_start:]
        leg_low = min(b["low"] for b in leg_bars)
        leg_high = max(b["high"] for b in leg_bars)

        if direction == "BULLISH":
            # Price extreme must have reached HTF Discount zone
            if leg_low > eq:
                continue
            zone_ref = leg_low
            pd_zone = "DISCOUNT"
            matching = [
                p for p in pois
                if p.side == "BULLISH" and leg_low <= p.high and leg_high >= p.low
            ]
        else:
            # Price extreme must have reached HTF Premium zone
            if leg_high < eq:
                continue
            zone_ref = leg_high
            pd_zone = "PREMIUM"
            matching = [
                p for p in pois
                if p.side == "BEARISH" and leg_high >= p.low and leg_low <= p.high
            ]

        if not matching:
            continue

        # Sort matched POIs by recency/significance (OB/FVG/Old High-Low)
        matching.sort(key=lambda p: p.created_epoch, reverse=True)
        pd_pct = max(0.0, min(100.0, ((zone_ref - range_low) / span) * 100.0)) if span > 0 else 50.0
        top_poi = matching[0]
        poi_key = f"{symbol}|{htf}|{ltf}|{direction}|{top_poi.kind}|{top_poi.created_epoch}"

        return ICTSetupSignal(
            symbol=symbol,
            htf=htf,
            ltf=ltf,
            direction=direction,
            pd_zone=pd_zone,
            pd_pct=pd_pct,
            range_low=range_low,
            range_high=range_high,
            equilibrium=eq,
            matched_pois=matching[:3],
            cisd_level=cisd_level,
            cisd_close=last_bar["close"],
            cisd_bar_epoch=last_bar["epoch"],
            series_bars=series_len,
            poi_key=poi_key,
        )

    return None


class AlertDispatcher:
    """Sends Telegram + optional ntfy fallback alerts with HTTP delivery telemetry."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.telegram_token = str(cfg.get("telegram_bot_token", "") or "").strip()
        self.telegram_chat_id = str(cfg.get("telegram_chat_id", "") or "").strip()
        self.ntfy_topic = str(cfg.get("ntfy_topic", "") or "").strip()
        self.ntfy_server = str(cfg.get("ntfy_server", "https://ntfy.sh")).rstrip("/")
        self.last_tg_status: Optional[int] = None
        self.last_tg_error: Optional[str] = None
        self.tg_ok_count = 0
        self.tg_fail_count = 0

    def send_telegram(self, text: str) -> bool:
        if not self.telegram_token or not self.telegram_chat_id:
            return False
        try:
            resp = requests.post(
                f"https://api.telegram.org/bot{self.telegram_token}/sendMessage",
                json={
                    "chat_id": self.telegram_chat_id,
                    "text": text,
                    "parse_mode": "HTML",
                    "disable_web_page_preview": True,
                },
                timeout=10,
            )
            self.last_tg_status = resp.status_code
            if resp.status_code == 200:
                self.tg_ok_count += 1
                self.last_tg_error = None
                return True
            self.tg_fail_count += 1
            self.last_tg_error = f"HTTP {resp.status_code}: {resp.text[:200]}"
            log.error(f"Telegram failed: {self.last_tg_error}")
            return False
        except Exception as e:
            self.tg_fail_count += 1
            self.last_tg_error = str(e)
            log.error(f"Telegram exception: {e}")
            return False

    def send_ntfy(self, title: str, message: str, priority: str = "high") -> bool:
        if not self.ntfy_topic or "YOUR_" in self.ntfy_topic:
            return False
        try:
            resp = requests.post(
                f"{self.ntfy_server}/{self.ntfy_topic}",
                data=message.encode("utf-8"),
                headers={"Title": title, "Priority": priority, "Tags": "chart_with_upwards_trend"},
                timeout=8,
            )
            return resp.status_code in (200, 201, 202)
        except Exception:
            return False

    def dispatch_signal(self, sig: ICTSetupSignal):
        sym_lbl = SYMBOL_DISPLAY.get(sig.symbol, sig.symbol)
        is_bull = sig.direction == "BULLISH"
        icon = "🟢" if is_bull else "🔴"
        action_word = "BUY / BULLISH" if is_bull else "SELL / BEARISH"
        ts_utc = datetime.fromtimestamp(sig.cisd_bar_epoch, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

        poi_lines = []
        for p in sig.matched_pois:
            if p.kind in ("OLD_HIGH", "OLD_LOW"):
                p_lbl = "Old Low (SSL)" if p.kind == "OLD_LOW" else "Old High (BSL)"
                poi_lines.append(f"• <b>{sig.htf} {p_lbl}</b> @ <code>{fmt_price(sig.symbol, p.ref_price)}</code>")
            else:
                poi_lines.append(
                    f"• <b>{sig.htf} {p.kind}</b>: <code>{fmt_price(sig.symbol, p.low)} – {fmt_price(sig.symbol, p.high)}</code>"
                )
        poi_block = "\n".join(poi_lines)

        tg_text = (
            f"{icon} <b>ICT SETUP ALERT | {sym_lbl}</b>\n"
            f"<b>Bias:</b> {action_word} ({sig.htf} ➜ {sig.ltf} CISD)\n\n"
            f"<b>Zone:</b> {sig.htf} <b>{sig.pd_zone}</b> ({sig.pd_pct:.0f}% of range)\n"
            f"Range: <code>{fmt_price(sig.symbol, sig.range_low)} – {fmt_price(sig.symbol, sig.range_high)}</code> (Eq: <code>{fmt_price(sig.symbol, sig.equilibrium)}</code>)\n\n"
            f"<b>HTF POI Tagged:</b>\n{poi_block}\n\n"
            f"<b>{sig.ltf} Confirmation:</b> {sig.direction.title()} CISD ({sig.series_bars}-bar delivery flip)\n"
            f"CISD Open Level: <code>{fmt_price(sig.symbol, sig.cisd_level)}</code>\n"
            f"{sig.ltf} Close: <code>{fmt_price(sig.symbol, sig.cisd_close)}</code>\n"
            f"Candle Time: <code>{ts_utc}</code>"
        )

        log.info(f"[SIGNAL] {sig.symbol} | {sig.htf}->{sig.ltf} | {sig.direction} in {sig.pd_zone} ({sig.matched_pois[0].kind}) @ {fmt_price(sig.symbol, sig.cisd_close)}")
        self.send_telegram(tg_text)
        plain = (
            f"{action_word} | {sig.htf} {sig.pd_zone} ({sig.matched_pois[0].kind}) + {sig.ltf} CISD "
            f"@ {fmt_price(sig.symbol, sig.cisd_close)} (CISD lvl {fmt_price(sig.symbol, sig.cisd_level)})"
        )
        self.send_ntfy(f"{sym_lbl} ICT {sig.direction}", plain)


class ForexICTRadar:
    """24/7 WebSocket Scanner evaluating ICT Multi-Timeframe PD-Array + CISD setups."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.symbols: List[str] = cfg["symbols"]
        self.tf_pairs: List[Tuple[str, str]] = cfg["tf_pairs"]
        self.alerts = AlertDispatcher(cfg)

        # Store raw bars: bars[sym][tf] -> list of bar dicts
        self.bars: Dict[str, Dict[str, List[dict]]] = {
            sym: {tf: [] for tf in RAW_TIMEFRAMES} for sym in self.symbols
        }
        # Track last closed epoch evaluated per (sym, ltf) and per POI cooldown
        self.last_eval_epoch: Dict[Tuple[str, str], int] = {}
        self.last_alert_by_poi: Dict[str, float] = {}
        self.last_alert_summary: Optional[str] = None
        self.signals_sent: int = 0

        # Cloud telemetry for /diag
        self.started_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        self.ws_connected = False
        self.current_ws_url: Optional[str] = None
        self.last_error: Optional[str] = None
        self.last_refresh_utc: Optional[str] = None
        self._startup_ping_sent = False
        self._pending_req_meta: Dict[int, Tuple[str, str]] = {}
        self._req_id_counter = 100

    def _next_req_id(self) -> int:
        self._req_id_counter += 1
        return self._req_id_counter

    def get_tf_bars(self, sym: str, tf: str, now_ts: Optional[float] = None) -> List[dict]:
        if tf in RAW_TIMEFRAMES:
            return get_closed_bars(self.bars[sym][tf], tf, now_ts)
        if tf in ("W1", "MN"):
            d1 = self.bars[sym]["D1"]
            agg = aggregate_daily_bars(d1, tf)
            return get_closed_bars(agg, tf, now_ts)
        return []

    def evaluate_symbol_ltf(self, sym: str, ltf: str, now_ts: Optional[float] = None) -> List[ICTSetupSignal]:
        """Run evaluation for all (HTF, ltf) pairs matching the newly closed `ltf`."""
        now_t = time.time() if now_ts is None else float(now_ts)
        ltf_closed = self.get_tf_bars(sym, ltf, now_t)
        if len(ltf_closed) < 6:
            return []

        newest_closed_epoch = ltf_closed[-1]["epoch"]
        prev_epoch = self.last_eval_epoch.get((sym, ltf))
        if prev_epoch is not None and newest_closed_epoch <= prev_epoch:
            return []
        self.last_eval_epoch[(sym, ltf)] = newest_closed_epoch

        # Avoid alerting on stale weekend/closed market candles during initial boot
        if prev_epoch is None:
            return []

        fired: List[ICTSetupSignal] = []
        cooldown_sec = float(self.cfg["poi_cooldown_seconds"])
        for htf, pair_ltf in self.tf_pairs:
            if pair_ltf != ltf:
                continue
            htf_closed = self.get_tf_bars(sym, htf, now_t)
            sig = evaluate_ict_pair(
                symbol=sym,
                htf=htf,
                ltf=ltf,
                htf_bars=htf_closed,
                ltf_bars=ltf_closed,
                entry_lookback_ltf=self.cfg["entry_lookback_ltf"],
            )
            if sig is None:
                continue

            last_poi_ts = self.last_alert_by_poi.get(sig.poi_key, 0.0)
            if now_t - last_poi_ts < cooldown_sec:
                continue

            self.last_alert_by_poi[sig.poi_key] = now_t
            self.signals_sent += 1
            self.last_alert_summary = f"{sig.symbol} {sig.htf}->{sig.ltf} {sig.direction} ({sig.matched_pois[0].kind})"
            self.alerts.dispatch_signal(sig)
            fired.append(sig)
        return fired

    def prime_eval_watermarks(self, now_ts: Optional[float] = None):
        """Set initial closed-candle epochs after bootstrap so old historical bars don't spam on startup."""
        now_t = time.time() if now_ts is None else float(now_ts)
        for sym in self.symbols:
            for _, ltf in self.tf_pairs:
                closed = self.get_tf_bars(sym, ltf, now_t)
                if closed:
                    self.last_eval_epoch[(sym, ltf)] = closed[-1]["epoch"]

    def _status_snapshot(self) -> dict:
        loaded = {}
        for sym in self.symbols:
            loaded[sym] = {tf: len(self.bars[sym][tf]) for tf in RAW_TIMEFRAMES}
        return {
            "status": "ok",
            "service": "forex-ict-radar",
            "started_at": self.started_at,
            "ws_connected": self.ws_connected,
            "ws_url": self.current_ws_url,
            "symbols": self.symbols,
            "tf_pairs": [f"{h}->{l}" for h, l in self.tf_pairs],
            "signals_sent": self.signals_sent,
            "last_alert": self.last_alert_summary,
            "last_refresh_utc": self.last_refresh_utc,
            "telegram_ok_count": self.alerts.tg_ok_count,
            "telegram_fail_count": self.alerts.tg_fail_count,
            "last_telegram_status": self.alerts.last_tg_status,
            "last_telegram_error": self.alerts.last_tg_error,
            "last_error": self.last_error,
            "bars_loaded": loaded,
        }

    async def _request_history(self, ws, sym: str, tf: str, subscribe: bool = False):
        req_id = self._next_req_id()
        self._pending_req_meta[req_id] = (sym, tf)
        req = {
            "ticks_history": sym,
            "adjust_start_time": 1,
            "count": self.cfg["history_count"],
            "end": "latest",
            "granularity": GRANULARITY_MAP[tf],
            "style": "candles",
            "req_id": req_id,
        }
        if subscribe:
            req["subscribe"] = 1
        await ws.send(json.dumps(req))

    async def run(self, smoke_only: bool = False):
        backoff = 3
        url_idx = 0
        while True:
            ws_url = DERIV_WS_URLS[url_idx % len(DERIV_WS_URLS)]
            url_idx += 1
            try:
                self.current_ws_url = ws_url
                log.info(f"Connecting to Deriv WS ({ws_url})...")
                async with websockets.connect(
                    ws_url,
                    origin=BROWSER_ORIGIN,
                    user_agent_header=BROWSER_UA,
                    open_timeout=15,
                    ping_interval=25,
                    ping_timeout=15,
                ) as ws:
                    self.ws_connected = True
                    self.last_error = None
                    backoff = 3
                    self._pending_req_meta.clear()

                    # Initial history fetch across M5, M15, H1, H4, D1 WITHOUT subscribe
                    # (Deriv rejects subscribe=1 on weekends/daily market breaks, whereas history always succeeds)
                    expected_init = len(self.symbols) * len(RAW_TIMEFRAMES)
                    got_init = set()
                    subscribed_m5 = set()
                    for sym in self.symbols:
                        for tf in RAW_TIMEFRAMES:
                            await self._request_history(ws, sym, tf, subscribe=False)
                            await asyncio.sleep(0.03)

                    last_poll_slot: Dict[str, int] = {
                        tf: int(time.time()) // GRANULARITY_MAP[tf]
                        for tf in RAW_TIMEFRAMES
                    }
                    last_sub_retry_ts = 0.0

                    async def _periodic_tasks():
                        nonlocal last_sub_retry_ts
                        while True:
                            await asyncio.sleep(20)
                            try:
                                await ws.send(json.dumps({"ping": 1}))
                                now_sec = int(time.time())
                                # Retry M5 live stream subscription every 10 mins for any symbol that was closed earlier
                                if (not smoke_only) and (now_sec - last_sub_retry_ts >= 600):
                                    last_sub_retry_ts = now_sec
                                    for sym in self.symbols:
                                        if sym not in subscribed_m5:
                                            await self._request_history(ws, sym, "M5", subscribe=True)
                                            await asyncio.sleep(0.05)

                                for tf in RAW_TIMEFRAMES:
                                    # Skip polling M5 if already live-subscribed via ohlc stream
                                    slot = now_sec // GRANULARITY_MAP[tf]
                                    # Wait ~4s past bar open before fetching newly closed bars
                                    if slot > last_poll_slot[tf] and (now_sec % GRANULARITY_MAP[tf]) >= 4:
                                        last_poll_slot[tf] = slot
                                        for sym in self.symbols:
                                            if tf == "M5" and sym in subscribed_m5:
                                                continue
                                            await self._request_history(ws, sym, tf, subscribe=False)
                                            await asyncio.sleep(0.03)
                            except Exception:
                                break

                    bg_task = asyncio.create_task(_periodic_tasks())
                    try:
                        primed = False
                        async for raw in ws:
                            data = json.loads(raw)
                            if "error" in data:
                                err_obj = data["error"]
                                err_code = err_obj.get("code", "")
                                err_msg = err_obj.get("message", "Unknown WS error")
                                if err_code == "MarketIsClosed" or "presently closed" in err_msg.lower():
                                    log.info(f"Deriv market notice: {err_msg}")
                                else:
                                    self.last_error = err_msg
                                    log.error(f"Deriv WS error: {err_msg}")
                                continue

                            msg_type = data.get("msg_type")
                            if msg_type == "candles":
                                req_id = data.get("req_id")
                                meta = self._pending_req_meta.pop(req_id, None)
                                echo = data.get("echo_req", {})
                                if not meta:
                                    sym_e = echo.get("ticks_history")
                                    gran_e = echo.get("granularity")
                                    tf_e = next((k for k, v in GRANULARITY_MAP.items() if v == gran_e), None)
                                    if sym_e and tf_e:
                                        meta = (sym_e, tf_e)
                                if not meta:
                                    continue

                                sym, tf = meta
                                if tf == "M5" and echo.get("subscribe"):
                                    subscribed_m5.add(sym)
                                candles = [
                                    {
                                        "epoch": int(c["epoch"]),
                                        "open": float(c["open"]),
                                        "high": float(c["high"]),
                                        "low": float(c["low"]),
                                        "close": float(c["close"]),
                                    }
                                    for c in data.get("candles", [])
                                ]
                                if sym in self.bars and tf in self.bars[sym] and candles:
                                    self.bars[sym][tf] = candles
                                    self.last_refresh_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
                                    if not primed:
                                        got_init.add((sym, tf))
                                        if len(got_init) >= expected_init:
                                            primed = True
                                            self.prime_eval_watermarks()
                                            log.info(
                                                f"[READY] ICT Radar bootstrapped {len(self.symbols)} symbols x "
                                                f"{len(self.tf_pairs)} TF pairs (H1->M5, H4->M15, D1->H1, W1->H4, MN->D1)."
                                            )
                                            if smoke_only:
                                                return
                                            # Attempt live M5 streaming subscriptions now (safe if some markets are on break)
                                            last_sub_retry_ts = time.time()
                                            for sub_sym in self.symbols:
                                                await self._request_history(ws, sub_sym, "M5", subscribe=True)
                                                await asyncio.sleep(0.05)
                                            if (not self._startup_ping_sent) and os.environ.get("PORT"):
                                                self._startup_ping_sent = True
                                                self.alerts.send_telegram(
                                                    "📡 <b>ICT Forex/Gold/Indices Radar Online</b>\n"
                                                    f"Markets: <code>{len(self.symbols)}</code> symbols\n"
                                                    "Rules: <code>H1→M5 | H4→M15 | D1→H1 | W1→H4 | MN→D1</code>\n"
                                                    "Conditions: Premium/Discount + (FVG / OB / Old H-L) + CISD"
                                                )
                                    else:
                                        self.evaluate_symbol_ltf(sym, tf)

                            elif msg_type == "ohlc":
                                ohlc = data.get("ohlc", {})
                                sym = ohlc.get("symbol") or ohlc.get("underlying_symbol")
                                if sym not in self.bars:
                                    continue
                                bar = {
                                    "epoch": int(ohlc["open_time"]),
                                    "open": float(ohlc["open"]),
                                    "high": float(ohlc["high"]),
                                    "low": float(ohlc["low"]),
                                    "close": float(ohlc["close"]),
                                }
                                m5_list = self.bars[sym]["M5"]
                                if not m5_list:
                                    m5_list.append(bar)
                                elif bar["epoch"] == m5_list[-1]["epoch"]:
                                    m5_list[-1] = bar
                                elif bar["epoch"] > m5_list[-1]["epoch"]:
                                    m5_list.append(bar)
                                    if len(m5_list) > 500:
                                        del m5_list[:-500]
                                    if primed:
                                        self.evaluate_symbol_ltf(sym, "M5")
                    finally:
                        bg_task.cancel()

            except KeyboardInterrupt:
                log.info("ICT Radar stopped by user.")
                return
            except Exception as e:
                self.ws_connected = False
                self.last_error = str(e)
                log.warning(f"WS disconnected ({e}); retrying in {backoff}s...")
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 30)


def start_health_server_if_cloud(radar: ForexICTRadar):
    port_str = os.environ.get("PORT", "").strip()
    if not port_str:
        return
    port = int(port_str)

    class HealthHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/diag":
                payload = json.dumps(radar._status_snapshot(), indent=2).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(payload)
            else:
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.end_headers()
                self.wfile.write(b"OK - ICT Forex Radar alive")

        def log_message(self, fmt, *args):
            return

    server = HTTPServer(("0.0.0.0", port), HealthHandler)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    log.info(f"HTTP health/diag server listening on port {port} (/ and /diag)")


def main():
    cfg = load_ict_config()
    if "--test" in sys.argv:
        dispatcher = AlertDispatcher(cfg)
        ok = dispatcher.send_telegram(
            "✅ <b>ICT Forex Radar Test</b>\n"
            "Connected! Watching EURUSD, GBPUSD, USDJPY, AUDUSD, GBPJPY, EURJPY, USDCHF, GOLD, NAS100, SP500.\n"
            "Timeframes: H1→M5, H4→M15, D1→H1, W1→H4, MN→D1."
        )
        print("Telegram test:", "OK" if ok else f"FAILED ({dispatcher.last_tg_error})")
        sys.exit(0 if ok else 1)

    radar = ForexICTRadar(cfg)
    if "--smoke" in sys.argv:
        asyncio.run(radar.run(smoke_only=True))
        snap = radar._status_snapshot()
        log.info(f"[SMOKE PASSED] Loaded {len(snap['bars_loaded'])} symbols cleanly.")
        return

    start_health_server_if_cloud(radar)
    asyncio.run(radar.run(smoke_only=False))


if __name__ == "__main__":
    main()
