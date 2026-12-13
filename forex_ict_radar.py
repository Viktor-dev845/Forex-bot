"""
24/7 Cloud Multi-Market Alert Radar (Telegram + Render Cloud)
==============================================================
Watches 46 markets across FX, Crypto, and Global Stock Indices:
  - Deriv Public WebSocket (31 symbols):
      FX (24): AUDCAD, AUDCHF, AUDJPY, AUDNZD, AUDUSD, EURAUD, EURCAD, EURCHF,
               EURGBP, EURJPY, EURNZD, EURUSD, GBPAUD, GBPCAD, GBPCHF, GBPJPY,
               GBPNZD, GBPUSD, NZDJPY, NZDUSD, USDCAD, USDJPY, USDMXN, USDPLN
      Crypto (2): BTCUSD, ETHUSD
      Indices (5): JPN225, NAS100, SP500, UK100, US30
  - Yahoo Finance Chart Feed (15 symbols):
      FX (9): CADCHF, CADJPY, CHFJPY, NZDCAD, NZDCHF, USDBRL, USDDKK, USDHKD, USDZAR
      Crypto (6): BTCEUR, DOGUSD, ETHEUR, LTCUSD, SOLUSD, XRPUSD

Default Strategy (RADAR_STRATEGY=H1_3BAR_SWEEP_ENGULF):
  Strict closed H1 candle pattern (4 consecutive closed H1 bars: c1, c2, c3, c4):
    - BULLISH: c1, c2, c3 are all bearish (close < open), AND c4 is bullish
               (close > open) that SWEEPS c3's low (c4.low < c3.low) and
               ENGULFS c3 (c4.open <= c3.open and c4.close > c3.open).
    - BEARISH: c1, c2, c3 are all bullish (close > open), AND c4 is bearish
               (close < open) that SWEEPS c3's high (c4.high > c3.high) and
               ENGULFS c3 (c4.open >= c3.open and c4.close < c3.open).

Legacy ICT Multi-Timeframe Strategy (optional via RADAR_STRATEGY=ICT_PD_CISD):
  H1->M5, H4->M15, D1->H1, W1->H4, MN->D1 Premium/Discount + FVG/OB/Old H-L + CISD.

Usage:
  python forex_ict_radar.py          # Start 24/7 Cloud Scanner
  python forex_ict_radar.py --test   # Send instant Telegram test message
  python forex_ict_radar.py --smoke  # Fetch live H1 candles across all 46 symbols & exit
"""

import asyncio
import json
import logging
import math
import os
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Dict, List, Optional, Tuple

import requests
import websockets

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("forex_radar")

DERIV_WS_URLS = [
    "wss://api.derivws.com/trading/v1/options/ws/public",
]
BROWSER_ORIGIN = "https://app.deriv.com"
BROWSER_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)

# Canonical 46-symbol watchlist (plus optional XAUUSD/GOLD alias)
SYMBOL_SPEC: Dict[str, dict] = {
    # --- 31 Deriv Public WS Native Symbols ---
    "AUDCAD": {"provider": "deriv", "feed": "frxAUDCAD", "display": "AUD/CAD", "decimals": 5},
    "AUDCHF": {"provider": "deriv", "feed": "frxAUDCHF", "display": "AUD/CHF", "decimals": 5},
    "AUDJPY": {"provider": "deriv", "feed": "frxAUDJPY", "display": "AUD/JPY", "decimals": 3},
    "AUDNZD": {"provider": "deriv", "feed": "frxAUDNZD", "display": "AUD/NZD", "decimals": 5},
    "AUDUSD": {"provider": "deriv", "feed": "frxAUDUSD", "display": "AUD/USD", "decimals": 5},
    "EURAUD": {"provider": "deriv", "feed": "frxEURAUD", "display": "EUR/AUD", "decimals": 5},
    "EURCAD": {"provider": "deriv", "feed": "frxEURCAD", "display": "EUR/CAD", "decimals": 5},
    "EURCHF": {"provider": "deriv", "feed": "frxEURCHF", "display": "EUR/CHF", "decimals": 5},
    "EURGBP": {"provider": "deriv", "feed": "frxEURGBP", "display": "EUR/GBP", "decimals": 5},
    "EURJPY": {"provider": "deriv", "feed": "frxEURJPY", "display": "EUR/JPY", "decimals": 3},
    "EURNZD": {"provider": "deriv", "feed": "frxEURNZD", "display": "EUR/NZD", "decimals": 5},
    "EURUSD": {"provider": "deriv", "feed": "frxEURUSD", "display": "EUR/USD", "decimals": 5},
    "GBPAUD": {"provider": "deriv", "feed": "frxGBPAUD", "display": "GBP/AUD", "decimals": 5},
    "GBPCAD": {"provider": "deriv", "feed": "frxGBPCAD", "display": "GBP/CAD", "decimals": 5},
    "GBPCHF": {"provider": "deriv", "feed": "frxGBPCHF", "display": "GBP/CHF", "decimals": 5},
    "GBPJPY": {"provider": "deriv", "feed": "frxGBPJPY", "display": "GBP/JPY", "decimals": 3},
    "GBPNZD": {"provider": "deriv", "feed": "frxGBPNZD", "display": "GBP/NZD", "decimals": 5},
    "GBPUSD": {"provider": "deriv", "feed": "frxGBPUSD", "display": "GBP/USD", "decimals": 5},
    "NZDJPY": {"provider": "deriv", "feed": "frxNZDJPY", "display": "NZD/JPY", "decimals": 3},
    "NZDUSD": {"provider": "deriv", "feed": "frxNZDUSD", "display": "NZD/USD", "decimals": 5},
    "USDCAD": {"provider": "deriv", "feed": "frxUSDCAD", "display": "USD/CAD", "decimals": 5},
    "USDJPY": {"provider": "deriv", "feed": "frxUSDJPY", "display": "USD/JPY", "decimals": 3},
    "USDMXN": {"provider": "deriv", "feed": "frxUSDMXN", "display": "USD/MXN", "decimals": 4},
    "USDPLN": {"provider": "deriv", "feed": "frxUSDPLN", "display": "USD/PLN", "decimals": 4},
    "BTCUSD": {"provider": "deriv", "feed": "cryBTCUSD", "display": "BTC/USD", "decimals": 2},
    "ETHUSD": {"provider": "deriv", "feed": "cryETHUSD", "display": "ETH/USD", "decimals": 2},
    "JPN225": {"provider": "deriv", "feed": "OTC_N225", "display": "JPN225 (Nikkei 225)", "decimals": 2},
    "NAS100": {"provider": "deriv", "feed": "OTC_NDX", "display": "NAS100 (US Tech 100)", "decimals": 2},
    "SP500": {"provider": "deriv", "feed": "OTC_SPC", "display": "SP500 (US 500)", "decimals": 2},
    "UK100": {"provider": "deriv", "feed": "OTC_FTSE", "display": "UK100 (FTSE 100)", "decimals": 2},
    "US30": {"provider": "deriv", "feed": "OTC_DJI", "display": "US30 (Wall Street 30)", "decimals": 2},
    # --- 15 Yahoo Finance REST Symbols (not in Deriv public options feed) ---
    "CADCHF": {"provider": "yahoo", "feed": "CADCHF=X", "display": "CAD/CHF", "decimals": 5},
    "CADJPY": {"provider": "yahoo", "feed": "CADJPY=X", "display": "CAD/JPY", "decimals": 3},
    "CHFJPY": {"provider": "yahoo", "feed": "CHFJPY=X", "display": "CHF/JPY", "decimals": 3},
    "NZDCAD": {"provider": "yahoo", "feed": "NZDCAD=X", "display": "NZD/CAD", "decimals": 5},
    "NZDCHF": {"provider": "yahoo", "feed": "NZDCHF=X", "display": "NZD/CHF", "decimals": 5},
    "USDBRL": {"provider": "yahoo", "feed": "USDBRL=X", "display": "USD/BRL", "decimals": 4},
    "USDDKK": {"provider": "yahoo", "feed": "USDDKK=X", "display": "USD/DKK", "decimals": 4},
    "USDHKD": {"provider": "yahoo", "feed": "USDHKD=X", "display": "USD/HKD", "decimals": 4},
    "USDZAR": {"provider": "yahoo", "feed": "USDZAR=X", "display": "USD/ZAR", "decimals": 4},
    "BTCEUR": {"provider": "yahoo", "feed": "BTC-EUR", "display": "BTC/EUR", "decimals": 2},
    "DOGUSD": {"provider": "yahoo", "feed": "DOGE-USD", "display": "DOGE/USD", "decimals": 5},
    "ETHEUR": {"provider": "yahoo", "feed": "ETH-EUR", "display": "ETH/EUR", "decimals": 2},
    "LTCUSD": {"provider": "yahoo", "feed": "LTC-USD", "display": "LTC/USD", "decimals": 2},
    "SOLUSD": {"provider": "yahoo", "feed": "SOL-USD", "display": "SOL/USD", "decimals": 2},
    "XRPUSD": {"provider": "yahoo", "feed": "XRP-USD", "display": "XRP/USD", "decimals": 4},
    # Optional extra alias if requested via env
    "XAUUSD": {"provider": "deriv", "feed": "frxXAUUSD", "display": "GOLD (XAU/USD)", "decimals": 2},
}

DEFAULT_SYMBOLS: List[str] = [
    "AUDCAD", "AUDCHF", "AUDJPY", "AUDNZD", "AUDUSD",
    "CADCHF", "CADJPY", "CHFJPY",
    "EURAUD", "EURCAD", "EURCHF", "EURGBP", "EURJPY", "EURNZD", "EURUSD",
    "GBPAUD", "GBPCAD", "GBPCHF", "GBPJPY", "GBPNZD", "GBPUSD",
    "NZDCAD", "NZDCHF", "NZDJPY", "NZDUSD",
    "USDBRL", "USDCAD", "USDDKK", "USDHKD", "USDJPY", "USDMXN", "USDPLN", "USDZAR",
    "BTCEUR", "BTCUSD", "DOGUSD", "ETHEUR", "ETHUSD", "LTCUSD", "SOLUSD", "XRPUSD",
    "JPN225", "NAS100", "SP500", "UK100", "US30",
]

# Aliases normalized to canonical symbol key (e.g. FRXEURUSD -> EURUSD, GOLD -> XAUUSD)
SYMBOL_ALIASES: Dict[str, str] = {sym: sym for sym in SYMBOL_SPEC}
SYMBOL_ALIASES.update({
    "GOLD": "XAUUSD",
    "FRXXAUUSD": "XAUUSD",
    "DOGEUSD": "DOGUSD",
    "DOGE": "DOGUSD",
    "US100": "NAS100",
    "USTEC": "NAS100",
    "OTC_NDX": "NAS100",
    "US500": "SP500",
    "SPX500": "SP500",
    "OTC_SPC": "SP500",
    "OTC_N225": "JPN225",
    "NI225": "JPN225",
    "OTC_FTSE": "UK100",
    "FTSE100": "UK100",
    "OTC_DJI": "US30",
    "DJ30": "US30",
})
for _sym, _info in SYMBOL_SPEC.items():
    SYMBOL_ALIASES[_info["feed"].upper()] = _sym

DERIV_FEED_TO_SYM: Dict[str, str] = {
    info["feed"]: sym for sym, info in SYMBOL_SPEC.items() if info["provider"] == "deriv"
}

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

YAHOO_INTERVAL_MAP: Dict[str, Tuple[str, str]] = {
    "M5": ("5m", "5d"),
    "M15": ("15m", "14d"),
    "H1": ("1h", "30d"),
    "H4": ("1h", "60d"),  # aggregated if ever needed
    "D1": ("1d", "1y"),
}

RAW_TIMEFRAMES: Tuple[str, ...] = ("M5", "M15", "H1", "H4", "D1")


@dataclass
class PDArray:
    """Represents a single unmitigated HTF Point of Interest (FVG, OB, or Old High/Low)."""

    kind: str
    side: str
    low: float
    high: float
    ref_price: float
    created_epoch: int
    zone_tag: str

    @property
    def midpoint(self) -> float:
        return 0.5 * (self.low + self.high)


@dataclass
class ICTSetupSignal:
    """Validated HTF PD-Array + LTF CISD setup ready for notification."""

    symbol: str
    htf: str
    ltf: str
    direction: str
    pd_zone: str
    pd_pct: float
    range_low: float
    range_high: float
    equilibrium: float
    matched_pois: List[PDArray]
    cisd_level: float
    cisd_close: float
    cisd_bar_epoch: int
    series_bars: int
    poi_key: str


@dataclass
class SweepEngulfSignal:
    """Validated H1 3-bar consecutive trend + liquidity sweep + engulfing candle signal."""

    symbol: str
    direction: str        # "BULLISH" or "BEARISH"
    timeframe: str        # "H1"
    engulf_type: str      # "BODY_ENGULF" | "FULL_RANGE_ENGULF" | "CLOSE_BEYOND_EXTREME"
    c1: dict
    c2: dict
    c3: dict
    c4: dict
    swept_level: float    # c3.low for BULLISH, c3.high for BEARISH
    sweep_extreme: float  # c4.low for BULLISH, c4.high for BEARISH
    c3_open: float
    c4_close: float
    bar_epoch: int


def fmt_price(symbol: str, price: float) -> str:
    spec = SYMBOL_SPEC.get(symbol)
    if spec is not None:
        dec = spec["decimals"]
    elif "JPY" in symbol.upper():
        dec = 3
    else:
        dec = 5
    return f"{price:.{dec}f}"


def parse_symbols(raw: Optional[str]) -> List[str]:
    if not raw:
        return list(DEFAULT_SYMBOLS)
    out: List[str] = []
    for item in raw.split(","):
        cleaned = item.strip().upper().replace("/", "")
        mapped = SYMBOL_ALIASES.get(cleaned) or SYMBOL_ALIASES.get(item.strip().upper())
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
    raw_strat = os.environ.get("RADAR_STRATEGY", "H1_3BAR_SWEEP_ENGULF").strip().upper()
    if raw_strat not in ("H1_3BAR_SWEEP_ENGULF", "ICT_PD_CISD"):
        raw_strat = "H1_3BAR_SWEEP_ENGULF"

    return {
        "strategy": raw_strat,
        "symbols": parse_symbols(os.environ.get("ICT_SYMBOLS")),
        "tf_pairs": parse_tf_pairs(os.environ.get("ICT_TF_PAIRS")),
        "telegram_bot_token": os.environ.get("TELEGRAM_BOT_TOKEN", "").strip().strip('"').strip("'"),
        "telegram_chat_id": os.environ.get("TELEGRAM_CHAT_ID", "").strip().strip('"').strip("'"),
        "ntfy_topic": os.environ.get("NTFY_TOPIC", "").strip(),
        "ntfy_server": os.environ.get("NTFY_SERVER", "https://ntfy.sh").strip().rstrip("/"),
        "poi_cooldown_seconds": int(os.environ.get("ICT_POI_COOLDOWN_SEC", "14400")),
        "history_count": int(os.environ.get("ICT_HISTORY_COUNT", "150")),
        "entry_lookback_ltf": int(os.environ.get("ICT_ENTRY_LOOKBACK_LTF", "8")),
        "require_full_range_engulf": os.environ.get("REQUIRE_FULL_RANGE_ENGULF", "false").strip().lower() in ("1", "true", "yes"),
    }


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
        # Exclude any trailing candle whose close boundary has not passed yet
        out = [b for b in bars if (b["epoch"] + gran) <= (now_ts + 1.0)]
        return out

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


def sanitize_bars(raw_bars: List[dict]) -> List[dict]:
    """Keep strictly valid numeric OHLC candles sorted ascending by epoch."""
    cleaned: List[dict] = []
    seen_epochs = set()
    for b in raw_bars:
        try:
            ep = int(b["epoch"])
            o = float(b["open"])
            h = float(b["high"])
            l = float(b["low"])
            c = float(b["close"])
        except (KeyError, TypeError, ValueError):
            continue
        if any(math.isnan(x) or math.isinf(x) for x in (o, h, l, c)):
            continue
        if ep in seen_epochs:
            continue
        seen_epochs.add(ep)
        cleaned.append({"epoch": ep, "open": o, "high": h, "low": l, "close": c})
    cleaned.sort(key=lambda x: x["epoch"])
    return cleaned


def fetch_yahoo_candles(feed_ticker: str, timeframe: str = "H1", session: Optional[requests.Session] = None) -> List[dict]:
    """Fetch OHLC candles from Yahoo Finance v8 chart JSON endpoint (no extra dependencies)."""
    interval, rng = YAHOO_INTERVAL_MAP.get(timeframe, ("1h", "30d"))
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{feed_ticker}?interval={interval}&range={rng}"
    sess = session or requests
    resp = sess.get(url, headers={"User-Agent": BROWSER_UA}, timeout=12)
    if resp.status_code != 200:
        raise RuntimeError(f"Yahoo HTTP {resp.status_code} for {feed_ticker}")
    payload = resp.json()
    res_list = payload.get("chart", {}).get("result") or []
    if not res_list:
        return []
    res = res_list[0]
    ts_list = res.get("timestamp") or []
    q_list = res.get("indicators", {}).get("quote") or []
    if not ts_list or not q_list:
        return []
    q = q_list[0]
    opens = q.get("open") or []
    highs = q.get("high") or []
    lows = q.get("low") or []
    closes = q.get("close") or []

    raw = []
    for ts, o, h, l, c in zip(ts_list, opens, highs, lows, closes):
        if None in (ts, o, h, l, c):
            continue
        raw.append({"epoch": int(ts), "open": o, "high": h, "low": l, "close": c})
    return sanitize_bars(raw)


# ======================================================================
# Strategy 1 (Default): H1 3 Consecutive Candles + Sweep + Engulfing
# ======================================================================
def detect_h1_3bar_sweep_engulf(
    symbol: str,
    closed_bars: List[dict],
    timeframe: str = "H1",
    require_full_range_engulf: bool = False,
) -> Optional[SweepEngulfSignal]:
    """
    Evaluate ONLY the latest 4 closed candles (c1, c2, c3, c4):
      - BULLISH: c1, c2, c3 all bearish (close < open), AND c4 bullish (close > open)
                 sweeping c3.low (c4.low < c3.low) and engulfing c3 (c4.open <= c3.open and c4.close > c3.open).
      - BEARISH: c1, c2, c3 all bullish (close > open), AND c4 bearish (close < open)
                 sweeping c3.high (c4.high > c3.high) and engulfing c3 (c4.open >= c3.open and c4.close < c3.open).
    """
    if len(closed_bars) < 4:
        return None

    c1, c2, c3, c4 = closed_bars[-4], closed_bars[-3], closed_bars[-2], closed_bars[-1]

    three_bear = (
        c1["close"] < c1["open"]
        and c2["close"] < c2["open"]
        and c3["close"] < c3["open"]
    )
    three_bull = (
        c1["close"] > c1["open"]
        and c2["close"] > c2["open"]
        and c3["close"] > c3["open"]
    )

    if three_bear and c4["close"] > c4["open"]:
        swept = c4["low"] < c3["low"]
        body_engulf = (c4["open"] <= c3["open"]) and (c4["close"] > c3["open"])
        full_range = body_engulf and (c4["high"] >= c3["high"])
        if swept and body_engulf and ((not require_full_range_engulf) or full_range):
            if c4["close"] > c3["high"]:
                etype = "CLOSE_BEYOND_EXTREME"
            elif full_range:
                etype = "FULL_RANGE_ENGULF"
            else:
                etype = "BODY_ENGULF"
            return SweepEngulfSignal(
                symbol=symbol,
                direction="BULLISH",
                timeframe=timeframe,
                engulf_type=etype,
                c1=c1,
                c2=c2,
                c3=c3,
                c4=c4,
                swept_level=c3["low"],
                sweep_extreme=c4["low"],
                c3_open=c3["open"],
                c4_close=c4["close"],
                bar_epoch=c4["epoch"],
            )

    if three_bull and c4["close"] < c4["open"]:
        swept = c4["high"] > c3["high"]
        body_engulf = (c4["open"] >= c3["open"]) and (c4["close"] < c3["open"])
        full_range = body_engulf and (c4["low"] <= c3["low"])
        if swept and body_engulf and ((not require_full_range_engulf) or full_range):
            if c4["close"] < c3["low"]:
                etype = "CLOSE_BEYOND_EXTREME"
            elif full_range:
                etype = "FULL_RANGE_ENGULF"
            else:
                etype = "BODY_ENGULF"
            return SweepEngulfSignal(
                symbol=symbol,
                direction="BEARISH",
                timeframe=timeframe,
                engulf_type=etype,
                c1=c1,
                c2=c2,
                c3=c3,
                c4=c4,
                swept_level=c3["high"],
                sweep_extreme=c4["high"],
                c3_open=c3["open"],
                c4_close=c4["close"],
                bar_epoch=c4["epoch"],
            )

    return None


# ======================================================================
# Strategy 2 (Legacy Optional): ICT PD-Array + CISD
# ======================================================================
def find_swings(bars: List[dict], left_right: int) -> Tuple[List[Tuple[int, float]], List[Tuple[int, float]]]:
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
        if is_hi and any(hi > bars[j]["high"] for j in range(i + 1, i + lr + 1)):
            highs.append((i, hi))
        if is_lo and any(lo < bars[j]["low"] for j in range(i + 1, i + lr + 1)):
            lows.append((i, lo))
    return highs, lows


def compute_dealing_range(htf_bars: List[dict], htf: str) -> Optional[Tuple[float, float, float]]:
    if len(htf_bars) < 6:
        return None
    lookback_map = {"H1": 60, "H4": 50, "D1": 45, "W1": 26, "MN": 12}
    lr_map = {"H1": 3, "H4": 3, "D1": 3, "W1": 2, "MN": 1}

    win = htf_bars[-lookback_map.get(htf, 45):]
    sw_hi, sw_lo = find_swings(win, lr_map.get(htf, 3))

    if sw_hi and sw_lo:
        recent_hi = max(p for _, p in sw_hi[-2:])
        recent_lo = min(p for _, p in sw_lo[-2:])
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
    if len(htf_bars) < 8:
        return []

    atr = compute_atr(htf_bars, 14)
    min_gap = atr * 0.05
    lr_map = {"H1": 3, "H4": 3, "D1": 3, "W1": 2, "MN": 1}
    lr = lr_map.get(htf, 3)

    scan_len = min(len(htf_bars), 80 if htf in ("H1", "H4", "D1") else 52)
    bars = htf_bars[-scan_len:]
    n = len(bars)
    pois: List[PDArray] = []

    for i in range(2, n):
        b0, b2 = bars[i - 2], bars[i]
        if b2["low"] - b0["high"] > min_gap:
            z_lo, z_hi = b0["high"], b2["low"]
            mid = 0.5 * (z_lo + z_hi)
            if mid <= eq and not any(bars[k]["close"] < z_lo for k in range(i + 1, n)):
                pois.append(PDArray("FVG", "BULLISH", z_lo, z_hi, mid, b2["epoch"], "DISCOUNT"))
        if b0["low"] - b2["high"] > min_gap:
            z_lo, z_hi = b2["high"], b0["low"]
            mid = 0.5 * (z_lo + z_hi)
            if mid >= eq and not any(bars[k]["close"] > z_hi for k in range(i + 1, n)):
                pois.append(PDArray("FVG", "BEARISH", z_lo, z_hi, mid, b2["epoch"], "PREMIUM"))

    for i in range(2, n - 2):
        ob = bars[i]
        nxt1, nxt2 = bars[i + 1], bars[i + 2]
        prev_hi = max(bars[m]["high"] for m in range(max(0, i - 3), i))
        prev_lo = min(bars[m]["low"] for m in range(max(0, i - 3), i))

        if ob["close"] < ob["open"]:
            disp_close = max(nxt1["close"], nxt2["close"])
            if disp_close > ob["high"] and (disp_close > prev_hi or nxt2["low"] > ob["high"]):
                z_lo, z_hi = ob["low"], ob["high"]
                if 0.5 * (z_lo + z_hi) <= eq and not any(bars[k]["close"] < z_lo for k in range(i + 2, n)):
                    pois.append(PDArray("OB", "BULLISH", z_lo, z_hi, z_hi, ob["epoch"], "DISCOUNT"))

        if ob["close"] > ob["open"]:
            disp_close = min(nxt1["close"], nxt2["close"])
            if disp_close < ob["low"] and (disp_close < prev_lo or nxt2["high"] < ob["low"]):
                z_lo, z_hi = ob["low"], ob["high"]
                if 0.5 * (z_lo + z_hi) >= eq and not any(bars[k]["close"] > z_hi for k in range(i + 2, n)):
                    pois.append(PDArray("OB", "BEARISH", z_lo, z_hi, z_lo, ob["epoch"], "PREMIUM"))

    sw_hi, sw_lo = find_swings(bars, lr)
    sweep_pad = atr * 0.75 if atr > 0 else (range_high - range_low) * 0.05
    touch_pad = atr * 0.12 if atr > 0 else (range_high - range_low) * 0.01

    for idx, level in sw_hi:
        if level >= eq and not any(bars[k]["close"] > level + sweep_pad for k in range(idx + 1, n - 1)):
            pois.append(PDArray("OLD_HIGH", "BEARISH", level - touch_pad, level + sweep_pad, level, bars[idx]["epoch"], "PREMIUM"))

    for idx, level in sw_lo:
        if level <= eq and not any(bars[k]["close"] < level - sweep_pad for k in range(idx + 1, n - 1)):
            pois.append(PDArray("OLD_LOW", "BULLISH", level - sweep_pad, level + touch_pad, level, bars[idx]["epoch"], "DISCOUNT"))

    return pois


def detect_cisd_on_last_bar(ltf_bars: List[dict]) -> List[Tuple[str, float, int, int]]:
    if len(ltf_bars) < 4:
        return []

    last_idx = len(ltf_bars) - 1
    last = ltf_bars[last_idx]
    out: List[Tuple[str, float, int, int]] = []

    if last["close"] < last["open"]:
        i = last_idx - 1
        while i >= 0 and ltf_bars[i]["close"] == ltf_bars[i]["open"]:
            i -= 1
        series_end = i
        while i >= 0 and ltf_bars[i]["close"] > ltf_bars[i]["open"]:
            i -= 1
        series_start = i + 1
        if series_start <= series_end:
            cisd_level = ltf_bars[series_start]["open"]
            if last["close"] < cisd_level and ltf_bars[last_idx - 1]["close"] >= cisd_level:
                out.append(("BEARISH", cisd_level, series_end - series_start + 1, series_start))

    if last["close"] > last["open"]:
        i = last_idx - 1
        while i >= 0 and ltf_bars[i]["close"] == ltf_bars[i]["open"]:
            i -= 1
        series_end = i
        while i >= 0 and ltf_bars[i]["close"] < ltf_bars[i]["open"]:
            i -= 1
        series_start = i + 1
        if series_start <= series_end:
            cisd_level = ltf_bars[series_start]["open"]
            if last["close"] > cisd_level and ltf_bars[last_idx - 1]["close"] <= cisd_level:
                out.append(("BULLISH", cisd_level, series_end - series_start + 1, series_start))

    return out


def evaluate_ict_pair(
    symbol: str,
    htf: str,
    ltf: str,
    htf_bars: List[dict],
    ltf_bars: List[dict],
    entry_lookback_ltf: int = 8,
) -> Optional[ICTSetupSignal]:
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
        leg_start = min(series_start, max(0, len(ltf_bars) - entry_lookback_ltf))
        leg_bars = ltf_bars[leg_start:]
        leg_low = min(b["low"] for b in leg_bars)
        leg_high = max(b["high"] for b in leg_bars)

        if direction == "BULLISH":
            if leg_low > eq:
                continue
            zone_ref = leg_low
            pd_zone = "DISCOUNT"
            matching = [p for p in pois if p.side == "BULLISH" and leg_low <= p.high and leg_high >= p.low]
        else:
            if leg_high < eq:
                continue
            zone_ref = leg_high
            pd_zone = "PREMIUM"
            matching = [p for p in pois if p.side == "BEARISH" and leg_high >= p.low and leg_low <= p.high]

        if not matching:
            continue

        matching.sort(key=lambda p: p.created_epoch, reverse=True)
        pd_pct = max(0.0, min(100.0, ((zone_ref - range_low) / span) * 100.0)) if span > 0 else 50.0
        top_poi = matching[0]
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
            poi_key=f"{symbol}|{htf}|{ltf}|{direction}|{top_poi.kind}|{top_poi.created_epoch}",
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

    def dispatch_sweep_engulf(self, sig: SweepEngulfSignal):
        sym_lbl = SYMBOL_SPEC.get(sig.symbol, {}).get("display", sig.symbol)
        is_bull = sig.direction == "BULLISH"
        icon = "🟢" if is_bull else "🔴"
        action_word = "BUY / BULLISH REVERSAL" if is_bull else "SELL / BEARISH REVERSAL"
        pattern_txt = (
            "3 Consecutive Bearish H1 ➜ Bullish Sweep & Engulf"
            if is_bull
            else "3 Consecutive Bullish H1 ➜ Bearish Sweep & Engulf"
        )
        strength_map = {
            "CLOSE_BEYOND_EXTREME": "🔥 Strong (Closed beyond C3 extreme)",
            "FULL_RANGE_ENGULF": "✅ Full Range Engulf (Body + High & Low)",
            "BODY_ENGULF": "✅ Body Engulf + Liquidity Sweep",
        }
        sweep_lbl = "Low Swept (C4 Low < C3 Low)" if is_bull else "High Swept (C4 High > C3 High)"
        ts_utc = datetime.fromtimestamp(sig.bar_epoch, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        c4_time_open = datetime.fromtimestamp(sig.c4["epoch"], tz=timezone.utc).strftime("%H:%M UTC")

        tg_text = (
            f"{icon} <b>H1 SWEEP & ENGULF | {sym_lbl}</b>\n"
            f"<b>Bias:</b> {action_word}\n"
            f"<b>Pattern:</b> {pattern_txt}\n"
            f"<b>Quality:</b> {strength_map.get(sig.engulf_type, sig.engulf_type)}\n\n"
            f"<b>{sweep_lbl}:</b>\n"
            f"C3 Level: <code>{fmt_price(sig.symbol, sig.swept_level)}</code> ➜ "
            f"C4 Extreme: <code>{fmt_price(sig.symbol, sig.sweep_extreme)}</code>\n"
            f"C3 Open: <code>{fmt_price(sig.symbol, sig.c3_open)}</code> ➜ "
            f"C4 Close: <code>{fmt_price(sig.symbol, sig.c4_close)}</code>\n\n"
            f"<b>C4 OHLC ({c4_time_open}):</b>\n"
            f"<code>O:{fmt_price(sig.symbol, sig.c4['open'])}  H:{fmt_price(sig.symbol, sig.c4['high'])}  "
            f"L:{fmt_price(sig.symbol, sig.c4['low'])}  C:{fmt_price(sig.symbol, sig.c4['close'])}</code>\n"
            f"Candle Open Time: <code>{ts_utc}</code>"
        )
        log.info(
            f"[SIGNAL H1] {sig.symbol} | {sig.direction} ({sig.engulf_type}) | "
            f"Swept {fmt_price(sig.symbol, sig.swept_level)} -> {fmt_price(sig.symbol, sig.sweep_extreme)} | "
            f"Close {fmt_price(sig.symbol, sig.c4_close)}"
        )
        self.send_telegram(tg_text)
        plain = f"{action_word} | H1 3-Bar Sweep & Engulf | Close @ {fmt_price(sig.symbol, sig.c4_close)}"
        self.send_ntfy(f"{sym_lbl} H1 {sig.direction}", plain)

    def dispatch_signal(self, sig: ICTSetupSignal):
        sym_lbl = SYMBOL_SPEC.get(sig.symbol, {}).get("display", sig.symbol)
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

        log.info(f"[SIGNAL] {sig.symbol} | {sig.htf}->{sig.ltf} | {sig.direction} in {sig.pd_zone}")
        self.send_telegram(tg_text)


class ForexICTRadar:
    """24/7 Hybrid WebSocket + Yahoo Chart Scanner supporting H1 3-Bar Sweep & Engulf + ICT Modes."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.strategy = cfg.get("strategy", "H1_3BAR_SWEEP_ENGULF")
        self.symbols: List[str] = cfg["symbols"]
        self.tf_pairs: List[Tuple[str, str]] = cfg["tf_pairs"]
        self.alerts = AlertDispatcher(cfg)

        self.deriv_symbols: List[str] = [
            s for s in self.symbols if SYMBOL_SPEC.get(s, {}).get("provider") == "deriv"
        ]
        self.yahoo_symbols: List[str] = [
            s for s in self.symbols if SYMBOL_SPEC.get(s, {}).get("provider") == "yahoo"
        ]
        self.active_raw_tfs: Tuple[str, ...] = (
            ("H1",) if self.strategy == "H1_3BAR_SWEEP_ENGULF" else RAW_TIMEFRAMES
        )

        self.bars: Dict[str, Dict[str, List[dict]]] = {
            sym: {tf: [] for tf in self.active_raw_tfs} for sym in self.symbols
        }
        self.last_eval_epoch: Dict[Tuple[str, str], int] = {}
        self.last_alert_by_poi: Dict[str, float] = {}
        self.last_alert_summary: Optional[str] = None
        self.signals_sent: int = 0

        self.started_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        self.ws_connected = False
        self.current_ws_url: Optional[str] = None
        self.last_error: Optional[str] = None
        self.last_yahoo_error: Optional[str] = None
        self.last_refresh_utc: Optional[str] = None
        self._startup_ping_sent = False
        self._pending_req_meta: Dict[int, Tuple[str, str]] = {}
        self._req_id_counter = 100
        self._http_sess = requests.Session()

    def _next_req_id(self) -> int:
        self._req_id_counter += 1
        return self._req_id_counter

    def get_tf_bars(self, sym: str, tf: str, now_ts: Optional[float] = None) -> List[dict]:
        if tf in self.bars.get(sym, {}):
            return get_closed_bars(self.bars[sym][tf], tf, now_ts)
        if tf in ("W1", "MN") and "D1" in self.bars.get(sym, {}):
            agg = aggregate_daily_bars(self.bars[sym]["D1"], tf)
            return get_closed_bars(agg, tf, now_ts)
        return []

    def evaluate_symbol_ltf(self, sym: str, ltf: str, now_ts: Optional[float] = None) -> List[object]:
        """Evaluate newly closed bars for `sym` / `ltf` under the active strategy."""
        now_t = time.time() if now_ts is None else float(now_ts)
        closed = self.get_tf_bars(sym, ltf, now_t)
        min_bars = 4 if self.strategy == "H1_3BAR_SWEEP_ENGULF" else 6
        if len(closed) < min_bars:
            return []

        newest_closed_epoch = closed[-1]["epoch"]
        prev_epoch = self.last_eval_epoch.get((sym, ltf))
        if prev_epoch is not None and newest_closed_epoch <= prev_epoch:
            return []
        self.last_eval_epoch[(sym, ltf)] = newest_closed_epoch

        # Prevent historical boot flood before watermarks are primed
        if prev_epoch is None:
            return []

        if self.strategy == "H1_3BAR_SWEEP_ENGULF":
            if ltf != "H1":
                return []
            sig = detect_h1_3bar_sweep_engulf(
                symbol=sym,
                closed_bars=closed,
                timeframe="H1",
                require_full_range_engulf=self.cfg.get("require_full_range_engulf", False),
            )
            if sig is None:
                return []
            self.signals_sent += 1
            self.last_alert_summary = f"{sig.symbol} H1 {sig.direction} ({sig.engulf_type})"
            self.alerts.dispatch_sweep_engulf(sig)
            return [sig]

        # Legacy ICT Multi-Timeframe Strategy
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
                ltf_bars=closed,
                entry_lookback_ltf=self.cfg["entry_lookback_ltf"],
            )
            if sig is None:
                continue
            last_poi_ts = self.last_alert_by_poi.get(sig.poi_key, 0.0)
            if now_t - last_poi_ts < cooldown_sec:
                continue
            self.last_alert_by_poi[sig.poi_key] = now_t
            self.signals_sent += 1
            self.last_alert_summary = f"{sig.symbol} {sig.htf}->{sig.ltf} {sig.direction}"
            self.alerts.dispatch_signal(sig)
            fired.append(sig)
        return fired

    def prime_eval_watermarks(self, now_ts: Optional[float] = None):
        now_t = time.time() if now_ts is None else float(now_ts)
        target_tfs = ("H1",) if self.strategy == "H1_3BAR_SWEEP_ENGULF" else tuple({ltf for _, ltf in self.tf_pairs})
        for sym in self.symbols:
            for ltf in target_tfs:
                closed = self.get_tf_bars(sym, ltf, now_t)
                if closed:
                    self.last_eval_epoch[(sym, ltf)] = closed[-1]["epoch"]

    def _refresh_yahoo_sync(self, timeframes: Tuple[str, ...], evaluate_new: bool = True):
        """Synchronously refresh Yahoo Finance feeds (run inside executor so WS loop never blocks)."""
        for sym in self.yahoo_symbols:
            ticker = SYMBOL_SPEC[sym]["feed"]
            for tf in timeframes:
                try:
                    bars = fetch_yahoo_candles(ticker, tf, session=self._http_sess)
                    if bars:
                        self.bars[sym][tf] = bars
                        self.last_refresh_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
                        if evaluate_new:
                            self.evaluate_symbol_ltf(sym, tf)
                except Exception as e:
                    self.last_yahoo_error = f"{sym}: {e}"
                    log.warning(f"Yahoo fetch error ({sym} {tf}): {e}")
                time.sleep(0.15)

    def _status_snapshot(self) -> dict:
        loaded = {}
        ok_syms = 0
        for sym in self.symbols:
            counts = {tf: len(self.bars[sym][tf]) for tf in self.active_raw_tfs}
            loaded[sym] = counts
            if all(v > 0 for v in counts.values()):
                ok_syms += 1
        return {
            "status": "ok",
            "service": "forex-multi-market-radar",
            "strategy": self.strategy,
            "started_at": self.started_at,
            "ws_connected": self.ws_connected,
            "ws_url": self.current_ws_url,
            "symbols_total": len(self.symbols),
            "symbols_loaded_ok": ok_syms,
            "deriv_symbols_count": len(self.deriv_symbols),
            "yahoo_symbols_count": len(self.yahoo_symbols),
            "symbols": self.symbols,
            "timeframes": ["H1"] if self.strategy == "H1_3BAR_SWEEP_ENGULF" else [f"{h}->{l}" for h, l in self.tf_pairs],
            "signals_sent": self.signals_sent,
            "last_alert": self.last_alert_summary,
            "last_refresh_utc": self.last_refresh_utc,
            "telegram_ok_count": self.alerts.tg_ok_count,
            "telegram_fail_count": self.alerts.tg_fail_count,
            "last_telegram_status": self.alerts.last_tg_status,
            "last_telegram_error": self.alerts.last_tg_error,
            "last_error": self.last_error,
            "last_yahoo_error": self.last_yahoo_error,
            "bars_loaded": loaded,
        }

    async def _request_history(self, ws, sym: str, tf: str, subscribe: bool = False):
        req_id = self._next_req_id()
        deriv_sym = SYMBOL_SPEC[sym]["feed"]
        self._pending_req_meta[req_id] = (sym, tf)
        req = {
            "ticks_history": deriv_sym,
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

    def _send_startup_ping_once(self):
        if self._startup_ping_sent or (not os.environ.get("PORT")):
            return
        self._startup_ping_sent = True
        if self.strategy == "H1_3BAR_SWEEP_ENGULF":
            self.alerts.send_telegram(
                "📡 <b>H1 Sweep & Engulf Radar Online</b>\n"
                f"Markets: <code>{len(self.symbols)}</code> symbols (FX, Crypto &amp; Indices)\n"
                "Timeframe: <code>H1</code> (on closed candle)\n"
                "Rule: <b>3 Consecutive Bull/Bear H1 ➜ Sweep High/Low + Engulf</b>"
            )
        else:
            self.alerts.send_telegram(
                "📡 <b>ICT Forex/Gold/Indices Radar Online</b>\n"
                f"Markets: <code>{len(self.symbols)}</code> symbols\n"
                "Rules: <code>H1→M5 | H4→M15 | D1→H1 | W1→H4 | MN→D1</code>"
            )

    async def run(self, smoke_only: bool = False):
        loop = asyncio.get_running_loop()
        # Bootstrap Yahoo symbols once at start before/alongside Deriv WS
        if self.yahoo_symbols:
            log.info(f"Fetching initial Yahoo Chart candles for {len(self.yahoo_symbols)} symbols...")
            await loop.run_in_executor(None, self._refresh_yahoo_sync, self.active_raw_tfs, False)

        if not self.deriv_symbols:
            self.prime_eval_watermarks()
            if smoke_only:
                return

        backoff = 3
        url_idx = 0
        sub_tf = "H1" if self.strategy == "H1_3BAR_SWEEP_ENGULF" else "M5"
        enable_live_sub = (self.strategy != "H1_3BAR_SWEEP_ENGULF")

        while True:
            ws_url = DERIV_WS_URLS[url_idx % len(DERIV_WS_URLS)]
            url_idx += 1
            try:
                self.current_ws_url = ws_url
                log.info(f"Connecting to Deriv WS ({ws_url}) for {len(self.deriv_symbols)} symbols...")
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

                    expected_init = len(self.deriv_symbols) * len(self.active_raw_tfs)
                    got_init = set()
                    subscribed_live = set()
                    for sym in self.deriv_symbols:
                        for tf in self.active_raw_tfs:
                            await self._request_history(ws, sym, tf, subscribe=False)
                            await asyncio.sleep(0.03)

                    last_poll_slot: Dict[str, int] = {
                        tf: int(time.time()) // GRANULARITY_MAP[tf]
                        for tf in self.active_raw_tfs
                    }
                    # Second follow-up check 45s into the new hour so Yahoo/Deriv settled closes are never missed
                    recheck_done_slot: Dict[str, int] = dict(last_poll_slot)
                    last_sub_retry_ts = 0.0

                    async def _periodic_tasks():
                        nonlocal last_sub_retry_ts
                        while True:
                            await asyncio.sleep(15)
                            try:
                                await ws.send(json.dumps({"ping": 1}))
                                now_sec = int(time.time())

                                if enable_live_sub and (not smoke_only) and (now_sec - last_sub_retry_ts >= 600):
                                    last_sub_retry_ts = now_sec
                                    for s in self.deriv_symbols:
                                        if s not in subscribed_live:
                                            # Only subscribe markets active within last 2h (avoids weekend 1008 disconnects)
                                            bars_s = self.bars[s].get(sub_tf, [])
                                            if bars_s and (now_sec - bars_s[-1]["epoch"]) <= 7200:
                                                await self._request_history(ws, s, sub_tf, subscribe=True)
                                                await asyncio.sleep(0.04)

                                for tf in self.active_raw_tfs:
                                    gran = GRANULARITY_MAP[tf]
                                    slot = now_sec // gran
                                    elapsed_in_bar = now_sec % gran
                                    should_poll = (slot > last_poll_slot[tf] and elapsed_in_bar >= 8)
                                    should_recheck = (
                                        slot == last_poll_slot[tf]
                                        and slot > recheck_done_slot[tf]
                                        and elapsed_in_bar >= 45
                                    )
                                    if should_poll:
                                        last_poll_slot[tf] = slot
                                    elif should_recheck:
                                        recheck_done_slot[tf] = slot
                                    else:
                                        continue

                                    for s in self.deriv_symbols:
                                        if tf == sub_tf and (s in subscribed_live) and not should_recheck:
                                            continue
                                        await self._request_history(ws, s, tf, subscribe=False)
                                        await asyncio.sleep(0.03)

                                    if self.yahoo_symbols:
                                        await loop.run_in_executor(
                                            None, self._refresh_yahoo_sync, (tf,), True
                                        )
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
                                    feed_e = echo.get("ticks_history")
                                    gran_e = echo.get("granularity")
                                    sym_e = DERIV_FEED_TO_SYM.get(str(feed_e))
                                    tf_e = next((k for k, v in GRANULARITY_MAP.items() if v == gran_e), None)
                                    if sym_e and tf_e:
                                        meta = (sym_e, tf_e)
                                if not meta:
                                    continue

                                sym, tf = meta
                                if tf == sub_tf and echo.get("subscribe"):
                                    subscribed_live.add(sym)
                                candles = sanitize_bars(
                                    [
                                        {
                                            "epoch": c["epoch"],
                                            "open": c["open"],
                                            "high": c["high"],
                                            "low": c["low"],
                                            "close": c["close"],
                                        }
                                        for c in data.get("candles", [])
                                    ]
                                )
                                if sym in self.bars and tf in self.bars[sym] and candles:
                                    self.bars[sym][tf] = candles
                                    self.last_refresh_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
                                    if not primed:
                                        got_init.add((sym, tf))
                                        if len(got_init) >= expected_init:
                                            primed = True
                                            self.prime_eval_watermarks()
                                            log.info(
                                                f"[READY] {self.strategy} bootstrapped {len(self.symbols)} symbols "
                                                f"({len(self.deriv_symbols)} Deriv + {len(self.yahoo_symbols)} Yahoo)."
                                            )
                                            if smoke_only:
                                                return
                                            self._send_startup_ping_once()
                                            if enable_live_sub:
                                                now_sec = int(time.time())
                                                last_sub_retry_ts = now_sec
                                                for sub_sym in self.deriv_symbols:
                                                    bars_s = self.bars[sub_sym].get(sub_tf, [])
                                                    if bars_s and (now_sec - bars_s[-1]["epoch"]) <= 7200:
                                                        await self._request_history(ws, sub_sym, sub_tf, subscribe=True)
                                                        await asyncio.sleep(0.04)
                                    else:
                                        self.evaluate_symbol_ltf(sym, tf)

                            elif msg_type == "ohlc":
                                ohlc = data.get("ohlc", {})
                                feed_code = ohlc.get("symbol") or ohlc.get("underlying_symbol")
                                sym = DERIV_FEED_TO_SYM.get(str(feed_code))
                                if not sym or sym not in self.bars:
                                    continue
                                bar = {
                                    "epoch": int(ohlc["open_time"]),
                                    "open": float(ohlc["open"]),
                                    "high": float(ohlc["high"]),
                                    "low": float(ohlc["low"]),
                                    "close": float(ohlc["close"]),
                                }
                                tf_list = self.bars[sym][sub_tf]
                                if not tf_list:
                                    tf_list.append(bar)
                                elif bar["epoch"] == tf_list[-1]["epoch"]:
                                    tf_list[-1] = bar
                                elif bar["epoch"] > tf_list[-1]["epoch"]:
                                    tf_list.append(bar)
                                    if len(tf_list) > 500:
                                        del tf_list[:-500]
                                    if primed:
                                        self.evaluate_symbol_ltf(sym, sub_tf)
                    finally:
                        bg_task.cancel()

            except KeyboardInterrupt:
                log.info("Radar stopped by user.")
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
                self.wfile.write(b"OK - Forex Multi-Market Radar alive")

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
            "✅ <b>H1 Sweep & Engulf Radar Test</b>\n"
            f"Connected! Watching {len(cfg['symbols'])} markets (FX, Crypto &amp; Indices) on H1.\n"
            "Rule: 3 consecutive Bull/Bear candles ➜ Sweep High/Low + Engulf."
        )
        print("Telegram test:", "OK" if ok else f"FAILED ({dispatcher.last_tg_error})")
        sys.exit(0 if ok else 1)

    radar = ForexICTRadar(cfg)
    if "--smoke" in sys.argv:
        asyncio.run(radar.run(smoke_only=True))
        snap = radar._status_snapshot()
        log.info(
            f"[SMOKE PASSED] Strategy={snap['strategy']} | "
            f"Loaded {snap['symbols_loaded_ok']}/{snap['symbols_total']} symbols cleanly."
        )
        return

    start_health_server_if_cloud(radar)
    asyncio.run(radar.run(smoke_only=False))


if __name__ == "__main__":
    main()
