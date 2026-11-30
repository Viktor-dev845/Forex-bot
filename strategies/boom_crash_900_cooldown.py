"""
Boom 900 & Crash 900 Bollinger-Band Cooldown Anti-Spike Engine (M5 & M1 Ready)
==============================================================================
Dedicated, isolated engine running alongside the 7-Pair Forex Portfolio on Deriv Demo.

M5 Mode (User's Active Crash 900 M5 Specification):
  1. Watches M5 (5-minute) candles on "Crash 900 Index" with exact MT5 Bollinger Bands
     (Period=18, Deviation=2.0, population std ddof=0 — matching user's phone chart).
  2. Any red M5 candle (close < open) OR hidden crash wick >= min_spike_pts counts as a crash
     and immediately resets the waiting timer.
  3. INSIDE BOLLINGER BANDS (crash stayed between Lower & Upper BB):
     - Wait 20 minutes = 4 consecutive clean green M5 candles (in_bb_wait_bars=4)
     - Enter BUY on the 5th M5 candle (minute 20 -> 25, "on the 25th min") for 1 M5 candle (5 mins).
     - Any crash during those 20 minutes automatically resets the count to 0!
  4. CROSSED LOWER BOLLINGER BAND (low < Lower BB on Crash 900; high > Upper BB on Boom 900):
     - Wait for 2 consecutive clean green M5 candles (out_bb_wait_bars=2 = 10 mins)
     - Enter BUY on the 3rd M5 candle for 1 M5 candle (5 mins).
     - Any crash during those 2 candles automatically resets the count to 0!
  5. Isolated daily profit target (+$5.00) and daily loss limit (-$6.00) that NEVER halt
     the 7-Pair / 12-Engine Forex Portfolio.

M1 Mode (Legacy fallback if config timeframe="M1"):
  - Preserves 5m In-BB / 15m Sticky Cluster Lock / 4-candle hold cleanly.
"""

from dataclasses import dataclass
from datetime import datetime
from enum import Enum, auto
from typing import Dict, Optional
import logging
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class BC900SignalType(Enum):
    DO_NOTHING = auto()
    BUY = auto()
    SELL = auto()


@dataclass
class BC900TradeSignal:
    signal_type: BC900SignalType
    symbol: str
    entry_price: float
    stop_loss: float
    take_profit: float
    hold_candles: int
    hold_minutes: int
    wait_type: str  # e.g. "M5_InBB20m", "M5_LoBB2g", "InBB_5m", "Cluster_15m"
    reason: str
    bar_timestamp: Optional[str] = None


class BoomCrash900CooldownStrategy:
    """
    Implements the M5 (and legacy M1) BB-Cooldown anti-spike strategy
    exclusively for Crash 900 Index / Boom 900 Index.
    """

    SUPPORTED_SYMBOLS = {"BOOM 900 INDEX", "CRASH 900 INDEX"}

    def __init__(self, config: Optional[dict] = None, custom_logger=None):
        self.config = config or {}
        self.log = custom_logger or logger
        bc_cfg = self.config.get("boom_crash_900", {})

        self.enabled = bool(bc_cfg.get("enabled", False))
        self.timeframe = str(bc_cfg.get("timeframe", "M5")).strip().upper()
        self.bar_minutes = 5 if self.timeframe == "M5" else 1
        self.symbols = list(bc_cfg.get("symbols", ["Crash 900 Index"]))
        self.lot_size = float(bc_cfg.get("lot_size", 1.0))
        self.bb_period = int(bc_cfg.get("bb_period", 18 if self.timeframe == "M5" else 20))
        self.bb_std = float(bc_cfg.get("bb_std", 2.0))
        self.min_spike_pts = float(bc_cfg.get("min_spike_pts", 1.5))

        # M5 defaults: 4 clean M5 bars (20m) Inside-BB -> fire on 5th bar (25th min); 2 green M5 bars after Lower-BB cross
        if self.timeframe == "M5":
            self.in_bb_wait_bars = int(bc_cfg.get("in_bb_wait_bars", 4))
            self.out_bb_wait_bars = int(bc_cfg.get("out_bb_wait_bars", 2))
            self.hold_candles = int(bc_cfg.get("hold_candles", 1))
        else:
            self.in_bb_wait_bars = int(bc_cfg.get("in_bb_wait_minutes", 5))
            self.out_bb_wait_bars = int(bc_cfg.get("out_bb_wait_minutes", 15))
            self.hold_candles = int(bc_cfg.get("hold_candles", 4))

        self.hold_minutes = self.hold_candles * self.bar_minutes
        self.cluster_window_minutes = int(bc_cfg.get("cluster_window_minutes", 20))
        self.boom_sl_pts = float(bc_cfg.get("boom_sl_pts", 8.0))
        self.crash_sl_pts = float(bc_cfg.get("crash_sl_pts", 12.0))
        self.daily_profit_target = float(bc_cfg.get("daily_profit_target", 5.0))
        self.daily_loss_limit = float(bc_cfg.get("daily_loss_limit", 6.0))

        self._traded_spike_ts: Dict[str, str] = {}
        self.daily_pnl: float = 0.0
        self._pnl_date = datetime.now().date()

    def _roll_day_if_needed(self):
        today = datetime.now().date()
        if today != self._pnl_date:
            self._pnl_date = today
            self.daily_pnl = 0.0

    def record_pnl(self, pnl: float):
        self._roll_day_if_needed()
        self.daily_pnl += float(pnl)

    def is_daily_halted(self) -> Optional[str]:
        self._roll_day_if_needed()
        if self.daily_profit_target > 0 and self.daily_pnl >= self.daily_profit_target:
            return f"BC900 Daily Profit Target Reached (${self.daily_pnl:+.2f} >= +${self.daily_profit_target:.2f})"
        if self.daily_loss_limit > 0 and self.daily_pnl <= -self.daily_loss_limit:
            return f"BC900 Daily Loss Limit Hit (${self.daily_pnl:+.2f} <= -${self.daily_loss_limit:.2f})"
        return None

    @staticmethod
    def _normalize_df(df: Optional[pd.DataFrame]) -> Optional[pd.DataFrame]:
        if df is None or df.empty:
            return None
        out = df.copy()
        col_map = {}
        for c in out.columns:
            cl = str(c).lower()
            if cl in ("open", "high", "low", "close", "volume", "tick_volume", "time"):
                col_map[c] = cl.capitalize()
        if col_map:
            out.rename(columns=col_map, inplace=True)
        for req in ("Open", "High", "Low", "Close"):
            if req not in out.columns:
                return None
        return out

    @staticmethod
    def _bar_ts(df: pd.DataFrame, idx: int) -> str:
        if "Time" in df.columns:
            return str(df["Time"].iloc[idx])
        return str(df.index[idx])

    def _no_trade(self, symbol: str, price: float, reason: str) -> BC900TradeSignal:
        return BC900TradeSignal(
            signal_type=BC900SignalType.DO_NOTHING,
            symbol=symbol,
            entry_price=price,
            stop_loss=0.0,
            take_profit=0.0,
            hold_candles=self.hold_candles,
            hold_minutes=self.hold_minutes,
            wait_type="WAIT",
            reason=reason,
        )

    def analyze(
        self,
        symbol: str,
        df_m1: Optional[pd.DataFrame] = None,
        current_price: Optional[float] = None,
        spread: float = 0.0,
        df_m5: Optional[pd.DataFrame] = None,
    ) -> BC900TradeSignal:
        sym_up = symbol.upper()
        if sym_up not in self.SUPPORTED_SYMBOLS:
            return self._no_trade(symbol, float(current_price or 0.0), f"{symbol} not in Boom/Crash 900 engine")

        halt_reason = self.is_daily_halted()
        if halt_reason:
            return self._no_trade(symbol, float(current_price or 0.0), halt_reason)

        raw_df = df_m5 if self.timeframe == "M5" else df_m1
        df = self._normalize_df(raw_df)
        min_bars = max(self.bb_period + max(self.in_bb_wait_bars, self.out_bb_wait_bars) + 5, 35)
        if df is None or len(df) < min_bars:
            n_have = 0 if df is None else len(df)
            return self._no_trade(symbol, float(current_price or 0.0), f"Warming up {self.timeframe} data ({n_have}/{min_bars})")

        price = float(current_price or df["Close"].iloc[-1])
        is_boom = "BOOM" in sym_up

        # Closed bars only: indices [0 .. n-2] (index n-1 is currently forming bar)
        closed = df.iloc[:-1]
        c = closed["Close"]
        o = closed["Open"]
        h = closed["High"]
        l = closed["Low"]

        ma = c.rolling(self.bb_period).mean()
        sd = c.rolling(self.bb_period).std(ddof=0)  # Exact MT5 Bollinger population std
        up_bb = ma + self.bb_std * sd
        lo_bb = ma - self.bb_std * sd

        bodies = (c - o).values
        highs = h.values
        lows = l.values
        up_vals = up_bb.values
        lo_vals = lo_bb.values
        n_cl = len(closed)

        # Normal Crash 900 candles drift UP (green); normal Boom 900 candles drift DOWN (red).
        # Any opposite-color candle OR hidden counter-drift wick >= min_spike_pts proves a spike/crash occurred.
        def _is_spike_bar(k: int) -> bool:
            b = float(bodies[k])
            rng = float(highs[k] - lows[k])
            hidden_wick = rng - abs(b)
            if is_boom:
                return (b > 0.0) or (hidden_wick >= self.min_spike_pts)
            return (b < 0.0) or (hidden_wick >= self.min_spike_pts)

        last_spike_idx = None
        for idx in range(n_cl - 1, self.bb_period - 1, -1):
            if _is_spike_bar(idx):
                last_spike_idx = idx
                break

        if last_spike_idx is None:
            return self._no_trade(symbol, price, f"Waiting for a fresh {self.timeframe} spike to start BB timer")

        spike_ts = self._bar_ts(closed, last_spike_idx)
        if self._traded_spike_ts.get(sym_up) == spike_ts:
            return self._no_trade(symbol, price, f"Already traded post-spike cycle ({spike_ts}); awaiting next {self.timeframe} spike")

        def _bar_crossed_extreme_bb(k: int) -> bool:
            if is_boom:
                return bool((not np.isnan(up_vals[k])) and highs[k] > up_vals[k])
            return bool((not np.isnan(lo_vals[k])) and lows[k] < lo_vals[k])

        def _bar_crossed_any_bb(k: int) -> bool:
            return bool(
                (not np.isnan(up_vals[k]) and highs[k] > up_vals[k])
                or (not np.isnan(lo_vals[k]) and lows[k] < lo_vals[k])
            )

        clean_bars_since = (n_cl - 1) - last_spike_idx
        digits = 3

        if self.timeframe == "M5":
            # User's exact M5 rules:
            # - Crossed Lower BB (Crash 900) / Upper BB (Boom 900) -> wait 2 consecutive clean green M5 candles -> enter for 1 M5 candle
            # - Inside BB (between Lower & Upper BB) -> wait 4 clean M5 candles (20 mins) -> fire on 5th M5 candle (25th min) for 1 M5 candle
            crossed_target_bb = _bar_crossed_extreme_bb(last_spike_idx)
            if crossed_target_bb:
                req_bars = self.out_bb_wait_bars  # 2 clean green M5 bars (10m)
                wait_tag = f"M5_LoBB{req_bars}g" if not is_boom else f"M5_UpBB{req_bars}r"
                bb_state = "CROSSED LOWER BB" if not is_boom else "CROSSED UPPER BB"
            else:
                req_bars = self.in_bb_wait_bars  # 4 clean green M5 bars (20m) -> enter on 25th min
                wait_tag = f"M5_InBB{req_bars * 5}m"
                bb_state = "INSIDE BB"

            if clean_bars_since < req_bars:
                return self._no_trade(
                    symbol, price,
                    f"M5 Spike {bb_state} ({abs(bodies[last_spike_idx]):.1f}pts) -> Waiting {clean_bars_since}/{req_bars} clean M5 bars ({clean_bars_since*5}/{req_bars*5}m)"
                )

            if clean_bars_since > req_bars:
                self._traded_spike_ts[sym_up] = spike_ts
                return self._no_trade(
                    symbol, price,
                    f"Stale M5 spike ({clean_bars_since*5}m old > {req_bars*5}m entry bar); waiting for next fresh spike"
                )
        else:
            # Legacy M1 Sticky 15m Cluster Lock mode
            crossed_bb = _bar_crossed_any_bb(last_spike_idx)
            win_start = max(self.bb_period, last_spike_idx - self.cluster_window_minutes)
            recent_spike_indices = [k for k in range(win_start, last_spike_idx + 1) if _is_spike_bar(k)]
            is_cluster = len(recent_spike_indices) >= 2
            any_recent_cross = any(_bar_crossed_any_bb(k) for k in recent_spike_indices)
            force_long = crossed_bb or any_recent_cross or is_cluster

            req_bars = self.out_bb_wait_bars if force_long else self.in_bb_wait_bars
            if crossed_bb:
                wait_tag = f"OutBB_{req_bars}m"
                bb_state = "CROSSED BB"
            elif is_cluster or any_recent_cross:
                wait_tag = f"Cluster_{req_bars}m"
                bb_state = f"CLUSTER ({len(recent_spike_indices)} spikes/{self.cluster_window_minutes}m)"
            else:
                wait_tag = f"InBB_{req_bars}m"
                bb_state = "INSIDE BB"

            if clean_bars_since < req_bars:
                return self._no_trade(
                    symbol, price,
                    f"Spike {bb_state} ({abs(bodies[last_spike_idx]):.1f}pts) -> Cooldown {clean_bars_since}/{req_bars} clean min"
                )

            if clean_bars_since > req_bars + 1:
                self._traded_spike_ts[sym_up] = spike_ts
                return self._no_trade(
                    symbol, price,
                    f"Stale spike ({clean_bars_since}m old > {req_bars}m window); waiting for next fresh spike"
                )

        # Trigger entry! Mark spike cycle traded so it fires at most once
        self._traded_spike_ts[sym_up] = spike_ts
        if is_boom:
            sl_p = round(price + self.boom_sl_pts, digits)
            tp_p = round(price - max(5.0, self.hold_minutes * 1.1 + spread), digits)
            return BC900TradeSignal(
                signal_type=BC900SignalType.SELL,
                symbol=symbol,
                entry_price=round(price, digits),
                stop_loss=sl_p,
                take_profit=tp_p,
                hold_candles=self.hold_candles,
                hold_minutes=self.hold_minutes,
                wait_type=wait_tag,
                reason=(
                    f"Boom 900 SELL [{wait_tag}]: {clean_bars_since} clean {self.timeframe} bars ({clean_bars_since*self.bar_minutes}m) "
                    f"after {bb_state} +{abs(bodies[last_spike_idx]):.1f}pt spike | Hold {self.hold_candles} {self.timeframe} ({self.hold_minutes}m) | DailyPnL=${self.daily_pnl:+.2f}"
                ),
                bar_timestamp=spike_ts,
            )
        else:
            sl_p = round(price - self.crash_sl_pts, digits)
            tp_p = round(price + max(8.0, self.hold_minutes * 1.5 + spread), digits)
            return BC900TradeSignal(
                signal_type=BC900SignalType.BUY,
                symbol=symbol,
                entry_price=round(price, digits),
                stop_loss=sl_p,
                take_profit=tp_p,
                hold_candles=self.hold_candles,
                hold_minutes=self.hold_minutes,
                wait_type=wait_tag,
                reason=(
                    f"Crash 900 BUY [{wait_tag}]: {clean_bars_since} clean {self.timeframe} bars ({clean_bars_since*self.bar_minutes}m) "
                    f"after {bb_state} -{abs(bodies[last_spike_idx]):.1f}pt crash | Hold {self.hold_candles} {self.timeframe} ({self.hold_minutes}m) | DailyPnL=${self.daily_pnl:+.2f}"
                ),
                bar_timestamp=spike_ts,
            )
