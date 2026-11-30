"""
Jeff Benson's Key Level Break & Retest Strategy (High-Performance Single-Pass)
=============================================================================
Emulates Jeff Benson's pure price action trading playbook:
1. Dynamic Support & Resistance (Key Level) Clustering:
   - Scans structural pivots and clusters significant reaction points into Key Zones.
2. Decisive Breakout:
   - Candle body closes completely outside the Key Level zone with momentum.
3. The Retest (Role Reversal):
   - Price pulls back into the broken level:
     * Broken Resistance becomes New Support (Bullish Retest).
     * Broken Support becomes New Resistance (Bearish Retest).
4. Wick Rejection Confirmation (Jeff Benson Signature):
   - Waits for a pin bar / hammer or engulfing candle confirming rejection at the zone.
5. Asymmetric Risk-to-Reward:
   - Minimum 1:2.8 to 1:3.0 Risk-to-Reward.
"""

from dataclasses import dataclass
from datetime import datetime
from enum import Enum, auto
from typing import Optional, List, Tuple, Dict
import pandas as pd
import numpy as np
import logging

logger = logging.getLogger(__name__)


class BreakRetestSignalType(Enum):
    DO_NOTHING = auto()
    BUY_RETEST = auto()   # Broken Resistance -> Retested as Support -> Long
    SELL_RETEST = auto()  # Broken Support -> Retested as Resistance -> Short


@dataclass
class KeyZone:
    price: float
    high_bound: float
    low_bound: float
    touch_count: int
    is_broken: bool = False
    break_direction: Optional[str] = None  # "BULLISH" or "BEARISH"
    break_idx: Optional[int] = None


@dataclass
class BreakRetestSignal:
    signal_type: BreakRetestSignalType
    symbol: str
    entry_price: float
    stop_loss: float
    take_profit: float
    risk_reward: float
    key_level: float
    reason: str
    timestamp: Optional[datetime] = None


class KeyLevelBreakRetestStrategy:
    """
    Jeff Benson's Pure Price Action Break & Retest Strategy.
    """

    def __init__(self, config: Optional[dict] = None):
        self.config = config or {}
        cfg = self.config.get('break_retest', {})

        self.min_touches = int(cfg.get('min_touches', 2))
        self.zone_tolerance = float(cfg.get('zone_tolerance', 1.50))
        self.retest_window_bars = int(cfg.get('retest_window_bars', 30))
        self.min_risk_reward = float(cfg.get('min_risk_reward', 2.8))
        self.sl_buffer = float(cfg.get('sl_buffer', 0.80))
        self.max_sl_dist = float(cfg.get('max_sl_dist', 8.50))

    def find_pivots(self, df: pd.DataFrame, window: int = 5) -> Tuple[List[float], List[float]]:
        highs = []
        lows = []

        for i in range(window, len(df) - window):
            curr_high = df['high'].iloc[i]
            curr_low = df['low'].iloc[i]

            if curr_high == max(df['high'].iloc[i - window : i + window + 1]):
                highs.append(float(curr_high))
            if curr_low == min(df['low'].iloc[i - window : i + window + 1]):
                lows.append(float(curr_low))

        return highs, lows

    def cluster_key_levels(self, pivots: List[float]) -> List[KeyZone]:
        if not pivots:
            return []

        sorted_pivots = sorted(pivots)
        clusters = []
        current_cluster = [sorted_pivots[0]]

        for p in sorted_pivots[1:]:
            if p - current_cluster[-1] <= self.zone_tolerance:
                current_cluster.append(p)
            else:
                clusters.append(current_cluster)
                current_cluster = [p]
        clusters.append(current_cluster)

        key_zones = []
        for c in clusters:
            if len(c) >= self.min_touches:
                mean_price = float(np.mean(c))
                kz = KeyZone(
                    price=round(mean_price, 2),
                    high_bound=round(max(c) + 0.30, 2),
                    low_bound=round(min(c) - 0.30, 2),
                    touch_count=len(c)
                )
                key_zones.append(kz)

        return key_zones

    def detect_rejection_candle(self, row: pd.Series, direction: str) -> bool:
        o = row['open']
        h = row['high']
        l = row['low']
        c = row['close']
        total_range = h - l

        if total_range <= 0.20:
            return False

        body = abs(c - o)
        upper_wick = h - max(o, c)
        lower_wick = min(o, c) - l

        if direction == "BULLISH":
            is_pinbar = (lower_wick >= total_range * 0.45) and (c >= (l + total_range * 0.40))
            is_bullish_engulfing = (c > o) and (body >= total_range * 0.55)
            return is_pinbar or is_bullish_engulfing

        elif direction == "BEARISH":
            is_pinbar = (upper_wick >= total_range * 0.45) and (c <= (h - total_range * 0.40))
            is_bearish_engulfing = (c < o) and (body >= total_range * 0.55)
            return is_pinbar or is_bearish_engulfing

        return False

    def analyze_market(self, df: pd.DataFrame) -> List[BreakRetestSignal]:
        data = df.copy()
        data.columns = [c.lower() for c in data.columns]

        if 'time' in data.columns:
            data['datetime'] = pd.to_datetime(data['time'])
        elif 'date' in data.columns:
            data['datetime'] = pd.to_datetime(data['date'])
        elif isinstance(data.index, pd.DatetimeIndex):
            data['datetime'] = data.index

        data = data.sort_values('datetime').reset_index(drop=True)

        if len(data) < 100:
            return []

        # Find key levels on the first 800 bars
        sample_bars = data.iloc[:800] if len(data) > 800 else data
        p_highs, p_lows = self.find_pivots(sample_bars, window=6)
        key_zones = self.cluster_key_levels(p_highs + p_lows)

        if not key_zones:
            return []

        signals: List[BreakRetestSignal] = []

        # Single-pass loop over candles for ultra-fast execution
        for i in range(50, len(data)):
            row = data.iloc[i]
            c_open = row['open']
            c_high = row['high']
            c_low = row['low']
            c_close = row['close']
            c_dt = row['datetime']

            # Only check key zones within $12 of current price
            nearby_zones = [kz for kz in key_zones if abs(kz.price - c_close) <= 12.0]

            for kz in nearby_zones:
                # 1. Check Breakout
                if not kz.is_broken:
                    if c_close > kz.high_bound and c_open < kz.high_bound:
                        kz.is_broken = True
                        kz.break_direction = "BULLISH"
                        kz.break_idx = i
                    elif c_close < kz.low_bound and c_open > kz.low_bound:
                        kz.is_broken = True
                        kz.break_direction = "BEARISH"
                        kz.break_idx = i

                # 2. Check Retest
                elif kz.is_broken and kz.break_idx is not None:
                    bars_since = i - kz.break_idx
                    if bars_since > self.retest_window_bars:
                        kz.is_broken = False
                        kz.break_direction = None
                        kz.break_idx = None
                        continue

                    if kz.break_direction == "BULLISH":
                        if c_low <= kz.high_bound and c_close >= kz.low_bound:
                            if self.detect_rejection_candle(row, "BULLISH"):
                                entry = float(c_close)
                                stop_loss = round(min(c_low, kz.low_bound) - self.sl_buffer, 2)
                                sl_dist = entry - stop_loss

                                if 0 < sl_dist <= self.max_sl_dist:
                                    tp = round(entry + (sl_dist * self.min_risk_reward), 2)
                                    sig = BreakRetestSignal(
                                        signal_type=BreakRetestSignalType.BUY_RETEST,
                                        symbol="XAUUSD",
                                        entry_price=entry,
                                        stop_loss=stop_loss,
                                        take_profit=tp,
                                        risk_reward=self.min_risk_reward,
                                        key_level=kz.price,
                                        reason=f"[Jeff Benson] Bullish Break & Retest of Key Level ${kz.price:.2f} + Rejection Pin",
                                        timestamp=c_dt
                                    )
                                    signals.append(sig)
                                    kz.is_broken = False

                    elif kz.break_direction == "BEARISH":
                        if c_high >= kz.low_bound and c_close <= kz.high_bound:
                            if self.detect_rejection_candle(row, "BEARISH"):
                                entry = float(c_close)
                                stop_loss = round(max(c_high, kz.high_bound) + self.sl_buffer, 2)
                                sl_dist = stop_loss - entry

                                if 0 < sl_dist <= self.max_sl_dist:
                                    tp = round(entry - (sl_dist * self.min_risk_reward), 2)
                                    sig = BreakRetestSignal(
                                        signal_type=BreakRetestSignalType.SELL_RETEST,
                                        symbol="XAUUSD",
                                        entry_price=entry,
                                        stop_loss=stop_loss,
                                        take_profit=tp,
                                        risk_reward=self.min_risk_reward,
                                        key_level=kz.price,
                                        reason=f"[Jeff Benson] Bearish Break & Retest of Key Level ${kz.price:.2f} + Rejection Pin",
                                        timestamp=c_dt
                                    )
                                    signals.append(sig)
                                    kz.is_broken = False

        signals.sort(key=lambda x: x.timestamp if x.timestamp else datetime.min)
        return signals

    def evaluate_live(self, df: pd.DataFrame) -> Optional[BreakRetestSignal]:
        signals = self.analyze_market(df)
        if not signals:
            return None

        latest_signal = signals[-1]
        latest_time = pd.to_datetime(df['time'].iloc[-1] if 'time' in df.columns else df.index[-1])

        if latest_signal.timestamp and abs((latest_time - latest_signal.timestamp).total_seconds()) <= 600:
            return latest_signal

        return None
