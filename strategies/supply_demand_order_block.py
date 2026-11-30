"""
HabbyFX Institutional Supply & Demand / Order Block Strategy (High-Speed Numpy Vectorized)
========================================================================================
Emulates HabbyFX's institutional order flow playbook:
1. Identification of Unmitigated Order Blocks (OB):
   - Bullish OB: The last bearish candle before a strong upward displacement
     that breaks structural swing highs (BOS) and leaves imbalance.
   - Bearish OB: The last bullish candle before a strong downward displacement
     that breaks structural swing lows (BOS) and leaves imbalance.
2. Freshness & Mitigation Status:
   - Order blocks are valid only while unmitigated (untapped).
3. High Risk-to-Reward (R:R >= 1:3.0):
   - Tight stop loss placed behind the Order Block extreme.
"""

from dataclasses import dataclass
from datetime import datetime
from enum import Enum, auto
from typing import Optional, List, Tuple, Dict
import pandas as pd
import numpy as np
import logging

logger = logging.getLogger(__name__)


class OrderBlockType(Enum):
    BULLISH = auto()
    BEARISH = auto()


class SDTradeAction(Enum):
    DO_NOTHING = auto()
    BUY_OB = auto()
    SELL_OB = auto()


@dataclass
class OrderBlock:
    ob_type: OrderBlockType
    high: float
    low: float
    open_price: float
    close_price: float
    time: datetime
    bar_index: int
    is_mitigated: bool = False
    is_invalidated: bool = False


@dataclass
class SDSignal:
    signal_type: SDTradeAction
    symbol: str
    entry_price: float
    stop_loss: float
    take_profit: float
    risk_reward: float
    ob_price: float
    reason: str
    timestamp: Optional[datetime] = None


class SupplyDemandOrderBlockStrategy:
    """
    HabbyFX Institutional Supply & Demand / Order Block Strategy.
    """

    def __init__(self, config: Optional[dict] = None):
        self.config = config or {}
        cfg = self.config.get('supply_demand', {})

        self.min_displacement_ratio = float(cfg.get('min_displacement_ratio', 1.6))
        self.min_risk_reward = float(cfg.get('min_risk_reward', 3.0))
        self.sl_buffer = float(cfg.get('sl_buffer', 0.70))
        self.max_sl_dist = float(cfg.get('max_sl_dist', 9.50))

    def compute_atr(self, df: pd.DataFrame, period: int = 14) -> pd.Series:
        tr1 = df['high'] - df['low']
        tr2 = (df['high'] - df['close'].shift(1)).abs()
        tr3 = (df['low'] - df['close'].shift(1)).abs()
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        return tr.rolling(window=period).mean()

    def analyze_market(self, df: pd.DataFrame) -> List[SDSignal]:
        data = df.copy()
        data.columns = [c.lower() for c in data.columns]

        if 'time' in data.columns:
            data['datetime'] = pd.to_datetime(data['time'])
        elif 'date' in data.columns:
            data['datetime'] = pd.to_datetime(data['date'])
        elif isinstance(data.index, pd.DatetimeIndex):
            data['datetime'] = data.index

        data = data.sort_values('datetime').reset_index(drop=True)
        if len(data) < 50:
            return []

        data['atr'] = self.compute_atr(data, 14)
        opens = data['open'].to_numpy(dtype=float)
        highs = data['high'].to_numpy(dtype=float)
        lows = data['low'].to_numpy(dtype=float)
        closes = data['close'].to_numpy(dtype=float)
        atrs = data['atr'].fillna(1.5).to_numpy(dtype=float)
        dts = data['datetime'].tolist()

        signals: List[SDSignal] = []
        active_obs: List[OrderBlock] = []

        for i in range(15, len(data)):
            c_open = opens[i]
            c_high = highs[i]
            c_low = lows[i]
            c_close = closes[i]
            c_dt = dts[i]
            atr = atrs[i]

            prev_open = opens[i - 1]
            prev_high = highs[i - 1]
            prev_low = lows[i - 1]
            prev_close = closes[i - 1]

            curr_body = abs(c_close - c_open)

            # Bullish OB Formation
            if (prev_close < prev_open) and (c_close > c_open) and (curr_body >= atr * self.min_displacement_ratio):
                recent_high = np.max(highs[max(0, i - 6) : i - 1])
                if c_close > recent_high:
                    ob = OrderBlock(
                        ob_type=OrderBlockType.BULLISH,
                        high=prev_high,
                        low=prev_low,
                        open_price=prev_open,
                        close_price=prev_close,
                        time=dts[i - 1],
                        bar_index=i - 1
                    )
                    active_obs.append(ob)
                    if len(active_obs) > 15:
                        active_obs.pop(0)

            # Bearish OB Formation
            elif (prev_close > prev_open) and (c_close < c_open) and (curr_body >= atr * self.min_displacement_ratio):
                recent_low = np.min(lows[max(0, i - 6) : i - 1])
                if c_close < recent_low:
                    ob = OrderBlock(
                        ob_type=OrderBlockType.BEARISH,
                        high=prev_high,
                        low=prev_low,
                        open_price=prev_open,
                        close_price=prev_close,
                        time=dts[i - 1],
                        bar_index=i - 1
                    )
                    active_obs.append(ob)
                    if len(active_obs) > 15:
                        active_obs.pop(0)

            # Check for Mitigation
            for ob in active_obs:
                if ob.is_mitigated or ob.is_invalidated or i <= ob.bar_index + 2:
                    continue

                if ob.ob_type == OrderBlockType.BULLISH:
                    if c_close < ob.low:
                        ob.is_invalidated = True
                        continue

                    if c_low <= ob.high and c_close >= ob.low:
                        entry = c_close
                        stop_loss = round(ob.low - self.sl_buffer, 2)
                        sl_dist = entry - stop_loss

                        if 0 < sl_dist <= self.max_sl_dist:
                            tp = round(entry + (sl_dist * self.min_risk_reward), 2)
                            sig = SDSignal(
                                signal_type=SDTradeAction.BUY_OB,
                                symbol="XAUUSD",
                                entry_price=round(entry, 2),
                                stop_loss=stop_loss,
                                take_profit=tp,
                                risk_reward=self.min_risk_reward,
                                ob_price=round(ob.high, 2),
                                reason=f"[HabbyFX] Bullish Order Block Mitigation (${ob.high:.2f})",
                                timestamp=c_dt
                            )
                            signals.append(sig)
                            ob.is_mitigated = True

                elif ob.ob_type == OrderBlockType.BEARISH:
                    if c_close > ob.high:
                        ob.is_invalidated = True
                        continue

                    if c_high >= ob.low and c_close <= ob.high:
                        entry = c_close
                        stop_loss = round(ob.high + self.sl_buffer, 2)
                        sl_dist = stop_loss - entry

                        if 0 < sl_dist <= self.max_sl_dist:
                            tp = round(entry - (sl_dist * self.min_risk_reward), 2)
                            sig = SDSignal(
                                signal_type=SDTradeAction.SELL_OB,
                                symbol="XAUUSD",
                                entry_price=round(entry, 2),
                                stop_loss=stop_loss,
                                take_profit=tp,
                                risk_reward=self.min_risk_reward,
                                ob_price=round(ob.low, 2),
                                reason=f"[HabbyFX] Bearish Order Block Mitigation (${ob.low:.2f})",
                                timestamp=c_dt
                            )
                            signals.append(sig)
                            ob.is_mitigated = True

        return signals

    def evaluate_live(self, df: pd.DataFrame) -> Optional[SDSignal]:
        signals = self.analyze_market(df)
        if not signals:
            return None

        latest_signal = signals[-1]
        latest_time = pd.to_datetime(df['time'].iloc[-1] if 'time' in df.columns else df.index[-1])

        if latest_signal.timestamp and abs((latest_time - latest_signal.timestamp).total_seconds()) <= 600:
            return latest_signal

        return None
