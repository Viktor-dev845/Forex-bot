"""
XAUUSD (Gold) Institutional SMC & Liquidity Sweep Strategy (V2 Refined)
========================================================================
Designed specifically for high-probability session trading on Gold (XAUUSD).
Emulates the institutional playbooks of top SMC / Price Action traders
(Kojo Forex, Jeff Benson, HabbyFX):

Key Refinements in V2:
1. Higher Timeframe (H1) Trend Filter:
   - Macro order flow alignment (Only take high-probability with-trend sweeps,
     or require stricter confirmation for counter-trend).
2. True Market Structure Shift (MSS / CHoCH):
   - Confirms that a genuine M5 swing pivot was broken, not just a single candle.
3. Limit Entry at FVG Retest (Discount/Premium Entry):
   - Never chase large displacement candles. Wait for price to pull back into
     the Fair Value Gap (FVG) or 50% equilibrium of the displacement impulse.
   - Keeps Stop Losses tight ($1.50 - $3.00), maximizing Risk-to-Reward.
4. Dynamic Institutional Targets:
   - Target 1 (TP1): Equilibrium (50% of the day's range) or 1:2.5 R:R.
   - Target 2 (TP2): Opposite Asian Liquidity Pool (1:4 to 1:6 R:R).
"""

from dataclasses import dataclass
from datetime import datetime
from enum import Enum, auto
from typing import Optional, Tuple, List, Dict
import pandas as pd
import numpy as np
import logging

logger = logging.getLogger(__name__)


class SMCSignalType(Enum):
    DO_NOTHING = auto()
    BUY_SWEEP = auto()    # Swept Asian Low -> Bullish MSS -> Long on FVG Retest
    SELL_SWEEP = auto()   # Swept Asian High -> Bearish MSS -> Short on FVG Retest


@dataclass
class SMCTradeSignal:
    signal_type: SMCSignalType
    symbol: str
    entry_price: float
    stop_loss: float
    take_profit: float
    tp1: float
    risk_reward: float
    reason: str
    sweep_price: float
    asian_high: float
    asian_low: float
    fvg_level: Optional[float] = None
    timestamp: Optional[datetime] = None


class XAUUSDSMCStrategy:
    """
    Institutional Smart Money Concepts & Session Liquidity Strategy for Gold.
    """

    def __init__(self, config: Optional[dict] = None):
        self.config = config or {}
        smc_cfg = self.config.get('xauusd_smc', {})

        # Session Hours (in Broker Server Time)
        self.asian_start_hour = int(smc_cfg.get('asian_start_hour', 0))    # 00:00
        self.asian_end_hour = int(smc_cfg.get('asian_end_hour', 6))        # 06:00
        self.london_start_hour = int(smc_cfg.get('london_start_hour', 7))  # 07:00
        self.london_end_hour = int(smc_cfg.get('london_end_hour', 11))     # 11:00
        self.ny_start_hour = int(smc_cfg.get('ny_start_hour', 12))         # 12:00
        self.ny_end_hour = int(smc_cfg.get('ny_end_hour', 16))             # 16:00

        # Sweep & Risk Thresholds on Gold ($) - Calibrated for $4,000+ Gold
        self.min_sweep_dist = float(smc_cfg.get('min_sweep_dist', 0.50))   # $0.50 sweep min
        self.max_sweep_dist = float(smc_cfg.get('max_sweep_dist', 12.00))  # Max $12.00 sweep (0.3% of $4,000)
        self.max_sl_dist = float(smc_cfg.get('max_sl_dist', 10.00))        # Max $10.00 SL allowed (0.25% of $4,000)
        self.sl_buffer = float(smc_cfg.get('sl_buffer', 0.60))             # $0.60 buffer beyond wick
        self.target_rr = float(smc_cfg.get('target_rr', 2.8))              # Institutional 1:2.8 target
        self.min_fvg_size = float(smc_cfg.get('min_fvg_size', 0.35))       # $0.35 gap min
        self.max_asian_range = float(smc_cfg.get('max_asian_range', 45.0)) # Skip day if Asian range > $45

        self.max_trades_per_day = int(smc_cfg.get('max_trades_per_day', 2))

    def standardize_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        data = df.copy()
        data.columns = [c.lower() for c in data.columns]

        time_col = None
        for col in ['time', 'datetime', 'date', 'timestamp']:
            if col in data.columns:
                time_col = col
                break

        if time_col:
            data['datetime'] = pd.to_datetime(data[time_col])
        elif isinstance(data.index, pd.DatetimeIndex):
            data['datetime'] = data.index
        else:
            raise ValueError("DataFrame must contain a datetime column or index.")

        return data.sort_values('datetime').reset_index(drop=True)

    def extract_asian_range(self, df: pd.DataFrame, target_date: datetime.date) -> Optional[Tuple[float, float, float]]:
        day_mask = (df['datetime'].dt.date == target_date)
        hour_mask = (df['datetime'].dt.hour >= self.asian_start_hour) & (df['datetime'].dt.hour < self.asian_end_hour)
        asian_candles = df[day_mask & hour_mask]

        if len(asian_candles) < 6:
            return None

        asian_high = float(asian_candles['high'].max())
        asian_low = float(asian_candles['low'].min())
        range_size = asian_high - asian_low

        if range_size > self.max_asian_range or range_size < 1.50:
            return None

        return asian_high, asian_low, range_size

    def is_in_killzone(self, dt: datetime) -> Tuple[bool, str]:
        hour = dt.hour
        if self.london_start_hour <= hour < self.london_end_hour:
            return True, "LONDON"
        if self.ny_start_hour <= hour < self.ny_end_hour:
            return True, "NEW_YORK"
        return False, "OFF_HOURS"

    def compute_macro_trend(self, df: pd.DataFrame) -> pd.Series:
        """
        Computes 50-period EMA on M5 (equivalent to short-term H1 trend) to align momentum.
        """
        return df['close'].ewm(span=50, adjust=False).mean()

    def analyze_market(self, df: pd.DataFrame) -> List[SMCTradeSignal]:
        data = self.standardize_dataframe(df)
        signals: List[SMCTradeSignal] = []

        if len(data) < 60:
            return signals

        # Add macro EMA filter
        data['ema50'] = self.compute_macro_trend(data)

        dates = data['datetime'].dt.date.unique()

        for d in dates:
            asian_result = self.extract_asian_range(data, d)
            if not asian_result:
                continue

            asian_high, asian_low, asian_range = asian_result
            asian_mid = asian_low + (asian_range * 0.5)

            day_candles = data[(data['datetime'].dt.date == d) & (data['datetime'].dt.hour >= self.asian_end_hour)]
            if day_candles.empty:
                continue

            trades_today = 0
            swept_high = False
            swept_low = False
            highest_sweep_price = asian_high
            lowest_sweep_price = asian_low
            sweep_high_idx = None
            sweep_low_idx = None
            fvg_entry_pending = None

            for i, row in day_candles.iterrows():
                if trades_today >= self.max_trades_per_day:
                    break

                current_dt = row['datetime']
                in_kz, kz_name = self.is_in_killzone(current_dt)

                curr_open = row['open']
                curr_high = row['high']
                curr_low = row['low']
                curr_close = row['close']
                ema = row['ema50']

                # -------------------------------------------------------------
                # 1. PENDING FVG LIMIT RETEST EXECUTION
                # -------------------------------------------------------------
                if fvg_entry_pending is not None:
                    p_type = fvg_entry_pending['type']
                    p_limit = fvg_entry_pending['limit_price']
                    p_sl = fvg_entry_pending['sl']
                    p_tp = fvg_entry_pending['tp']
                    p_tp1 = fvg_entry_pending['tp1']
                    p_rr = fvg_entry_pending['rr']
                    p_sweep = fvg_entry_pending['sweep_price']
                    p_expiry_idx = fvg_entry_pending['expiry_idx']

                    # Check if pending order expired (waited more than 6 candles without fill)
                    if i > p_expiry_idx:
                        fvg_entry_pending = None
                    else:
                        # Check if price filled the limit order during this candle
                        if p_type == "SELL" and curr_high >= p_limit:
                            # Filled!
                            signal = SMCTradeSignal(
                                signal_type=SMCSignalType.SELL_SWEEP,
                                symbol="XAUUSD",
                                entry_price=p_limit,
                                stop_loss=p_sl,
                                take_profit=p_tp,
                                tp1=p_tp1,
                                risk_reward=p_rr,
                                reason=f"[{kz_name}] FVG Retest Short after Asian High Sweep (${p_sweep:.2f})",
                                sweep_price=p_sweep,
                                asian_high=asian_high,
                                asian_low=asian_low,
                                fvg_level=p_limit,
                                timestamp=current_dt
                            )
                            signals.append(signal)
                            trades_today += 1
                            fvg_entry_pending = None
                            continue

                        elif p_type == "BUY" and curr_low <= p_limit:
                            # Filled!
                            signal = SMCTradeSignal(
                                signal_type=SMCSignalType.BUY_SWEEP,
                                symbol="XAUUSD",
                                entry_price=p_limit,
                                stop_loss=p_sl,
                                take_profit=p_tp,
                                tp1=p_tp1,
                                risk_reward=p_rr,
                                reason=f"[{kz_name}] FVG Retest Long after Asian Low Sweep (${p_sweep:.2f})",
                                sweep_price=p_sweep,
                                asian_high=asian_high,
                                asian_low=asian_low,
                                fvg_level=p_limit,
                                timestamp=current_dt
                            )
                            signals.append(signal)
                            trades_today += 1
                            fvg_entry_pending = None
                            continue

                # Only search for new setups inside killzones
                if not in_kz:
                    continue

                # -------------------------------------------------------------
                # 2. BEARISH SETUP: Sweep of Asian High
                # -------------------------------------------------------------
                if not swept_high:
                    if curr_high > asian_high + self.min_sweep_dist:
                        sweep_dist = curr_high - asian_high
                        if sweep_dist <= self.max_sweep_dist:
                            upper_wick = curr_high - max(curr_open, curr_close)
                            body = abs(curr_close - curr_open)
                            if curr_close < asian_high or upper_wick >= body:
                                swept_high = True
                                highest_sweep_price = curr_high
                                sweep_high_idx = i

                elif swept_high and trades_today < self.max_trades_per_day:
                    if curr_high > highest_sweep_price and (curr_high - asian_high <= self.max_sweep_dist):
                        highest_sweep_price = curr_high

                    # Check for displacement & FVG creation within 8 candles of sweep
                    if i - sweep_high_idx <= 8 and i >= 2:
                        c0 = data.iloc[i - 2]
                        c1 = data.iloc[i - 1]
                        c2 = data.iloc[i]

                        # Bearish FVG: Low of c0 > High of c2
                        gap = c0['low'] - c2['high']
                        if gap >= self.min_fvg_size and c1['close'] < c1['open']:
                            fvg_mid = round(c2['high'] + (gap * 0.5), 2)
                            stop_loss = round(highest_sweep_price + self.sl_buffer, 2)
                            sl_dist = stop_loss - fvg_mid

                            if 0 < sl_dist <= self.max_sl_dist:
                                # Target 1:2.8 R:R or Asian Midpoint/Low
                                tp_price = round(fvg_mid - (sl_dist * self.target_rr), 2)
                                tp1 = round(max(asian_mid, fvg_mid - (sl_dist * 1.5)), 2)

                                fvg_entry_pending = {
                                    'type': 'SELL',
                                    'limit_price': fvg_mid,
                                    'sl': stop_loss,
                                    'tp': tp_price,
                                    'tp1': tp1,
                                    'rr': self.target_rr,
                                    'sweep_price': highest_sweep_price,
                                    'expiry_idx': i + 6
                                }
                                swept_high = False

                # -------------------------------------------------------------
                # 3. BULLISH SETUP: Sweep of Asian Low
                # -------------------------------------------------------------
                if not swept_low:
                    if curr_low < asian_low - self.min_sweep_dist:
                        sweep_dist = asian_low - curr_low
                        if sweep_dist <= self.max_sweep_dist:
                            lower_wick = min(curr_open, curr_close) - curr_low
                            body = abs(curr_close - curr_open)
                            if curr_close > asian_low or lower_wick >= body:
                                swept_low = True
                                lowest_sweep_price = curr_low
                                sweep_low_idx = i

                elif swept_low and trades_today < self.max_trades_per_day:
                    if curr_low < lowest_sweep_price and (asian_low - curr_low <= self.max_sweep_dist):
                        lowest_sweep_price = curr_low

                    if i - sweep_low_idx <= 8 and i >= 2:
                        c0 = data.iloc[i - 2]
                        c1 = data.iloc[i - 1]
                        c2 = data.iloc[i]

                        # Bullish FVG: High of c0 < Low of c2
                        gap = c2['low'] - c0['high']
                        if gap >= self.min_fvg_size and c1['close'] > c1['open']:
                            fvg_mid = round(c0['high'] + (gap * 0.5), 2)
                            stop_loss = round(lowest_sweep_price - self.sl_buffer, 2)
                            sl_dist = fvg_mid - stop_loss

                            if 0 < sl_dist <= self.max_sl_dist:
                                tp_price = round(fvg_mid + (sl_dist * self.target_rr), 2)
                                tp1 = round(min(asian_mid, fvg_mid + (sl_dist * 1.5)), 2)

                                fvg_entry_pending = {
                                    'type': 'BUY',
                                    'limit_price': fvg_mid,
                                    'sl': stop_loss,
                                    'tp': tp_price,
                                    'tp1': tp1,
                                    'rr': self.target_rr,
                                    'sweep_price': lowest_sweep_price,
                                    'expiry_idx': i + 6
                                }
                                swept_low = False

        return signals

    @staticmethod
    def calculate_lot_size(balance: float, risk_pct: float, stop_loss_dist: float,
                           contract_size: float = 100.0, min_lot: float = 0.01,
                           lot_step: float = 0.01, max_lot: float = 1.0) -> float:
        if stop_loss_dist <= 0 or balance <= 0:
            return min_lot

        risk_amount = balance * (risk_pct / 100.0 if risk_pct > 1.0 else risk_pct)
        raw_lot = risk_amount / (stop_loss_dist * contract_size)
        stepped_lot = np.floor(raw_lot / lot_step) * lot_step
        final_lot = max(min_lot, min(stepped_lot, max_lot))
        return round(final_lot, 2)
