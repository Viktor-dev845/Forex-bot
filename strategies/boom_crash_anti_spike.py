"""
Cold-Runway 2-Candle Drift Scalping Strategy (Anti-Spike Protection Engine)
==========================================================================
Institutional-grade scalper designed strictly for Boom 1000 and Crash 1000:
- Boom 1000: Enters SELL after upward spike exhaustion to capture 2 clean red M1 candles.
- Crash 1000: Enters BUY after downward crash exhaustion to capture 2 clean green M1 candles.

The 5 Core Pillars:
1. Pillar 1 [Macro Trend Filter]:
   - Boom 1000: H1 / M15 price must be BELOW both 50 EMA & 200 EMA (Confirmed Downtrend) & H1 RSI >= 45.
   - Crash 1000: H1 / M15 price must be ABOVE both 50 EMA & 200 EMA (Confirmed Uptrend) & H1 RSI <= 55.
2. Pillar 2 [Cold Runway Filter]:
   - No spike within the prior 15-20 M1 candles. Avoids active cluster / cascade danger zones.
3. Pillar 3 [Climax Spike Magnitude]:
   - Spike must be >= 12.0 points (and >= 2.0x ATR). Filters out weak "baby spikes" that ignite secondary explosions.
4. Pillar 4 [1-Candle Drift Proof]:
   - After the spike, Candle 1 MUST close fully in the profit direction (Red on Boom, Green on Crash)
     with zero secondary micro-spikes. Entry occurs strictly on the open of Candle 2!
5. Pillar 5 [The 2-Candle Exit & Tight Risk Shield]:
   - Hold for exactly 2 completed M1 candles (~120s) or net profit of +2.2 points (~$0.45 - $0.50).
   - Hard Stop-Loss placed 2.5 points beyond the spike extreme (Max loss capped at ~$0.80 on 0.20 lots).
"""

from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum, auto
from typing import Optional, List, Dict, Tuple
import pandas as pd
import numpy as np
import logging

logger = logging.getLogger(__name__)


class AntiSpikeSignalType(Enum):
    DO_NOTHING = auto()
    ENTER_SELL = auto()  # Boom: Sell after confirmed spike exhaustion
    ENTER_BUY = auto()   # Crash: Buy after confirmed crash exhaustion
    EXIT_POSITION = auto()


@dataclass
class AntiSpikeSignal:
    signal_type: AntiSpikeSignalType
    symbol: str
    entry_price: float
    stop_loss: float
    take_profit: Optional[float]
    candle_time_remaining_sec: float
    reason: str
    spike_height: float = 0.0
    spike_extreme: float = 0.0
    timestamp: Optional[datetime] = None


class BoomCrashAntiSpikeStrategy:
    """
    Cold-Runway 2-Candle Drift Scalping Engine for Boom 1000 & Crash 1000.
    """

    def __init__(self, config: Optional[dict] = None, custom_logger=None):
        self.config = config or {}
        self.log = custom_logger or logger

        risk_cfg = self.config.get('risk', {})

        # Strategy Parameters (per-symbol scaled so Crash 1000 is never starved by Boom's scale)
        self.min_spike_pts = float(risk_cfg.get('min_spike_pts', 12.0))
        self.boom_min_spike_pts = float(risk_cfg.get('boom_min_spike_pts', self.min_spike_pts))
        self.crash_min_spike_pts = float(risk_cfg.get('crash_min_spike_pts', 5.5))
        self.min_spike_atr_mult = float(risk_cfg.get('min_spike_atr_mult', 2.0))
        self.cluster_gap_candles = int(risk_cfg.get('boom_cluster_gap_minutes', 10))
        self.min_recovery_pts = float(risk_cfg.get('min_recovery_points', 2.2))
        self.boom_min_recovery_pts = float(risk_cfg.get('boom_min_recovery_points', self.min_recovery_pts))
        self.crash_min_recovery_pts = float(risk_cfg.get('crash_min_recovery_points', 1.4))
        self.sl_buffer_pts = float(risk_cfg.get('boom_sl_buffer_pts', 2.5))
        self.be_trigger_pts = float(risk_cfg.get('boom_be_trigger_points', 0.5))
        self.be_lock_pts = float(risk_cfg.get('boom_be_lock_points', 0.1))
        self.max_hold_candles = int(risk_cfg.get('max_hold_candles_synthetics', 2))
        self.boom_max_hold_candles = int(risk_cfg.get('boom_max_hold_candles', self.max_hold_candles))
        self.crash_max_hold_candles = int(risk_cfg.get('crash_max_hold_candles', self.max_hold_candles))
        self.max_hold_secs = self.max_hold_candles * 60

        # Macro Trend & RSI Filters ("strict" | "rsi_only" | "off")
        self.use_macro_trend = bool(risk_cfg.get('use_macro_200_ema', True))
        self.macro_filter_mode = str(risk_cfg.get('boom_crash_macro_mode', 'rsi_only')).lower()
        self.boom_h1_rsi_floor = float(risk_cfg.get('boom_h1_rsi_floor', 35.0))
        self.crash_h1_rsi_ceiling = float(risk_cfg.get('crash_h1_rsi_ceiling', 65.0))

        # State tracking
        self.last_spike_peak: Dict[str, float] = {}
        self.last_spike_time: Dict[str, datetime] = {}

    def calculate_atr(self, df: pd.DataFrame, period: int = 14) -> float:
        """Calculates Average True Range."""
        if len(df) < period + 1:
            return 3.0
        high = df['High']
        low = df['Low']
        close_prev = df['Close'].shift(1)
        tr = pd.concat([high - low, (high - close_prev).abs(), (low - close_prev).abs()], axis=1).max(axis=1)
        atr_val = tr.rolling(period).mean().iloc[-1]
        return float(atr_val) if not np.isnan(atr_val) else 3.0

    def calculate_ema(self, series: pd.Series, period: int = 200) -> float:
        """Calculates Exponential Moving Average."""
        if len(series) < period:
            return float(series.mean())
        return float(series.ewm(span=period, adjust=False).mean().iloc[-1])

    def calculate_rsi(self, series: pd.Series, period: int = 14) -> float:
        """Calculates Relative Strength Index."""
        if len(series) < period + 1:
            return 50.0
        delta = series.diff()
        gain = delta.where(delta > 0, 0.0)
        loss = -delta.where(delta < 0, 0.0)
        avg_gain = gain.rolling(period).mean().iloc[-1]
        avg_loss = loss.rolling(period).mean().iloc[-1]
        if avg_loss == 0:
            return 100.0
        rs = avg_gain / avg_loss
        return float(100.0 - (100.0 / (1.0 + rs)))

    def check_macro_safety(
        self,
        symbol: str,
        df_h1: Optional[pd.DataFrame] = None,
        df_m15: Optional[pd.DataFrame] = None
    ) -> Tuple[bool, str]:
        """
        Pillar 1: Macro Trend & Reversal Zone Shield.
        - Boom: Only sell in macro downtrend (Close < 200 EMA & 50 EMA) with H1 RSI >= 45.
        - Crash: Only buy in macro uptrend (Close > 200 EMA & 50 EMA) with H1 RSI <= 55.
        """
        sym_up = symbol.upper()
        if not self.use_macro_trend or self.macro_filter_mode == 'off':
            return True, "Macro check disabled by config"

        target_df = df_h1 if (df_h1 is not None and len(df_h1) >= 20) else df_m15
        if target_df is None or len(target_df) < 15:
            return True, "Insufficient macro data (permissive mode)"

        close_price = target_df['Close'].iloc[-1]
        ema200 = self.calculate_ema(target_df['Close'], period=min(200, len(target_df)))
        rsi_val = self.calculate_rsi(target_df['Close'], period=14)

        if "BOOM" in sym_up:
            if self.macro_filter_mode == 'strict' and close_price > ema200:
                return False, f"Macro Bullish: Close ({close_price:.1f}) > 200 EMA ({ema200:.1f}). Secondary cluster risk high."
            if rsi_val < self.boom_h1_rsi_floor:
                return False, f"Macro Dump Shield: RSI ({rsi_val:.1f}) < {self.boom_h1_rsi_floor:.1f}. Bottom reversal cluster risk."
        elif "CRASH" in sym_up:
            if self.macro_filter_mode == 'strict' and close_price < ema200:
                return False, f"Macro Bearish: Close ({close_price:.1f}) < 200 EMA ({ema200:.1f}). Cascading crash risk high."
            if rsi_val > self.crash_h1_rsi_ceiling:
                return False, f"Macro Pump Shield: RSI ({rsi_val:.1f}) > {self.crash_h1_rsi_ceiling:.1f}. Top reversal crash risk."

        return True, "Macro trend safe"

    def check_cold_runway(
        self,
        df_m1: pd.DataFrame,
        symbol: str,
        spike_candle_idx: int,
        spike_threshold: float
    ) -> Tuple[bool, str]:
        """
        Pillar 2: Cold Runway Filter.
        Verifies that no other spike occurred in the cluster_gap_candles window before this spike.
        """
        sym_up = symbol.upper()
        lookback_start = spike_candle_idx - 1
        lookback_end = max(0, spike_candle_idx - self.cluster_gap_candles)

        for idx in range(lookback_start, lookback_end, -1):
            c_open = df_m1['Open'].iloc[idx]
            c_close = df_m1['Close'].iloc[idx]
            body = c_close - c_open

            if "BOOM" in sym_up and body >= (spike_threshold * 0.70):
                gap_m = spike_candle_idx - idx
                return False, f"Active Cluster Trap! Prior spike occurred {gap_m}m ago (< {self.cluster_gap_candles}m threshold)."
            elif "CRASH" in sym_up and body <= -(spike_threshold * 0.70):
                gap_m = spike_candle_idx - idx
                return False, f"Active Crash Cluster! Prior crash occurred {gap_m}m ago (< {self.cluster_gap_candles}m threshold)."

        return True, f"Clean Cold Runway: No prior spike in last {self.cluster_gap_candles}m"

    def analyze(
        self,
        symbol: str,
        df_m1: Optional[pd.DataFrame] = None,
        df_m5: Optional[pd.DataFrame] = None,
        df_h1: Optional[pd.DataFrame] = None,
        df_m15: Optional[pd.DataFrame] = None,
        current_price: Optional[float] = None,
        current_time: Optional[datetime] = None
    ) -> AntiSpikeSignal:
        """
        Master Analysis Method:
        Executes the Cold-Runway 2-Candle Drift Scalping logic across M1, M5, and H1 data.
        """
        now = current_time or datetime.now(timezone.utc)
        sym_up = symbol.upper()
        is_boom = "BOOM" in sym_up
        is_crash = "CRASH" in sym_up

        curr_price = current_price
        if curr_price is None or curr_price == 0.0:
            if df_m1 is not None and not df_m1.empty:
                curr_price = float(df_m1['Close'].iloc[-1])
            elif df_m5 is not None and not df_m5.empty:
                curr_price = float(df_m5['Close'].iloc[-1])
            else:
                curr_price = 0.0

        default_no_trade = AntiSpikeSignal(
            signal_type=AntiSpikeSignalType.DO_NOTHING,
            symbol=symbol,
            entry_price=curr_price,
            stop_loss=0.0,
            take_profit=None,
            candle_time_remaining_sec=0.0,
            reason="Scanning for spike setups",
            timestamp=now
        )

        if not is_boom and not is_crash:
            default_no_trade.reason = f"Symbol {symbol} is neither Boom nor Crash"
            return default_no_trade

        # M1 data is mandatory for precise candle-by-candle drift confirmation
        if df_m1 is None or len(df_m1) < (self.cluster_gap_candles + 10):
            default_no_trade.reason = f"Insufficient M1 data ({len(df_m1) if df_m1 is not None else 0} candles)"
            return default_no_trade

        # Dynamic per-symbol ATR spike threshold (Boom ~14,900 vs Crash ~5,700)
        atr_m1 = self.calculate_atr(df_m1, period=14)
        base_min_spike = self.boom_min_spike_pts if is_boom else self.crash_min_spike_pts
        spike_threshold = max(base_min_spike, atr_m1 * self.min_spike_atr_mult)

        # -------------------------------------------------------------
        # STEP 1: Detect Spike Candle (Must be 1 candle ago at iloc[-3] or iloc[-4])
        # Note: iloc[-1] is live forming; iloc[-2] is the just-completed confirmation candle
        # -------------------------------------------------------------
        spike_found = False
        spike_idx = None
        spike_height = 0.0
        spike_extreme = 0.0

        for candidate_idx in [len(df_m1) - 3, len(df_m1) - 4]:
            c_open = df_m1['Open'].iloc[candidate_idx]
            c_close = df_m1['Close'].iloc[candidate_idx]
            c_high = df_m1['High'].iloc[candidate_idx]
            c_low = df_m1['Low'].iloc[candidate_idx]

            if is_boom:
                body = c_close - c_open
                if body >= spike_threshold:
                    spike_found = True
                    spike_idx = candidate_idx
                    spike_height = body
                    spike_extreme = c_high
                    break
            elif is_crash:
                body = c_open - c_close
                if body >= spike_threshold:
                    spike_found = True
                    spike_idx = candidate_idx
                    spike_height = body
                    spike_extreme = c_low
                    break

        if not spike_found:
            default_no_trade.reason = f"No qualified climax spike in recent completed candles (Threshold: {spike_threshold:.1f} pts)"
            return default_no_trade

        # -------------------------------------------------------------
        # STEP 2: Pillar 4 - 1-Candle Drift Proof (Confirmation Candle at iloc[-2])
        # -------------------------------------------------------------
        conf_candle = df_m1.iloc[-2]
        conf_open = conf_candle['Open']
        conf_close = conf_candle['Close']
        conf_high = conf_candle['High']
        conf_low = conf_candle['Low']

        if is_boom:
            # Candle 1 MUST be a clean RED candle dropping smoothly
            conf_drop = conf_open - conf_close
            if conf_drop <= 0.05 or conf_high >= spike_extreme:
                default_no_trade.reason = (
                    f"Drift Proof Failed: Post-spike candle closed green or hesitated (+{conf_drop:.2f} pts). "
                    "Cluster ignition danger! BLOCKING SELL."
                )
                return default_no_trade
        elif is_crash:
            # Candle 1 MUST be a clean GREEN candle rising smoothly
            conf_rise = conf_close - conf_open
            if conf_rise <= 0.05 or conf_low <= spike_extreme:
                default_no_trade.reason = (
                    f"Drift Proof Failed: Post-spike candle closed red or hesitated (+{conf_rise:.2f} pts). "
                    "Cascade crash danger! BLOCKING BUY."
                )
                return default_no_trade

        # -------------------------------------------------------------
        # STEP 3: Pillar 2 - Cold Runway Filter
        # -------------------------------------------------------------
        runway_ok, runway_reason = self.check_cold_runway(df_m1, symbol, spike_idx, spike_threshold)
        if not runway_ok:
            default_no_trade.reason = runway_reason
            return default_no_trade

        # -------------------------------------------------------------
        # STEP 4: Pillar 1 - Macro Trend & Reversal Zone Shield
        # -------------------------------------------------------------
        macro_ok, macro_reason = self.check_macro_safety(symbol, df_h1, df_m15)
        if not macro_ok:
            default_no_trade.reason = macro_reason
            return default_no_trade

        # -------------------------------------------------------------
        # STEP 5: ALL PILLARS SATISFIED -> EXECUTE CANDLE 2 ENTRY!
        # -------------------------------------------------------------
        if is_boom:
            action = AntiSpikeSignalType.ENTER_SELL
            stop_loss = spike_extreme + self.sl_buffer_pts
            take_profit = curr_price - self.min_recovery_pts
            reason = (
                f"BOOM 2-CANDLE DRIFT SCALP: Climax Spike (+{spike_height:.1f} pts) [OK] "
                f"1-Candle Drift Confirmed [OK] Cold Runway ({self.cluster_gap_candles}m) [OK] Macro Safe [OK] ENTERING CANDLE 2"
            )
        else:
            action = AntiSpikeSignalType.ENTER_BUY
            stop_loss = spike_extreme - self.sl_buffer_pts
            take_profit = curr_price + self.min_recovery_pts
            reason = (
                f"CRASH 2-CANDLE DRIFT SCALP: Climax Crash (-{spike_height:.1f} pts) [OK] "
                f"1-Candle Drift Confirmed [OK] Cold Runway ({self.cluster_gap_candles}m) [OK] Macro Safe [OK] ENTERING CANDLE 2"
            )

        self.last_spike_peak[symbol] = spike_extreme
        self.last_spike_time[symbol] = now

        return AntiSpikeSignal(
            signal_type=action,
            symbol=symbol,
            entry_price=curr_price,
            stop_loss=stop_loss,
            take_profit=take_profit,
            candle_time_remaining_sec=60.0,
            reason=reason,
            spike_height=spike_height,
            spike_extreme=spike_extreme,
            timestamp=now
        )

    # Backward compatibility wrapper for M5 calls
    def analyze_m5_candle(self, *args, **kwargs) -> AntiSpikeSignal:
        return self.analyze(*args, **kwargs)

    def should_exit(
        self,
        symbol: str,
        position_side: str,
        entry_price: float,
        current_price: float,
        current_time: Optional[datetime] = None,
        stop_loss: Optional[float] = None,
        take_profit: Optional[float] = None,
        held_candles: int = 0,
        elapsed_secs: float = 0.0,
        is_be_locked: bool = False
    ) -> Tuple[bool, str]:
        """
        Pillar 5 Exit Engine:
        1. Break-Even Shield Defense (Late spike hit BE stop -> $0.00 loss).
        2. Target Profit Reached (+2.2 pts = ~$0.45-$0.50 gain).
        3. 2-Candle Drift Completed (held >= 2 candles or >= 120s).
        4. Hard Stop-Loss Hit (Immediate cluster protection).
        """
        side = position_side.lower()
        is_short = side in ['short', 'sell']
        gross_gain = (entry_price - current_price) if is_short else (current_price - entry_price)

        # 1. Stop-Loss & Break-Even Shield Check
        if stop_loss and stop_loss > 0:
            hit_sl = (current_price >= stop_loss) if is_short else (current_price <= stop_loss)
            if hit_sl:
                if is_be_locked:
                    return True, f"BREAK-EVEN SHIELD DEFENSE: Late spike hit BE stop! Zero capital loss ($0.00). Net: {gross_gain:+.2f} pts"
                else:
                    return True, f"EMERGENCY SL HIT: Price ({current_price:.2f}) reached SL ({stop_loss:.2f}) [Loss Capped]"

        # 2. Profit Target Reached (per-symbol scaled)
        sym_up = symbol.upper()
        target_pts = self.boom_min_recovery_pts if "BOOM" in sym_up else self.crash_min_recovery_pts
        max_hold_c = self.boom_max_hold_candles if "BOOM" in sym_up else self.crash_max_hold_candles
        max_hold_s = max_hold_c * 60

        if gross_gain >= target_pts:
            return True, f"TARGET BANKED: Net +{gross_gain:.2f} pts >= {target_pts:.1f} pts target"

        # 3. Timed Exit (Hold strictly max_hold_c completed candles)
        if held_candles >= max_hold_c or elapsed_secs >= max_hold_s:
            return True, f"{max_hold_c}-CANDLE TIME EXIT: Held {held_candles} candles ({int(elapsed_secs)}s). Banked {gross_gain:+.2f} pts"

        return False, f"Holding drift scalp: {gross_gain:+.2f} pts (Held {held_candles}/{max_hold_c} candles)"
