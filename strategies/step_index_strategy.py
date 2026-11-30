"""
Dual-Timeframe Parabolic SAR Strategy Engine
============================================
Implements the user's manual trading strategy:
- 1-Hour Timeframe (H1): Defines macro trend momentum.
- 5-Minute Timeframe (M5): Defines entry trigger and wave riding.

Rules:
1. Confluence Entry:
   - BUY: 1H PSAR dots are below price (pointing upwards, bullish)
          AND 5M PSAR dots are below price (pointing upwards, bullish).
   - SELL: 1H PSAR dots are above price (pointing downwards, bearish)
           AND 5M PSAR dots are above price (pointing downwards, bearish).
   - WAIT: If 1H and 5M disagree, do not trade.
2. Wave Riding & Graceful Exit:
   - Ride the 5M wave until an opposite PSAR dot appears on the 5M chart.
   - For Long: exit immediately when a Bearish PSAR dot appears.
   - For Short: exit immediately when a Bullish PSAR dot appears.
3. Risk Protection:
   - Dynamic Stop Loss anchored to the 5M SAR dot level.
   - Multi-tier Profit-Lock & Dynamic Trailing Stop to protect gains.
"""

import pandas as pd
import numpy as np


class StepIndexStrategy:
    """
    Dual-Timeframe Parabolic SAR Confluence Strategy.
    Enforces strict alignment between 1-Hour and 5-Minute Parabolic SAR.
    """

    def __init__(self, config=None, logger=None):
        self.config = config or {}
        self.logger = logger

        # Risk parameters
        risk_cfg = self.config.get('risk', {})
        self.min_risk_reward = float(risk_cfg.get('step_index_min_rr', 2.0))
        self.min_tp_pts = float(risk_cfg.get('step_index_tp_points', 15.0))
        self.max_sl_pts = float(risk_cfg.get('step_index_sl_points', 3.5))
        self.min_sl_pts = float(risk_cfg.get('step_index_min_sl', 1.5))
        self.sl_buffer = float(risk_cfg.get('step_index_sl_buffer', 0.4))

        # Parabolic SAR Momentum Trigger Settings
        self.use_psar = bool(risk_cfg.get('step_index_use_psar', True))
        self.psar_step = float(risk_cfg.get('step_index_psar_step', 0.02))
        self.psar_max_step = float(risk_cfg.get('step_index_psar_max_step', 0.20))
        self.psar_max_dot_entry = int(risk_cfg.get('step_index_psar_max_dot', 5))
        self.require_candle_confirmation = bool(risk_cfg.get('psar_require_candle_confirmation', True))
        self.require_wick_confirmation = bool(risk_cfg.get('forex_require_wick_confirmation', True))

        # Exit levels for the active signal
        self.last_tp = self.min_tp_pts
        self.last_sl = self.max_sl_pts

    def log(self, msg, level="info"):
        if self.logger:
            if level == "warning":
                self.logger.warning(f"[Dual-PSAR Strategy] {msg}")
            else:
                self.logger.info(f"[Dual-PSAR Strategy] {msg}")

    def _normalize_df(self, df):
        """Ensure standard Title-case column names."""
        if df is None or df.empty:
            return None
        df_norm = df.copy()
        col_map = {c: c.capitalize() for c in df_norm.columns}
        df_norm.rename(columns=col_map, inplace=True)
        return df_norm

    def _calculate_psar(self, df, step=None, max_step=None):
        """
        Calculates Parabolic SAR and determines current momentum regime and dot streak count.
        Returns dict:
          - bullish: True if dot is below candle (bullish momentum, dots ascending)
          - bearish: True if dot is above candle (bearish momentum, dots descending)
          - sar: current SAR price level
          - dot_count: number of consecutive dots on current side (1 = fresh flip dot!)
        """
        step = step or self.psar_step
        max_step = max_step or self.psar_max_step

        try:
            if df is None or len(df) < 5:
                return {'bullish': True, 'bearish': True, 'sar': 0.0, 'dot_count': 1}

            high_arr = np.asarray(df['High'].values, dtype=np.float64)
            low_arr = np.asarray(df['Low'].values, dtype=np.float64)
            close_arr = np.asarray(df['Close'].values, dtype=np.float64)
            n = len(close_arr)
            if n < 5:
                return {'bullish': True, 'bearish': True, 'sar': float(close_arr[-1]), 'dot_count': 1}

            psar = np.zeros(n)
            is_bullish_arr = np.zeros(n, dtype=bool)

            is_up = close_arr[1] >= close_arr[0]
            af = step
            ep_high = max(high_arr[0], high_arr[1])
            ep_low = min(low_arr[0], low_arr[1])
            psar[0] = ep_low if is_up else ep_high
            psar[1] = ep_low if is_up else ep_high
            is_bullish_arr[0] = is_up
            is_bullish_arr[1] = is_up

            for i in range(2, n):
                if is_up:
                    psar[i] = psar[i-1] + af * (ep_high - psar[i-1])
                    if low_arr[i] < psar[i]:
                        is_up = False
                        psar[i] = ep_high
                        ep_low = low_arr[i]
                        af = step
                    else:
                        if high_arr[i] > ep_high:
                            ep_high = high_arr[i]
                            af = min(af + step, max_step)
                        if low_arr[i-1] < psar[i]:
                            psar[i] = low_arr[i-1]
                        if low_arr[i-2] < psar[i]:
                            psar[i] = low_arr[i-2]
                else:
                    psar[i] = psar[i-1] - af * (psar[i-1] - ep_low)
                    if high_arr[i] > psar[i]:
                        is_up = True
                        psar[i] = ep_low
                        ep_high = high_arr[i]
                        af = step
                    else:
                        if low_arr[i] < ep_low:
                            ep_low = low_arr[i]
                            af = min(af + step, max_step)
                        if high_arr[i-1] > psar[i]:
                            psar[i] = high_arr[i-1]
                        if high_arr[i-2] > psar[i]:
                            psar[i] = high_arr[i-2]

                is_bullish_arr[i] = is_up

            # Streak count: consecutive dots on the current side
            streak = 1
            current_regime = is_bullish_arr[-1]
            for i in range(n - 2, -1, -1):
                if is_bullish_arr[i] == current_regime:
                    streak += 1
                else:
                    break

            return {
                'bullish': bool(current_regime),
                'bearish': not bool(current_regime),
                'sar': round(float(psar[-1]), 4),
                'dot_count': int(streak)
            }
        except Exception as e:
            self.log(f"Error calculating PSAR: {e}", level="warning")
            return {'bullish': True, 'bearish': True, 'sar': 0.0, 'dot_count': 1}

    def check_psar_reversal(self, df_m5, position_side):
        """
        Checks if an opposite Parabolic SAR dot (Dot #1 or #2) has appeared on the 5-Minute chart,
        signaling that the wave has reversed against an active position.
        Returns:
            (is_reversal: bool, dot_count: int, sar_level: float)
        """
        if df_m5 is None or len(df_m5) < 5:
            return False, 0, 0.0

        psar = self._calculate_psar(self._normalize_df(df_m5))
        side_norm = position_side.lower() if position_side else 'long'

        # Long position: reversed if bearish dot appeared (dots above candles)
        if side_norm == 'long' and psar['bearish']:
            return True, psar['dot_count'], psar['sar']

        # Short position: reversed if bullish dot appeared (dots below candles)
        elif side_norm == 'short' and psar['bullish']:
            return True, psar['dot_count'], psar['sar']

        return False, psar['dot_count'], psar['sar']

    def analyze(self, current_rsi=50.0, current_price=0.0, bb_middle=0.0, bb_upper=0.0, bb_lower=0.0,
                ema_50=0.0, candle_open=0.0, candle_close=0.0, ml_confidence=0.5, df=None, df_h1=None,
                trend_context=None, symbol="Step Index"):
        """
        Dual-Timeframe Parabolic SAR Analysis (1H + 5M Confluence).
        Enforces 1H trend alignment before triggering 5M wave trades.
        """
        signal = "WAIT"

        if df is None or df.empty or len(df) < 5:
            self.log(f"[{symbol}] WAIT. Insufficient 5M candles ({len(df) if df is not None else 0}) for PSAR.")
            return signal

        df_m5_norm = self._normalize_df(df)

        # Fallback to fetch H1 if not supplied
        if df_h1 is None or len(df_h1) < 5:
            try:
                import MetaTrader5 as mt5
                mapped_sym = symbol
                rates_h1 = mt5.copy_rates_from_pos(mapped_sym, mt5.TIMEFRAME_H1, 0, 50)
                if rates_h1 is not None and len(rates_h1) >= 10:
                    df_h1 = pd.DataFrame(rates_h1)
                    df_h1.rename(columns={'open': 'Open', 'high': 'High', 'low': 'Low', 'close': 'Close'}, inplace=True)
            except Exception:
                pass

        if df_h1 is None or df_h1.empty or len(df_h1) < 5:
            self.log(f"[{symbol}] WAIT. 1-Hour data unavailable for macro PSAR confluence check.")
            return signal

        df_h1_norm = self._normalize_df(df_h1)

        # 1. Calculate 1-Hour Macro PSAR
        psar_h1 = self._calculate_psar(df_h1_norm)

        # 2. Calculate 5-Minute Entry Trigger PSAR
        psar_m5 = self._calculate_psar(df_m5_norm)

        h1_dir = "BULLISH (UP)" if psar_h1['bullish'] else "BEARISH (DOWN)"
        m5_dir = "BULLISH (UP)" if psar_m5['bullish'] else "BEARISH (DOWN)"

        # 3. Candle Color & Rejection Wick Analysis (5-Minute)
        c_open = float(df_m5_norm['Open'].iloc[-1])
        c_close = float(df_m5_norm['Close'].iloc[-1])
        live_price = current_price if current_price > 0 else c_close
        is_green_candle = (live_price > c_open) or (c_close > c_open)
        is_red_candle = (live_price < c_open) or (c_close < c_open)

        # Scan recent 3 candles for institutional rejection wicks
        recent_candles = df_m5_norm.iloc[-3:] if len(df_m5_norm) >= 3 else df_m5_norm
        has_upper_wick = False
        has_lower_wick = False
        for _, c in recent_candles.iterrows():
            o = float(c['Open'])
            cl = float(c['Close'])
            h = float(c['High'])
            l = float(c['Low'])
            b_size = abs(cl - o)
            c_spread = h - l
            top_w = h - max(o, cl)
            bot_w = min(o, cl) - l
            if c_spread > 0:
                if top_w >= (b_size * 0.35) or (top_w / c_spread) >= 0.25:
                    has_upper_wick = True
                if bot_w >= (b_size * 0.35) or (bot_w / c_spread) >= 0.25:
                    has_lower_wick = True

        # 4. SELL Setup: Both 1H and 5M PSAR are BEARISH (dots above price pointing downwards)
        if psar_h1['bearish'] and psar_m5['bearish']:
            # Freshness Check: Must be Dot #1, #2, or #3 (not exhausted trend)
            if psar_m5['dot_count'] > self.psar_max_dot_entry:
                self.log(
                    f"[{symbol}] SELL blocked: 5M PSAR trend is too mature (Dot #{psar_m5['dot_count']} > {self.psar_max_dot_entry}). "
                    f"Waiting for fresh pullback flip dot."
                )
                return "WAIT"

            # Must wait for red candle confirmation
            if self.require_candle_confirmation and not is_red_candle:
                self.log(
                    f"[{symbol}] SELL confluence active (1H=BEARISH, 5M=BEARISH), but waiting for RED candle confirmation "
                    f"(Current candle is GREEN: Open={c_open:.4f}, Current={live_price:.4f}). WAITING."
                )
                return "WAIT"

            # Must confirm upper rejection wick (sellers pushed price down from highs)
            if self.require_wick_confirmation and not has_upper_wick:
                self.log(
                    f"[{symbol}] SELL confluence active, but waiting for UPPER REJECTION WICK on recent 5M candles "
                    f"(buyers have not exhausted yet). WAITING."
                )
                return "WAIT"

            signal = "SELL"
            # Stop loss anchored above 5M SAR dot
            sar_risk = (psar_m5['sar'] - current_price) + self.sl_buffer if psar_m5['sar'] > current_price else self.max_sl_pts
            self.last_sl = round(min(self.max_sl_pts, max(self.min_sl_pts, sar_risk)), 4)
            self.last_tp = self.min_tp_pts

            self.log(
                f"*** SELL SIGNAL (1H + 5M PSAR CONFLUENCE + RED CANDLE + UPPER WICK CONFIRMED) *** | Symbol: {symbol} | "
                f"1H PSAR: BEARISH (Dot #{psar_h1['dot_count']}, SAR={psar_h1['sar']:.4f}) | "
                f"5M PSAR: BEARISH (Dot #{psar_m5['dot_count']}, SAR={psar_m5['sar']:.4f}) | "
                f"Candle: RED (Open={c_open:.4f}, Close={live_price:.4f}) | Upper Wick Confirmed: YES | "
                f"Entry: {current_price:.4f}"
            )
            return signal

        # 5. BUY Setup: Both 1H and 5M PSAR are BULLISH (dots below price pointing upwards)
        elif psar_h1['bullish'] and psar_m5['bullish']:
            # Freshness Check: Must be Dot #1, #2, or #3 (not exhausted trend)
            if psar_m5['dot_count'] > self.psar_max_dot_entry:
                self.log(
                    f"[{symbol}] BUY blocked: 5M PSAR trend is too mature (Dot #{psar_m5['dot_count']} > {self.psar_max_dot_entry}). "
                    f"Waiting for fresh pullback flip dot."
                )
                return "WAIT"

            # Must wait for green candle confirmation
            if self.require_candle_confirmation and not is_green_candle:
                self.log(
                    f"[{symbol}] BUY confluence active (1H=BULLISH, 5M=BULLISH), but waiting for GREEN candle confirmation "
                    f"(Current candle is RED: Open={c_open:.4f}, Current={live_price:.4f}). WAITING."
                )
                return "WAIT"

            # Must confirm lower rejection wick (sellers pushed down but were rejected)
            if self.require_wick_confirmation and not has_lower_wick:
                self.log(
                    f"[{symbol}] BUY confluence active, but waiting for LOWER REJECTION WICK on recent 5M candles "
                    f"(sellers have not exhausted yet). WAITING."
                )
                return "WAIT"

            signal = "BUY"
            # Stop loss anchored below 5M SAR dot
            sar_risk = (current_price - psar_m5['sar']) + self.sl_buffer if current_price > psar_m5['sar'] else self.max_sl_pts
            self.last_sl = round(min(self.max_sl_pts, max(self.min_sl_pts, sar_risk)), 4)
            self.last_tp = self.min_tp_pts

            self.log(
                f"*** BUY SIGNAL (1H + 5M PSAR CONFLUENCE + GREEN CANDLE + LOWER WICK CONFIRMED) *** | Symbol: {symbol} | "
                f"1H PSAR: BULLISH (Dot #{psar_h1['dot_count']}, SAR={psar_h1['sar']:.4f}) | "
                f"5M PSAR: BULLISH (Dot #{psar_m5['dot_count']}, SAR={psar_m5['sar']:.4f}) | "
                f"Candle: GREEN (Open={c_open:.4f}, Close={live_price:.4f}) | Lower Wick Confirmed: YES | "
                f"Entry: {current_price:.4f}"
            )
            return signal

        # 6. Conflict: 1H and 5M timeframes disagree
        else:
            self.log(
                f"[{symbol}] WAIT (Timeframes In Conflict). 1H PSAR: {h1_dir} (SAR={psar_h1['sar']:.4f}) vs "
                f"5M PSAR: {m5_dir} (Dot #{psar_m5['dot_count']}, SAR={psar_m5['sar']:.4f}). "
                f"Waiting for 5M to align with 1H trend."
            )
            return "WAIT"

    def get_exit_levels(self, entry_price, direction, symbol="Step Index"):
        """
        Calculate Stop Loss and Take Profit anchored to the Parabolic SAR wave.
        Supports Step Index, BTCUSD, and Forex currency pairs.
        """
        if "BTC" in symbol.upper():
            sl_pts = float(self.config.get('risk', {}).get('btcusd_sl_points', 150.0))
            tp_pts = float(self.config.get('risk', {}).get('btcusd_tp_points', 300.0))
            if direction == "BUY":
                tp = round(entry_price + tp_pts, 2)
                sl = round(entry_price - sl_pts, 2)
            else:
                tp = round(entry_price - tp_pts, 2)
                sl = round(entry_price + sl_pts, 2)
            return tp, sl

        # Forex currency pairs
        forex_keywords = ['EUR', 'GBP', 'USD', 'JPY', 'AUD', 'CAD', 'CHF', 'NZD']
        if any(curr in symbol.upper() for curr in forex_keywords):
            is_jpy = 'JPY' in symbol.upper()
            pip_size = 0.01 if is_jpy else 0.0001
            decimals = 3 if is_jpy else 5
            sl_pips = float(self.config.get('risk', {}).get('forex_risk', {}).get('stop_loss_pips', 30.0))
            rr = float(self.config.get('risk', {}).get('forex_risk', {}).get('risk_reward_ratio', 2.0))
            tp_dist = sl_pips * rr * pip_size
            sl_dist = sl_pips * pip_size
            if direction == "BUY":
                tp = round(entry_price + tp_dist, decimals)
                sl = round(entry_price - sl_dist, decimals)
            else:
                tp = round(entry_price - tp_dist, decimals)
                sl = round(entry_price + sl_dist, decimals)
            self.log(f"Exit levels for {symbol} {direction} @ {entry_price}: TP={tp} (+{sl_pips*rr:.1f} pips), SL={sl} (-{sl_pips:.1f} pips)")
            return tp, sl

        # Step Index
        if direction == "BUY":
            tp = round(entry_price + self.last_tp, 2)
            sl = round(entry_price - self.last_sl, 2)
        else:  # SELL
            tp = round(entry_price - self.last_tp, 2)
            sl = round(entry_price + self.last_sl, 2)

        self.log(f"Exit levels for {symbol} {direction} @ {entry_price:.2f}: TP={tp:.2f} (+{self.last_tp:.1f} pts), SL={sl:.2f} (-{self.last_sl:.1f} pts)")
        return tp, sl
