"""
Integration Script: Connect BoomCrashAntiSpikeStrategy to trading_bot.py
"""
import re

with open('Forex-bot/trading_bot.py', 'r', encoding='utf-8') as f:
    content = f.read()

start_marker = '        # ========== SPIKE SNIPER & ANTI-CLUSTER SHIELD =========='
end_marker = '        # ========== INSTITUTIONAL STRATEGY SUITE (SMC + BREAK/RETEST + ORDER BLOCKS) =========='

idx1 = content.find(start_marker)
idx2 = content.find(end_marker)

assert idx1 != -1, "start_marker not found!"
assert idx2 != -1, "end_marker not found!"
assert idx1 < idx2, "start_marker after end_marker!"

new_eval_block = '''        # ========== SPIKE SNIPER & ANTI-CLUSTER SHIELD (BOOM & CRASH 1000) ==========
        is_synthetic_spike_asset = ("BOOM" in symbol.upper() or "CRASH" in symbol.upper())
        if action is None and not position_info and is_synthetic_spike_asset:
            sym_up = symbol.upper()
            df_m1 = getattr(self, 'm1_data_map', {}).get(symbol)
            df_h1 = getattr(self, 'h1_data_map', {}).get(symbol)

            sig = self.boom_crash_strategy.analyze_m5_candle(
                symbol=symbol,
                df_m5=df,
                df_m1=df_m1,
                df_h1=df_h1,
                current_price=current_price
            )

            if sig.signal_type == AntiSpikeSignalType.ENTER_SELL:
                recovery_prob = 0.60
                if self.spike_classifier is not None and df_m1 is not None and len(df_m1) >= 30:
                    try:
                        recovery_prob = self.spike_classifier.predict_recovery(df_m1)
                    except Exception as e:
                        self.monitor.logger.warning(f"[{symbol}] ML Classifier evaluation note: {e}")

                gate_threshold = float(self.config.get('risk', {}).get('spike_ml_confidence_threshold', 0.52))
                if recovery_prob >= gate_threshold:
                    self.monitor.logger.info(
                        f"[{symbol}] *** ANTI-SPIKE SNIPE TRIGGERED (3:50 COUNTDOWN): {sig.reason} | ML Recovery Prob={recovery_prob*100:.1f}%"
                    )
                    self.last_spike_peak[symbol] = sig.spike_extreme
                    action = TradeAction.GO_SHORT
                else:
                    self.monitor.logger.info(
                        f"[{symbol}] Anti-Spike setup valid, but ML gate rejected: {recovery_prob*100:.1f}% vs {gate_threshold*100:.0f}%. WAITING."
                    )
                    action = TradeAction.DO_NOTHING

            elif sig.signal_type == AntiSpikeSignalType.ENTER_BUY:
                self.monitor.logger.info(
                    f"[{symbol}] *** ANTI-SPIKE SNIPE TRIGGERED (3:50 COUNTDOWN): {sig.reason}"
                )
                self.last_spike_peak[symbol] = sig.spike_extreme
                action = TradeAction.GO_LONG

            else:
                if "Outside 3:50 entry window" not in sig.reason:
                    self.monitor.logger.info(f"[{symbol}] Anti-Cluster Shield: {sig.reason}")
                action = TradeAction.DO_NOTHING

'''

content = content[:idx1] + new_eval_block + content[idx2:]

# Now update the exit block
old_exit_block = '''                    if is_spike_asset:
                        min_rec = float(self.config.get('risk', {}).get('min_recovery_points', 8.0))
                        max_hold_secs = float(self.config.get('risk', {}).get('max_hold_candles_synthetics', 5)) * 60
                        elapsed_secs = time.time() - position_info.get('entry_time', time.time())'''

new_exit_block = '''                    if is_spike_asset:
                        # 1. Evaluate strategy timed 00:59 exit or SL hit
                        should_strat_exit, strat_reason = self.boom_crash_strategy.should_exit(
                            symbol=symbol,
                            position_side=position_side,
                            entry_price=entry_p,
                            current_price=current_price,
                            stop_loss=sl_price,
                            take_profit=tp_price
                        )
                        if should_strat_exit:
                            should_close = True
                            exit_reason = strat_reason
                        min_rec = float(self.config.get('risk', {}).get('min_recovery_points', 8.0))
                        max_hold_secs = float(self.config.get('risk', {}).get('max_hold_candles_synthetics', 5)) * 60
                        elapsed_secs = time.time() - position_info.get('entry_time', time.time())'''

assert old_exit_block in content, "Old exit block not found!"
content = content.replace(old_exit_block, new_exit_block, 1)

with open('Forex-bot/trading_bot.py', 'w', encoding='utf-8') as f:
    f.write(content)

print("trading_bot.py updated successfully!")
