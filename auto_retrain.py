"""
Auto-Retrainer — Background 24-Hour Retraining Scheduler
==========================================================
Runs as a silent daemon thread inside the trading bot.
Every 24 hours it:
  1. Fetches the latest 5,000 M1 candles from MT5
  2. Retrains the spike classifier on fresh data
  3. Saves new weights — bot picks them up automatically

Zero manual intervention required.
"""

import threading
import time
import logging
import os
import sys

logger = logging.getLogger("auto_retrain")

RETRAIN_INTERVAL_HOURS = 24        # How often to retrain
MODEL_PATH             = "models/boom_spike_classifier.pth"


class RetrainScheduler:
    """
    Launch with start(). Runs as a background daemon thread.
    Does not interrupt live trading — retraining happens in a separate thread.
    """

    def __init__(self, interval_hours: float = RETRAIN_INTERVAL_HOURS):
        self.interval_seconds = interval_hours * 3600
        self._thread          = None
        self._stop_event      = threading.Event()
        self._retrain_count   = 0

    def start(self):
        """Launch the background retraining scheduler."""
        self._thread = threading.Thread(
            target=self._run,
            name="SpikeClassifierRetrainer",
            daemon=True          # Dies automatically when the bot stops
        )
        self._thread.start()
        logger.info(
            f"[AUTO-RETRAIN] Scheduler started. "
            f"First retrain in {self.interval_seconds/3600:.0f}h."
        )

    def stop(self):
        """Signal the scheduler to stop gracefully."""
        self._stop_event.set()
        logger.info("[AUTO-RETRAIN] Scheduler stopping.")

    def _run(self):
        """Main scheduler loop — sleeps between retraining cycles."""
        # Wait the full interval before the first retrain
        # (model was just trained at startup)
        self._stop_event.wait(timeout=self.interval_seconds)

        while not self._stop_event.is_set():
            self._do_retrain()
            self._stop_event.wait(timeout=self.interval_seconds)

    def _do_retrain(self):
        """Execute one retraining cycle."""
        self._retrain_count += 1
        logger.info(
            f"[AUTO-RETRAIN] ─── Cycle #{self._retrain_count} starting ───"
        )

        try:
            # Import here to avoid circular imports at module load time
            import spike_classifier_train as sct

            logger.info("[AUTO-RETRAIN] Fetching latest candles from MT5...")
            df_raw  = sct.fetch_m1_candles(sct.N_CANDLES)

            logger.info("[AUTO-RETRAIN] Computing features...")
            df_feat = sct.compute_features(df_raw)

            logger.info("[AUTO-RETRAIN] Identifying spikes & labelling...")
            spike_indices, labels = sct.identify_spikes_and_label(df_feat)
            logger.info(f"[AUTO-RETRAIN] Found {len(spike_indices)} spike events")

            if len(spike_indices) < 30:
                logger.warning(
                    "[AUTO-RETRAIN] Too few spikes (<30) to retrain. Skipping cycle."
                )
                return

            logger.info("[AUTO-RETRAIN] Building sequences...")
            X, y = sct.build_sequences(
                df_feat, spike_indices, labels, sct.FEATURE_COLS
            )

            logger.info(f"[AUTO-RETRAIN] Training on {len(X)} sequences...")
            # Call the core training logic directly
            acc = sct.train()

            if acc is not None:
                logger.info(
                    f"[AUTO-RETRAIN] ✓ Retraining complete. "
                    f"New accuracy: {acc*100:.2f}%. "
                    f"Model saved → {MODEL_PATH}"
                )
            else:
                logger.warning("[AUTO-RETRAIN] Training returned None. Model unchanged.")

        except Exception as e:
            logger.error(
                f"[AUTO-RETRAIN] ✗ Retraining failed (will retry next cycle): {e}",
                exc_info=True
            )


# ── Spike Classifier Inference Helper ────────────────────────────────────────

class SpikeClassifier:
    """
    Lightweight inference wrapper.  
    Loaded once on bot startup; used to gate Spike Sniper entries.
    """

    def __init__(self, model_path: str = MODEL_PATH):
        self.model_path  = model_path
        self.model       = None
        self.scaler      = None
        self.feature_cols = None
        self.seq_length  = 30
        self._loaded     = False
        self._load()

    def _load(self):
        """Load model weights and scaler from disk."""
        import torch
        import joblib
        import spike_classifier_train as sct

        if not os.path.exists(self.model_path):
            logger.warning(
                f"[SPIKE GATE] Model not found at {self.model_path}. "
                "Run spike_classifier_train.py first. Gate will be OPEN (no filtering)."
            )
            return

        try:
            checkpoint          = torch.load(self.model_path, weights_only=False)
            input_size          = checkpoint['input_size']
            self.feature_cols   = checkpoint['feature_cols']
            self.seq_length     = checkpoint['seq_length']

            self.model = sct.SpikeLSTM(
                input_size=input_size, hidden_size=64, num_layers=2, dropout=0.0
            )
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.model.eval()

            scaler_path = "models/boom_spike_classifier_scaler.gz"
            if os.path.exists(scaler_path):
                self.scaler = joblib.load(scaler_path)

            self._loaded = True
            acc = checkpoint.get('accuracy', 0) * 100
            logger.info(
                f"[SPIKE GATE] Classifier loaded. "
                f"Trained accuracy: {acc:.2f}%"
            )
        except Exception as e:
            logger.error(f"[SPIKE GATE] Failed to load classifier: {e}")

    def reload(self):
        """Hot-reload weights after auto-retrain updates the model file."""
        logger.info("[SPIKE GATE] Reloading model weights...")
        self._loaded = False
        self.model   = None
        self._load()

    def predict_recovery(self, df_m1) -> float:
        """
        Given the last SEQ_LENGTH M1 candles (as a DataFrame),
        return the probability [0.0 – 1.0] that the price will 
        recover MIN_RECOVERY_PTS in the next MAX_HOLD_CANDLES minutes.

        Returns 0.5 (neutral / gate open) if model is not loaded.
        """
        if not self._loaded or self.model is None:
            return 0.5   # Gate open — no model

        try:
            import torch
            import spike_classifier_train as sct

            df_feat = sct.compute_features(df_m1.copy())

            # Need at least SEQ_LENGTH rows after feature computation
            if len(df_feat) < self.seq_length:
                return 0.5

            seq_raw = df_feat[self.feature_cols].values[-self.seq_length:]

            if self.scaler is not None:
                seq_scaled = self.scaler.transform(seq_raw)
            else:
                seq_scaled = seq_raw

            x     = torch.FloatTensor(seq_scaled).unsqueeze(0)   # shape (1, seq, features)
            with torch.no_grad():
                logit = self.model(x)
                prob  = torch.sigmoid(logit).item()

            return prob

        except Exception as e:
            logger.error(f"[SPIKE GATE] Inference error: {e}")
            return 0.5   # Fail open — don't block trading on error


if __name__ == "__main__":
    # Quick smoke test
    logging.basicConfig(level=logging.INFO)
    classifier = SpikeClassifier()
    print(f"Classifier loaded: {classifier._loaded}")

    scheduler = RetrainScheduler(interval_hours=0.001)  # ~3.6 seconds for testing
    scheduler.start()
    time.sleep(5)
    scheduler.stop()
    print("Smoke test complete.")
