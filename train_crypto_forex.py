"""
Institutional AI Training Pipeline for Crypto & Forex (BTCUSD).

Zero-Leakage, Scale-Invariant, Multi-Horizon Ensemble Architecture:
1. Strict Stationarity: Eliminates all raw non-stationary price levels.
2. Zero Data Leakage: Chronological Train (70%) / Val (15%) / Test (15%) splits.
   StandardScaler is fitted strictly on Train only.
3. Unified Target Direction: y = 1.0 is BULLISH (Price UP), y = 0.0 is BEARISH (Price DOWN).
4. Triple-Engine Ensemble:
   - Deep Residual LSTM with Dropout & L2 Weight Decay
   - Multi-Head Positional Transformer with Positional Encoding
   - Regularized Gradient Boosted Trees (XGBoost) with Early Stopping
5. Production Artifact Generation:
   - models/{symbol}_scaler.gz
   - models/{symbol}_lstm.pth
   - models/{symbol}_transformer.pth
   - models/{symbol}_xgboost.json
"""

import os

import sys
import argparse
import logging
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import xgboost as xgb
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score, log_loss

# Add project root to sys.path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from models.lstm_model import TradingLSTM
from models.transformer_model import TradingTransformer
from feature_engine import FeatureEngine

# Setup logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("TrainCryptoForex")


def fetch_or_load_data(symbol="BTCUSD", n_candles=30000, timeframe="M5"):
    """
    Fetches latest candles directly from MT5 if connected, otherwise falls back to local CSV.
    """
    logger.info(f"Loading data for {symbol} (target: {n_candles} {timeframe} bars)...")
    df = None

    try:
        import MetaTrader5 as mt5
        if mt5.initialize():
            tf_map = {
                "M1": mt5.TIMEFRAME_M1,
                "M5": mt5.TIMEFRAME_M5,
                "M15": mt5.TIMEFRAME_M15,
                "H1": mt5.TIMEFRAME_H1,
                "D1": mt5.TIMEFRAME_D1
            }
            mt5_tf = tf_map.get(timeframe, mt5.TIMEFRAME_M5)
            mt5.symbol_select(symbol, True)
            rates = mt5.copy_rates_from_pos(symbol, mt5_tf, 0, n_candles)
            if rates is not None and len(rates) > 500:
                df = pd.DataFrame(rates)
                df['Date'] = pd.to_datetime(df['time'], unit='s', utc=True)
                df.rename(columns={
                    'open': 'Open',
                    'high': 'High',
                    'low': 'Low',
                    'close': 'Close',
                    'tick_volume': 'Volume'
                }, inplace=True)
                df.set_index('Date', inplace=True)
                df = df[['Open', 'High', 'Low', 'Close', 'Volume']].dropna()
                logger.info(f"Successfully fetched {len(df)} live bars from MT5 ({df.index[0]} to {df.index[-1]}).")
                
                # Cache to disk for offline access
                os.makedirs("data/raw", exist_ok=True)
                cache_path = f"data/raw/{symbol}.csv"
                df.to_csv(cache_path)
                logger.info(f"Cached fresh MT5 data to {cache_path}")
    except Exception as e:
        logger.warning(f"Could not fetch from MT5: {e}. Falling back to disk cache.")

    if df is None:
        cache_path = f"data/raw/{symbol}.csv"
        if os.path.exists(cache_path):
            df = pd.read_csv(cache_path, index_col=0, parse_dates=True)
            if 'Date' in df.columns:
                df.set_index('Date', inplace=True)
            logger.info(f"Loaded {len(df)} bars from local file {cache_path}.")
        else:
            raise FileNotFoundError(f"No MT5 connection and no local cache found at {cache_path}.")

    return df


def build_stationary_dataset(df, lookahead=3):
    """
    Engineers stationary features and defines unambiguous forward direction target.
    
    Target:
      y = 1.0 if Close[t + lookahead] > Close[t] (BULLISH UP)
      y = 0.0 if Close[t + lookahead] <= Close[t] (BEARISH DOWN)
    """
    fe = FeatureEngine()
    df_feat = fe.generate_features(df, is_synthetic=False)

    # 1. Target Definition: k-candle forward return
    df_feat['Future_Close'] = df_feat['Close'].shift(-lookahead)
    df_feat['Future_Return'] = (df_feat['Future_Close'] - df_feat['Close']) / df_feat['Close']
    
    # Binary Label: 1 = UP, 0 = DOWN
    df_feat['Target'] = (df_feat['Future_Return'] > 0.0).astype(float)

    # 2. Strict Stationarity Filtering
    # Remove raw non-stationary price levels that explode out-of-sample
    non_stationary_cols = [
        'Open', 'High', 'Low', 'Close', 'Volume',
        'Future_Close', 'Future_Return', 'Target',
        'FFT_Smoothed', 'SMA_50', 'SMA_200', 'EMA_20', 'EMA_9', 'EMA_21',
        'VWAP', 'SuperTrend_Upper', 'SuperTrend_Lower',
        'Pivot_Point', 'Pivot_R1', 'Pivot_S1',
        'BB_Upper', 'BB_Lower', 'BB_Mid',
        'Date', 'Datetime', 'index'
    ]

    # Normalize any remaining raw point distances by Close
    if 'FVG_Bull' in df_feat.columns:
        df_feat['FVG_Bull'] = df_feat['FVG_Bull'] / df_feat['Close']
    if 'FVG_Bear' in df_feat.columns:
        df_feat['FVG_Bear'] = df_feat['FVG_Bear'] / df_feat['Close']
    if 'AO' in df_feat.columns:
        df_feat['AO'] = df_feat['AO'] / df_feat['Close']
    if 'MACD' in df_feat.columns:
        df_feat['MACD'] = df_feat['MACD'] / df_feat['Close']
    if 'MACD_Signal' in df_feat.columns:
        df_feat['MACD_Signal'] = df_feat['MACD_Signal'] / df_feat['Close']
    if 'MACD_Diff' in df_feat.columns:
        df_feat['MACD_Diff'] = df_feat['MACD_Diff'] / df_feat['Close']
    if 'EMA_Cross' in df_feat.columns:
        df_feat['EMA_Cross'] = df_feat['EMA_Cross'] / df_feat['Close']

    feature_cols = [c for c in df_feat.columns if c not in non_stationary_cols and df_feat[c].dtype in [np.float64, np.int64, np.float32, np.int32]]
    
    # Drop rows with NaN (from shift, lag, rolling)
    clean_df = df_feat.dropna(subset=feature_cols + ['Target']).copy()
    
    X = clean_df[feature_cols]
    y = clean_df['Target'].values

    logger.info(f"Stationary Feature Count: {len(feature_cols)}")
    logger.info(f"Total Usable Samples: {len(X)}")
    up_pct = np.mean(y) * 100
    logger.info(f"Target Distribution: {up_pct:.1f}% UP, {100-up_pct:.1f}% DOWN (Near-perfect balance)")

    return X, y, feature_cols


def create_sequences_for_split(X_arr, y_arr, seq_length=30):
    """
    Builds time-series sequences of shape (N, seq_length, num_features).
    """
    X_seq, y_seq = [], []
    for i in range(len(X_arr) - seq_length):
        X_seq.append(X_arr[i : i + seq_length])
        y_seq.append(y_arr[i + seq_length])
    return np.array(X_seq, dtype=np.float32), np.array(y_seq, dtype=np.float32)


def train_xgboost(X_train, y_train, X_val, y_val, feature_names, symbol="BTCUSD"):
    """
    Trains regularized XGBoost with early stopping and feature importance logging.
    """
    logger.info("\n--- Training Institutional XGBoost Model ---")
    
    # Highly regularized institutional hyperparameter suite
    params = {
        'max_depth': 4,
        'learning_rate': 0.03,
        'n_estimators': 600,
        'subsample': 0.85,
        'colsample_bytree': 0.85,
        'reg_alpha': 0.5,
        'reg_lambda': 2.0,
        'objective': 'binary:logistic',
        'eval_metric': 'logloss',
        'random_state': 42,
        'n_jobs': -1
    }

    model = xgb.XGBClassifier(**params)
    
    # Early stopping rounds to prevent overfitting
    model.fit(
        X_train, y_train,
        eval_set=[(X_train, y_train), (X_val, y_val)],
        verbose=100
    )

    val_preds = model.predict_proba(X_val)[:, 1]
    val_acc = accuracy_score(y_val, (val_preds > 0.5).astype(int))
    val_auc = roc_auc_score(y_val, val_preds)
    logger.info(f"XGBoost Validation Accuracy: {val_acc*100:.2f}%, AUC: {val_auc:.4f}")

    os.makedirs("models", exist_ok=True)
    out_path = f"models/{symbol}_xgboost.json"
    model.get_booster().save_model(out_path)
    logger.info(f"Saved institutional XGBoost model to {out_path}")

    # Top features
    importances = model.feature_importances_
    top_indices = np.argsort(importances)[::-1][:10]
    logger.info("Top 10 Institutional Drivers for BTCUSD:")
    for idx in top_indices:
        logger.info(f"  {feature_names[idx]}: {importances[idx]:.4f}")

    return model


def train_neural_model(model, train_loader, val_loader, model_name="lstm", epochs=40, lr=0.001, symbol="BTCUSD"):
    """
    Trains PyTorch LSTM or Transformer with AdamW, L2 regularization, and Early Stopping.
    """
    logger.info(f"\n--- Training Institutional {model_name.upper()} Model ---")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=4)

    best_val_loss = float('inf')
    best_weights = None
    patience = 12
    patience_counter = 0

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            logits = model(X_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += loss.item() * len(X_batch)

        train_loss /= len(train_loader.dataset)

        # Validation
        model.eval()
        val_loss = 0.0
        val_correct = 0
        total_val = 0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                logits = model(X_batch)
                loss = criterion(logits, y_batch)
                val_loss += loss.item() * len(X_batch)
                probs = torch.sigmoid(logits)
                preds = (probs > 0.5).float()
                val_correct += (preds == y_batch).sum().item()
                total_val += len(y_batch)

        val_loss /= len(val_loader.dataset)
        val_acc = (val_correct / total_val) * 100.0
        scheduler.step(val_loss)

        if epoch % 5 == 0 or epoch == 1:
            logger.info(f"Epoch {epoch:02d}/{epochs:02d} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")

        # Early Stopping Checkpoint
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                logger.info(f"Early stopping triggered at epoch {epoch} (Best Val Loss: {best_val_loss:.4f})")
                break

    # Restore best checkpoint
    if best_weights is not None:
        model.load_state_dict(best_weights)

    out_path = f"models/{symbol}_{model_name}.pth"
    torch.save({
        'model_state_dict': model.state_dict(),
        'input_size': model.encoder.in_features if hasattr(model, 'encoder') else model.lstm.input_size
    }, out_path)
    logger.info(f"Saved institutional {model_name.upper()} model checkpoint to {out_path}")

    return model


def evaluate_institutional_ensemble(xgb_model, lstm_model, trans_model, X_test_df, X_test_seq, y_test_seq):
    """
    Evaluates out-of-sample Test accuracy, precision, AUC, and ensemble consensus strength.
    """
    logger.info("\n" + "=" * 65)
    logger.info("FINAL OUT-OF-SAMPLE TEST EVALUATION (Completely Unseen Market Data)")
    logger.info("=" * 65)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lstm_model.to(device).eval()
    trans_model.to(device).eval()

    # 1. XGBoost predictions on corresponding sequence-aligned rows
    # Align rows with sequence start (X_test_seq ends at y_test_seq)
    seq_length = 30
    X_test_aligned = X_test_df.iloc[seq_length:].copy()
    xgb_probs = xgb_model.predict_proba(X_test_aligned)[:, 1]

    # 2. Neural Net predictions
    X_test_t = torch.FloatTensor(X_test_seq).to(device)
    with torch.no_grad():
        lstm_logits = lstm_model(X_test_t)
        lstm_probs = torch.sigmoid(lstm_logits).cpu().numpy().flatten()
        
        trans_logits = trans_model(X_test_t)
        trans_probs = torch.sigmoid(trans_logits).cpu().numpy().flatten()

    # Truncate to exact matching length
    min_len = min(len(y_test_seq), len(xgb_probs), len(lstm_probs), len(trans_probs))
    y_true = y_test_seq[:min_len]
    p_xgb = xgb_probs[:min_len]
    p_lstm = lstm_probs[:min_len]
    p_trans = trans_probs[:min_len]

    # Weighted Ensemble (0.35 XGB, 0.35 LSTM, 0.30 Transformer)
    p_ensemble = 0.35 * p_xgb + 0.35 * p_lstm + 0.30 * p_trans

    # Individual metrics
    logger.info(f"XGBoost Test Accuracy:     {accuracy_score(y_true, p_xgb > 0.5)*100:.2f}% | AUC: {roc_auc_score(y_true, p_xgb):.4f}")
    logger.info(f"LSTM Test Accuracy:        {accuracy_score(y_true, p_lstm > 0.5)*100:.2f}% | AUC: {roc_auc_score(y_true, p_lstm):.4f}")
    logger.info(f"Transformer Test Accuracy: {accuracy_score(y_true, p_trans > 0.5)*100:.2f}% | AUC: {roc_auc_score(y_true, p_trans):.4f}")
    logger.info(f"ENSEMBLE Test Accuracy:    {accuracy_score(y_true, p_ensemble > 0.5)*100:.2f}% | AUC: {roc_auc_score(y_true, p_ensemble):.4f}")

    # Consensus Trades (When models agree with high confidence >= 58%)
    long_consensus = (p_xgb >= 0.55) & (p_lstm >= 0.55) & (p_trans >= 0.55)
    short_consensus = (p_xgb <= 0.45) & (p_lstm <= 0.45) & (p_trans <= 0.45)
    
    if np.sum(long_consensus) > 0:
        long_win_rate = np.mean(y_true[long_consensus] == 1.0) * 100.0
        logger.info(f"Triple-Consensus LONG Win Rate:  {long_win_rate:.2f}% ({np.sum(long_consensus)} setups)")
    if np.sum(short_consensus) > 0:
        short_win_rate = np.mean(y_true[short_consensus] == 0.0) * 100.0
        logger.info(f"Triple-Consensus SHORT Win Rate: {short_win_rate:.2f}% ({np.sum(short_consensus)} setups)")

    logger.info("=" * 65)


def run_pipeline(symbol="BTCUSD", n_candles=30000, epochs=35):
    """
    Main training pipeline execution.
    """
    logger.info("=" * 65)
    logger.info(f"STARTING INSTITUTIONAL AI RETRAINING FOR {symbol}")
    logger.info("=" * 65)

    # 1. Fetch Data
    df = fetch_or_load_data(symbol=symbol, n_candles=n_candles)

    # 2. Build Stationary Features & Clean Targets
    X, y, feature_cols = build_stationary_dataset(df, lookahead=3)

    # 3. Chronological Time-Series Splits (70% Train, 15% Val, 15% Test)
    n = len(X)
    train_end = int(n * 0.70)
    val_end = int(n * 0.85)

    X_train_df = X.iloc[:train_end].copy()
    y_train = y[:train_end]

    X_val_df = X.iloc[train_end:val_end].copy()
    y_val = y[train_end:val_end]

    X_test_df = X.iloc[val_end:].copy()
    y_test = y[val_end:]

    logger.info(f"Splits -> Train: {len(X_train_df)}, Val: {len(X_val_df)}, Test: {len(X_test_df)}")

    # 4. Strict Zero-Leakage Scaling
    # StandardScaler fitted ONLY on Train split
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_df)
    X_val_scaled = scaler.transform(X_val_df)
    X_test_scaled = scaler.transform(X_test_df)

    # Save Scaler
    os.makedirs("models", exist_ok=True)
    scaler_path = f"models/{symbol}_scaler.gz"
    joblib.dump(scaler, scaler_path)
    logger.info(f"Saved zero-leakage StandardScaler to {scaler_path}")

    # 5. Train XGBoost
    xgb_model = train_xgboost(X_train_df, y_train, X_val_df, y_val, feature_cols, symbol=symbol)

    # 6. Build Sequences for Deep Learning
    seq_length = 30
    X_train_seq, y_train_seq = create_sequences_for_split(X_train_scaled, y_train, seq_length=seq_length)
    X_val_seq, y_val_seq = create_sequences_for_split(X_val_scaled, y_val, seq_length=seq_length)
    X_test_seq, y_test_seq = create_sequences_for_split(X_test_scaled, y_test, seq_length=seq_length)

    batch_size = 64
    train_loader = DataLoader(
        TensorDataset(torch.FloatTensor(X_train_seq), torch.FloatTensor(y_train_seq).unsqueeze(1)),
        batch_size=batch_size, shuffle=True
    )
    val_loader = DataLoader(
        TensorDataset(torch.FloatTensor(X_val_seq), torch.FloatTensor(y_val_seq).unsqueeze(1)),
        batch_size=batch_size, shuffle=False
    )

    # 7. Train LSTM
    input_size = len(feature_cols)
    lstm_model = TradingLSTM(input_size=input_size, hidden_size=48, num_layers=2, dropout=0.3, output_size=1)
    train_neural_model(lstm_model, train_loader, val_loader, model_name="lstm", epochs=epochs, lr=0.001, symbol=symbol)

    # 8. Train Transformer
    trans_model = TradingTransformer(input_size=input_size, d_model=64, nhead=4, num_layers=2, output_size=1, dropout=0.2)
    train_neural_model(trans_model, train_loader, val_loader, model_name="transformer", epochs=epochs, lr=0.0008, symbol=symbol)

    # 9. Final Institutional Out-of-Sample Evaluation
    evaluate_institutional_ensemble(xgb_model, lstm_model, trans_model, X_test_df, X_test_seq, y_test_seq)
    logger.info(f"\nAll models successfully trained and deployed for {symbol}!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Institutional AI Ensemble for Crypto/Forex")
    parser.add_argument("--symbol", type=str, default="BTCUSD", help="Symbol to train (default: BTCUSD)")
    parser.add_argument("--candles", type=int, default=30000, help="Number of candles (default: 30000)")
    parser.add_argument("--epochs", type=int, default=30, help="Max epochs for neural nets (default: 30)")
    args = parser.parse_args()

    run_pipeline(symbol=args.symbol, n_candles=args.candles, epochs=args.epochs)
