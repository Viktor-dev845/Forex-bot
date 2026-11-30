"""
Spike-Specific Classifier Training Pipeline
============================================
Trains an LSTM to answer one very specific question:
  "After a confirmed spike on Boom 1000, will the price recover 
   at least MIN_RECOVERY_POINTS within the next MAX_HOLD_CANDLES minutes?"

This maps 1:1 to the Spike Sniper exit logic, making the ML 
directly useful rather than predicting generic up/down direction.
"""

import os
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
import MetaTrader5 as mt5
import json

# -- Config --------------------------------------------------------------------
def _load_config_vals():
    try:
        with open("config.json", "r") as f:
            cfg = json.load(f)
            return (
                cfg.get("risk", {}).get("min_recovery_points", 8),
                cfg.get("risk", {}).get("max_hold_candles_synthetics", 5)
            )
    except Exception:
        return 8, 5

_rec_pts, _hold_candles = _load_config_vals()

SYMBOL           = "Boom 1000 Index"
TIMEFRAME        = mt5.TIMEFRAME_M1
N_CANDLES        = 5000          # How many M1 candles to train on
SEQ_LENGTH       = 30            # How many candles before spike to use as input
MIN_RECOVERY_PTS = _rec_pts      # Points of recovery = trade success (synced with config.json)
MAX_HOLD_CANDLES = _hold_candles # Minutes to check for recovery (synced with config.json)
ATR_SPIKE_MULT   = 3.0           # Spike must be > ATR * this multiplier
MIN_SPIKE_PTS    = 10.0          # Absolute minimum spike size
MODEL_SAVE_PATH  = "models/boom_spike_classifier.pth"
SCALER_SAVE_PATH = "models/boom_spike_classifier_scaler.gz"
EPOCHS           = 80
BATCH_SIZE       = 32
LR               = 0.001

# -- LSTM Architecture (matches existing TradingLSTM) -------------------------
class SpikeLSTM(nn.Module):
    def __init__(self, input_size, hidden_size=64, num_layers=2, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size, hidden_size, num_layers,
            batch_first=True, dropout=dropout if num_layers > 1 else 0.0
        )
        self.bn   = nn.BatchNorm1d(hidden_size)
        self.fc   = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        last    = out[:, -1, :]          # Take last timestep
        last    = self.bn(last)
        return self.fc(last)             # Raw logit — sigmoid applied at inference

# -- Feature Extraction (lightweight — no SMA200 warmup needed) ---------------
def compute_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute a lean set of spike-relevant features.
    All features are strictly causal (no lookahead).
    """
    d = df.copy()
    # Candle body direction & size
    d['Body']        = d['Close'] - d['Open']
    d['Body_Pct']    = d['Body'] / (d['Open'] + 1e-9)
    d['Upper_Wick']  = d['High'] - d[['Open','Close']].max(axis=1)
    d['Lower_Wick']  = d[['Open','Close']].min(axis=1) - d['Low']
    d['Range']       = d['High'] - d['Low']

    # ATR-14 (rolling True Range)
    tr = pd.concat([
        d['High'] - d['Low'],
        (d['High'] - d['Close'].shift(1)).abs(),
        (d['Low']  - d['Close'].shift(1)).abs()
    ], axis=1).max(axis=1)
    d['ATR']         = tr.rolling(14, min_periods=1).mean()
    d['ATR_Pct']     = d['ATR'] / (d['Close'] + 1e-9)

    # Normalised spike magnitude (how big was the spike relative to ATR)
    d['Spike_Mag']   = d['Body'] / (d['ATR'] + 1e-9)

    # RSI-14
    delta  = d['Close'].diff()
    gain   = delta.where(delta > 0, 0).rolling(14, min_periods=1).mean()
    loss   = (-delta.where(delta < 0, 0)).rolling(14, min_periods=1).mean()
    rs     = gain / (loss + 1e-9)
    d['RSI'] = 100 - (100 / (1 + rs))

    # Bollinger %B
    sma20       = d['Close'].rolling(20, min_periods=1).mean()
    std20       = d['Close'].rolling(20, min_periods=1).std().fillna(1e-9)
    bb_up       = sma20 + 2 * std20
    bb_lo       = sma20 - 2 * std20
    d['BB_PctB']= (d['Close'] - bb_lo) / (bb_up - bb_lo + 1e-9)
    d['BB_Width']= (bb_up - bb_lo) / (d['Close'] + 1e-9)

    # Log returns + lags
    d['LogRet']  = np.log(d['Close'] / d['Close'].shift(1).replace(0, np.nan)).fillna(0)
    for lag in [1, 2, 3, 5]:
        d[f'LR_{lag}'] = d['LogRet'].shift(lag).fillna(0)

    # Inter-spike interval proxy: bars since last big candle
    big_body = (d['Body'].abs() > MIN_SPIKE_PTS).astype(int)
    d['Bars_Since_Big'] = big_body.groupby(
        (big_body != big_body.shift()).cumsum()
    ).cumcount()

    # Rolling momentum
    d['Mom_5']   = d['Close'] - d['Close'].shift(5).fillna(d['Close'])
    d['Mom_10']  = d['Close'] - d['Close'].shift(10).fillna(d['Close'])

    # Volume change
    d['Vol_Chg'] = d['Volume'].pct_change().replace([np.inf,-np.inf], 0).fillna(0)

    d.dropna(inplace=True)
    return d

FEATURE_COLS = [
    'Body','Body_Pct','Upper_Wick','Lower_Wick','Range',
    'ATR','ATR_Pct','Spike_Mag',
    'RSI','BB_PctB','BB_Width',
    'LogRet','LR_1','LR_2','LR_3','LR_5',
    'Bars_Since_Big','Mom_5','Mom_10','Vol_Chg'
]

# -- MT5 Data Fetch ------------------------------------------------------------
def fetch_m1_candles(n: int = N_CANDLES) -> pd.DataFrame:
    config = json.load(open("config.json"))
    mt5_cfg = config['brokers']['mt5']

    if not mt5.initialize():
        raise RuntimeError(f"MT5 init failed: {mt5.last_error()}")

    if not mt5.login(int(mt5_cfg['login']), mt5_cfg['password'], mt5_cfg['server']):
        raise RuntimeError(f"MT5 login failed: {mt5.last_error()}")

    rates = mt5.copy_rates_from_pos(SYMBOL, TIMEFRAME, 0, n)
    mt5.shutdown()

    if rates is None or len(rates) == 0:
        raise RuntimeError(f"No data returned for {SYMBOL}")

    df = pd.DataFrame(rates)
    df['time'] = pd.to_datetime(df['time'], unit='s')
    df.set_index('time', inplace=True)
    df.rename(columns={'open':'Open','high':'High','low':'Low',
                       'close':'Close','tick_volume':'Volume'}, inplace=True)
    print(f"Fetched {len(df)} M1 candles for {SYMBOL}")
    return df

# -- Label Generation ----------------------------------------------------------
def identify_spikes_and_label(df: pd.DataFrame):
    """
    Find every spike candle, then label whether the price recovered 
    MIN_RECOVERY_PTS within the next MAX_HOLD_CANDLES minutes.
    
    Returns:
        spike_indices : list of integer positions (iloc) of spike candles
        labels        : list of 1/0 labels (1 = recovery succeeded)
    """
    closes  = df['Close'].values
    opens   = df['Open'].values
    atr_arr = df['ATR'].values

    spike_indices = []
    labels        = []

    for i in range(SEQ_LENGTH, len(df) - MAX_HOLD_CANDLES - 1):
        body = closes[i] - opens[i]
        atr  = atr_arr[i]
        threshold = max(MIN_SPIKE_PTS, atr * ATR_SPIKE_MULT)

        # Only care about upward Boom 1000 spikes (large positive candles)
        if body < threshold:
            continue

        spike_indices.append(i)
        spike_close = closes[i]

        # Check if price drops >= MIN_RECOVERY_PTS in the next MAX_HOLD_CANDLES bars
        recovered = any(
            spike_close - closes[i + k] >= MIN_RECOVERY_PTS
            for k in range(1, MAX_HOLD_CANDLES + 1)
        )
        labels.append(1.0 if recovered else 0.0)

    return spike_indices, labels

# -- Build Sequences -----------------------------------------------------------
def build_sequences(df_feat: pd.DataFrame, spike_indices, labels, feature_cols):
    """
    For each spike at position i, take the SEQ_LENGTH candles BEFORE it 
    as the input sequence. This teaches the model what market conditions 
    precede a successful vs failed recovery.
    """
    from sklearn.preprocessing import StandardScaler
    import joblib

    data = df_feat[feature_cols].values

    # Fit scaler on all data (no future leakage per-sequence — scaler uses global stats)
    scaler = StandardScaler()
    data_scaled = scaler.fit_transform(data)
    joblib.dump(scaler, SCALER_SAVE_PATH)
    print(f"Scaler saved -> {SCALER_SAVE_PATH}")

    X, y = [], []
    for idx, label in zip(spike_indices, labels):
        seq = data_scaled[idx - SEQ_LENGTH : idx]
        if len(seq) == SEQ_LENGTH:
            X.append(seq)
            y.append(label)

    return np.array(X), np.array(y)

# -- Training ------------------------------------------------------------------
def train():
    print("=" * 55)
    print("  Boom 1000 Spike Recovery Classifier — Training")
    print("=" * 55)

    # 1. Fetch data
    print("\n[1/5] Fetching M1 candles from MT5...")
    df_raw  = fetch_m1_candles(N_CANDLES)

    # 2. Feature engineering
    print("[2/5] Computing features...")
    df_feat = compute_features(df_raw)

    # 3. Label spikes
    print("[3/5] Identifying spikes & labelling recovery...")
    spike_indices, labels = identify_spikes_and_label(df_feat)
    print(f"      Found {len(spike_indices)} spike events")
    if len(spike_indices) < 30:
        print("Not enough spikes to train on (<30). Exiting.")
        return

    recovery_rate = np.mean(labels)
    print(f"      Recovery rate: {recovery_rate*100:.1f}% (Label=1 means recovery succeeded)")

    # 4. Build sequences
    print("[4/5] Building input sequences...")
    X, y = build_sequences(df_feat, spike_indices, labels, FEATURE_COLS)
    print(f"      Dataset: {X.shape[0]} spike sequences, {X.shape[2]} features each")

    # Time-series split (no shuffle)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, shuffle=False)

    X_tr_t = torch.FloatTensor(X_tr)
    y_tr_t = torch.FloatTensor(y_tr).unsqueeze(1)
    X_te_t = torch.FloatTensor(X_te)
    y_te_t = torch.FloatTensor(y_te).unsqueeze(1)

    loader = DataLoader(TensorDataset(X_tr_t, y_tr_t), batch_size=BATCH_SIZE, shuffle=True)

    # 5. Model
    print(f"[5/5] Training SpikeLSTM for up to {EPOCHS} epochs...")
    input_size = X.shape[2]
    model      = SpikeLSTM(input_size=input_size, hidden_size=64, num_layers=2, dropout=0.3)

    # Class-weighted loss (recovery may be more/less common)
    pos_w     = torch.tensor([(1 - recovery_rate) / (recovery_rate + 1e-9)])
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-2)
    sched     = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)

    best_loss, best_state, patience_ctr = float('inf'), None, 0
    patience = 15

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        for bX, by in loader:
            optimizer.zero_grad()
            loss = criterion(model(bX), by)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(X_te_t), y_te_t).item()

        sched.step(val_loss)

        if val_loss < best_loss:
            best_loss   = val_loss
            best_state  = {k: v.clone() for k, v in model.state_dict().items()}
            patience_ctr = 0
        else:
            patience_ctr += 1

        if (epoch + 1) % 10 == 0:
            print(f"  Epoch {epoch+1:03d} | Train Loss: {total_loss/len(loader):.4f} | Val Loss: {val_loss:.4f} | Patience: {patience_ctr}/{patience}")

        if patience_ctr >= patience:
            print(f"  Early stopping at epoch {epoch+1}")
            break

    # Evaluate
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        probs = torch.sigmoid(model(X_te_t))
        preds = (probs > 0.5).float()
        acc   = (preds == y_te_t).float().mean().item()

    print(f"\n  [OK] Test Accuracy: {acc*100:.2f}%")
    print(f"  [OK] (Previous generic LSTM baseline: 54.24%)")

    # Save
    os.makedirs("models", exist_ok=True)
    torch.save({
        'model_state_dict': best_state,
        'input_size':       input_size,
        'seq_length':       SEQ_LENGTH,
        'feature_cols':     FEATURE_COLS,
        'accuracy':         acc,
        'recovery_rate':    recovery_rate,
        'min_recovery_pts': MIN_RECOVERY_PTS,
        'max_hold_candles': MAX_HOLD_CANDLES,
    }, MODEL_SAVE_PATH)
    print(f"  [OK] Model saved -> {MODEL_SAVE_PATH}")
    return acc

if __name__ == "__main__":
    result = train()
    if result is None:
        raise SystemExit(1)
