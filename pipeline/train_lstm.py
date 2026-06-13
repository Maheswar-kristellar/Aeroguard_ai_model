# ============================================================
# SOC AI/ML Pipeline - LSTM (Sequential Anomaly Detection)
# ============================================================

import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import joblib
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DATA_PROCESSED, MODELS_DIR, LSTM_CONFIG

MODEL_PATH = os.path.join(MODELS_DIR, "lstm", "lstm_model.pt")
os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# MODEL ARCHITECTURE
# ============================================================

class SOC_LSTM(nn.Module):
    def __init__(self, input_size, hidden_size=64, num_layers=2, output_features=32):
        super(SOC_LSTM, self).__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=LSTM_CONFIG["dropout"],
            bidirectional=False,
        )
        self.batch_norm = nn.BatchNorm1d(hidden_size)
        self.fc_features = nn.Linear(hidden_size, output_features)
        self.fc_classify  = nn.Linear(output_features, 1)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)

    def forward(self, x, return_features=False):
        # x: (batch, seq_len, input_size)
        lstm_out, (hn, cn) = self.lstm(x)
        last_out = lstm_out[:, -1, :]           # Last timestep
        normed   = self.batch_norm(last_out)
        features = self.relu(self.fc_features(normed))
        features = self.dropout(features)

        if return_features:
            return features                     # (batch, 32) for XGBoost

        logits = self.fc_classify(features)     # (batch, 1)
        return logits.squeeze(-1)


# ============================================================
# TRAIN
# ============================================================

def train_lstm(X_seq, y_seq=None):
    print("\n" + "=" * 60)
    print("  Training LSTM")
    print("=" * 60)
    print(f"   Device: {DEVICE}")
    print(f"   Sequence shape: {X_seq.shape}")

    cfg = LSTM_CONFIG
    input_size = X_seq.shape[2]

    model = SOC_LSTM(
        input_size=input_size,
        hidden_size=cfg["hidden_size"],
        num_layers=cfg["num_layers"],
        output_features=cfg["output_features"],
    ).to(DEVICE)

    # If no labels, use reconstruction-based unsupervised training
    if y_seq is None:
        print("   No labels — using unsupervised reconstruction training")
        _train_autoencoder(model, X_seq, cfg)
    else:
        print("   Labels provided — supervised sequence classification")
        _train_supervised(model, X_seq, y_seq, cfg)

    torch.save(model.state_dict(), MODEL_PATH)
    print(f"\n   [OK] LSTM model saved to {MODEL_PATH}")
    return model


def _train_supervised(model, X_seq, y_seq, cfg):
    X_tensor = torch.FloatTensor(X_seq).to(DEVICE)
    y_tensor = torch.FloatTensor(y_seq).to(DEVICE)

    dataset = TensorDataset(X_tensor, y_tensor)
    loader  = DataLoader(dataset, batch_size=cfg["batch_size"], shuffle=True)

    pos_weight = torch.tensor([cfg["pos_weight"]]).to(DEVICE)
    criterion  = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer  = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"])
    scheduler  = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

    for epoch in range(cfg["epochs"]):
        model.train()
        total_loss = 0
        for X_batch, y_batch in loader:
            optimizer.zero_grad()
            logits = model(X_batch)
            loss   = criterion(logits, y_batch)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item()

        scheduler.step()
        avg_loss = total_loss / len(loader)
        if (epoch + 1) % 5 == 0:
            print(f"   Epoch [{epoch+1}/{cfg['epochs']}]  Loss: {avg_loss:.4f}  LR: {scheduler.get_last_lr()[0]:.6f}")


def _train_autoencoder(model, X_seq, cfg):
    """Unsupervised: train LSTM to reconstruct normal sequences."""
    X_tensor = torch.FloatTensor(X_seq).to(DEVICE)
    dataset  = TensorDataset(X_tensor)
    loader   = DataLoader(dataset, batch_size=cfg["batch_size"], shuffle=True)

    # Add a reconstruction decoder head temporarily
    input_size = X_seq.shape[2]
    decoder = nn.Linear(cfg["output_features"], input_size).to(DEVICE)
    criterion = nn.MSELoss()
    params    = list(model.parameters()) + list(decoder.parameters())
    optimizer = torch.optim.Adam(params, lr=cfg["learning_rate"])

    for epoch in range(cfg["epochs"]):
        model.train()
        total_loss = 0
        for (X_batch,) in loader:
            optimizer.zero_grad()
            features     = model(X_batch, return_features=True)
            reconstructed = decoder(features)
            # Compare with last timestep of sequence
            target = X_batch[:, -1, :]
            loss   = criterion(reconstructed, target)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        if (epoch + 1) % 5 == 0:
            print(f"   Epoch [{epoch+1}/{cfg['epochs']}]  Reconstruction Loss: {total_loss/len(loader):.4f}")


# ============================================================
# EXTRACT FEATURES FOR XGBOOST
# ============================================================

def extract_lstm_features(X_seq, model=None):
    """Extract 32 learned features per sequence for XGBoost."""
    if model is None:
        cfg = LSTM_CONFIG
        input_size = X_seq.shape[2]
        model = SOC_LSTM(
            input_size=input_size,
            hidden_size=cfg["hidden_size"],
            num_layers=cfg["num_layers"],
            output_features=cfg["output_features"],
        ).to(DEVICE)
        model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))

    model.eval()
    X_tensor = torch.FloatTensor(X_seq).to(DEVICE)
    features_list = []

    with torch.no_grad():
        for i in range(0, len(X_tensor), 256):
            batch   = X_tensor[i: i + 256]
            feats   = model(batch, return_features=True)
            features_list.append(np.asarray(feats.cpu().tolist(), dtype=np.float32))

    return np.vstack(features_list)  # (n, 32)


# ============================================================
# MAIN
# ============================================================

def run_lstm():
    print("\nLoading log sequences...")
    seq_path = os.path.join(DATA_PROCESSED, "log_sequences.npy")

    if not os.path.exists(seq_path):
        print("   No log sequences found. Run preprocess.py first.")
        return None

    X_seq = np.load(seq_path)
    print(f"   Loaded sequences: {X_seq.shape}")

    model = train_lstm(X_seq, y_seq=None)

    # Extract and save features
    features = extract_lstm_features(X_seq, model)
    np.save(os.path.join(DATA_PROCESSED, "lstm_features.npy"), features)
    print(f"\n   [OK] LSTM features saved: {features.shape}")
    return model, features


if __name__ == "__main__":
    run_lstm()
