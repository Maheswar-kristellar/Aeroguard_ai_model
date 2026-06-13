# ============================================================
# SOC AI/ML - Model Tester (Final Fixed Version)
# ============================================================

import os
import sys
import numpy as np

SOC_PATH = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SOC_PATH)

print("\n" + "="*60)
print("  SOC AI/ML MODEL TESTER")
print("="*60)

import joblib
import torch
from pipeline.train_lstm import SOC_LSTM, LSTM_CONFIG
from config import MODELS_DIR, DATA_PROCESSED, THRESHOLDS

DEVICE = torch.device("cpu")

# Load models
IF_MODEL  = joblib.load(os.path.join(MODELS_DIR, "isolation_forest", "iso_forest.pkl"))
XGB_MODEL = joblib.load(os.path.join(MODELS_DIR, "xgboost", "xgb_model.pkl"))
SCALER    = joblib.load(os.path.join(DATA_PROCESSED, "scaler.pkl"))
FEATURE_NAMES = joblib.load(os.path.join(DATA_PROCESSED, "feature_names.pkl"))

LSTM_MODEL = SOC_LSTM(
    input_size=LSTM_CONFIG["input_size"],
    hidden_size=LSTM_CONFIG["hidden_size"],
    num_layers=LSTM_CONFIG["num_layers"],
    output_features=LSTM_CONFIG["output_features"],
).to(DEVICE)
LSTM_MODEL.load_state_dict(torch.load(
    os.path.join(MODELS_DIR, "lstm", "lstm_model.pt"),
    map_location=DEVICE
))
LSTM_MODEL.eval()

thresh_path = os.path.join(MODELS_DIR, "xgboost", "optimal_threshold.pkl")
THRESHOLD = joblib.load(thresh_path) if os.path.exists(thresh_path) else 0.5

IF_FEATURES  = IF_MODEL.n_features_in_
XGB_FEATURES = XGB_MODEL.n_features_in_

print(f"✅ All models loaded! Threshold: {THRESHOLD:.4f}")
print(f"   Isolation Forest expects: {IF_FEATURES} features")
print(f"   XGBoost expects:          {XGB_FEATURES} features")
print(f"   Feature names count:      {len(FEATURE_NAMES)}")


# ── Find correct X_test file ──────────────────────────────
def find_correct_xtest():
    """Find X_test file with correct number of features."""
    candidates = [
        ("X_test.npy",         "y_test.npy"),
        ("ids2018_X_test.npy", "ids2018_y_test.npy"),
        ("iot_X_test.npy",     "iot_y_test.npy"),
    ]
    for x_file, y_file in candidates:
        x_path = os.path.join(DATA_PROCESSED, x_file)
        y_path = os.path.join(DATA_PROCESSED, y_file)
        if os.path.exists(x_path) and os.path.exists(y_path):
            X = np.load(x_path)
            y = np.load(y_path)
            if X.shape[1] == IF_FEATURES:
                print(f"   Using: {x_file} ({X.shape})")
                return X, y
    return None, None

X_test, y_test = find_correct_xtest()
if X_test is None:
    print("❌ No matching X_test file found!")
    sys.exit(1)


# ── Core scorer ───────────────────────────────────────────
def score_raw(X_scaled):
    # IF score
    raw_if   = IF_MODEL.decision_function(X_scaled)
    if_score = float(1 - (raw_if[0] + 0.5))
    if_score = max(0.0, min(1.0, if_score))

    # LSTM features
    seq = np.zeros((1, 30, LSTM_CONFIG["input_size"]), dtype=np.float32)
    with torch.no_grad():
        lstm_feats = np.asarray(
            LSTM_MODEL(torch.FloatTensor(seq), return_features=True).tolist(),
            dtype=np.float32,
        )

    # Combine all features
    X_combined = np.hstack([X_scaled, [[if_score]], lstm_feats])

    # Pad to XGBoost expected size
    if X_combined.shape[1] < XGB_FEATURES:
        pad = np.zeros((1, XGB_FEATURES - X_combined.shape[1]))
        X_combined = np.hstack([X_combined, pad])
    X_combined = X_combined[:, :XGB_FEATURES]

    risk_score = float(XGB_MODEL.predict_proba(X_combined)[0, 1])

    if risk_score >= THRESHOLDS["critical"]:   label, icon = "CRITICAL", "🔴"
    elif risk_score >= THRESHOLDS["high"]:     label, icon = "HIGH",     "🟠"
    elif risk_score >= THRESHOLDS["medium"]:   label, icon = "MEDIUM",   "🟡"
    elif risk_score >= THRESHOLDS["low"]:      label, icon = "LOW",      "🟢"
    else:                                      label, icon = "NORMAL",   "⚪"

    return risk_score, label, icon, if_score


def print_result(name, risk_score, label, icon, if_score, expected):
    correct = "✅" if label in ["NORMAL"] and expected == "NORMAL" else \
              "✅" if label in ["HIGH", "CRITICAL", "MEDIUM"] and expected == "ATTACK" else "⚠️ "
    print(f"  {correct} {icon} {label:8s} score={risk_score:.4f} "
          f"if={if_score:.3f}  [{name}]")


# ============================================================
# TEST 1 — REAL NORMAL SAMPLES
# ============================================================

print("\n" + "─"*60)
print("TEST 1 — REAL NORMAL SAMPLES (expect NORMAL)")
print("─"*60)

normal_idx = np.where((y_test == 0))[0][:10]
print(f"\n  Testing {len(normal_idx)} normal samples:")
for i, idx in enumerate(normal_idx):
    X = X_test[idx].reshape(1, -1)
    risk_score, label, icon, if_score = score_raw(X)
    print_result(f"Normal {i+1}", risk_score, label, icon, if_score, "NORMAL")


# ============================================================
# TEST 2 — REAL ATTACK SAMPLES
# ============================================================

print("\n" + "─"*60)
print("TEST 2 — REAL ATTACK SAMPLES (expect CRITICAL/HIGH)")
print("─"*60)

attack_idx = np.where((y_test > 0))[0][:10]
print(f"\n  Testing {len(attack_idx)} attack samples:")
for i, idx in enumerate(attack_idx):
    X = X_test[idx].reshape(1, -1)
    risk_score, label, icon, if_score = score_raw(X)
    attack_type = int(y_test[idx])
    print_result(f"Attack type={attack_type}", risk_score, label, icon, if_score, "ATTACK")


# ============================================================
# TEST 3 — BULK ACCURACY (500 samples)
# ============================================================

print("\n" + "─"*60)
print("TEST 3 — BULK ACCURACY (500 real samples)")
print("─"*60)

np.random.seed(42)
sample_size = min(500, len(X_test))
indices  = np.random.choice(len(X_test), sample_size, replace=False)
X_sample = X_test[indices]
y_sample = (y_test[indices] > 0).astype(int)

tp = fp = tn = fn = 0

for i in range(len(X_sample)):
    X = X_sample[i].reshape(1, -1)
    risk_score, label, icon, if_score = score_raw(X)
    pred = 1 if risk_score >= THRESHOLD else 0
    true = y_sample[i]
    if pred == 1 and true == 1: tp += 1
    if pred == 1 and true == 0: fp += 1
    if pred == 0 and true == 0: tn += 1
    if pred == 0 and true == 1: fn += 1

accuracy  = (tp + tn) / sample_size * 100
precision = tp / (tp + fp + 1e-9) * 100
recall    = tp / (tp + fn + 1e-9) * 100
f1        = 2 * precision * recall / (precision + recall + 1e-9)

print(f"""
  Results on {sample_size} real samples:
  ┌─────────────────────────────┐
  │ Accuracy:   {accuracy:6.1f}%         │
  │ Precision:  {precision:6.1f}%         │
  │ Recall:     {recall:6.1f}%         │
  │ F1-Score:   {f1:6.1f}%         │
  └─────────────────────────────┘

  Confusion Matrix:
    TN={tn:5d}  FP={fp:5d}  (normal traffic)
    FN={fn:5d}  TP={tp:5d}  (attack traffic)

  Sample: {(y_sample==0).sum()} normal, {(y_sample==1).sum()} attacks
""")


# ============================================================
# TEST 4 — FEATURE MAP (for your consumer.py)
# ============================================================

print("─"*60)
print("TEST 4 — FEATURE NAMES (use these in consumer.py)")
print("─"*60)
print(f"\n  Your {len(FEATURE_NAMES)} features in correct order:")
for i, name in enumerate(FEATURE_NAMES):
    print(f"    [{i:2d}] {name}")


# ============================================================
# FINAL VERDICT
# ============================================================

print("\n" + "="*60)
verdict = "🏆 EXCELLENT" if recall > 90 else "✅ GOOD" if recall > 70 else "⚠️  NEEDS TUNING"
print(f"  VERDICT: {verdict}")
print(f"  Model catches {recall:.1f}% of attacks")
print(f"  False alarm rate: {fp/(fp+tn+1e-9)*100:.1f}%")
print("="*60)
