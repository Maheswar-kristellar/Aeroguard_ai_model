# ============================================================
# SOC AI/ML Pipeline - Isolation Forest (Anomaly Detection)
# ============================================================

import os
import numpy as np
import joblib
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DATA_PROCESSED, MODELS_DIR, IF_CONFIG

MODEL_PATH = os.path.join(MODELS_DIR, "isolation_forest", "iso_forest.pkl")
os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)


# ============================================================
# TRAIN
# ============================================================

def train_isolation_forest(X_train, y_train=None):
    print("\n" + "=" * 60)
    print("  Training Isolation Forest")
    print("=" * 60)

    # Train ONLY on normal traffic (unsupervised best practice)
    if y_train is not None:
        X_normal = X_train[y_train == 0]
        print(f"   Training on normal traffic only: {X_normal.shape}")
    else:
        X_normal = X_train
        print(f"   Training on all data: {X_normal.shape}")

    model = IsolationForest(**IF_CONFIG)
    model.fit(X_normal)

    joblib.dump(model, MODEL_PATH)
    print(f"   [OK] Model saved to {MODEL_PATH}")
    return model


# ============================================================
# EVALUATE
# ============================================================

def evaluate_isolation_forest(model, X_test, y_test):
    print("\n   Evaluating Isolation Forest...")

    # Raw anomaly scores (lower = more anomalous)
    scores = model.decision_function(X_test)

    # Predictions: -1 = anomaly, 1 = normal → convert to 0/1
    preds_raw = model.predict(X_test)
    preds = (preds_raw == -1).astype(int)

    # Normalize scores to 0-1 range (higher = more anomalous)
    scores_normalized = 1 - (scores - scores.min()) / (scores.max() - scores.min() + 1e-9)

    # Binarize labels for evaluation (0=normal, anything else=attack)
    y_test_binary = (y_test > 0).astype(int)

    print("\n   Classification Report:")
    print(classification_report(y_test_binary, preds, target_names=["Normal", "Attack"]))

    try:
        auc = roc_auc_score(y_test_binary, scores_normalized)
        print(f"   AUC-ROC: {auc:.4f}")
    except Exception:
        auc = None

    print(f"\n   Confusion Matrix:")
    cm = confusion_matrix(y_test_binary, preds)
    print(f"   TN={cm[0,0]} FP={cm[0,1]} FN={cm[1,0]} TP={cm[1,1]}")

    return scores_normalized, preds


# ============================================================
# SCORE NEW DATA
# ============================================================

def get_anomaly_scores(X):
    """Return anomaly scores (0-1) for new data. Higher = more suspicious."""
    model = joblib.load(MODEL_PATH)
    scores = model.decision_function(X)
    scores_normalized = 1 - (scores - scores.min()) / (scores.max() - scores.min() + 1e-9)
    return scores_normalized


# ============================================================
# MAIN
# ============================================================

def run_isolation_forest():
    print("\nLoading preprocessed data...")
    X_train = np.load(os.path.join(DATA_PROCESSED, "X_train.npy"))
    X_test  = np.load(os.path.join(DATA_PROCESSED, "X_test.npy"))
    y_train = np.load(os.path.join(DATA_PROCESSED, "y_train.npy"))
    y_test  = np.load(os.path.join(DATA_PROCESSED, "y_test.npy"))

    model = train_isolation_forest(X_train, y_train)
    scores, preds = evaluate_isolation_forest(model, X_test, y_test)

    # Save scores for XGBoost input
    np.save(os.path.join(DATA_PROCESSED, "if_scores_test.npy"), scores)
    print("\n   [OK] Anomaly scores saved for XGBoost pipeline")
    return model, scores


if __name__ == "__main__":
    run_isolation_forest()
