# ============================================================
# SOC AI/ML Pipeline - XGBoost (Final Risk Classifier)
# ============================================================

import os
import numpy as np
import joblib
import xgboost as xgb
try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    print("⚠️  SHAP not installed — run: pip install shap")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    roc_auc_score, classification_report,
    confusion_matrix, precision_recall_curve
)
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DATA_PROCESSED, MODELS_DIR, XGB_CONFIG, THRESHOLDS

MODEL_PATH = os.path.join(MODELS_DIR, "xgboost", "xgb_model.pkl")
os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)


# ============================================================
# COMBINE ALL FEATURES
# ============================================================

def combine_features(X_tabular, if_scores=None, lstm_features=None):
    """
    Combine tabular features + Isolation Forest scores + LSTM features
    into a single feature matrix for XGBoost.
    """
    print("\n   Combining features for XGBoost...")
    parts = [X_tabular]

    if if_scores is not None:
        if if_scores.ndim == 1:
            if_scores = if_scores.reshape(-1, 1)
        parts.append(if_scores)
        print(f"   + IF scores:      {if_scores.shape}")

    if lstm_features is not None:
        # Align sizes — take first N rows
        n = X_tabular.shape[0]
        if lstm_features.shape[0] > n:
            lstm_features = lstm_features[:n]
        elif lstm_features.shape[0] < n:
            # Tile to match
            reps = int(np.ceil(n / lstm_features.shape[0]))
            lstm_features = np.tile(lstm_features, (reps, 1))[:n]
        parts.append(lstm_features)
        print(f"   + LSTM features:  {lstm_features.shape}")

    X_combined = np.hstack(parts)
    print(f"   Combined shape:   {X_combined.shape}")
    return X_combined


# ============================================================
# TRAIN
# ============================================================

def train_xgboost(X_train, y_train, X_test, y_test):
    print("\n" + "=" * 60)
    print("  Training XGBoost")
    print("=" * 60)

    cfg = XGB_CONFIG.copy()
    early_stop = cfg.pop("early_stopping_rounds")

    model = xgb.XGBClassifier(**cfg)

    try:
        model.fit(
            X_train, y_train,
            eval_set=[(X_test, y_test)],
            early_stopping_rounds=early_stop,
            verbose=50,
        )
    except TypeError as e:
        if "early_stopping_rounds" not in str(e):
            raise
        model = xgb.XGBClassifier(**cfg, early_stopping_rounds=early_stop)
        model.fit(
            X_train, y_train,
            eval_set=[(X_test, y_test)],
            verbose=50,
        )

    # Fix SHAP tree mismatch: sync n_estimators to actual boosted rounds
    actual_rounds = model.get_booster().num_boosted_rounds()
    model.n_estimators = actual_rounds
    print(f"   Actual boosted rounds: {actual_rounds}")

    # Save as both pkl (for prediction) and json (for SHAP)
    joblib.dump(model, MODEL_PATH)
    json_path = MODEL_PATH.replace(".pkl", ".json")
    model.get_booster().save_model(json_path)

    print(f"\n   ✅ XGBoost model saved to {MODEL_PATH}")
    print(f"   ✅ XGBoost JSON saved to {json_path} (for SHAP)")
    return model


# ============================================================
# EVALUATE
# ============================================================

def evaluate_xgboost(model, X_test, y_test):
    print("\n   Evaluating XGBoost...")

    # Fix 1 — Binarize labels
    y_test_binary = (y_test > 0).astype(int)

    risk_scores = model.predict_proba(X_test)[:, 1]

    # Fix 2 — Find optimal threshold from ROC curve
    from sklearn.metrics import roc_curve
    fpr, tpr, thresholds_roc = roc_curve(y_test_binary, risk_scores)
    optimal_idx = (tpr - fpr).argmax()
    optimal_threshold = float(thresholds_roc[optimal_idx])
    print(f"   Optimal threshold: {optimal_threshold:.4f}")

    # Save optimal threshold for API use
    joblib.dump(optimal_threshold, os.path.join(MODELS_DIR, "xgboost", "optimal_threshold.pkl"))

    # Use optimal threshold for predictions
    preds = (risk_scores >= optimal_threshold).astype(int)

    auc = roc_auc_score(y_test_binary, risk_scores)
    print(f"   AUC-ROC: {auc:.4f}")
    print("\n   Classification Report:")
    print(classification_report(y_test_binary, preds, target_names=["Normal", "Attack"]))

    cm = confusion_matrix(y_test_binary, preds)
    print(f"\n   Confusion Matrix:")
    print(f"   TN={cm[0,0]:,}  FP={cm[0,1]:,}")
    print(f"   FN={cm[1,0]:,}  TP={cm[1,1]:,}")

    # Fix 3 — Show distribution using updated thresholds
    print("\n   Risk Score Distribution:")
    for label, thresh in THRESHOLDS.items():
        count = (risk_scores >= thresh).sum()
        print(f"   {label.upper():8s} (≥{thresh}): {count:,} alerts")

    return risk_scores


# ============================================================
# SHAP EXPLAINABILITY
# ============================================================

def explain_with_shap(model, X_test, feature_names=None, max_samples=500):
    print("\n   Generating SHAP explanations...")

    if not SHAP_AVAILABLE:
        print("   ⚠️  SHAP not available — skipping explainability")
        return None

    try:
        import pandas as pd

        # KEY FIX: reload model fresh from disk to sync tree count
        # This prevents SHAP tree layer mismatch (3030 vs 353)
        fresh_booster = xgb.Booster()
        fresh_booster.load_model(MODEL_PATH.replace(".pkl", ".json"))

        X_sample = X_test[:max_samples]

        # Build feature names matching exact feature count
        n_features = X_sample.shape[1]
        if feature_names:
            fn = list(feature_names)
            if len(fn) < n_features:
                fn += [f"feature_{i}" for i in range(n_features - len(fn))]
            else:
                fn = fn[:n_features]
        else:
            fn = [f"f_{i}" for i in range(n_features)]

        X_sample_df = pd.DataFrame(X_sample, columns=fn)

        # Use fresh booster — avoids n_estimators mismatch
        explainer = shap.TreeExplainer(fresh_booster)
        shap_values = explainer.shap_values(X_sample_df)

        # Handle both list and array outputs
        if isinstance(shap_values, list):
            shap_values = shap_values[1] if len(shap_values) > 1 else shap_values[0]

        # Save
        joblib.dump(explainer, os.path.join(MODELS_DIR, "xgboost", "shap_explainer.pkl"))
        joblib.dump(fn, os.path.join(MODELS_DIR, "xgboost", "shap_feature_names.pkl"))

        # Plot
        plt.figure(figsize=(12, 8))
        shap.summary_plot(shap_values, X_sample_df, show=False, max_display=20)
        plot_path = os.path.join(MODELS_DIR, "xgboost", "shap_summary.png")
        plt.savefig(plot_path, bbox_inches="tight", dpi=150)
        plt.close()
        print(f"   ✅ SHAP plot saved to {plot_path}")
        return shap_values

    except Exception as e:
        print(f"   ⚠️  SHAP explanation failed: {e}")
        print("   ⚠️  Skipping SHAP — pipeline will continue")
        return None


def explain_single_alert(X_single, feature_names=None):
    """
    Explain one alert for SOC analyst.
    Returns top 5 contributing features.
    """
    explainer   = joblib.load(os.path.join(MODELS_DIR, "xgboost", "shap_explainer.pkl"))
    shap_vals   = explainer.shap_values(X_single.reshape(1, -1))[0]

    if feature_names is None:
        feature_names = [f"feature_{i}" for i in range(len(shap_vals))]

    top_indices = np.argsort(np.abs(shap_vals))[::-1][:5]
    explanation = [
        {
            "feature": feature_names[i],
            "shap_value": float(shap_vals[i]),
            "direction": "↑ raises risk" if shap_vals[i] > 0 else "↓ lowers risk",
        }
        for i in top_indices
    ]
    return explanation


# ============================================================
# RISK SCORING FOR DASHBOARD
# ============================================================

def get_risk_label(score):
    if score >= THRESHOLDS["critical"]:
        return "CRITICAL", "🔴"
    elif score >= THRESHOLDS["high"]:
        return "HIGH", "🟠"
    elif score >= THRESHOLDS["medium"]:
        return "MEDIUM", "🟡"
    elif score >= THRESHOLDS["low"]:
        return "LOW", "🟢"
    else:
        return "NORMAL", "⚪"


def score_events(X, feature_names=None):
    """Score new events and return structured alerts."""
    model = joblib.load(MODEL_PATH)
    risk_scores = model.predict_proba(X)[:, 1]

    alerts = []
    for i, score in enumerate(risk_scores):
        label, icon = get_risk_label(score)
        alert = {
            "event_id":   i,
            "risk_score": round(float(score), 4),
            "risk_label": label,
            "icon":       icon,
        }
        if score >= THRESHOLDS["medium"] and feature_names:
            alert["explanation"] = explain_single_alert(X[i], feature_names)
        alerts.append(alert)

    return alerts


# ============================================================
# MAIN
# ============================================================

def run_xgboost():
    print("\nLoading preprocessed data...")
    X_train = np.load(os.path.join(DATA_PROCESSED, "X_train.npy"))
    X_test  = np.load(os.path.join(DATA_PROCESSED, "X_test.npy"))
    y_train = np.load(os.path.join(DATA_PROCESSED, "y_train.npy"))
    y_test  = np.load(os.path.join(DATA_PROCESSED, "y_test.npy"))

    # Load IF scores if available
    if_path = os.path.join(DATA_PROCESSED, "if_scores_test.npy")
    if_scores_test = np.load(if_path) if os.path.exists(if_path) else None

    if_path_train = os.path.join(DATA_PROCESSED, "if_scores_train.npy")
    if_scores_train = np.load(if_path_train) if os.path.exists(if_path_train) else None

    # Load LSTM features if available
    lstm_path = os.path.join(DATA_PROCESSED, "lstm_features.npy")
    lstm_feats = np.load(lstm_path) if os.path.exists(lstm_path) else None

    # Binarize labels — critical fix for multiclass issue
    # 0 = normal, 1 = attack (any attack type)
    y_train = (y_train > 0).astype(int)
    y_test  = (y_test > 0).astype(int)
    print(f"   Labels binarized — Attack rate train: {y_train.mean():.3f}")

    # Combine features
    X_train_combined = combine_features(X_train, if_scores_train, lstm_feats)
    X_test_combined  = combine_features(X_test,  if_scores_test,  lstm_feats)

    # Train
    model = train_xgboost(X_train_combined, y_train, X_test_combined, y_test)

    # Evaluate
    risk_scores = evaluate_xgboost(model, X_test_combined, y_test)

    # SHAP
    feature_names = joblib.load(os.path.join(DATA_PROCESSED, "feature_names.pkl"))
    explain_with_shap(model, X_test_combined, feature_names)

    return model, risk_scores


if __name__ == "__main__":
    run_xgboost()
