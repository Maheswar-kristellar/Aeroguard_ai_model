# ============================================================
# SOC AI/ML Pipeline - Master Runner (with skip logic)
# ============================================================

import os
import sys
import time
import numpy as np

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import DATA_PROCESSED, MODELS_DIR
import joblib

def check_exists(path):
    return os.path.exists(path)

def run_full_pipeline():
    start = time.time()

    print("\n" + "*" * 60)
    print("  SOC AI/ML FULL PIPELINE — START")
    print("*" * 60)

    # ─────────────────────────────────────────
    # STEP 1: PREPROCESS
    # ─────────────────────────────────────────
    X_train_path = os.path.join(DATA_PROCESSED, "X_train.npy")
    log_seq_path = os.path.join(DATA_PROCESSED, "log_sequences.npy")

    if check_exists(X_train_path) and check_exists(log_seq_path):
        print("\n[STEP 1] DATA PREPROCESSING — [SKIP] (already done)")
    else:
        print("\n[STEP 1] DATA PREPROCESSING")
        from pipeline.preprocess import run_preprocessing
        run_preprocessing()

    # Load data
    X_train = np.load(os.path.join(DATA_PROCESSED, "X_train.npy"))
    X_test  = np.load(os.path.join(DATA_PROCESSED, "X_test.npy"))
    y_train = np.load(os.path.join(DATA_PROCESSED, "y_train.npy"))
    y_test  = np.load(os.path.join(DATA_PROCESSED, "y_test.npy"))

    # ─────────────────────────────────────────
    # STEP 2: ISOLATION FOREST
    # ─────────────────────────────────────────
    if_model_path    = os.path.join(MODELS_DIR, "isolation_forest", "iso_forest.pkl")
    if_scores_train  = os.path.join(DATA_PROCESSED, "if_scores_train.npy")
    if_scores_test   = os.path.join(DATA_PROCESSED, "if_scores_test.npy")

    if check_exists(if_model_path) and check_exists(if_scores_train) and check_exists(if_scores_test):
        print("\n[STEP 2] ISOLATION FOREST — [SKIP] (already trained)")
        if_scores_test_arr  = np.load(if_scores_test)
        if_scores_train_arr = np.load(if_scores_train)
    else:
        print("\n[STEP 2] ISOLATION FOREST")
        from pipeline.train_isolation_forest import train_isolation_forest, evaluate_isolation_forest

        if_model = train_isolation_forest(X_train, y_train)
        if_scores_test_arr, _ = evaluate_isolation_forest(if_model, X_test, y_test)

        if_model_loaded = joblib.load(if_model_path)
        scores_train = if_model_loaded.decision_function(X_train)
        if_scores_train_arr = 1 - (scores_train - scores_train.min()) / (scores_train.max() - scores_train.min() + 1e-9)

        np.save(if_scores_train, if_scores_train_arr)
        np.save(if_scores_test,  if_scores_test_arr)
        print("   [OK] Isolation Forest complete")

    # ─────────────────────────────────────────
    # STEP 3: LSTM
    # ─────────────────────────────────────────
    lstm_model_path   = os.path.join(MODELS_DIR, "lstm", "lstm_model.pt")
    lstm_features_path = os.path.join(DATA_PROCESSED, "lstm_features.npy")

    if check_exists(lstm_model_path) and check_exists(lstm_features_path):
        print("\n[STEP 3] LSTM — [SKIP] (already trained)")
    else:
        print("\n[STEP 3] LSTM")
        from pipeline.train_lstm import run_lstm
        lstm_result = run_lstm()
        if lstm_result:
            print("   [OK] LSTM complete")
        else:
            print("   [WARNING] LSTM skipped (no log sequences found)")

    # ─────────────────────────────────────────
    # STEP 4: XGBOOST
    # ─────────────────────────────────────────
    xgb_model_path = os.path.join(MODELS_DIR, "xgboost", "xgb_model.pkl")

    if check_exists(xgb_model_path):
        print("\n[STEP 4] XGBOOST — [SKIP] (already trained)")
    else:
        print("\n[STEP 4] XGBOOST")
        from pipeline.train_xgboost import run_xgboost
        run_xgboost()
        print("   [OK] XGBoost complete")

    # ─────────────────────────────────────────
    # SUMMARY
    # ─────────────────────────────────────────
    elapsed = time.time() - start
    mins, secs = divmod(int(elapsed), 60)

    print("\n" + "*" * 60)
    print("  PIPELINE COMPLETE!")
    print(f"  Total time: {mins}m {secs}s")
    print("*" * 60)

    print("""
Models saved:
  isolation_forest/iso_forest.pkl
  lstm/lstm_model.pt
  xgboost/xgb_model.pkl

Next Steps:
  1. Start API:       uvicorn api.main:app --reload --port 8000
  2. Test API:        http://localhost:8000/docs
  3. Build Dashboard: React frontend
    """)

    # Show which models are ready
    print("=" * 40)
    print("MODEL STATUS:")
    models = {
        "Isolation Forest": os.path.join(MODELS_DIR, "isolation_forest", "iso_forest.pkl"),
        "LSTM":             os.path.join(MODELS_DIR, "lstm", "lstm_model.pt"),
        "XGBoost":          os.path.join(MODELS_DIR, "xgboost", "xgb_model.pkl"),
    }
    for name, path in models.items():
        status = "[OK] Ready" if check_exists(path) else "[MISSING]"
        print(f"  {name:20s} → {status}")
    print("=" * 40)


if __name__ == "__main__":
    run_full_pipeline()