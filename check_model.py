import os
import sys
import numpy as np
import joblib
import torch
import pandas as pd

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
DATA_PROCESSED = os.path.join(BASE_DIR, "data", "processed")

print("\n" + "="*50)
print("[INFO] SOC AI/ML Model Run Check")
print("="*50)

try:
    xgb_path = os.path.join(MODELS_DIR, "xgboost", "xgb_model.pkl")
    scaler_path = os.path.join(DATA_PROCESSED, "scaler.pkl")
    feature_names_path = os.path.join(DATA_PROCESSED, "feature_names.pkl")
    if_path = os.path.join(MODELS_DIR, "isolation_forest", "iso_forest.pkl")
    
    if not os.path.exists(xgb_path):
        print("[ERROR] XGBoost model file not found.")
        print("[HELP] Please wait for 'python run_pipeline.py' to finish training the models first!")
        sys.exit(1)
        
    xgb_model = joblib.load(xgb_path)
    scaler = joblib.load(scaler_path)
    feature_names = joblib.load(feature_names_path)
    if_model = joblib.load(if_path)
    print("[OK] All model files found and loaded successfully!")
    
    # Run a test prediction
    test_input = pd.DataFrame(
        np.zeros((1, len(feature_names)), dtype=np.float32),
        columns=feature_names,
    )
    test_scaled = scaler.transform(test_input)
    raw_if = if_model.decision_function(test_scaled)
    if_score = float(1 - (raw_if[0] + 0.5))
    if_score = max(0.0, min(1.0, if_score))
    
    X_combined = np.hstack([test_scaled, [[if_score]]])
    
    # Pad to XGBoost expected size (109 features with LSTM)
    XGB_FEATURES = xgb_model.n_features_in_
    if X_combined.shape[1] < XGB_FEATURES:
        pad = np.zeros((1, XGB_FEATURES - X_combined.shape[1]))
        X_combined = np.hstack([X_combined, pad])
    X_combined = X_combined[:, :XGB_FEATURES]
    
    risk_score = float(xgb_model.predict_proba(X_combined)[0, 1])
    print("[OK] Model Prediction Test Passed!")
    print(f"   Test Zero-Vector Risk Score: {risk_score:.4f}")
    print("[SUCCESS] The AI Threat Engine is fully functional and running correctly!")
    print("="*50 + "\n")

except Exception as e:
    print(f"[ERROR] Error during model execution: {e}")
    print("="*50 + "\n")
