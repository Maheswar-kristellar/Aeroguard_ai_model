# ============================================================
# SOC AI/ML Pipeline - FastAPI Serving Layer
# Run: uvicorn api.main:app --reload --port 8000
# ============================================================

import os
import sys
import json
import numpy as np
import joblib
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
from fastapi import Request
import torch

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import MODELS_DIR, DATA_PROCESSED, THRESHOLDS, BASE_DIR
from pipeline.train_xgboost import get_risk_label, explain_single_alert
from pipeline.train_lstm import SOC_LSTM, LSTM_CONFIG, DEVICE

app = FastAPI(
    title="SOC AI/ML API",
    description="Real-time threat scoring using Isolation Forest + LSTM + XGBoost",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Load models at startup ─────────────────────────────────
@app.on_event("startup")
def load_models():
    global xgb_model, attack_type_model, attack_type_names, fusion_config
    global scaler, feature_names, if_model, lstm_model, optimal_threshold

    try:
        xgb_model = joblib.load(os.path.join(MODELS_DIR, "xgboost", "xgb_model.pkl"))
        print("[OK] XGBoost loaded")
    except:
        xgb_model = None
        print("[WARNING] XGBoost not found")

    try:
        attack_type_model = joblib.load(os.path.join(MODELS_DIR, "xgboost", "xgb_attack_type.pkl"))
        attack_type_names = joblib.load(os.path.join(MODELS_DIR, "xgboost", "attack_type_names.pkl"))
        fusion_config = joblib.load(os.path.join(MODELS_DIR, "xgboost", "fusion_config.pkl"))
        optimal_threshold = joblib.load(os.path.join(MODELS_DIR, "xgboost", "optimal_threshold.pkl"))
        print("[OK] Attack type model loaded")
    except Exception as e:
        attack_type_model = None
        attack_type_names = {}
        fusion_config = {}
        optimal_threshold = THRESHOLDS["medium"]
        print(f"[WARNING] Attack type model not loaded: {e}")

    try:
        scaler = joblib.load(os.path.join(DATA_PROCESSED, "scaler.pkl"))
        feature_names = joblib.load(os.path.join(DATA_PROCESSED, "feature_names.pkl"))
        print("[OK] Scaler and features loaded")
    except:
        scaler = None
        feature_names = None

    try:
        if_model = joblib.load(os.path.join(MODELS_DIR, "isolation_forest", "iso_forest.pkl"))
        print("[OK] Isolation Forest loaded")
    except:
        if_model = None

    try:
        cfg = LSTM_CONFIG
        lstm_model = SOC_LSTM(
            input_size=cfg["input_size"],
            hidden_size=cfg["hidden_size"],
            num_layers=cfg["num_layers"],
            output_features=cfg["output_features"],
        ).to(DEVICE)
        lstm_model.load_state_dict(torch.load(
            os.path.join(MODELS_DIR, "lstm", "lstm_model.pt"),
            map_location=DEVICE
        ))
        lstm_model.eval()
        print("[OK] LSTM loaded")
    except:
        lstm_model = None


# ── Request / Response Models ──────────────────────────────

# Paths for ingestion
LOG_FILE_PATH = os.path.join(BASE_DIR, "live_network.log")
ALERTS_FILE_PATH = os.path.join(BASE_DIR, "alerts.jsonl")


class NetworkEvent(BaseModel):
    features: List[float]
    event_id: Optional[str] = "unknown"
    source_ip: Optional[str] = None
    dest_ip: Optional[str] = None
    protocol: Optional[str] = None
    timestamp: Optional[str] = None

class BatchEvents(BaseModel):
    events: List[NetworkEvent]

class AlertResponse(BaseModel):
    event_id: str
    risk_score: float
    risk_label: str
    icon: str
    binary_risk: Optional[float] = None
    attack_type: Optional[str] = None
    attack_confidence: Optional[float] = None
    if_score: Optional[float] = None
    source_ip: Optional[str]
    dest_ip: Optional[str]
    explanation: Optional[List[dict]]


# ── Endpoints ─────────────────────────────────────────────

@app.get("/")
def root():
    return {
        "status": "SOC AI/ML API running",
        "models": {
            "isolation_forest": if_model is not None,
            "lstm":             lstm_model is not None,
            "xgboost":          xgb_model is not None,
            "attack_type":      attack_type_model is not None,
        }
    }


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/score/event", response_model=AlertResponse)
def score_single_event(event: NetworkEvent):
    """Score a single network event and return risk level."""
    if xgb_model is None:
        raise HTTPException(503, "XGBoost model not loaded")

    X = np.array(event.features, dtype=np.float32).reshape(1, -1)

    if scaler:
        X = scaler.transform(X)

    # Get IF score
    if_score_value = 0.0
    if if_model:
        raw = if_model.decision_function(X)
        if_score_value = float(np.clip(1 - (raw[0] + 0.5), 0, 1))

    # LSTM features for API single-event scoring. In production, replace this
    # zero sequence with the latest 30 events for the same source/asset/session.
    lstm_feats = np.zeros((1, 32), dtype=np.float32)
    if lstm_model:
        seq = np.zeros((1, 30, LSTM_CONFIG["input_size"]), dtype=np.float32)
        with torch.no_grad():
            lstm_feats = np.asarray(
                lstm_model(torch.FloatTensor(seq).to(DEVICE), return_features=True).cpu().tolist(),
                dtype=np.float32,
            )

    X_combined = np.hstack([X, [[if_score_value]], lstm_feats])
    if X_combined.shape[1] < xgb_model.n_features_in_:
        pad = np.zeros((1, xgb_model.n_features_in_ - X_combined.shape[1]))
        X_combined = np.hstack([X_combined, pad])
    X_combined = X_combined[:, :xgb_model.n_features_in_]

    binary_risk = float(xgb_model.predict_proba(X_combined)[0, 1])
    attack_type = "Normal"
    attack_confidence = 1.0

    if attack_type_model is not None and binary_risk >= optimal_threshold:
        type_probs = attack_type_model.predict_proba(X_combined)[0]
        type_id = int(np.argmax(type_probs))
        attack_confidence = float(type_probs[type_id])
        attack_type = attack_type_names.get(type_id, f"Attack Type {type_id}")

    risk_score = (
        float(fusion_config.get("risk_model_weight", 1.0)) * binary_risk
        + float(fusion_config.get("isolation_forest_weight", 0.0)) * if_score_value
        + float(fusion_config.get("attack_type_confidence_weight", 0.0))
          * (attack_confidence if binary_risk >= optimal_threshold else 0.0)
    )
    risk_score = float(np.clip(risk_score, 0, 1))
    label, icon = get_risk_label(risk_score)

    explanation = None
    if risk_score >= THRESHOLDS["medium"] and feature_names:
        try:
            explanation = explain_single_alert(X_combined[0], feature_names)
        except:
            pass

    return AlertResponse(
        event_id=event.event_id,
        risk_score=round(risk_score, 4),
        risk_label=label,
        icon=icon,
        binary_risk=round(binary_risk, 4),
        attack_type=attack_type,
        attack_confidence=round(attack_confidence, 4),
        if_score=round(if_score_value, 4),
        source_ip=event.source_ip,
        dest_ip=event.dest_ip,
        explanation=explanation,
    )


@app.post("/score/batch")
def score_batch_events(batch: BatchEvents):
    """Score multiple events at once."""
    if xgb_model is None:
        raise HTTPException(503, "XGBoost model not loaded")

    results = []
    for event in batch.events:
        try:
            result = score_single_event(event)
            results.append(result)
        except Exception as e:
            results.append({"event_id": event.event_id, "error": str(e)})

    # Summary stats
    scores = [r.risk_score for r in results if hasattr(r, "risk_score")]
    summary = {
        "total_events":    len(results),
        "critical_alerts": sum(1 for r in results if hasattr(r, "risk_label") and r.risk_label == "CRITICAL"),
        "high_alerts":     sum(1 for r in results if hasattr(r, "risk_label") and r.risk_label == "HIGH"),
        "medium_alerts":   sum(1 for r in results if hasattr(r, "risk_label") and r.risk_label == "MEDIUM"),
        "avg_risk_score":  round(float(np.mean(scores)), 4) if scores else 0.0,
    }

    return {"summary": summary, "alerts": results}


@app.get("/stats/model")
def model_stats():
    """Return model performance stats."""
    stats_path = os.path.join(MODELS_DIR, "xgboost", "model_stats.json")
    if os.path.exists(stats_path):
        import json
        with open(stats_path) as f:
            return json.load(f)
    return {"message": "No stats available yet. Run training pipeline first."}


@app.get("/thresholds")
def get_thresholds():
    return THRESHOLDS


# ── Ingest and Alerts Endpoints ─────────────────────────────

@app.post("/api/ingest")
async def api_ingest(request: Request, log_format: Optional[str] = "unknown"):
    """Accept raw logs (text/plain or JSON) from ingestion pipeline or consumer.
    This is used by `consumer_with_ai.py` as a best-effort delivery to the threat engine.
    """
    try:
        body = await request.body()
        payload = body.decode('utf-8')
    except Exception:
        raise HTTPException(status_code=400, detail="Could not read request body")

    # persist to live_network.log for tailing and debugging
    try:
        with open(LOG_FILE_PATH, "a", encoding="utf-8") as f:
            f.write(payload.strip() + "\n")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed writing log: {e}")

    return {"status": "ingested", "log_format": log_format}


@app.post("/api/alerts")
async def api_alerts(alert: dict):
    """Receive scored alerts from consumers or model pipelines and persist for dashboarding.
    Appends newline-delimited JSON objects to `alerts.jsonl`.
    """
    try:
        with open(ALERTS_FILE_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(alert) + "\n")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed writing alert: {e}")
    return {"status": "ok"}

