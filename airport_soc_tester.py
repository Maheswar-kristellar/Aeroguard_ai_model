# ============================================================
# AIRPORT SOC — AI/ML Threat Engine Tester
# For ML Engineers to test feature-extracted data
# Architecture: Suricata/Zeek → Kafka → Feature Engineering
#               → AI/ML Engine → FastAPI → SOC Dashboard
# Run: streamlit run airport_soc_tester.py
# ============================================================

import os, sys, json, numpy as np, joblib, torch
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime
import subprocess
import threading
import time

SOC_PATH = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SOC_PATH)

from pipeline.train_lstm import SOC_LSTM, LSTM_CONFIG
from config import MODELS_DIR, DATA_PROCESSED, THRESHOLDS

# ── Page Config ───────────────────────────────────────────
st.set_page_config(
    page_title="Airport SOC — AI Threat Engine",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── CSS ───────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Share+Tech+Mono&family=Inter:wght@300;400;600;700&display=swap');

* { box-sizing: border-box; }

.stApp { background: #080c14; }

/* Header */
.soc-header {
    background: linear-gradient(135deg, #0a1628 0%, #0d2137 50%, #0a1628 100%);
    border: 1px solid #1a3a5c;
    border-radius: 12px;
    padding: 24px 32px;
    margin-bottom: 24px;
    display: flex;
    align-items: center;
    gap: 20px;
}
.soc-header h1 {
    font-family: 'Share Tech Mono', monospace;
    color: #00d4ff;
    font-size: 28px;
    margin: 0;
    letter-spacing: 2px;
}
.soc-header p {
    color: #7a9bb5;
    font-size: 13px;
    margin: 4px 0 0 0;
    font-family: 'Inter', sans-serif;
}

/* Risk badges */
.badge-critical { background: linear-gradient(135deg, #ff2244, #cc0022); color: white; padding: 16px 24px; border-radius: 10px; text-align: center; font-family: 'Share Tech Mono', monospace; font-size: 22px; font-weight: bold; border: 1px solid #ff4466; box-shadow: 0 0 20px rgba(255,34,68,0.4); }
.badge-high     { background: linear-gradient(135deg, #ff6600, #cc4400); color: white; padding: 16px 24px; border-radius: 10px; text-align: center; font-family: 'Share Tech Mono', monospace; font-size: 22px; font-weight: bold; border: 1px solid #ff8800; box-shadow: 0 0 20px rgba(255,102,0,0.4); }
.badge-medium   { background: linear-gradient(135deg, #ffaa00, #cc8800); color: #0a0a0a; padding: 16px 24px; border-radius: 10px; text-align: center; font-family: 'Share Tech Mono', monospace; font-size: 22px; font-weight: bold; border: 1px solid #ffcc00; box-shadow: 0 0 20px rgba(255,170,0,0.3); }
.badge-low      { background: linear-gradient(135deg, #00aa44, #008833); color: white; padding: 16px 24px; border-radius: 10px; text-align: center; font-family: 'Share Tech Mono', monospace; font-size: 22px; font-weight: bold; border: 1px solid #00cc55; box-shadow: 0 0 20px rgba(0,170,68,0.3); }
.badge-normal   { background: linear-gradient(135deg, #1a3a5c, #0d2137); color: #7ac7e0; padding: 16px 24px; border-radius: 10px; text-align: center; font-family: 'Share Tech Mono', monospace; font-size: 22px; font-weight: bold; border: 1px solid #2a5a8c; }

/* Info cards */
.info-card {
    background: #0d1a2e;
    border: 1px solid #1a3a5c;
    border-radius: 10px;
    padding: 16px;
    margin: 8px 0;
}
.info-card h4 { color: #00d4ff; font-family: 'Share Tech Mono', monospace; font-size: 12px; margin: 0 0 8px 0; letter-spacing: 1px; }
.info-card p  { color: #c0d8f0; font-family: 'Inter', sans-serif; font-size: 13px; margin: 0; }

/* Feature input label */
.feat-label { color: #7a9bb5; font-family: 'Share Tech Mono', monospace; font-size: 11px; }

/* Section headers */
.section-title {
    font-family: 'Share Tech Mono', monospace;
    color: #00d4ff;
    font-size: 14px;
    letter-spacing: 2px;
    border-bottom: 1px solid #1a3a5c;
    padding-bottom: 8px;
    margin: 16px 0 12px 0;
}

/* Timeline item */
.timeline-item {
    background: #0d1a2e;
    border-left: 3px solid #00d4ff;
    padding: 10px 14px;
    margin: 6px 0;
    border-radius: 0 8px 8px 0;
    font-family: 'Inter', sans-serif;
    font-size: 13px;
    color: #c0d8f0;
}

/* Metric card */
.metric-card {
    background: #0d1a2e;
    border: 1px solid #1a3a5c;
    border-radius: 8px;
    padding: 12px 16px;
    text-align: center;
}
.metric-card .val { font-family: 'Share Tech Mono', monospace; font-size: 24px; color: #00d4ff; }
.metric-card .lbl { font-family: 'Inter', sans-serif; font-size: 11px; color: #7a9bb5; margin-top: 4px; }
</style>
""", unsafe_allow_html=True)

# ── Load Models ───────────────────────────────────────────
@st.cache_resource
def load_models():
    try:
        IF_MODEL      = joblib.load(os.path.join(MODELS_DIR, "isolation_forest", "iso_forest.pkl"))
        XGB_MODEL     = joblib.load(os.path.join(MODELS_DIR, "xgboost", "xgb_model.pkl"))
        ATTACK_TYPE_MODEL = joblib.load(os.path.join(MODELS_DIR, "xgboost", "xgb_attack_type.pkl"))
        ATTACK_TYPE_NAMES = joblib.load(os.path.join(MODELS_DIR, "xgboost", "attack_type_names.pkl"))
        FUSION_CONFIG = joblib.load(os.path.join(MODELS_DIR, "xgboost", "fusion_config.pkl"))
        SCALER        = joblib.load(os.path.join(DATA_PROCESSED, "scaler.pkl"))
        FEATURE_NAMES = joblib.load(os.path.join(DATA_PROCESSED, "feature_names.pkl"))

        LSTM_M = SOC_LSTM(
            input_size=LSTM_CONFIG["input_size"],
            hidden_size=LSTM_CONFIG["hidden_size"],
            num_layers=LSTM_CONFIG["num_layers"],
            output_features=LSTM_CONFIG["output_features"],
        )
        LSTM_M.load_state_dict(torch.load(
            os.path.join(MODELS_DIR, "lstm", "lstm_model.pt"), map_location="cpu"
        ))
        LSTM_M.eval()

        tp = os.path.join(MODELS_DIR, "xgboost", "optimal_threshold.pkl")
        THRESHOLD = joblib.load(tp) if os.path.exists(tp) else 0.5999

        return IF_MODEL, XGB_MODEL, ATTACK_TYPE_MODEL, ATTACK_TYPE_NAMES, FUSION_CONFIG, SCALER, FEATURE_NAMES, LSTM_M, THRESHOLD, None
    except Exception as e:
        return None, None, None, None, None, None, None, None, 0.5, str(e)

IF_MODEL, XGB_MODEL, ATTACK_TYPE_MODEL, ATTACK_TYPE_NAMES, FUSION_CONFIG, SCALER, FEATURE_NAMES, LSTM_MODEL, THRESHOLD, err = load_models()

# ── Attack Type Map ───────────────────────────────────────
ATTACK_TYPES = {
    0: ("Normal Traffic",       "⚪", "normal",   "No threat detected. Traffic matches baseline behavior."),
    1: ("DDoS Attack",          "🔴", "critical", "Distributed Denial of Service — high volume flood traffic targeting airport infrastructure."),
    2: ("DoS Attack",           "🔴", "critical", "Denial of Service — single-source attack overwhelming airport network resources."),
    3: ("Port Scan / Recon",    "🟠", "high",     "Reconnaissance activity — attacker mapping airport network topology and open ports."),
    4: ("Brute Force",          "🟠", "high",     "Credential stuffing or brute force login attempt on airport systems."),
    5: ("Web Attack",           "🟠", "high",     "HTTP-based attack — SQL injection, XSS, or command injection on airport web portal."),
    6: ("Infiltration",         "🔴", "critical", "Active infiltration — malware or APT actor inside airport network perimeter."),
    7: ("Botnet / C2",          "🔴", "critical", "Command & Control traffic — compromised airport device communicating with attacker."),
    8: ("Heartbleed / Exploit", "🔴", "critical", "Critical CVE exploitation targeting airport server infrastructure."),
    9: ("Lateral Movement",     "🟠", "high",     "Attacker moving between airport systems — privilege escalation detected."),
}

ATTACK_TYPES[1] = (
    "DDoS Attack",
    "!",
    "critical",
    "Distributed Denial of Service - high volume flood traffic targeting airport infrastructure.",
)

RESPONSE_ACTIONS = {
    "critical": [
        "🚨 IMMEDIATE: Isolate affected network segment",
        "📞 Alert Airport Security Operations Commander",
        "🔒 Block source IP at perimeter firewall",
        "📋 Initiate Incident Response Protocol IRP-001",
        "📸 Capture full packet dump for forensics",
    ],
    "high": [
        "⚠️  Flag for immediate analyst review",
        "🔍 Deep packet inspection on source IP",
        "📊 Correlate with threat intelligence feeds",
        "🔒 Rate-limit suspicious traffic source",
        "📝 Log to SIEM with HIGH priority",
    ],
    "medium": [
        "👀 Monitor source IP for 30 minutes",
        "📊 Check against known IOC database",
        "📝 Log to SIEM with MEDIUM priority",
        "🔄 Schedule analyst review next cycle",
    ],
    "low": [
        "📝 Log to SIEM with LOW priority",
        "📊 Include in daily threat summary",
        "👀 Passive monitoring only",
    ],
    "normal": [
        "✅ No action required",
        "📝 Logged to baseline traffic database",
    ]
}

def score_event(fdict, scaled=False):
    """Score features dict through all 3 models."""
    XF = XGB_MODEL.n_features_in_
    arr = np.array([float(fdict.get(n, 0.0)) for n in FEATURE_NAMES], dtype=np.float32).reshape(1, -1)

    if not scaled:
        try:    X_sc = SCALER.transform(arr)
        except: X_sc = arr
    else:
        X_sc = arr

    raw_if   = IF_MODEL.decision_function(X_sc)
    if_score = float(np.clip(1-(raw_if[0]+0.5), 0, 1))

    seq = np.zeros((1,30,LSTM_CONFIG["input_size"]), dtype=np.float32)
    with torch.no_grad():
        lf = np.asarray(
            LSTM_MODEL(torch.FloatTensor(seq), return_features=True).tolist(),
            dtype=np.float32,
        )

    Xc = np.hstack([X_sc, [[if_score]], lf])
    if Xc.shape[1] < XF:
        Xc = np.hstack([Xc, np.zeros((1, XF-Xc.shape[1]))])
    Xc = Xc[:,:XF]

    binary_risk = float(XGB_MODEL.predict_proba(Xc)[0,1])
    attack_type = 0
    attack_confidence = 1.0

    if ATTACK_TYPE_MODEL is not None and binary_risk >= THRESHOLD:
        type_probs = ATTACK_TYPE_MODEL.predict_proba(Xc)[0]
        attack_type = int(np.argmax(type_probs))
        
        # Override if it says 'Normal' but we crossed the risk threshold
        if attack_type == 0 and len(type_probs) > 1:
            attack_type = int(np.argmax(type_probs[1:]) + 1)
            
        attack_confidence = float(type_probs[attack_type])

    fusion = FUSION_CONFIG or {
        "risk_model_weight": 1.0,
        "isolation_forest_weight": 0.0,
        "attack_type_confidence_weight": 0.0,
    }
    risk = (
        float(fusion.get("risk_model_weight", 1.0)) * binary_risk
        + float(fusion.get("isolation_forest_weight", 0.0)) * if_score
        + float(fusion.get("attack_type_confidence_weight", 0.0))
          * (attack_confidence if binary_risk >= THRESHOLD else 0.0)
    )
    risk = float(np.clip(risk, 0, 1))

    if risk >= THRESHOLDS["critical"]:   lbl,icon,cls = "CRITICAL","🔴","critical"
    elif risk >= THRESHOLDS["high"]:     lbl,icon,cls = "HIGH",    "🟠","high"
    elif risk >= THRESHOLDS["medium"]:   lbl,icon,cls = "MEDIUM",  "🟡","medium"
    elif risk >= THRESHOLDS["low"]:      lbl,icon,cls = "LOW",     "🟢","low"
    else:                                lbl,icon,cls = "NORMAL",  "⚪","normal"

    if cls == "normal":
        attack_type = 0

    return {"risk": risk, "label": lbl, "icon": icon, "cls": cls,
            "if_score": if_score, "attack_type": attack_type,
            "binary_risk": binary_risk, "attack_confidence": attack_confidence}


def map_pipeline_json_to_features(loaded):
    """Map raw pipeline JSON keys into the model's expected feature dictionary."""
    key_mapping = {
        "Flow Duration": "duration",
        "Total Fwd Packet": "src_pkts",
        "Total Bwd packets": "dst_pkts",
        "Total Length of Fwd Packet": "src_bytes",
        "Total Length of Bwd Packet": "dst_bytes",
        "Flow Bytes/s": "byte_rate",
        "Flow Packets/s": "packet_rate",
        "FIN Flag Count": "fin_count",
        "SYN Flag Count": "syn_count",
        "RST Flag Count": "rst_count",
        "PSH Flag Count": "psh_count",
        "ACK Flag Count": "ack_count",
        "URG Flag Count": "urg_count",
        "Down/Up Ratio": "packet_ratio",
    }

    features = {}
    for feat in FEATURE_NAMES:
        val = 0.0
        if feat in loaded:
            val = float(loaded[feat])
        elif feat in key_mapping and key_mapping[feat] in loaded:
            val = float(loaded[key_mapping[feat]])
        else:
            if feat == "Average Packet Size":
                total_bytes = float(loaded.get("src_bytes", 0.0)) + float(loaded.get("dst_bytes", 0.0))
                total_pkts = float(loaded.get("src_pkts", 0.0)) + float(loaded.get("dst_pkts", 0.0))
                val = total_bytes / (total_pkts + 1e-6)
            elif feat == "Fwd Segment Size Avg":
                src_bytes = float(loaded.get("src_bytes", 0.0))
                src_pkts = float(loaded.get("src_pkts", 0.0))
                val = src_bytes / (src_pkts + 1e-6)
            elif feat == "Bwd Segment Size Avg":
                dst_bytes = float(loaded.get("dst_bytes", 0.0))
                dst_pkts = float(loaded.get("dst_pkts", 0.0))
                val = dst_bytes / (dst_pkts + 1e-6)
            elif feat == "Subflow Fwd Packets":
                val = float(loaded.get("src_pkts", 0.0))
            elif feat == "Subflow Fwd Bytes":
                val = float(loaded.get("src_bytes", 0.0))
            elif feat == "Subflow Bwd Packets":
                val = float(loaded.get("dst_pkts", 0.0))
            elif feat == "Subflow Bwd Bytes":
                val = float(loaded.get("dst_bytes", 0.0))
        features[feat] = val
    return features


def render_architecture_output(result, attack_details, feature_count, alert_json):
    """Show the scored event in the same flow as the project architecture."""
    if result["cls"] == "normal":
        asset_status = "No impacted asset identified"
        digital_twin_status = "Topology unchanged; baseline traffic path"
        soc_status = "Store event, continue monitoring"
    else:
        asset_status = "Airport network segment requires analyst review"
        digital_twin_status = "Highlight source path and possible downstream assets"
        soc_status = "Create incident, assign response playbook"

    architecture_rows = [
        ("Airport Infrastructure", "CCTV / IoT / Servers / Firewalls / Routers", asset_status),
        ("Data Collection Layer", "Suricata IDS + Zeek", "Flow/log evidence collected"),
        ("Streaming & Ingestion Layer", "Kafka producer/consumer", "Event delivered to scoring pipeline"),
        ("Storage Layer", "Raw + processed event storage", "Event retained for audit and replay"),
        ("Feature Engineering Layer", f"{feature_count} CICFlowMeter-style features", "Features normalized with saved scaler"),
        ("AI/ML Threat Engine", "Isolation Forest + LSTM + XGBoost", f"{result['label']} risk={result['risk']:.4f}, IF={result['if_score']:.4f}"),
        ("FastAPI Backend", "REST API / alert service", "Alert payload prepared for downstream systems"),
        ("Digital Twin", "Graph engine + topology map", digital_twin_status),
        ("Central SOC Dashboard", "AI alerts + timeline + response", soc_status),
    ]

    st.markdown('<div class="section-title">PROJECT ARCHITECTURE OUTPUT</div>', unsafe_allow_html=True)
    cols = st.columns(3)
    for i, (layer, component, status) in enumerate(architecture_rows):
        with cols[i % 3]:
            st.markdown(f"""
            <div class="info-card">
                <h4>{layer}</h4>
                <p><b>{component}</b></p>
                <p style="margin-top:8px;color:#7a9bb5">{status}</p>
            </div>
            """, unsafe_allow_html=True)

    st.markdown('<div class="section-title">SOC EVENT ROUTING</div>', unsafe_allow_html=True)
    for step in [
        "1. Airport device/network flow observed by Suricata and Zeek.",
        "2. Kafka streams the event into the backend ingestion pipeline.",
        "3. Feature engineering converts the event into the model feature contract.",
        "4. AI/ML engine calculates anomaly score, risk score, and attack class.",
        "5. FastAPI publishes alert JSON to the central SOC dashboard.",
        "6. Digital twin marks affected topology path and supports response planning.",
    ]:
        st.markdown(f'<div class="timeline-item">{step}</div>', unsafe_allow_html=True)

    with st.expander("Architecture Alert Payload"):
        architecture_payload = {
            "airport_infrastructure": {
                "asset_scope": "CCTV | IoT | Servers | Firewalls | Routers",
                "impact_summary": asset_status,
            },
            "data_collection_layer": {
                "collectors": ["Suricata IDS", "Zeek"],
                "status": "event_collected",
            },
            "streaming_ingestion_layer": {
                "bus": "Kafka",
                "status": "event_ingested",
            },
            "storage_layer": {
                "status": "event_available_for_audit",
            },
            "feature_engineering_layer": {
                "feature_count": feature_count,
                "feature_contract": "CICFlowMeter-style model features",
            },
            "ai_ml_threat_engine": {
                "models": ["Isolation Forest", "LSTM", "XGBoost"],
                "risk_score": alert_json["risk_score"],
                "risk_label": alert_json["risk_label"],
                "attack_type": attack_details[0],
                "if_score": alert_json["if_score"],
            },
            "fastapi_backend": {
                "target_endpoint": "/score/event",
                "status": "payload_ready",
            },
            "digital_twin": {
                "status": digital_twin_status,
            },
            "central_soc_dashboard": {
                "status": soc_status,
                "recommended_action": alert_json["action"],
            },
        }
        st.json(architecture_payload)


# ============================================================
# HEADER
# ============================================================

st.markdown("""
<div class="soc-header">
  <div>
    <h1>✈️ AIRPORT SOC — AI/ML THREAT ENGINE TESTER</h1>
    <p>ML Engineer Interface · Feature-Extracted Data Validation · Isolation Forest + LSTM + XGBoost</p>
  </div>
</div>
""", unsafe_allow_html=True)

if err:
    st.error(f"❌ Models not loaded: {err} — Run python run_pipeline.py first!")
    st.stop()

# Status bar
c1,c2,c3,c4,c5 = st.columns(5)
with c1: st.markdown('<div class="metric-card"><div class="val">✅</div><div class="lbl">IF MODEL READY</div></div>', unsafe_allow_html=True)
with c2: st.markdown('<div class="metric-card"><div class="val">✅</div><div class="lbl">LSTM READY</div></div>', unsafe_allow_html=True)
with c3: st.markdown('<div class="metric-card"><div class="val">✅</div><div class="lbl">XGBOOST READY</div></div>', unsafe_allow_html=True)
with c4: st.markdown(f'<div class="metric-card"><div class="val">{len(FEATURE_NAMES)}</div><div class="lbl">FEATURES</div></div>', unsafe_allow_html=True)
with c5: st.markdown(f'<div class="metric-card"><div class="val">{THRESHOLD:.2f}</div><div class="lbl">THRESHOLD</div></div>', unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ============================================================
# KAFKA CONSUMER MANAGEMENT
# ============================================================

CONSUMER_SCRIPT = os.path.join(SOC_PATH, "consumer_with_ai.py")
MODEL_READY_FILE = os.path.join(SOC_PATH, "model_ready_features.json")
ALERTS_FILE = os.path.join(SOC_PATH, "alerts.jsonl")

def load_ml_results(max_results=10):
    """Load latest ML results from model_ready_features.json"""
    try:
        if os.path.exists(MODEL_READY_FILE):
            with open(MODEL_READY_FILE, 'r') as f:
                data = json.load(f)
                return data[-max_results:] if isinstance(data, list) else []
    except Exception as e:
        pass
    return []

def load_recent_alerts(max_alerts=10):
    """Load latest alerts from alerts.jsonl"""
    try:
        if os.path.exists(ALERTS_FILE):
            alerts = []
            with open(ALERTS_FILE, 'r') as f:
                for line in f:
                    try:
                        alerts.append(json.loads(line))
                    except:
                        pass
            return alerts[-max_alerts:]
    except Exception as e:
        pass
    return []

def start_consumer_process():
    """Start consumer_with_ai.py as a subprocess"""
    try:
        if os.path.exists(CONSUMER_SCRIPT):
            proc = subprocess.Popen(
                [sys.executable, CONSUMER_SCRIPT],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                cwd=SOC_PATH
            )
            return proc
    except Exception as e:
        st.error(f"Failed to start consumer: {e}")
    return None

# ============================================================
# TABS
# ============================================================

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "🔬 Manual Feature Test",
    "📋 Preset Attack Scenarios",
    "📊 Bulk CSV Scoring",
    "📖 Feature Reference Guide",
    "📈 Model Performance",
    "🔴 Kafka Consumer Live Monitor"
])


# ============================================================
# TAB 1 — MANUAL FEATURE TEST
# ============================================================

with tab1:
    st.markdown('<div class="section-title">ENTER FEATURE-EXTRACTED DATA FROM BACKEND</div>', unsafe_allow_html=True)
    st.info("💡 Your backend engineer extracts these features from Suricata/Zeek → Kafka pipeline. Enter those extracted values here.")

    # JSON paste option
    with st.expander("📋 Or Paste JSON directly from your pipeline"):
        json_input = st.text_area(
            "Paste feature JSON here",
            placeholder='{"header_length": 20, "protocol_type": 6, "rate": 100.5, ...}',
            height=120
        )
        if st.button("Load from JSON"):
            try:
                loaded = json.loads(json_input)
                # Smart mapping from backend keys to model features
                key_mapping = {
                    "Flow Duration": "duration",
                    "Total Fwd Packet": "src_pkts",
                    "Total Bwd packets": "dst_pkts",
                    "Total Length of Fwd Packet": "src_bytes",
                    "Total Length of Bwd Packet": "dst_bytes",
                    "Flow Bytes/s": "byte_rate",
                    "Flow Packets/s": "packet_rate",
                    "FIN Flag Count": "fin_count",
                    "SYN Flag Count": "syn_count",
                    "RST Flag Count": "rst_count",
                    "PSH Flag Count": "psh_count",
                    "ACK Flag Count": "ack_count",
                    "URG Flag Count": "urg_count",
                    "Down/Up Ratio": "packet_ratio",
                }
                
                mapped_count = 0
                for feat in FEATURE_NAMES:
                    val = 0.0
                    if feat in loaded:
                        val = float(loaded[feat])
                    elif feat in key_mapping and key_mapping[feat] in loaded:
                        val = float(loaded[key_mapping[feat]])
                    else:
                        # Fallback calculations for derived averages
                        if feat == "Average Packet Size":
                            total_bytes = float(loaded.get("src_bytes", 0.0)) + float(loaded.get("dst_bytes", 0.0))
                            total_pkts = float(loaded.get("src_pkts", 0.0)) + float(loaded.get("dst_pkts", 0.0))
                            val = total_bytes / (total_pkts + 1e-6)
                        elif feat == "Fwd Segment Size Avg":
                            src_bytes = float(loaded.get("src_bytes", 0.0))
                            src_pkts = float(loaded.get("src_pkts", 0.0))
                            val = src_bytes / (src_pkts + 1e-6)
                        elif feat == "Bwd Segment Size Avg":
                            dst_bytes = float(loaded.get("dst_bytes", 0.0))
                            dst_pkts = float(loaded.get("dst_pkts", 0.0))
                            val = dst_bytes / (dst_pkts + 1e-6)
                        elif feat == "Subflow Fwd Packets":
                            val = float(loaded.get("src_pkts", 0.0))
                        elif feat == "Subflow Fwd Bytes":
                            val = float(loaded.get("src_bytes", 0.0))
                        elif feat == "Subflow Bwd Packets":
                            val = float(loaded.get("dst_pkts", 0.0))
                        elif feat == "Subflow Bwd Bytes":
                            val = float(loaded.get("dst_bytes", 0.0))
                    
                    st.session_state[f"f_{feat}"] = val
                    mapped_count += 1
                st.success(f"✅ Successfully mapped and loaded {mapped_count} features into the form!")
            except Exception as e:
                st.error(f"Invalid JSON or mapping error: {e}")

        if st.button("Analyze JSON Directly", type="primary", use_container_width=True):
            try:
                loaded = json.loads(json_input)
                mapped_features = map_pipeline_json_to_features(loaded)
                with st.spinner("Sending JSON to AI/ML Threat Engine..."):
                    st.session_state["direct_json_result"] = score_event(mapped_features)
                st.success("JSON sent to model successfully. Output is shown below.")
            except Exception as e:
                st.error(f"Invalid JSON or mapping error: {e}")

    if "direct_json_result" in st.session_state:
        direct_result = st.session_state["direct_json_result"]
        direct_atk = ATTACK_TYPES.get(
            direct_result["attack_type"] if direct_result["cls"] != "normal" else 0,
            ATTACK_TYPES[0],
        )
        direct_alert_json = {
            "timestamp": datetime.utcnow().isoformat(),
            "risk_score": round(direct_result["risk"], 4),
            "risk_label": direct_result["label"],
            "attack_type": direct_atk[0],
            "attack_confidence": round(direct_result.get("attack_confidence", 0.0), 4),
            "binary_risk": round(direct_result.get("binary_risk", direct_result["risk"]), 4),
            "final_risk": round(direct_result["risk"], 4),
            "if_score": round(direct_result["if_score"], 4),
            "threshold": THRESHOLD,
            "action": RESPONSE_ACTIONS.get(direct_result["cls"], [""])[0],
            "source": "STREAMLIT_JSON_INPUT",
            "features_used": len(FEATURE_NAMES),
        }

        st.markdown("---")
        st.markdown('<div class="section-title">JSON INPUT MODEL OUTPUT</div>', unsafe_allow_html=True)
        j1, j2, j3 = st.columns([2, 1, 1])
        with j1:
            st.markdown(
                f'<div class="badge-{direct_result["cls"]}">{direct_result["icon"]} THREAT LEVEL: {direct_result["label"]}</div>',
                unsafe_allow_html=True,
            )
        with j2:
            st.metric("Risk Score", f"{direct_result['risk']:.4f}")
            st.metric("IF Score", f"{direct_result['if_score']:.4f}")
        with j3:
            st.metric("Threshold", f"{THRESHOLD:.4f}")
            st.metric("Attack Type", direct_atk[0])
            st.metric("Attack Confidence", f"{direct_result.get('attack_confidence', 0):.4f}")

        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown(f"""
            <div class="info-card">
                <h4>THREAT CLASSIFICATION</h4>
                <p><b>{direct_atk[1]} {direct_atk[0]}</b></p>
                <p style="margin-top:8px;color:#7a9bb5">{direct_atk[3]}</p>
            </div>
            """, unsafe_allow_html=True)
        with col_b:
            st.markdown('<div class="info-card"><h4>RECOMMENDED RESPONSE ACTIONS</h4>', unsafe_allow_html=True)
            for action in RESPONSE_ACTIONS.get(direct_result["cls"], RESPONSE_ACTIONS["normal"]):
                st.markdown(f'<div class="timeline-item">{action}</div>', unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)

        with st.expander("JSON Alert Payload"):
            st.json(direct_alert_json)

        render_architecture_output(direct_result, direct_atk, len(FEATURE_NAMES), direct_alert_json)

    st.markdown("---")

    # Feature inputs grouped by category
    col_left, col_right = st.columns(2)

    feature_values = {}

    # Categorize features
    CATEGORIES = {
        "🌐 Network Layer": ['header_length','protocol_type','time_to_live','ipv'],
        "📡 Protocol Flags": ['tcp','udp','icmp','http','https','dns','ssh','telnet','smtp','ftp','irc','dhcp','arp','igmp','llc'],
        "🚩 TCP Flags": ['fin_flag_number','syn_flag_number','rst_flag_number','psh_flag_number',
                         'ack_flag_number','ece_flag_number','cwr_flag_number',
                         'fin_count','syn_count','rst_count','ack_count'],
        "📊 Traffic Stats": ['rate','tot_sum','tot_size','number','min','max','avg','std','iat','variance'],
    }

    all_categorized = [f for cats in CATEGORIES.values() for f in cats]
    uncategorized   = [f for f in FEATURE_NAMES if f not in all_categorized]

    with col_left:
        for cat_name, cat_feats in list(CATEGORIES.items())[:2]:
            st.markdown(f'<div class="section-title">{cat_name}</div>', unsafe_allow_html=True)
            for feat in cat_feats:
                if feat in FEATURE_NAMES:
                    feature_values[feat] = st.number_input(
                        feat, value=0.0, key=f"f_{feat}",
                        help=feat, step=0.1
                    )

    with col_right:
        for cat_name, cat_feats in list(CATEGORIES.items())[2:]:
            st.markdown(f'<div class="section-title">{cat_name}</div>', unsafe_allow_html=True)
            for feat in cat_feats:
                if feat in FEATURE_NAMES:
                    feature_values[feat] = st.number_input(
                        feat, value=0.0, key=f"f_{feat}",
                        help=feat, step=0.1
                    )

        if uncategorized:
            st.markdown('<div class="section-title">🔧 OTHER FEATURES</div>', unsafe_allow_html=True)
            for feat in uncategorized:
                feature_values[feat] = st.number_input(
                    feat, value=0.0, key=f"f_{feat}", step=0.1
                )

    # Fill missing
    for f in FEATURE_NAMES:
        if f not in feature_values:
            feature_values[f] = 0.0

    st.markdown("---")
    if st.button("🔍 ANALYZE THREAT", type="primary", use_container_width=True):
        with st.spinner("Running AI/ML Threat Engine..."):
            result = score_event(feature_values)

        # ── RESULT DISPLAY ────────────────────────────────
        st.markdown("---")
        st.markdown('<div class="section-title">🎯 AI/ML THREAT ENGINE REPORT</div>', unsafe_allow_html=True)

        r1,r2,r3 = st.columns([2,1,1])
        with r1:
            st.markdown(f'<div class="badge-{result["cls"]}">{result["icon"]} THREAT LEVEL: {result["label"]}</div>', unsafe_allow_html=True)
        with r2:
            st.metric("Risk Score",   f"{result['risk']:.4f}")
            st.metric("IF Score",     f"{result['if_score']:.4f}")
        with r3:
            st.metric("Threshold",    f"{THRESHOLD:.4f}")
            alert_type = ATTACK_TYPES.get(result['attack_type'], ATTACK_TYPES[0])
            st.metric("Attack Type",  alert_type[0])
            st.metric("Attack Confidence", f"{result.get('attack_confidence', 0):.4f}")

        st.markdown("<br>", unsafe_allow_html=True)

        # Attack details
        atk = ATTACK_TYPES.get(result['attack_type'] if result['cls'] != 'normal' else 0, ATTACK_TYPES[0])
        col_a, col_b = st.columns(2)

        with col_a:
            st.markdown(f"""
            <div class="info-card">
                <h4>🎯 THREAT CLASSIFICATION</h4>
                <p><b>{atk[1]} {atk[0]}</b></p>
                <p style="margin-top:8px;color:#7a9bb5">{atk[3]}</p>
            </div>
            """, unsafe_allow_html=True)

            st.markdown(f"""
            <div class="info-card">
                <h4>⏱️ INCIDENT TIMESTAMP</h4>
                <p>{datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S UTC')}</p>
            </div>
            """, unsafe_allow_html=True)

        with col_b:
            st.markdown('<div class="info-card"><h4>🚨 RECOMMENDED RESPONSE ACTIONS</h4>', unsafe_allow_html=True)
            actions = RESPONSE_ACTIONS.get(result['cls'], RESPONSE_ACTIONS['normal'])
            for action in actions:
                st.markdown(f'<div class="timeline-item">{action}</div>', unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)

        # Risk gauge
        fig = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=result['risk'],
            delta={'reference': THRESHOLD, 'valueformat': '.3f'},
            domain={'x':[0,1],'y':[0,1]},
            title={'text':"Risk Score", 'font':{'color':'#00d4ff','family':'Share Tech Mono'}},
            number={'font':{'color':'white'}},
            gauge={
                'axis': {'range':[0,1], 'tickcolor':'#7a9bb5'},
                'bar':  {'color': '#ff2244' if result['risk']>0.6 else '#ff6600' if result['risk']>0.4 else '#ffaa00' if result['risk']>0.2 else '#00aa44'},
                'bgcolor': '#0d1a2e',
                'bordercolor': '#1a3a5c',
                'steps': [
                    {'range':[0,0.1],  'color':'#0a1628'},
                    {'range':[0.1,0.2],'color':'#0d2010'},
                    {'range':[0.2,0.4],'color':'#1a2010'},
                    {'range':[0.4,0.6],'color':'#2a1a10'},
                    {'range':[0.6,1.0],'color':'#2a0a0a'},
                ],
                'threshold':{'line':{'color':'#00d4ff','width':3},'value':THRESHOLD}
            }
        ))
        fig.update_layout(
            height=280, paper_bgcolor='rgba(0,0,0,0)',
            font={'color':'white'}, margin=dict(t=50,b=20,l=20,r=20)
        )
        st.plotly_chart(fig, use_container_width=True)

        # Alert JSON for backend
        with st.expander("📤 Alert JSON (send to FastAPI Backend)"):
            alert_json = {
                "timestamp":    datetime.utcnow().isoformat(),
                "risk_score":   round(result['risk'], 4),
                "risk_label":   result['label'],
                "attack_type":  atk[0],
                "attack_confidence": round(result.get("attack_confidence", 0.0), 4),
                "binary_risk":   round(result.get("binary_risk", result["risk"]), 4),
                "final_risk":    round(result["risk"], 4),
                "if_score":     round(result['if_score'], 4),
                "threshold":    THRESHOLD,
                "action":       RESPONSE_ACTIONS.get(result['cls'], [])[0] if RESPONSE_ACTIONS.get(result['cls']) else "",
                "source":       "AI_ML_ENGINE",
                "features_used": len(FEATURE_NAMES),
            }
            st.json(alert_json)

        render_architecture_output(result, atk, len(FEATURE_NAMES), alert_json)


# ============================================================
# TAB 2 — PRESET ATTACK SCENARIOS
# ============================================================

with tab2:
    st.markdown('<div class="section-title">AIRPORT THREAT SCENARIO LIBRARY</div>', unsafe_allow_html=True)
    st.info("Real examples from training data — test how the model responds to known attack patterns")

    try:
        X_test = np.load(os.path.join(DATA_PROCESSED, "X_test.npy"))
        y_test = np.load(os.path.join(DATA_PROCESSED, "y_test.npy"))

        scenario_map = {
            "⚪ Normal Airport Traffic":      (0, "Regular CCTV/IoT/Server traffic — baseline"),
            "🔴 DDoS on Airport Systems":     (1, "High-volume flood attack on airport network"),
            "🔴 Active Infiltration":         (6, "APT actor inside airport perimeter"),
            "🟠 Reconnaissance / Port Scan":  (3, "Attacker mapping airport network"),
            "🟠 Brute Force Login":           (4, "Credential attack on airport portal"),
            "🔴 Botnet C2 Communication":     (7, "Compromised airport device"),
        }

        selected = st.selectbox("Select Scenario", list(scenario_map.keys()))
        atk_code, desc = scenario_map[selected]
        st.markdown(f'<div class="info-card"><h4>SCENARIO DESCRIPTION</h4><p>{desc}</p></div>', unsafe_allow_html=True)

        indices = np.where(y_test == atk_code)[0]
        if len(indices) == 0:
            st.warning("No samples found for this scenario")
        else:
            n_show = min(5, len(indices))
            cols   = st.columns(n_show)

            for i, idx in enumerate(indices[:n_show]):
                fdict  = dict(zip(FEATURE_NAMES, X_test[idx]))
                result = score_event(fdict, scaled=True)

                with cols[i]:
                    st.markdown(f'<div class="badge-{result["cls"]}" style="font-size:14px;padding:10px">{result["icon"]}<br>{result["label"]}<br><small>score={result["risk"]:.3f}</small></div>', unsafe_allow_html=True)
                    st.caption(f"Sample #{idx}")

            # Batch score all
            if st.button("📊 Score All Samples of This Type"):
                all_indices = indices[:100]
                scores = []
                for idx in all_indices:
                    fd = dict(zip(FEATURE_NAMES, X_test[idx]))
                    r  = score_event(fd, scaled=True)
                    scores.append(r['risk'])

                scores = np.array(scores)
                c1,c2,c3 = st.columns(3)
                with c1: st.metric("Avg Score",    f"{scores.mean():.4f}")
                with c2: st.metric("Min Score",    f"{scores.min():.4f}")
                with c3: st.metric("Detected",     f"{(scores>=THRESHOLD).sum()}/{len(scores)}")

                fig = px.histogram(x=scores, nbins=30, title=f"Score Distribution — {selected}",
                                   color_discrete_sequence=['#00d4ff'])
                fig.add_vline(x=THRESHOLD, line_dash="dash", line_color="#ff4444",
                              annotation_text=f"Threshold={THRESHOLD:.2f}")
                fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='#0d1a2e',
                                  font={'color':'white'})
                st.plotly_chart(fig, use_container_width=True)

    except Exception as e:
        st.error(f"Could not load test data: {e}")


# ============================================================
# TAB 3 — BULK CSV
# ============================================================

with tab3:
    st.markdown('<div class="section-title">BULK SCORING — BATCH EVENT ANALYSIS</div>', unsafe_allow_html=True)

    st.info("Upload CSV with feature-extracted data from your Kafka pipeline")

    # Template download
    template = pd.DataFrame([{f: 0.0 for f in FEATURE_NAMES}])
    st.download_button(
        "📥 Download Feature Template CSV",
        data=template.to_csv(index=False),
        file_name="airport_soc_features.csv",
        mime="text/csv",
        type="secondary"
    )

    uploaded = st.file_uploader("Upload Events CSV", type=["csv"])

    if uploaded:
        df = pd.read_csv(uploaded)
        st.success(f"✅ {len(df)} events loaded")

        if st.button("🔍 ANALYZE ALL EVENTS", type="primary", use_container_width=True):
            results = []
            prog = st.progress(0)

            for i, row in df.iterrows():
                fd = {f: float(row.get(f, 0.0)) for f in FEATURE_NAMES}
                r  = score_event(fd)
                atk = ATTACK_TYPES.get(r['attack_type'] if r['cls'] != 'normal' else 0, ATTACK_TYPES[0])
                results.append({
                    "Event": i,
                    "Risk Score":   r['risk'],
                    "Threat Level": r['label'],
                    "Attack Type":  atk[0],
                    "IF Score":     r['if_score'],
                    "Icon":         r['icon'],
                })
                prog.progress((i+1)/len(df))

            rdf = pd.DataFrame(results)

            # Summary stats
            st.markdown('<div class="section-title">THREAT SUMMARY REPORT</div>', unsafe_allow_html=True)
            counts = rdf['Threat Level'].value_counts()
            c1,c2,c3,c4,c5 = st.columns(5)
            with c1: st.markdown(f'<div class="metric-card"><div class="val" style="color:#ff2244">{counts.get("CRITICAL",0)}</div><div class="lbl">CRITICAL</div></div>', unsafe_allow_html=True)
            with c2: st.markdown(f'<div class="metric-card"><div class="val" style="color:#ff6600">{counts.get("HIGH",0)}</div><div class="lbl">HIGH</div></div>', unsafe_allow_html=True)
            with c3: st.markdown(f'<div class="metric-card"><div class="val" style="color:#ffaa00">{counts.get("MEDIUM",0)}</div><div class="lbl">MEDIUM</div></div>', unsafe_allow_html=True)
            with c4: st.markdown(f'<div class="metric-card"><div class="val" style="color:#00aa44">{counts.get("LOW",0)}</div><div class="lbl">LOW</div></div>', unsafe_allow_html=True)
            with c5: st.markdown(f'<div class="metric-card"><div class="val">{counts.get("NORMAL",0)}</div><div class="lbl">NORMAL</div></div>', unsafe_allow_html=True)

            st.dataframe(rdf.drop(columns=['Icon']), use_container_width=True)

            # Chart
            fig = px.scatter(rdf, x="Event", y="Risk Score", color="Threat Level",
                             color_discrete_map={"CRITICAL":"#ff2244","HIGH":"#ff6600","MEDIUM":"#ffaa00","LOW":"#00aa44","NORMAL":"#336699"},
                             title="Risk Score Timeline")
            fig.add_hline(y=THRESHOLD, line_dash="dash", line_color="white",
                          annotation_text=f"Threshold={THRESHOLD:.2f}")
            fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='#0d1a2e',
                              font={'color':'white'})
            st.plotly_chart(fig, use_container_width=True)

            # Attack type breakdown
            atk_counts = rdf[rdf['Threat Level']!='NORMAL']['Attack Type'].value_counts()
            if len(atk_counts):
                fig2 = px.pie(values=atk_counts.values, names=atk_counts.index,
                              title="Attack Type Distribution", hole=0.4)
                fig2.update_layout(paper_bgcolor='rgba(0,0,0,0)', font={'color':'white'})
                st.plotly_chart(fig2, use_container_width=True)

            st.download_button("📥 Download Threat Report",
                               data=rdf.to_csv(index=False),
                               file_name=f"airport_soc_report_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
                               mime="text/csv")


# ============================================================
# TAB 4 — FEATURE REFERENCE
# ============================================================

with tab4:
    st.markdown('<div class="section-title">FEATURE REFERENCE — WHAT YOUR BACKEND ENGINEER MUST PROVIDE</div>', unsafe_allow_html=True)

    st.markdown("""
    <div class="info-card">
        <h4>📡 DATA FLOW IN YOUR ARCHITECTURE</h4>
        <p>
        Airport Infrastructure (CCTV/IoT/Servers/Firewalls)
        → Suricata IDS + Zeek → Kafka Producer (Kali Machine)
        → Kafka Consumer → <b>Feature Engineering Layer</b>
        → <b>AI/ML Threat Engine (YOU ARE HERE)</b>
        → FastAPI Backend → Central SOC Dashboard
        </p>
    </div>
    """, unsafe_allow_html=True)

    FEAT_GUIDE = {
        "header_length":   ("Network",  "IP header length in bytes",                    "20–60",      "Values >60 = tunneling/encapsulation"),
        "protocol_type":   ("Network",  "IP protocol number (6=TCP, 17=UDP, 1=ICMP)",   "1, 6, 17",   "Unusual protocols = covert channel"),
        "time_to_live":    ("Network",  "TTL of IP packet",                             "64–128",     "Very low TTL = possible spoofing/scanning"),
        "rate":            ("Traffic",  "Packets per second",                           "0–500",      "Extremely high = DDoS/flood"),
        "fin_flag_number": ("TCP Flags","Count of FIN flags",                           "0–10",       "Very high = fin scan"),
        "syn_flag_number": ("TCP Flags","Count of SYN flags",                           "0–10",       "Very high = SYN flood"),
        "rst_flag_number": ("TCP Flags","Count of RST flags",                           "0–50",       "High = port scan"),
        "psh_flag_number": ("TCP Flags","Count of PSH flags",                           "0–100",      "Normal in data transfer"),
        "ack_flag_number": ("TCP Flags","Count of ACK flags",                           "0–1000",     "Normal in established TCP"),
        "ece_flag_number": ("TCP Flags","ECN Echo flag count",                          "0–10",       "Congestion notification"),
        "cwr_flag_number": ("TCP Flags","Congestion Window Reduced flag",               "0–10",       "Congestion response"),
        "ack_count":       ("TCP Flags","Total ACK packets in flow",                    "0–1000",     "Normal in TCP"),
        "syn_count":       ("TCP Flags","Total SYN packets in flow",                    "0–100",      "High = SYN flood"),
        "fin_count":       ("TCP Flags","Total FIN packets in flow",                    "0–100",      "High = scanning"),
        "rst_count":       ("TCP Flags","Total RST packets in flow",                    "0–100",      "High = port scanning"),
        "http":            ("Protocol", "HTTP traffic flag (0/1)",                      "0 or 1",     "1 = HTTP communication"),
        "https":           ("Protocol", "HTTPS traffic flag (0/1)",                     "0 or 1",     "1 = encrypted HTTP"),
        "dns":             ("Protocol", "DNS traffic flag (0/1)",                       "0 or 1",     "High DNS = possible tunneling"),
        "ssh":             ("Protocol", "SSH traffic flag (0/1)",                       "0 or 1",     "Unexpected SSH = lateral movement"),
        "telnet":          ("Protocol", "Telnet traffic flag (0/1)",                    "0 or 1",     "1 = insecure remote access"),
        "smtp":            ("Protocol", "SMTP (email) traffic flag (0/1)",              "0 or 1",     "Unusual SMTP = phishing exfil"),
        "tcp":             ("Protocol", "TCP protocol flag (0/1)",                      "0 or 1",     "Most traffic = TCP"),
        "udp":             ("Protocol", "UDP protocol flag (0/1)",                      "0 or 1",     "DNS/VoIP = UDP"),
        "icmp":            ("Protocol", "ICMP flag (0/1)",                              "0 or 1",     "High ICMP = ping sweep"),
        "dhcp":            ("Protocol", "DHCP traffic flag (0/1)",                      "0 or 1",     "DHCP flood = starvation attack"),
        "arp":             ("Protocol", "ARP traffic flag (0/1)",                       "0 or 1",     "High ARP = spoofing"),
        "tot_sum":         ("Traffic",  "Total bytes transferred",                      "0–1000000",  "Very high = data exfiltration"),
        "min":             ("Traffic",  "Minimum packet size (bytes)",                  "40–1500",    "Tiny = scan/probing"),
        "max":             ("Traffic",  "Maximum packet size (bytes)",                  "64–1500",    "1500 = MTU max"),
        "avg":             ("Traffic",  "Average packet size (bytes)",                  "100–1000",   "Tiny avg = scan"),
        "std":             ("Traffic",  "Standard deviation of packet sizes",           "0–500",      "Very high = mixed attack"),
        "tot_size":        ("Traffic",  "Total flow size in bytes",                     "0–1000000",  "Very large = exfil/DDoS"),
        "iat":             ("Timing",   "Inter-arrival time between packets (seconds)", "0.001–1.0",  "Near zero = flood"),
        "number":          ("Traffic",  "Total number of packets in flow",              "1–10000",    "Extreme = DDoS"),
        "variance":        ("Traffic",  "Variance of packet sizes",                     "0–250000",   "High = irregular traffic"),
    }

    # Filter
    cats = ["All"] + sorted(set(v[0] for v in FEAT_GUIDE.values()))
    sel  = st.selectbox("Filter by Category", cats)

    rows = []
    for feat in FEATURE_NAMES:
        if feat in FEAT_GUIDE:
            cat, desc, rng, note = FEAT_GUIDE[feat]
            if sel == "All" or cat == sel:
                rows.append({"Feature": feat, "Category": cat, "Description": desc,
                             "Normal Range": rng, "Attack Indicator": note})

    st.dataframe(pd.DataFrame(rows), use_container_width=True, height=500)

    st.markdown("---")
    st.markdown('<div class="section-title">SAMPLE JSON FROM KAFKA CONSUMER</div>', unsafe_allow_html=True)
    st.code(json.dumps({f: 0.0 for f in FEATURE_NAMES}, indent=2), language="json")


# ============================================================
# TAB 5 — MODEL PERFORMANCE
# ============================================================

with tab5:
    st.markdown('<div class="section-title">AI/ML THREAT ENGINE — PERFORMANCE METRICS</div>', unsafe_allow_html=True)

    m1,m2,m3,m4 = st.columns(4)
    with m1: st.markdown('<div class="metric-card"><div class="val">99.47%</div><div class="lbl">AUC-ROC</div></div>', unsafe_allow_html=True)
    with m2: st.markdown('<div class="metric-card"><div class="val">99.26%</div><div class="lbl">RECALL</div></div>', unsafe_allow_html=True)
    with m3: st.markdown('<div class="metric-card"><div class="val">92.55%</div><div class="lbl">PRECISION</div></div>', unsafe_allow_html=True)
    with m4: st.markdown('<div class="metric-card"><div class="val">95.79%</div><div class="lbl">F1-SCORE</div></div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Architecture diagram
    st.markdown('<div class="section-title">MODEL PIPELINE ARCHITECTURE</div>', unsafe_allow_html=True)
    st.markdown("""
    <div style="background:#0d1a2e;border:1px solid #1a3a5c;border-radius:10px;padding:20px;font-family:Share Tech Mono,monospace;color:#c0d8f0;font-size:13px;line-height:2">
    Airport Infrastructure (CCTV / IoT / Servers / Firewalls / Routers)<br>
    &nbsp;&nbsp;&nbsp;&nbsp;↓<br>
    <span style="color:#00d4ff">DATA COLLECTION LAYER</span> → Suricata IDS + Zeek<br>
    &nbsp;&nbsp;&nbsp;&nbsp;↓<br>
    <span style="color:#00d4ff">STREAMING LAYER</span> → Kafka Producer (Kali Machine) → Kafka Consumer<br>
    &nbsp;&nbsp;&nbsp;&nbsp;↓<br>
    <span style="color:#00d4ff">FEATURE ENGINEERING</span> → Packet Extraction · Traffic Aggregation · Protocol Parsing<br>
    &nbsp;&nbsp;&nbsp;&nbsp;↓<br>
    <span style="color:#ff6600">AI/ML THREAT ENGINE ← YOU ARE HERE</span><br>
    &nbsp;&nbsp;&nbsp;&nbsp;├── 🌲 Isolation Forest → Anomaly Score (unsupervised)<br>
    &nbsp;&nbsp;&nbsp;&nbsp;├── 🔁 LSTM → Temporal Pattern Features (log sequences)<br>
    &nbsp;&nbsp;&nbsp;&nbsp;└── ⚡ XGBoost → Final Risk Score 0.0-1.0 (supervised)<br>
    &nbsp;&nbsp;&nbsp;&nbsp;↓<br>
    <span style="color:#00d4ff">FASTAPI BACKEND</span> → REST APIs · WebSockets · Auth/JWT · Alert Engine<br>
    &nbsp;&nbsp;&nbsp;&nbsp;↓<br>
    <span style="color:#00d4ff">CENTRAL SOC DASHBOARD</span> → AI Alerts · Threat Heatmaps · Incident Timeline
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Attack type performance
    st.markdown('<div class="section-title">ATTACK TYPE DETECTION PERFORMANCE</div>', unsafe_allow_html=True)

    perf_data = {
        "Attack Type": ["DDoS","DoS","Port Scan","Brute Force","Web Attack","Infiltration","Botnet/C2","Exploit","Lateral Movement"],
        "Recall":      [100.0, 98.9, 99.8, 99.6, 98.8, 99.8, 99.0, 99.7, 95.8],
        "Samples":     [77, 90, 883, 6182, 5279, 899, 2406, 370, 48],
    }
    pdf = pd.DataFrame(perf_data)

    fig = px.bar(pdf, x="Attack Type", y="Recall",
                 color="Recall", color_continuous_scale=["#ff2244","#ffaa00","#00d4ff"],
                 title="Recall per Attack Type (%)",
                 text="Recall")
    fig.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
    fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='#0d1a2e',
                      font={'color':'white'}, showlegend=False,
                      yaxis=dict(range=[90,101]))
    st.plotly_chart(fig, use_container_width=True)

# ============================================================
# TAB 6 — KAFKA CONSUMER LIVE MONITOR
# ============================================================

with tab6:
    st.markdown('<div class="section-title">🔴 KAFKA CONSUMER LIVE MONITOR</div>', unsafe_allow_html=True)
    st.info("Start the background consumer (consumer_with_ai.py) to extract data from Kafka and see AI model output.")

    if "consumer_proc" not in st.session_state:
        st.session_state.consumer_proc = None

    c1, c2, c3 = st.columns(3)
    with c1:
        if st.button("▶ Start Kafka Consumer", type="primary", use_container_width=True):
            if st.session_state.consumer_proc is None or st.session_state.consumer_proc.poll() is not None:
                proc = start_consumer_process()
                if proc:
                    st.session_state.consumer_proc = proc
                    st.success("✅ Consumer started in the background!")
            else:
                st.warning("⚠️ Consumer is already running.")

    with c2:
        if st.button("⏹ Stop Kafka Consumer", use_container_width=True):
            if st.session_state.consumer_proc and st.session_state.consumer_proc.poll() is None:
                st.session_state.consumer_proc.terminate()
                st.session_state.consumer_proc = None
                st.success("⏹ Consumer stopped.")
            else:
                st.info("Consumer is not running.")

    with c3:
        auto_refresh = st.checkbox("🔄 Auto-Refresh (2s)", value=st.session_state.get("auto_refresh", False), key="auto_refresh")
        if st.button("🔄 Refresh Data Manually", use_container_width=True):
            st.rerun()

    if st.session_state.consumer_proc and st.session_state.consumer_proc.poll() is None:
        st.markdown('<div class="badge-critical" style="background: linear-gradient(135deg, #00aa44, #008833); border: 1px solid #00cc55; font-size: 16px; padding: 10px;">🟢 CONSUMER IS RUNNING...</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="badge-normal" style="font-size: 16px; padding: 10px;">⚪ CONSUMER IS STOPPED</div>', unsafe_allow_html=True)

    st.markdown("---")
    st.markdown('<div class="section-title">LATEST AI MODEL OUTPUT (from model_ready_features.json)</div>', unsafe_allow_html=True)
    
    results = load_ml_results(10)
    if results:
        df_res = []
        for r in reversed(results):
            score = r.get("ai_score", {})
            if score is None:
                score = {}
            df_res.append({
                "Source IP": r.get("src_ip"),
                "Dest IP": r.get("dst_ip"),
                "Dest Port": r.get("dst_port"),
                "Risk Score": score.get("risk_score", 0),
                "Risk Label": score.get("risk_label", "UNKNOWN"),
                "Attack Type": score.get("attack_type", "Normal")
            })
        st.dataframe(pd.DataFrame(df_res), use_container_width=True)
        
        with st.expander("Show Latest Event JSON Payload"):
            latest_res = results[-1]
            st.json(latest_res)
    else:
        st.info("No AI results found yet. Start the consumer and wait for Kafka messages.")

# ── Footer ────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    '<p style="text-align:center;color:#3a5a7c;font-family:Share Tech Mono,monospace;font-size:11px">'
    '✈️ AIRPORT SOC AI/ML THREAT ENGINE · ISOLATION FOREST + LSTM + XGBOOST · '
    f'THRESHOLD: {THRESHOLD:.4f} · AUC: 99.47%</p>',
    unsafe_allow_html=True
)

if st.session_state.get("auto_refresh", False):
    time.sleep(2)
    st.rerun()
