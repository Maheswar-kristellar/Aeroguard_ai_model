# ============================================================
# SOC AI/ML - Streamlit Manual Testing App
# Run: streamlit run streamlit_tester.py
# ============================================================

import os
import sys
import numpy as np
import joblib
import torch
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import json
import threading
import time
from collections import deque

SOC_PATH = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SOC_PATH)

from pipeline.train_lstm import SOC_LSTM, LSTM_CONFIG
from config import MODELS_DIR, DATA_PROCESSED, THRESHOLDS

# Optional Kafka import
try:
    from kafka import KafkaConsumer
    KAFKA_AVAILABLE = True
except Exception:
    KAFKA_AVAILABLE = False

# ── Page Config ───────────────────────────────────────────
st.set_page_config(
    page_title="SOC AI Model Tester",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #0e1117; }
    .stMetric { background-color: #1e2130; padding: 10px; border-radius: 8px; }
    .risk-critical { background-color: #ff4444; color: white; padding: 15px; border-radius: 10px; text-align: center; font-size: 24px; font-weight: bold; }
    .risk-high     { background-color: #ff8800; color: white; padding: 15px; border-radius: 10px; text-align: center; font-size: 24px; font-weight: bold; }
    .risk-medium   { background-color: #ffcc00; color: black; padding: 15px; border-radius: 10px; text-align: center; font-size: 24px; font-weight: bold; }
    .risk-low      { background-color: #44bb44; color: white; padding: 15px; border-radius: 10px; text-align: center; font-size: 24px; font-weight: bold; }
    .risk-normal   { background-color: #336699; color: white; padding: 15px; border-radius: 10px; text-align: center; font-size: 24px; font-weight: bold; }
    .feature-box   { background-color: #1e2130; padding: 10px; border-radius: 8px; margin: 5px 0; }
</style>
""", unsafe_allow_html=True)


# ── Load Models (cached) ──────────────────────────────────
@st.cache_resource
def load_models():
    try:
        IF_MODEL      = joblib.load(os.path.join(MODELS_DIR, "isolation_forest", "iso_forest.pkl"))
        XGB_MODEL     = joblib.load(os.path.join(MODELS_DIR, "xgboost", "xgb_model.pkl"))
        SCALER        = joblib.load(os.path.join(DATA_PROCESSED, "scaler.pkl"))
        FEATURE_NAMES = joblib.load(os.path.join(DATA_PROCESSED, "feature_names.pkl"))

        LSTM_MODEL = SOC_LSTM(
            input_size=LSTM_CONFIG["input_size"],
            hidden_size=LSTM_CONFIG["hidden_size"],
            num_layers=LSTM_CONFIG["num_layers"],
            output_features=LSTM_CONFIG["output_features"],
        )
        LSTM_MODEL.load_state_dict(torch.load(
            os.path.join(MODELS_DIR, "lstm", "lstm_model.pt"),
            map_location="cpu"
        ))
        LSTM_MODEL.eval()

        thresh_path = os.path.join(MODELS_DIR, "xgboost", "optimal_threshold.pkl")
        THRESHOLD = joblib.load(thresh_path) if os.path.exists(thresh_path) else 0.5

        return IF_MODEL, XGB_MODEL, SCALER, FEATURE_NAMES, LSTM_MODEL, THRESHOLD, None
    except Exception as e:
        return None, None, None, None, None, 0.5, str(e)


def score_event(features_array, IF_MODEL, XGB_MODEL, SCALER, LSTM_MODEL, FEATURE_NAMES, THRESHOLD, scaled=False):
    """Score a single event with all 3 models."""
    XGB_FEATURES = XGB_MODEL.n_features_in_
    IF_FEATURES  = IF_MODEL.n_features_in_

    # Build correct feature array
    arr = np.array([float(features_array.get(n, 0.0)) for n in FEATURE_NAMES], dtype=np.float32)
    X   = arr.reshape(1, -1)

    # Scale
    if not scaled:
        try:
            X_scaled = SCALER.transform(X)
        except:
            X_scaled = X
    else:
        X_scaled = X

    # IF score
    raw_if   = IF_MODEL.decision_function(X_scaled)
    if_score = float(np.clip(1 - (raw_if[0] + 0.5), 0, 1))

    # LSTM features
    seq = np.zeros((1, 30, LSTM_CONFIG["input_size"]), dtype=np.float32)
    with torch.no_grad():
        lstm_feats = np.asarray(
            LSTM_MODEL(torch.FloatTensor(seq), return_features=True).tolist(),
            dtype=np.float32,
        )

    # Combine
    X_combined = np.hstack([X_scaled, [[if_score]], lstm_feats])
    if X_combined.shape[1] < XGB_FEATURES:
        pad = np.zeros((1, XGB_FEATURES - X_combined.shape[1]))
        X_combined = np.hstack([X_combined, pad])
    X_combined = X_combined[:, :XGB_FEATURES]

    risk_score = float(XGB_MODEL.predict_proba(X_combined)[0, 1])

    if risk_score >= THRESHOLDS["critical"]:   label, icon, color = "CRITICAL", "🔴", "risk-critical"
    elif risk_score >= THRESHOLDS["high"]:     label, icon, color = "HIGH",     "🟠", "risk-high"
    elif risk_score >= THRESHOLDS["medium"]:   label, icon, color = "MEDIUM",   "🟡", "risk-medium"
    elif risk_score >= THRESHOLDS["low"]:      label, icon, color = "LOW",      "🟢", "risk-low"
    else:                                      label, icon, color = "NORMAL",   "⚪", "risk-normal"

    # Ensemble reasoning (heuristic, mirrors consumer behavior)
    IF_ANOMALY_THRESHOLD = 0.8
    ensemble_reasons = []
    if if_score >= IF_ANOMALY_THRESHOLD:
        ensemble_reasons.append('isolation_forest')
    if risk_score >= THRESHOLD:
        ensemble_reasons.append('xgboost_binary')

    return {
        "risk_score": risk_score,
        "risk_label": label,
        "if_score":   if_score,
        "icon":       icon,
        "color":      color,
        "ensemble_reasons": ensemble_reasons,
    }


# ── Load models ───────────────────────────────────────────
IF_MODEL, XGB_MODEL, SCALER, FEATURE_NAMES, LSTM_MODEL, THRESHOLD, error = load_models()

# ── Sidebar ───────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/color/96/shield.png", width=80)
    st.title("🛡️ SOC AI Tester")
    st.markdown("---")

    if error:
        st.error(f"❌ Models not loaded: {error}")
    else:
        st.success("✅ All models loaded!")
        st.metric("IF Features",  IF_MODEL.n_features_in_)
        st.metric("XGB Features", XGB_MODEL.n_features_in_)
        st.metric("Threshold",    f"{THRESHOLD:.4f}")

    st.markdown("---")
    st.markdown("### Risk Levels")
    st.markdown("🔴 **CRITICAL** ≥ 0.6")
    st.markdown("🟠 **HIGH**     ≥ 0.4")
    st.markdown("🟡 **MEDIUM**   ≥ 0.2")
    st.markdown("🟢 **LOW**      ≥ 0.1")
    st.markdown("⚪ **NORMAL**   < 0.1")

    st.markdown("---")
    mode = st.radio(
        "Input Mode",
        ["📝 Manual Entry", "💻 JSON Entry", "📋 Preset Examples", "📊 Bulk CSV Upload", "🔍 Feature Guide", "🛰️ Kafka Stream"]
    )

# ── Main Header ───────────────────────────────────────────
st.title("🛡️ SOC AI Model — Manual Testing Interface")
st.markdown("Test your trained AI model by entering network event data manually")
st.markdown("---")

if error:
    st.error(f"❌ Could not load models: {error}")
    st.info("Make sure you have run `python run_pipeline.py` first!")
    st.stop()


# ============================================================
# MODE 1 — MANUAL ENTRY
# ============================================================

if mode == "📝 Manual Entry":
    st.subheader("📝 Enter Network Event Features")

    # Group features by category
    NETWORK_FEATURES = [f for f in FEATURE_NAMES if any(k in f.lower() for k in
        ['ip', 'port', 'proto', 'tcp', 'udp', 'icmp', 'http', 'https',
         'dns', 'ssh', 'ftp', 'telnet', 'smtp', 'tls', 'irc', 'dhcp',
         'arp', 'igmp', 'llc'])]

    TRAFFIC_FEATURES = [f for f in FEATURE_NAMES if any(k in f.lower() for k in
        ['byte', 'pkt', 'packet', 'rate', 'size', 'tot', 'sum',
         'min', 'max', 'avg', 'std', 'iat', 'variance', 'number'])]

    FLAG_FEATURES = [f for f in FEATURE_NAMES if any(k in f.lower() for k in
        ['flag', 'fin', 'syn', 'rst', 'psh', 'ack', 'ece', 'cwr', 'count'])]

    OTHER_FEATURES = [f for f in FEATURE_NAMES if f not in NETWORK_FEATURES
                      and f not in TRAFFIC_FEATURES and f not in FLAG_FEATURES]

    feature_values = {}

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("### 🌐 Network Features")
        for feat in NETWORK_FEATURES[:15]:
            feature_values[feat] = st.number_input(
                feat, value=0.0, key=f"net_{feat}",
                help=f"Feature: {feat}"
            )

    with col2:
        st.markdown("### 📊 Traffic Features")
        for feat in TRAFFIC_FEATURES[:15]:
            feature_values[feat] = st.number_input(
                feat, value=0.0, key=f"traf_{feat}",
                help=f"Feature: {feat}"
            )

    with col3:
        st.markdown("### 🚩 Flag Features")
        for feat in FLAG_FEATURES[:10]:
            feature_values[feat] = st.number_input(
                feat, min_value=0.0, max_value=1.0,
                value=0.0, key=f"flag_{feat}",
                help=f"0 = not set, 1 = set"
            )
        st.markdown("### 🔧 Other Features")
        for feat in OTHER_FEATURES[:5]:
            feature_values[feat] = st.number_input(
                feat, value=0.0, key=f"oth_{feat}"
            )

    # Fill remaining features with 0
    for feat in FEATURE_NAMES:
        if feat not in feature_values:
            feature_values[feat] = 0.0

    st.markdown("---")
    if st.button("🔍 SCORE THIS EVENT", type="primary", use_container_width=True):
        result = score_event(feature_values, IF_MODEL, XGB_MODEL, SCALER, LSTM_MODEL, FEATURE_NAMES, THRESHOLD)

        st.markdown("---")
        st.subheader("📊 Results")

        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.markdown(f'<div class="{result["color"]}">{result["icon"]} {result["risk_label"]}</div>', unsafe_allow_html=True)
        with col2:
            st.metric("Risk Score",    f"{result['risk_score']:.4f}")
        with col3:
            st.metric("IF Score",      f"{result['if_score']:.4f}")
        with col4:
            st.metric("Threshold",     f"{THRESHOLD:.4f}")

        # Risk gauge
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=result['risk_score'],
            domain={'x': [0, 1], 'y': [0, 1]},
            title={'text': "Risk Score"},
            gauge={
                'axis': {'range': [0, 1]},
                'bar': {'color': "red" if result['risk_score'] > 0.6 else
                                 "orange" if result['risk_score'] > 0.4 else
                                 "yellow" if result['risk_score'] > 0.2 else "green"},
                'steps': [
                    {'range': [0, 0.1],   'color': '#1a3a1a'},
                    {'range': [0.1, 0.2], 'color': '#1a3a1a'},
                    {'range': [0.2, 0.4], 'color': '#3a3a1a'},
                    {'range': [0.4, 0.6], 'color': '#3a2a1a'},
                    {'range': [0.6, 1.0], 'color': '#3a1a1a'},
                ],
                'threshold': {
                    'line': {'color': "white", 'width': 4},
                    'thickness': 0.75,
                    'value': THRESHOLD
                }
            }
        ))
        fig.update_layout(
            height=300,
            paper_bgcolor='rgba(0,0,0,0)',
            font={'color': 'white'}
        )
        st.plotly_chart(fig, use_container_width=True)


# ============================================================
# MODE 1.5 — JSON ENTRY
# ============================================================

elif mode == "💻 JSON Entry":
    st.subheader("💻 Enter Network Event as JSON")
    st.markdown("Paste a JSON dictionary containing feature names and their values.")

    # Show a small template
    default_json = json.dumps({
        "Flow Duration": 120.0,
        "Total Fwd Packet": 5.0,
        "Total Bwd packets": 3.0,
        "SYN Flag Count": 1.0,
        "ACK Flag Count": 4.0
    }, indent=4)

    json_input = st.text_area(
        "JSON Event Payload",
        value=default_json,
        height=300,
        help="Enter a JSON object with feature keys matching your model's expected features."
    )

    st.markdown("---")
    if st.button("🔍 SCORE THIS JSON EVENT", type="primary", use_container_width=True):
        try:
            parsed_data = json.loads(json_input)
            if not isinstance(parsed_data, dict):
                st.error("❌ Invalid JSON: Expected a JSON object/dictionary.")
            else:
                # Map keys to feature values using smart mapping from backend keys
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

                feature_values = {}
                for feat in FEATURE_NAMES:
                    if feat in parsed_data:
                        feature_values[feat] = float(parsed_data[feat])
                    elif feat in key_mapping and key_mapping[feat] in parsed_data:
                        feature_values[feat] = float(parsed_data[key_mapping[feat]])
                    else:
                        # Fallback calculations for derived averages
                        if feat == "Average Packet Size":
                            total_bytes = float(parsed_data.get("src_bytes", 0.0)) + float(parsed_data.get("dst_bytes", 0.0))
                            total_pkts = float(parsed_data.get("src_pkts", 0.0)) + float(parsed_data.get("dst_pkts", 0.0))
                            feature_values[feat] = total_bytes / (total_pkts + 1e-6)
                        elif feat == "Fwd Segment Size Avg":
                            src_bytes = float(parsed_data.get("src_bytes", 0.0))
                            src_pkts = float(parsed_data.get("src_pkts", 0.0))
                            feature_values[feat] = src_bytes / (src_pkts + 1e-6)
                        elif feat == "Bwd Segment Size Avg":
                            dst_bytes = float(parsed_data.get("dst_bytes", 0.0))
                            dst_pkts = float(parsed_data.get("dst_pkts", 0.0))
                            feature_values[feat] = dst_bytes / (dst_pkts + 1e-6)
                        elif feat == "Subflow Fwd Packets":
                            feature_values[feat] = float(parsed_data.get("src_pkts", 0.0))
                        elif feat == "Subflow Fwd Bytes":
                            feature_values[feat] = float(parsed_data.get("src_bytes", 0.0))
                        elif feat == "Subflow Bwd Packets":
                            feature_values[feat] = float(parsed_data.get("dst_pkts", 0.0))
                        elif feat == "Subflow Bwd Bytes":
                            feature_values[feat] = float(parsed_data.get("dst_bytes", 0.0))
                        else:
                            feature_values[feat] = 0.0

                result = score_event(feature_values, IF_MODEL, XGB_MODEL, SCALER, LSTM_MODEL, FEATURE_NAMES, THRESHOLD)

                st.markdown("---")
                st.subheader("📊 Results")

                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.markdown(f'<div class="{result["color"]}">{result["icon"]} {result["risk_label"]}</div>', unsafe_allow_html=True)
                with col2:
                    st.metric("Risk Score",    f"{result['risk_score']:.4f}")
                with col3:
                    st.metric("IF Score",      f"{result['if_score']:.4f}")
                with col4:
                    st.metric("Threshold",     f"{THRESHOLD:.4f}")

                # Risk gauge
                fig = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=result['risk_score'],
                    domain={'x': [0, 1], 'y': [0, 1]},
                    title={'text': "Risk Score"},
                    gauge={
                        'axis': {'range': [0, 1]},
                        'bar': {'color': "red" if result['risk_score'] > 0.6 else
                                         "orange" if result['risk_score'] > 0.4 else
                                         "yellow" if result['risk_score'] > 0.2 else "green"},
                        'steps': [
                            {'range': [0, 0.1],   'color': '#1a3a1a'},
                            {'range': [0.1, 0.2], 'color': '#1a3a1a'},
                            {'range': [0.2, 0.4], 'color': '#3a3a1a'},
                            {'range': [0.4, 0.6], 'color': '#3a2a1a'},
                            {'range': [0.6, 1.0], 'color': '#3a1a1a'},
                        ],
                        'threshold': {
                            'line': {'color': "white", 'width': 4},
                            'thickness': 0.75,
                            'value': THRESHOLD
                        }
                    }
                ))
                fig.update_layout(
                    height=300,
                    paper_bgcolor='rgba(0,0,0,0)',
                    font={'color': 'white'}
                )
                st.plotly_chart(fig, use_container_width=True)
        except Exception as e:
            st.error(f"❌ Error parsing/scoring JSON: {e}")


# ============================================================
# MODE 2 — PRESET EXAMPLES
# ============================================================

elif mode == "📋 Preset Examples":
    st.subheader("📋 Preset Attack/Normal Examples")
    st.info("These are real examples from your training data")

    # Load actual test data
    try:
        X_test = np.load(os.path.join(DATA_PROCESSED, "X_test.npy"))
        y_test = np.load(os.path.join(DATA_PROCESSED, "y_test.npy"))
        y_binary = (y_test > 0).astype(int)

        # Pick examples
        normal_indices = np.where(y_binary == 0)[0][:5]
        attack_indices = np.where(y_binary == 1)[0][:5]

        tab1, tab2 = st.tabs(["⚪ Normal Traffic Examples", "🔴 Attack Traffic Examples"])

        with tab1:
            for i, idx in enumerate(normal_indices):
                with st.expander(f"Normal Example {i+1} (index={idx})"):
                    features_dict = dict(zip(FEATURE_NAMES, X_test[idx]))
                    df = pd.DataFrame(
                        list(features_dict.items()),
                        columns=["Feature", "Value (scaled)"]
                    )
                    st.dataframe(df, use_container_width=True)

                    if st.button(f"Score Normal {i+1}", key=f"norm_{i}"):
                        result = score_event(features_dict, IF_MODEL, XGB_MODEL, SCALER, LSTM_MODEL, FEATURE_NAMES, THRESHOLD, scaled=True)
                        col1, col2 = st.columns(2)
                        with col1:
                            st.markdown(f'<div class="{result["color"]}">{result["icon"]} {result["risk_label"]}</div>', unsafe_allow_html=True)
                        with col2:
                            st.metric("Risk Score", f"{result['risk_score']:.4f}")

        with tab2:
            for i, idx in enumerate(attack_indices):
                attack_type = int(y_test[idx])
                with st.expander(f"Attack Example {i+1} — Type {attack_type} (index={idx})"):
                    features_dict = dict(zip(FEATURE_NAMES, X_test[idx]))
                    df = pd.DataFrame(
                        list(features_dict.items()),
                        columns=["Feature", "Value (scaled)"]
                    )
                    st.dataframe(df, use_container_width=True)

                    if st.button(f"Score Attack {i+1}", key=f"atk_{i}"):
                        result = score_event(features_dict, IF_MODEL, XGB_MODEL, SCALER, LSTM_MODEL, FEATURE_NAMES, THRESHOLD, scaled=True)
                        col1, col2 = st.columns(2)
                        with col1:
                            st.markdown(f'<div class="{result["color"]}">{result["icon"]} {result["risk_label"]}</div>', unsafe_allow_html=True)
                        with col2:
                            st.metric("Risk Score", f"{result['risk_score']:.4f}")

    except Exception as e:
        st.error(f"Could not load test data: {e}")


# ============================================================
# MODE 3 — BULK CSV UPLOAD
# ============================================================

elif mode == "📊 Bulk CSV Upload":
    st.subheader("📊 Bulk Score from CSV File")

    st.info(f"""
    Upload a CSV with these {len(FEATURE_NAMES)} columns:
    `{', '.join(FEATURE_NAMES[:5])}...`
    """)

    # Download template
    template_df = pd.DataFrame(columns=FEATURE_NAMES)
    template_df.loc[0] = [0.0] * len(FEATURE_NAMES)
    csv_template = template_df.to_csv(index=False)

    st.download_button(
        "📥 Download CSV Template",
        data=csv_template,
        file_name="soc_ai_template.csv",
        mime="text/csv"
    )

    uploaded_file = st.file_uploader("Upload your CSV", type=["csv"])

    if uploaded_file:
        df = pd.read_csv(uploaded_file)
        st.success(f"✅ Loaded {len(df)} rows")
        st.dataframe(df.head(), use_container_width=True)

        if st.button("🔍 Score All Events", type="primary"):
            results = []
            progress = st.progress(0)

            for i, row in df.iterrows():
                features_dict = {f: float(row.get(f, 0.0)) for f in FEATURE_NAMES}
                result = score_event(features_dict, IF_MODEL, XGB_MODEL, SCALER, LSTM_MODEL, FEATURE_NAMES, THRESHOLD)
                results.append({
                    "Row": i,
                    "Risk Score": result['risk_score'],
                    "Risk Label": result['risk_label'],
                    "Icon":       result['icon'],
                    "IF Score":   result['if_score'],
                })
                progress.progress((i+1) / len(df))

            results_df = pd.DataFrame(results)
            st.dataframe(results_df, use_container_width=True)

            # Summary
            col1, col2, col3, col4, col5 = st.columns(5)
            counts = results_df['Risk Label'].value_counts()
            with col1: st.metric("🔴 Critical", counts.get("CRITICAL", 0))
            with col2: st.metric("🟠 High",     counts.get("HIGH",     0))
            with col3: st.metric("🟡 Medium",   counts.get("MEDIUM",   0))
            with col4: st.metric("🟢 Low",      counts.get("LOW",      0))
            with col5: st.metric("⚪ Normal",   counts.get("NORMAL",   0))

            # Distribution chart
            fig = px.histogram(
                results_df, x="Risk Score", nbins=50,
                color="Risk Label",
                color_discrete_map={
                    "CRITICAL": "#ff4444", "HIGH": "#ff8800",
                    "MEDIUM": "#ffcc00", "LOW": "#44bb44", "NORMAL": "#336699"
                },
                title="Risk Score Distribution"
            )
            fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', font={'color':'white'})
            st.plotly_chart(fig, use_container_width=True)

            # Download results
            st.download_button(
                "📥 Download Results CSV",
                data=results_df.to_csv(index=False),
                file_name="soc_ai_results.csv",
                mime="text/csv"
            )


# ============================================================
# MODE 4 — FEATURE GUIDE
# ============================================================

elif mode == "🔍 Feature Guide":
    st.subheader("🔍 Feature Guide — What Data Does the Model Need?")

    st.markdown("""
    Your model was trained on **CIC-UNSW dataset** features.
    Below is a complete guide to what each feature means and
    what values to enter for accurate predictions.
    """)

    # Feature descriptions
    FEATURE_GUIDE = {
        "header_length":   ("Network", "IP header length in bytes", "20-60", "High values may indicate tunneling"),
        "protocol_type":   ("Network", "Protocol number (6=TCP, 17=UDP, 1=ICMP)", "1,6,17", "Use numeric value"),
        "time_to_live":    ("Network", "TTL value of IP packet", "0-255", "Low TTL may indicate scanning"),
        "rate":            ("Traffic", "Packet rate (packets/sec)", "0-10000", "Very high = DDoS"),
        "fin_flag_number": ("TCP Flags", "FIN flag count", "0-1000", "High = scan or teardown"),
        "syn_flag_number": ("TCP Flags", "SYN flag count", "0-1000", "Very high = SYN flood"),
        "rst_flag_number": ("TCP Flags", "RST flag count", "0-1000", "High = port scan"),
        "psh_flag_number": ("TCP Flags", "PSH flag count", "0-1000", "Normal in HTTP/data transfer"),
        "ack_flag_number": ("TCP Flags", "ACK flag count", "0-1000", "Normal in established connections"),
        "ack_count":       ("TCP Flags", "Total ACK packets", "0+", "Normal in TCP"),
        "syn_count":       ("TCP Flags", "Total SYN packets", "0+", "High = possible SYN flood"),
        "fin_count":       ("TCP Flags", "Total FIN packets", "0+", "Normal in connection teardown"),
        "rst_count":       ("TCP Flags", "Total RST packets", "0+", "High = scan or attack"),
        "http":            ("Protocol", "Is HTTP traffic? (0 or 1)", "0 or 1", "1 = HTTP traffic"),
        "https":           ("Protocol", "Is HTTPS traffic? (0 or 1)", "0 or 1", "1 = HTTPS traffic"),
        "dns":             ("Protocol", "Is DNS traffic? (0 or 1)", "0 or 1", "1 = DNS query/response"),
        "ssh":             ("Protocol", "Is SSH traffic? (0 or 1)", "0 or 1", "1 = SSH session"),
        "tcp":             ("Protocol", "Is TCP protocol? (0 or 1)", "0 or 1", "1 = TCP"),
        "udp":             ("Protocol", "Is UDP protocol? (0 or 1)", "0 or 1", "1 = UDP"),
        "icmp":            ("Protocol", "Is ICMP? (0 or 1)", "0 or 1", "1 = ping/traceroute"),
        "tot_sum":         ("Traffic", "Total bytes transferred", "0+", "Very high = data exfil"),
        "min":             ("Traffic", "Min packet size", "0-1500", "Very small = scan"),
        "max":             ("Traffic", "Max packet size", "0-1500", "1500 = max MTU"),
        "avg":             ("Traffic", "Average packet size", "0-1500", "Tiny avg = scan"),
        "std":             ("Traffic", "Std deviation of packet sizes", "0+", "High std = mixed traffic"),
        "tot_size":        ("Traffic", "Total traffic size in bytes", "0+", "Large = data transfer"),
        "iat":             ("Timing", "Inter-arrival time (ms)", "0+", "Very low = flood"),
        "number":          ("Traffic", "Number of packets in flow", "0+", "Very high = DDoS"),
        "variance":        ("Traffic", "Variance of packet sizes", "0+", "High = irregular traffic"),
    }

    # Show as table
    guide_data = []
    for feat in FEATURE_NAMES:
        if feat in FEATURE_GUIDE:
            cat, desc, typical, note = FEATURE_GUIDE[feat]
            guide_data.append({
                "Feature":      feat,
                "Category":     cat,
                "Description":  desc,
                "Typical Range":typical,
                "Attack Indicator": note
            })
        else:
            guide_data.append({
                "Feature":      feat,
                "Category":     "Other",
                "Description":  "Numeric network feature",
                "Typical Range":"0+",
                "Attack Indicator": "Depends on context"
            })

    guide_df = pd.DataFrame(guide_data)

    # Filter by category
    categories = ["All"] + sorted(guide_df["Category"].unique().tolist())
    selected_cat = st.selectbox("Filter by Category", categories)

    if selected_cat != "All":
        filtered = guide_df[guide_df["Category"] == selected_cat]
    else:
        filtered = guide_df

    st.dataframe(filtered, use_container_width=True, height=500)

    # Example values for common attacks
    st.markdown("---")
    st.subheader("🎯 Example Feature Values for Common Attacks")

    examples = {
        "Normal HTTP Browse": {
            "http": 1, "tcp": 1, "syn_flag_number": 1, "ack_flag_number": 10,
            "tot_size": 5000, "rate": 5.0, "avg": 500, "number": 10
        },
        "Port Scan": {
            "tcp": 1, "syn_flag_number": 1000, "rst_flag_number": 500,
            "rate": 500, "avg": 40, "number": 1000, "tot_size": 40000
        },
        "DDoS (SYN Flood)": {
            "tcp": 1, "syn_flag_number": 10000, "rate": 10000,
            "avg": 40, "number": 10000, "tot_size": 400000, "iat": 0.1
        },
        "SSH Brute Force": {
            "ssh": 1, "tcp": 1, "syn_flag_number": 500,
            "rate": 50, "number": 500, "tot_size": 25000
        },
        "DNS Tunneling": {
            "dns": 1, "udp": 1, "tot_size": 50000,
            "number": 1000, "avg": 50, "rate": 100
        },
    }

    selected_example = st.selectbox("Select Attack Type", list(examples.keys()))
    example_vals = examples[selected_example]

    col1, col2 = st.columns(2)
    with col1:
        st.json(example_vals)
    with col2:
        st.info(f"""
        **How to use:**
        1. Go to 📝 Manual Entry
        2. Enter these values
        3. Leave others as 0
        4. Click Score Event
        """)

    if st.button(f"🔍 Score {selected_example} Now", type="primary"):
        features_dict = {f: float(example_vals.get(f, 0.0)) for f in FEATURE_NAMES}
        result = score_event(features_dict, IF_MODEL, XGB_MODEL, SCALER, LSTM_MODEL, FEATURE_NAMES, THRESHOLD)
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown(f'<div class="{result["color"]}">{result["icon"]} {result["risk_label"]}</div>', unsafe_allow_html=True)
        with col2:
            st.metric("Risk Score", f"{result['risk_score']:.4f}")
        with col3:
            st.metric("IF Score", f"{result['if_score']:.4f}")

# ── Footer ─────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "**SOC AI Model** | Isolation Forest + LSTM + XGBoost | "
    f"Threshold: {THRESHOLD:.4f}"
)


# ============================================================
# MODE 5 — KAFKA STREAM
# ============================================================

elif mode == "🛰️ Kafka Stream":
    st.subheader("🛰️ Kafka Stream — Consume logs and score in real-time")

    if not KAFKA_AVAILABLE:
        st.error("Kafka support not available. Install `kafka-python` (pip install kafka-python).")
        st.stop()

    # Initialize session state for kafka
    if 'kafka_running' not in st.session_state:
        st.session_state.kafka_running = False
        st.session_state.kafka_results = []
        st.session_state.kafka_stats = {'total': 0, 'timestamps': deque(maxlen=500)}

    col1, col2, col3 = st.columns(3)
    with col1:
        bootstrap = st.text_input("Bootstrap servers (comma-separated)", value="localhost:9092")
        topic = st.text_input("Topic", value="soc_events")
    with col2:
        group = st.text_input("Group ID", value="soc_tester_group")
        expected = st.number_input("Expected total messages (0 = unknown)", min_value=0, value=0, step=1)
    with col3:
        max_messages = st.number_input("Max messages to keep in UI", min_value=10, value=200, step=10)

    start_col, stop_col, refresh_col = st.columns(3)
    with start_col:
        if st.button("▶ Start Consumer"):
            if not st.session_state.kafka_running:
                st.session_state.kafka_running = True

                def kafka_consumer_loop(bootstrap, topic, group, expected):
                    try:
                        consumer = KafkaConsumer(
                            topic,
                            bootstrap_servers=[s.strip() for s in bootstrap.split(',')],
                            group_id=group,
                            auto_offset_reset='latest',
                            enable_auto_commit=True,
                            value_deserializer=lambda x: x.decode('utf-8')
                        )
                    except Exception as e:
                        st.session_state.kafka_running = False
                        st.session_state.kafka_error = str(e)
                        return

                    for msg in consumer:
                        if not st.session_state.kafka_running:
                            break
                        raw = msg.value
                        try:
                            payload = json.loads(raw)
                        except Exception:
                            # skip non-json messages
                            continue

                        # Map payload to model features
                        features_dict = {f: float(payload.get(f, 0.0)) for f in FEATURE_NAMES}
                        try:
                            res = score_event(features_dict, IF_MODEL, XGB_MODEL, SCALER, LSTM_MODEL, FEATURE_NAMES, THRESHOLD)
                        except Exception as e:
                            res = {"risk_score": 0.0, "risk_label": "ERROR", "if_score": 0.0}

                        entry = {
                            'time': time.time(),
                            'payload': payload,
                            'risk_score': res.get('risk_score', 0.0),
                            'risk_label': res.get('risk_label', 'UNKNOWN'),
                            'ensemble_reasons': res.get('ensemble_reasons', []),
                        }

                        st.session_state.kafka_results.append(entry)
                        st.session_state.kafka_stats['total'] += 1
                        st.session_state.kafka_stats['timestamps'].append(time.time())

                        # Trim stored results
                        if len(st.session_state.kafka_results) > max_messages:
                            st.session_state.kafka_results = st.session_state.kafka_results[-max_messages:]

                        if expected and st.session_state.kafka_stats['total'] >= expected:
                            st.session_state.kafka_running = False
                            break

                    try:
                        consumer.close()
                    except Exception:
                        pass

                t = threading.Thread(target=kafka_consumer_loop, args=(bootstrap, topic, group, expected), daemon=True)
                t.start()

    with stop_col:
        if st.button("■ Stop Consumer"):
            st.session_state.kafka_running = False

    with refresh_col:
        if st.button("↻ Refresh Stats"):
            pass

    # Show stats
    total = st.session_state.kafka_stats['total']
    timestamps = list(st.session_state.kafka_stats['timestamps'])
    rate = 0.0
    if len(timestamps) >= 2:
        span = timestamps[-1] - timestamps[0]
        if span > 0:
            rate = len(timestamps) / span

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Received", total)
    with col2:
        st.metric("Incoming Rate (msg/s)", f"{rate:.2f}")
    with col3:
        st.metric("Running", "Yes" if st.session_state.kafka_running else "No")

    if expected:
        st.progress(min(total / expected, 1.0))

    # Results table (most recent first)
    if st.session_state.kafka_results:
        df = pd.DataFrame(list(reversed(st.session_state.kafka_results)))
        df['time'] = pd.to_datetime(df['time'], unit='s')
        st.dataframe(df.head(200), use_container_width=True)
    else:
        st.info("No messages received yet. Start the consumer and send JSON messages to the topic.")
