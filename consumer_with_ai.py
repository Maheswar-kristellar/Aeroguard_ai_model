import os
import sys
import json
import math
import requests
import warnings
import datetime
from collections import defaultdict
from confluent_kafka import Consumer

import joblib
import numpy as np
import torch

# Suppress sklearn feature names warning
warnings.filterwarnings("ignore", message="X does not have valid feature names")

from config import DATA_PROCESSED, MODELS_DIR, THRESHOLDS
from pipeline.train_lstm import LSTM_CONFIG, SOC_LSTM

# Absolute path to live_network.log in the project root
LOG_FILE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "live_network.log")

# Setup Threat Detection Engine for local fallback ingestion
LOCAL_ENGINE_AVAILABLE = False
try:
    # Ensure current directory is in Python path for local imports
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from feeds_manager import FeedsManager
    from engine import ThreatDetectionEngine

    feeds_manager = FeedsManager()
    engine = ThreatDetectionEngine(feeds_manager)
    engine.db.init_db()
    feeds_manager.refresh_feeds_sync()
    LOCAL_ENGINE_AVAILABLE = True
    print("Direct Engine integration loaded successfully (fallback mode enabled).")
except Exception as e:
    print(f"Warning: Standalone engine import failed. Falling back to HTTP API only. Detail: {e}")

BROKER = "172.30.4.218:9092"

TOPICS = [
    "Zeek_conn.log",
    "Zeek_dns.log",
    "Zeek_ssl.log",
    "Zeek_http.log",
    "Suricata"
]

TOPIC_MAP = {
    "Zeek_conn.log": ("zeek", "conn"),
    "Zeek_dns.log": ("zeek", "dns"),
    "Zeek_ssl.log": ("zeek", "ssl"),
    "Zeek_http.log": ("zeek", "http"),
    "Suricata": ("suricata", None)
}

OUTPUT_FILE = "extracted_features.json"
MODEL_FEATURES_FILE = "model_ready_features.json"

AI_SCORER = None
AI_SCORER_LOAD_ERROR = None

def shannon_entropy(s):
    if not s:
        return 0.0
    prob = [float(s.count(c)) / len(s) for c in dict.fromkeys(list(s))]
    entropy = - sum([p * math.log(p) / math.log(2.0) for p in prob])
    return entropy

def hash_categorical(val):
    if not val:
        return 0
    return hash(val) % 10000

def safe_float(value, default=0.0):
    try:
        if value is None:
            return default
        value = float(value)
        if math.isnan(value) or math.isinf(value):
            return default
        return value
    except (TypeError, ValueError):
        return default

def get_risk_label(score):
    if score >= THRESHOLDS["critical"]:
        return "CRITICAL"
    if score >= THRESHOLDS["high"]:
        return "HIGH"
    if score >= THRESHOLDS["medium"]:
        return "MEDIUM"
    if score >= THRESHOLDS["low"]:
        return "LOW"
    return "NORMAL"

def map_pipeline_json_to_model_features(loaded, feature_names):
    """Filter/reshape extracted Kafka flow features into the model feature contract."""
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
        "Fwd Packets/s": "src_packet_rate",
        "Bwd Packets/s": "dst_packet_rate",
        "Fwd PSH Flags": "psh_count",
        "Fwd URG Flags": "urg_count",
        "Subflow Fwd Packets": "src_pkts",
        "Subflow Fwd Bytes": "src_bytes",
        "Subflow Bwd Packets": "dst_pkts",
        "Subflow Bwd Bytes": "dst_bytes",
    }

    src_bytes = safe_float(loaded.get("src_bytes"))
    dst_bytes = safe_float(loaded.get("dst_bytes"))
    src_pkts = safe_float(loaded.get("src_pkts"))
    dst_pkts = safe_float(loaded.get("dst_pkts"))
    duration = safe_float(loaded.get("duration"))
    total_bytes = src_bytes + dst_bytes
    total_pkts = src_pkts + dst_pkts

    derived = {
        "Average Packet Size": total_bytes / (total_pkts + 1e-6),
        "Fwd Segment Size Avg": src_bytes / (src_pkts + 1e-6),
        "Bwd Segment Size Avg": dst_bytes / (dst_pkts + 1e-6),
        "Fwd Packet Length Mean": src_bytes / (src_pkts + 1e-6),
        "Bwd Packet Length Mean": dst_bytes / (dst_pkts + 1e-6),
        "Packet Length Mean": total_bytes / (total_pkts + 1e-6),
        "Fwd Packets/s": src_pkts / (duration + 1e-6),
        "Bwd Packets/s": dst_pkts / (duration + 1e-6),
        "Packet Length Min": 0.0,
        "Packet Length Max": max(src_bytes, dst_bytes),
        "Fwd Packet Length Max": src_bytes,
        "Bwd Packet Length Max": dst_bytes,
        "Fwd Act Data Pkts": src_pkts,
    }

    filtered = {}
    for feature_name in feature_names:
        if feature_name in loaded:
            filtered[feature_name] = safe_float(loaded.get(feature_name))
        elif feature_name in key_mapping:
            filtered[feature_name] = safe_float(loaded.get(key_mapping[feature_name]))
        elif feature_name in derived:
            filtered[feature_name] = safe_float(derived[feature_name])
        else:
            filtered[feature_name] = 0.0
    return filtered

def load_ai_scorer():
    """Load saved model artifacts once; Kafka can keep running if AI files are absent."""
    global AI_SCORER, AI_SCORER_LOAD_ERROR
    if AI_SCORER is not None or AI_SCORER_LOAD_ERROR is not None:
        return AI_SCORER

    try:
        feature_names = joblib.load(os.path.join(DATA_PROCESSED, "feature_names.pkl"))
        scaler = joblib.load(os.path.join(DATA_PROCESSED, "scaler.pkl"))
        if_model = joblib.load(os.path.join(MODELS_DIR, "isolation_forest", "iso_forest.pkl"))
        xgb_model = joblib.load(os.path.join(MODELS_DIR, "xgboost", "xgb_model.pkl"))
        attack_type_model = joblib.load(os.path.join(MODELS_DIR, "xgboost", "xgb_attack_type.pkl"))
        attack_type_names = joblib.load(os.path.join(MODELS_DIR, "xgboost", "attack_type_names.pkl"))
        fusion_config = joblib.load(os.path.join(MODELS_DIR, "xgboost", "fusion_config.pkl"))
        optimal_threshold = joblib.load(os.path.join(MODELS_DIR, "xgboost", "optimal_threshold.pkl"))

        lstm_model = None
        lstm_path = os.path.join(MODELS_DIR, "lstm", "lstm_model.pt")
        if os.path.exists(lstm_path):
            lstm_model = SOC_LSTM(
                input_size=LSTM_CONFIG["input_size"],
                hidden_size=LSTM_CONFIG["hidden_size"],
                num_layers=LSTM_CONFIG["num_layers"],
                output_features=LSTM_CONFIG["output_features"],
            )
            lstm_model.load_state_dict(torch.load(lstm_path, map_location="cpu"))
            lstm_model.eval()

        AI_SCORER = {
            "feature_names": feature_names,
            "scaler": scaler,
            "if_model": if_model,
            "xgb_model": xgb_model,
            "attack_type_model": attack_type_model,
            "attack_type_names": attack_type_names,
            "fusion_config": fusion_config,
            "optimal_threshold": optimal_threshold,
            "lstm_model": lstm_model,
        }
        print(f"[AI] Loaded model feature filter with {len(feature_names)} features.")
    except Exception as exc:
        AI_SCORER_LOAD_ERROR = str(exc)
        print(f"[AI] Model scoring disabled: {AI_SCORER_LOAD_ERROR}")
    return AI_SCORER

def score_model_ready_features(filtered_features):
    scorer = load_ai_scorer()
    if not scorer:
        return None

    feature_names = scorer["feature_names"]
    arr = np.array(
        [safe_float(filtered_features.get(name)) for name in feature_names],
        dtype=np.float32,
    ).reshape(1, -1)

    try:
        scaled = scorer["scaler"].transform(arr)
    except Exception:
        scaled = arr

    try:
        raw_if = scorer["if_model"].decision_function(scaled)
        if_score = float(np.clip(1 - (raw_if[0] + 0.5), 0, 1))
    except Exception:
        if_score = 0.0

    lstm_features = np.zeros((1, LSTM_CONFIG["output_features"]), dtype=np.float32)
    if scorer["lstm_model"] is not None:
        seq = np.zeros((1, LSTM_CONFIG["seq_len"], LSTM_CONFIG["input_size"]), dtype=np.float32)
        with torch.no_grad():
            lstm_features = np.asarray(
                scorer["lstm_model"](torch.FloatTensor(seq), return_features=True).tolist(),
                dtype=np.float32,
            )

    combined = np.hstack([scaled, [[if_score]], lstm_features])
    expected_features = scorer["xgb_model"].n_features_in_
    if combined.shape[1] < expected_features:
        combined = np.hstack([
            combined,
            np.zeros((1, expected_features - combined.shape[1]), dtype=np.float32),
        ])
    combined = combined[:, :expected_features]

    binary_risk = float(scorer["xgb_model"].predict_proba(combined)[0, 1])
    attack_type = "Normal"
    attack_confidence = 1.0

    if scorer["attack_type_model"] is not None and (binary_risk >= scorer.get("optimal_threshold", 0.5) or binary_risk >= THRESHOLDS.get("low", 0.1)):
        type_probs = scorer["attack_type_model"].predict_proba(combined)[0]
        type_id = int(np.argmax(type_probs))
        
        # Override if it says 'Normal' but we crossed the risk threshold
        if type_id == 0 and len(type_probs) > 1:
            type_id = int(np.argmax(type_probs[1:]) + 1)
            
        attack_confidence = float(type_probs[type_id])
        attack_type = scorer["attack_type_names"].get(type_id, f"Attack Type {type_id}")

    fusion = scorer["fusion_config"]
    risk_score = (
        float(fusion.get("risk_model_weight", 1.0)) * binary_risk
        + float(fusion.get("isolation_forest_weight", 0.0)) * if_score
        + float(fusion.get("attack_type_confidence_weight", 0.0))
          * (attack_confidence if (binary_risk >= scorer.get("optimal_threshold", 0.5) or binary_risk >= THRESHOLDS.get("low", 0.1)) else 0.0)
    )
    risk_score = float(np.clip(risk_score, 0, 1))
    # --- Ensemble: anomaly-first / any-model-detects-risk rule ---
    # If any single model signals risk, escalate and surface reason(s).
    # Isolation Forest threshold for flagging structural anomaly (tunable)
    IF_ANOMALY_THRESHOLD = float(fusion.get("if_anomaly_threshold", 0.8))

    iso_flag = if_score >= IF_ANOMALY_THRESHOLD
    xgb_flag = binary_risk >= scorer.get("optimal_threshold", 0.5)
    attack_flag = False
    if scorer.get("attack_type_model") is not None and attack_type != "Normal":
        attack_flag = attack_confidence >= float(fusion.get("attack_type_confidence_threshold", 0.7))

    ensemble_reasons = []
    if iso_flag:
        ensemble_reasons.append("isolation_forest")
    if xgb_flag:
        ensemble_reasons.append("xgboost_binary")
    if attack_flag:
        ensemble_reasons.append("attack_type_model")

    if ensemble_reasons:
        # Escalate: take the max signal among models as the risk score
        escalated_score = max(binary_risk, if_score, attack_confidence)
        final_score = float(np.clip(escalated_score, 0, 1))
        final_label = get_risk_label(final_score)
    else:
        final_score = risk_score
        final_label = get_risk_label(final_score)

    return {
        "risk_score": round(final_score, 4),
        "risk_label": final_label,
        "binary_risk": round(binary_risk, 4),
        "attack_type": attack_type,
        "attack_confidence": round(attack_confidence, 4),
        "if_score": round(if_score, 4),
        "features_used": len(feature_names),
        "ensemble_reasons": ensemble_reasons,
    }

class FlowFeatureExtractor:
    """
    A Feature Extraction pipeline to convert Zeek and Suricata logs into 
    feature vectors matching CICIDS2017 and UNSW-NB15 datasets.
    """
    def __init__(self):
        # A dictionary to hold the features for each flow
        # Key: (src_ip, dst_ip, src_port, dst_port, protocol)
        self.flows = defaultdict(self._default_flow_record)
        
        # Source IP Tracker for Statistical temporal features
        self.src_tracker = defaultdict(self._default_src_tracker)

    def _default_src_tracker(self):
        return {
            "first_seen": float('inf'),
            "last_seen": 0.0,
            "total_connections": 0,
            "failed_connections": 0,
            "dns_queries": 0,
            "http_requests": 0,
            "unique_dst_ips": set(),
            "unique_dst_ports": set()
        }

    def _default_flow_record(self):
        return {
            "duration": 0.0,
            "src_bytes": 0,
            "dst_bytes": 0,
            "src_pkts": 0,
            "dst_pkts": 0,
            "byte_rate": 0.0,
            "packet_rate": 0.0,
            "byte_ratio": 0.0,
            "packet_ratio": 0.0,
            "syn_count": 0,
            "ack_count": 0,
            "fin_count": 0,
            "rst_count": 0,
            "psh_count": 0,
            "urg_count": 0,
            
            # New Flow / TCP Features
            "missed_bytes": 0,
            "orig_ip_bytes": 0,
            "resp_ip_bytes": 0,
            "local_orig": 0,
            "local_resp": 0,
            "conn_state": 0,
            "service": 0,
            
            # Expanded DNS Features
            "dns_query_len": 0,
            "dns_rtt": 0.0,
            "dns_qtype": 0,
            "dns_rcode": 0,
            "dns_answer_count": 0,
            "dns_ttl_mean": 0.0,
            "dns_ttl_min": 0.0,
            "dns_ttl_max": 0.0,
            "subdomain_count": 0,
            "domain_entropy": 0.0,
            
            # Expanded HTTP Features
            "http_uri_len": 0,
            "http_method": 0,
            "http_status": 0,
            "host_length": 0,
            "user_agent_length": 0,
            "request_body_len": 0,
            "response_body_len": 0,
            
            # Expanded TLS Features
            "tls_version": 0.0,
            "tls_cipher": 0,
            "tls_curve": 0,
            "sni_length": 0,
            "tls_resumed": 0,
            "tls_established": 0,
            
            # Alert Features
            "alert_severity": 0,
            "signature_count": 0,
            
            # (Internal lists for calculations)
            "_dns_ttls": []
        }

    def get_flow_key(self, record, source_type):
        if source_type == "zeek":
            return (
                record.get("id.orig_h"), 
                record.get("id.resp_h"), 
                record.get("id.orig_p"), 
                record.get("id.resp_p"), 
                record.get("proto")
            )
        elif source_type == "suricata":
            return (
                record.get("src_ip"), 
                record.get("dest_ip"), 
                record.get("src_port"), 
                record.get("dest_port"), 
                record.get("proto", "").lower()
            )
        return None

    def process_log_line(self, record, log_source, log_type=None):
        if log_source == "zeek":
            self._process_zeek(record, log_type)
        elif log_source == "suricata":
            self._process_suricata(record)

    def _process_zeek(self, record, log_type):
        key = self.get_flow_key(record, "zeek")
        if not key or None in key:
            return
        
        flow = self.flows[key]
        src_ip = key[0]
        dst_ip = key[1]
        dst_port = key[3]
        ts = record.get("ts", 0)

        # Update Source Tracker
        tracker = self.src_tracker[src_ip]
        if ts:
            tracker["first_seen"] = min(tracker["first_seen"], ts)
            tracker["last_seen"] = max(tracker["last_seen"], ts)
            
        tracker["unique_dst_ips"].add(dst_ip)
        tracker["unique_dst_ports"].add(dst_port)

        if log_type == "conn":
            tracker["total_connections"] += 1
            
            # Core Flow Features
            duration = record.get("duration", 0.0)
            orig_bytes = record.get("orig_bytes", 0)
            resp_bytes = record.get("resp_bytes", 0)
            orig_pkts = record.get("orig_pkts", 0)
            resp_pkts = record.get("resp_pkts", 0)

            flow["duration"] = duration
            flow["src_bytes"] = orig_bytes
            flow["dst_bytes"] = resp_bytes
            flow["src_pkts"] = orig_pkts
            flow["dst_pkts"] = resp_pkts

            total_bytes = orig_bytes + resp_bytes
            total_pkts = orig_pkts + resp_pkts

            if duration > 0:
                flow["byte_rate"] = total_bytes / duration
                flow["packet_rate"] = total_pkts / duration

            if orig_bytes > 0:
                flow["byte_ratio"] = resp_bytes / orig_bytes
            if orig_pkts > 0:
                flow["packet_ratio"] = resp_pkts / orig_pkts

            # TCP Flags
            history = record.get("history", "")
            flow["syn_count"] += history.count('S') + history.count('s')
            flow["ack_count"] += history.count('A') + history.count('a')
            flow["fin_count"] += history.count('F') + history.count('f')
            flow["rst_count"] += history.count('R') + history.count('r')
            flow["psh_count"] += history.count('P') + history.count('p')
            flow["urg_count"] += history.count('U') + history.count('u')

            # Additional Flow/TCP Features
            flow["missed_bytes"] = record.get("missed_bytes", 0)
            flow["orig_ip_bytes"] = record.get("orig_ip_bytes", 0)
            flow["resp_ip_bytes"] = record.get("resp_ip_bytes", 0)
            flow["local_orig"] = 1 if record.get("local_orig", False) else 0
            flow["local_resp"] = 1 if record.get("local_resp", False) else 0

            # Conn State Encoding
            conn_state_map = {"SF":1, "S0":2, "REJ":3, "RSTO":4, "RSTR":5, "SHR":6, "S1":7, "S2":8, "S3":9, "RSTOS0":10, "RSTRH":11, "SH":12, "OTH":13}
            c_state = record.get("conn_state", "")
            flow["conn_state"] = conn_state_map.get(c_state, 0)
            
            if c_state in ["REJ", "S0", "RSTO", "RSTR"]:
                tracker["failed_connections"] += 1

            # Service Encoding
            service_map = {"dns":1, "http":2, "ssl":3, "ssh":4, "ftp":5, "smtp":6, "pop3":7, "imap":8}
            srv = record.get("service", "")
            if isinstance(srv, str):
                flow["service"] = service_map.get(srv, hash_categorical(srv))
            
        elif log_type == "dns":
            tracker["dns_queries"] += 1
            query = record.get("query", "")
            if query:
                flow["dns_query_len"] = len(query)
                flow["domain_entropy"] = shannon_entropy(query)
                flow["subdomain_count"] = query.count(".")
                
            flow["dns_rtt"] = record.get("rtt", 0.0)
            flow["dns_qtype"] = record.get("qtype", 0)
            flow["dns_rcode"] = record.get("rcode", 0)
            
            answers = record.get("answers", [])
            flow["dns_answer_count"] += len(answers)
            
            ttls = record.get("TTLs", [])
            if ttls:
                flow["_dns_ttls"].extend(ttls)

        elif log_type == "http":
            tracker["http_requests"] += 1
            uri = record.get("uri", "")
            if uri:
                flow["http_uri_len"] = len(uri)
                
            method_map = {"GET":1, "POST":2, "PUT":3, "DELETE":4, "HEAD":5, "OPTIONS":6}
            flow["http_method"] = method_map.get(record.get("method", ""), 0)
            flow["http_status"] = record.get("status_code", 0)
            flow["host_length"] = len(record.get("host", ""))
            flow["user_agent_length"] = len(record.get("user_agent", ""))
            flow["request_body_len"] = record.get("request_body_len", 0)
            flow["response_body_len"] = record.get("response_body_len", 0)

        elif log_type == "ssl":
            version = record.get("version", "")
            if version == "TLSv1.3":
                flow["tls_version"] = 1.3
            elif version == "TLSv1.2":
                flow["tls_version"] = 1.2
            elif version == "TLSv1.1":
                flow["tls_version"] = 1.1
            elif version == "TLSv1.0":
                flow["tls_version"] = 1.0
                
            flow["tls_cipher"] = hash_categorical(record.get("cipher", ""))
            flow["tls_curve"] = hash_categorical(record.get("curve", ""))
            flow["sni_length"] = len(record.get("server_name", ""))
            flow["tls_resumed"] = 1 if record.get("resumed", False) else 0
            flow["tls_established"] = 1 if record.get("established", False) else 0

    def _process_suricata(self, record):
        key = self.get_flow_key(record, "suricata")
        if not key or None in key:
            return
            
        flow = self.flows[key]
        event_type = record.get("event_type")

        if event_type == "alert":
            alert = record.get("alert", {})
            severity = alert.get("severity", 0)
            if severity > flow["alert_severity"]:
                flow["alert_severity"] = severity
            flow["signature_count"] += 1

    def get_final_feature_vectors(self):
        """
        Final Feature Vector compilation.
        """
        final_vectors = []
        for key, features in self.flows.items():
            if key and len(key) == 5:
                src_ip, dst_ip, src_port, dst_port, proto = key
                vector = {
                    "src_ip": src_ip,
                    "dst_ip": dst_ip,
                    "src_port": src_port,
                    "dst_port": dst_port,
                    "protocol": proto
                }
                
                # Compute DNS TTL Stats
                ttls = features.get("_dns_ttls", [])
                if ttls:
                    features["dns_ttl_min"] = min(ttls)
                    features["dns_ttl_max"] = max(ttls)
                    features["dns_ttl_mean"] = sum(ttls) / len(ttls)
                else:
                    features["dns_ttl_min"] = 0.0
                    features["dns_ttl_max"] = 0.0
                    features["dns_ttl_mean"] = 0.0

                # Inject Statistical Source Tracker Features
                tracker = self.src_tracker[src_ip]
                active_seconds = tracker["last_seen"] - tracker["first_seen"]
                active_minutes = active_seconds / 60.0 if active_seconds > 0 else 1.0
                if active_minutes <= 0:
                    active_minutes = 1.0
                    
                features["connections_per_minute"] = tracker["total_connections"] / active_minutes
                features["failed_connections_per_minute"] = tracker["failed_connections"] / active_minutes
                features["dns_queries_per_minute"] = tracker["dns_queries"] / active_minutes
                features["http_requests_per_minute"] = tracker["http_requests"] / active_minutes
                features["unique_dst_ips_count"] = len(tracker["unique_dst_ips"])
                features["unique_dst_ports_count"] = len(tracker["unique_dst_ports"])

                vector.update(features)
                final_vectors.append(vector)
            else:
                final_vectors.append(features)
        return final_vectors

def feed_to_threat_intel_model(log_payload: str, log_format: str):
    """
    Feeds log lines/blocks into the Threat Intelligence Engine.
    Attempts:
      1. HTTP API POST to local FastAPI server
      2. Direct database analysis via imported Python classes
      3. Appends raw JSON to live_network.log for the file tailer thread
    """
    # 1. Attempt API injection
    api_success = False
    try:
        res = requests.post(
            "http://127.0.0.1:8001/api/ingest",
            params={"log_format": log_format},
            data=log_payload,
            headers={"Content-Type": "text/plain"},
            timeout=2.0
        )
        if res.status_code == 200:
            api_success = True
            print(f"[Ingest: API] Sent log ({log_format}) to threat engine. Status: Success.")
    except Exception:
        # FastAPI server might be offline, proceed to fallback options
        pass

    # 2. Attempt local direct injection if API was offline
    if not api_success and LOCAL_ENGINE_AVAILABLE:
        try:
            result = engine.process_log_block(log_payload, log_format)
            print(f"[Ingest: Direct] Ingested log directly. Alerts generated: {result['new_alerts_count']}.")
            api_success = True
        except Exception as e:
            print(f"[Ingest: Direct] Failed direct ingestion: {e}")

    # 3. Always write to live_network.log to persist the event stream
    try:
        with open(LOG_FILE_PATH, "a", encoding="utf-8") as f:
            f.write(log_payload.strip() + "\n")
    except Exception as e:
        print(f"[Ingest: File] Failed writing to live_network.log: {e}")

def process_log_file(extractor, filepath, log_source, log_type=None):
    if not os.path.exists(filepath):
        print(f"File not found: {filepath}")
        return
    
    print(f"Processing {filepath}...")
    with open(filepath, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
                extractor.process_log_line(record, log_source=log_source, log_type=log_type)
            except json.JSONDecodeError:
                continue

def write_features(extractor, output_file=OUTPUT_FILE):
    features = extractor.get_final_feature_vectors()
    with open(output_file, "w") as f:
        json.dump(features, f, indent=2)
    return features

def write_model_ready_features(features, output_file=MODEL_FEATURES_FILE):
    """
    Write the exact 76-feature model input for each flow, plus the AI score.
    Use this file to validate producer -> Kafka -> consumer -> ML alignment.
    """
    scorer = load_ai_scorer()
    if not scorer:
        return []

    model_ready = []
    feature_names = scorer["feature_names"]

    for flow in features:
        model_features = map_pipeline_json_to_model_features(flow, feature_names)
        ai_score = score_model_ready_features(model_features)
        model_ready.append({
            "src_ip": flow.get("src_ip"),
            "dst_ip": flow.get("dst_ip"),
            "src_port": flow.get("src_port"),
            "dst_port": flow.get("dst_port"),
            "protocol": flow.get("protocol"),
            "model_features": model_features,
            "ai_score": ai_score,
        })

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(model_ready, f, indent=2)

    return model_ready

def handle_kafka_message(extractor, msg):
    topic = msg.topic()
    if topic not in TOPIC_MAP:
        print(f"Skipping unknown topic: {topic}")
        return

    try:
        record = json.loads(msg.value().decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        print(f"Could not parse message from {topic}: {exc}")
        print(msg.value())
        return

    log_source, log_type = TOPIC_MAP[topic]
    
    # 1. Process for statistical flow features
    extractor.process_log_line(record, log_source=log_source, log_type=log_type)
    features = write_features(extractor)
    model_ready = write_model_ready_features(features)

    # 2. Forward the original log record to threat intelligence matching
    try:
        log_payload = json.dumps(record)
        feed_to_threat_intel_model(log_payload, log_source)
    except Exception as e:
        print(f"[ERROR] Failed to forward log to threat engine: {e}")

    print("\n----------------------")
    print(f"Topic: {topic}")
    print(f"Processed flows: {len(features)}")
    print(f"Features written to: {OUTPUT_FILE}")
    if model_ready:
        latest_score = model_ready[-1].get("ai_score") or {}
        print(f"Model-ready features written to: {MODEL_FEATURES_FILE}")
        print(
            "Latest AI score: "
            f"{latest_score.get('risk_label')} "
            f"risk={latest_score.get('risk_score')} "
            f"type={latest_score.get('attack_type')} "
            f"confidence={latest_score.get('attack_confidence')}"
        )
        # If ML produced a significant alert, POST it to the API /api/alerts
        try:
            ai = latest_score
            if ai and isinstance(ai, dict):
                risk_val = float(ai.get('risk_score', 0.0))
                # Send alerts only for medium+ by default
                if risk_val >= THRESHOLDS.get('medium', 0.2):
                    alert_payload = {
                        'src_ip': model_ready[-1].get('src_ip'),
                        'dst_ip': model_ready[-1].get('dst_ip'),
                        'src_port': model_ready[-1].get('src_port'),
                        'dst_port': model_ready[-1].get('dst_port'),
                        'protocol': model_ready[-1].get('protocol'),
                        'risk_score': ai.get('risk_score'),
                        'risk_label': ai.get('risk_label'),
                        'attack_type': ai.get('attack_type'),
                        'attack_confidence': ai.get('attack_confidence'),
                        'if_score': ai.get('if_score'),
                        'ensemble_reasons': ai.get('ensemble_reasons', []),
                        'timestamp': datetime.datetime.now(datetime.timezone.utc).isoformat()
                    }
                    try:
                        requests.post('http://127.0.0.1:8001/api/alerts', json=alert_payload, timeout=1.5)
                        print('[API] Alert posted to /api/alerts')
                    except Exception as e:
                        print(f"[API] Failed to post alert: {e}")
        except Exception as e:
            print(f"[ALERT] Error preparing alert post: {e}")
    print("----------------------")

def consume_kafka():
    conf = {
        "bootstrap.servers": BROKER,
        "group.id": "aeroguard-group",
        "auto.offset.reset": "earliest"
    }

    consumer = Consumer(conf)
    consumer.subscribe(TOPICS)
    extractor = FlowFeatureExtractor()

    print("Consumer started... listening on all topics")

    try:
        while True:
            msg = consumer.poll(1.0)

            if msg is None:
                continue

            if msg.error():
                print(msg.error())
                continue

            handle_kafka_message(extractor, msg)
    except KeyboardInterrupt:
        print("Stopping consumer...")
    finally:
        consumer.close()

if __name__ == "__main__":
    consume_kafka()
