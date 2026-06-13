#!/usr/bin/env python3
import os, sys, json, requests, time
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

print("\n" + "="*80)
print("  SOC AI ML DETECTION DEMO")
print("="*80 + "\n")

# Test API on port 8001
try:
    r = requests.get("http://127.0.0.1:8001/", timeout=2)
    print("✓ API is running on port 8001\n")
except Exception as e:
    print(f"✗ API error: {e}\n")
    sys.exit(1)

# Generate test alerts
print("STEP 1: Generating ML Scores for Sample Network Events\n")

from consumer_with_ai import FlowFeatureExtractor, write_features, write_model_ready_features
from config import THRESHOLDS

extractor = FlowFeatureExtractor()

# Sample events
samples = {
    "Normal DNS": {
        "ts": 1686480000.0, "uid": "DNS1", "id.orig_h": "192.168.1.100",
        "id.resp_h": "8.8.8.8", "id.orig_p": 53421, "id.resp_p": 53,
        "proto": "udp", "service": "dns", "duration": 0.123,
        "orig_bytes": 256, "resp_bytes": 512, "orig_pkts": 2, "resp_pkts": 2,
        "conn_state": "SF", "history": "Dd", "orig_ip_bytes": 284,
        "resp_ip_bytes": 540, "missed_bytes": 0, "local_orig": True, "local_resp": False,
    },
    "SSH Brute Force": {
        "ts": 1686480060.0, "uid": "SSH1", "id.orig_h": "10.0.0.50",
        "id.resp_h": "10.0.0.5", "id.orig_p": 12345, "id.resp_p": 22,
        "proto": "tcp", "service": "ssh", "duration": 0.001,
        "orig_bytes": 50, "resp_bytes": 20, "orig_pkts": 500, "resp_pkts": 100,
        "conn_state": "S0", "history": "S", "orig_ip_bytes": 25000,
        "resp_ip_bytes": 2000, "missed_bytes": 0, "local_orig": True, "local_resp": False,
    },
    "Web Attack": {
        "ts": 1686480120.0, "uid": "WEB1", "id.orig_h": "192.168.1.200",
        "id.resp_h": "93.184.216.34", "id.orig_p": 54321, "id.resp_p": 443,
        "proto": "tcp", "service": "ssl", "duration": 0.18,
        "orig_bytes": 14200, "resp_bytes": 1800, "orig_pkts": 15, "resp_pkts": 12,
        "conn_state": "SF", "history": "ShADadFf", "orig_ip_bytes": 14500,
        "resp_ip_bytes": 2100, "missed_bytes": 0, "local_orig": True, "local_resp": False,
    }
}

for name, flow in samples.items():
    extractor.process_log_line(flow, log_source="zeek", log_type="conn")

features = write_features(extractor)
model_ready = write_model_ready_features(features)

print(f"Processed {len(model_ready)} flows through ML pipeline\n")

for i, (name, flow) in enumerate(samples.items()):
    if i < len(model_ready):
        score = model_ready[i].get("ai_score", {})
        print(f"{name}")
        print(f"  Risk Score: {score.get('risk_score', 0):.4f}")
        print(f"  Risk Label: {score.get('risk_label', 'N/A')}")
        print(f"  Attack Type: {score.get('attack_type', 'N/A')}")
        print(f"  Ensemble: {', '.join(score.get('ensemble_reasons', []))}\n")

# Post alerts
print("\nSTEP 2: Posting Medium+ Alerts to API\n")

posted = 0
for flow in model_ready:
    score = flow.get("ai_score", {})
    if score and float(score.get("risk_score", 0)) >= THRESHOLDS.get("medium", 0.2):
        alert = {
            "src_ip": flow.get("src_ip"),
            "dst_ip": flow.get("dst_ip"),
            "src_port": flow.get("src_port"),
            "dst_port": flow.get("dst_port"),
            "protocol": flow.get("protocol"),
            "risk_score": score.get("risk_score"),
            "risk_label": score.get("risk_label"),
            "attack_type": score.get("attack_type"),
            "attack_confidence": score.get("attack_confidence"),
            "if_score": score.get("if_score"),
            "ensemble_reasons": score.get("ensemble_reasons", []),
            "timestamp": datetime.utcnow().isoformat() + "Z"
        }
        try:
            r = requests.post("http://127.0.0.1:8001/api/alerts", json=alert, timeout=2)
            if r.status_code == 200:
                posted += 1
                print(f"✓ Posted: {alert['src_ip']} → {alert['dst_ip']} [{alert['risk_label']}]")
        except Exception as e:
            print(f"✗ Error: {e}")

print(f"\n✓ Posted {posted} alerts\n")

# Show alerts
print("STEP 3: Alerts Written to alerts.jsonl\n")

if os.path.exists("alerts.jsonl"):
    with open("alerts.jsonl") as f:
        lines = [l for l in f if l.strip()]
    print(f"✓ {len(lines)} total alerts in alerts.jsonl")
    for line in lines[-3:]:
        alert = json.loads(line)
        print(f"  • {alert.get('src_ip')} → {alert.get('dst_ip')} | {alert.get('risk_label')} | {alert.get('ensemble_reasons')}")
else:
    print("✗ alerts.jsonl not found")

print("\n" + "="*80)
print("✓ ML DETECTION PIPELINE WORKING")
print("="*80 + "\n")
print("Monitor alerts in real-time:")
print("  python monitor_alerts.py --filter HIGH,CRITICAL\n")
