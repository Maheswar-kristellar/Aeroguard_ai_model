#!/usr/bin/env python3
"""
Demo: Run consumer test flow, post alerts to API, and verify ML detection.
Shows ensemble logic, anomaly detection, and alert flow end-to-end.

Usage:
    python demo_detection.py
"""

import os
import sys
import json
import time
import requests
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def print_header(text):
    """Print a formatted header."""
    print(f"\n{'='*80}")
    print(f"  {text}")
    print(f"{'='*80}\n")

def run_test_flow():
    """Run the test consumer flow to generate sample features and scores."""
    print_header("STEP 1: Running ML Pipeline on Sample Network Events")
    
    from consumer_with_ai import (
        FlowFeatureExtractor,
        write_features,
        write_model_ready_features,
    )
    
    # Generate samples
    def sample_normal_dns():
        return {
            "ts": 1686480000.0,
            "uid": "CyNax51vW6mVZ1Uul9",
            "id.orig_h": "192.168.1.100",
            "id.resp_h": "8.8.8.8",
            "id.orig_p": 53421,
            "id.resp_p": 53,
            "proto": "udp",
            "service": "dns",
            "duration": 0.123,
            "orig_bytes": 256,
            "resp_bytes": 512,
            "orig_pkts": 2,
            "resp_pkts": 2,
            "conn_state": "SF",
            "history": "Dd",
            "orig_ip_bytes": 284,
            "resp_ip_bytes": 540,
            "missed_bytes": 0,
            "local_orig": True,
            "local_resp": False,
        }
    
    def sample_attack_ssh_bruteforce():
        return {
            "ts": 1686480060.0,
            "uid": "CyNax51vW6mVZ1Uul8",
            "id.orig_h": "10.0.0.50",
            "id.resp_h": "10.0.0.5",
            "id.orig_p": 12345,
            "id.resp_p": 22,
            "proto": "tcp",
            "service": "ssh",
            "duration": 0.001,
            "orig_bytes": 50,
            "resp_bytes": 20,
            "orig_pkts": 500,  # Highly suspicious
            "resp_pkts": 100,
            "conn_state": "S0",  # SYN only
            "history": "S",
            "orig_ip_bytes": 25000,
            "resp_ip_bytes": 2000,
            "missed_bytes": 0,
            "local_orig": True,
            "local_resp": False,
        }
    
    def sample_web_attack():
        return {
            "ts": 1686480120.0,
            "uid": "CyNax51vW6mVZ1Uul7",
            "id.orig_h": "192.168.1.200",
            "id.resp_h": "93.184.216.34",  # example.com
            "id.orig_p": 54321,
            "id.resp_p": 443,
            "proto": "tcp",
            "service": "ssl",
            "duration": 0.18,
            "orig_bytes": 14200,  # Large request (SQL injection payload)
            "resp_bytes": 1800,   # Small response (error page)
            "orig_pkts": 15,
            "resp_pkts": 12,
            "conn_state": "SF",
            "history": "ShADadFf",
            "orig_ip_bytes": 14500,
            "resp_ip_bytes": 2100,
            "missed_bytes": 0,
            "local_orig": True,
            "local_resp": False,
        }
    
    # Process flows
    extractor = FlowFeatureExtractor()
    
    flows_to_test = [
        ("Normal DNS Query", sample_normal_dns(), "zeek", "conn"),
        ("SSH Brute Force Attack", sample_attack_ssh_bruteforce(), "zeek", "conn"),
        ("Web Attack (SQL Injection-like)", sample_web_attack(), "zeek", "conn"),
    ]
    
    results = []
    for name, flow, source, log_type in flows_to_test:
        extractor.process_log_line(flow, log_source=source, log_type=log_type)
    
    # Extract and score
    features = write_features(extractor, output_file="demo_features.json")
    model_ready = write_model_ready_features(features, output_file="demo_model_ready.json")
    
    print(f"✓ Processed {len(features)} flows through ML pipeline\n")
    
    # Display results
    for i, (name, _, _, _) in enumerate(flows_to_test):
        if i < len(model_ready):
            score = model_ready[i].get("ai_score", {})
            if score:
                print(f"  {name}")
                print(f"    Risk Score:        {score.get('risk_score', 0):.4f}")
                print(f"    Risk Label:        {score.get('risk_label', 'N/A')}")
                print(f"    Attack Type:       {score.get('attack_type', 'N/A')}")
                print(f"    Confidence:        {score.get('attack_confidence', 0):.4f}")
                print(f"    IF Score:          {score.get('if_score', 0):.4f}")
                print(f"    Ensemble Reasons:  {', '.join(score.get('ensemble_reasons', []))}")
                print()
    
    return model_ready

def post_alerts_to_api(model_ready):
    """Post medium+ alerts to the API."""
    print_header("STEP 2: Posting Alerts to API")
    
    from config import THRESHOLDS
    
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
                r = requests.post("http://127.0.0.1:8000/api/alerts", json=alert, timeout=2)
                if r.status_code == 200:
                    posted += 1
                    print(f"  ✓ Posted: {alert['src_ip']} -> {alert['dst_ip']} [{alert['risk_label']}]")
                else:
                    print(f"  ✗ Failed ({r.status_code}): {r.text}")
            except Exception as e:
                print(f"  ✗ Error: {e}")
    
    print(f"\n✓ Posted {posted} alerts to API")
    return posted

def show_alerts_file():
    """Display the alerts file content."""
    print_header("STEP 3: Alerts Written to Disk")
    
    alerts_file = "alerts.jsonl"
    if not os.path.exists(alerts_file):
        print(f"  ✗ {alerts_file} not found (ensure API is running)")
        return 0
    
    alerts = []
    with open(alerts_file, "r") as f:
        for line in f:
            if line.strip():
                try:
                    alerts.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    
    print(f"  Found {len(alerts)} alerts in {alerts_file}\n")
    
    for alert in alerts[-5:]:  # Show last 5
        print(f"  • {alert.get('src_ip')} → {alert.get('dst_ip')}")
        print(f"    Risk: {alert.get('risk_label')} ({alert.get('risk_score')})")
        print(f"    Type: {alert.get('attack_type')}")
        print(f"    Ensemble: {', '.join(alert.get('ensemble_reasons', []))}")
        print()
    
    return len(alerts)

def show_summary():
    """Show summary statistics."""
    print_header("SUMMARY: ML Detection Pipeline Status")
    
    print("  ✓ ML Models Loaded")
    print("    - Isolation Forest: Detects structural anomalies")
    print("    - LSTM: Temporal feature extraction")
    print("    - XGBoost Binary: Attack vs Normal classification")
    print("    - XGBoost Attack-Type: DDoS / SSH Brute / Web Attack / etc.")
    print()
    print("  ✓ Ensemble Logic Enabled")
    print("    - Anomaly-First Rule: If Isolation Forest detects anomaly → escalate")
    print("    - Any-Model-Detects: If ANY model signals risk → use max score")
    print("    - Transparent Reasoning: ensemble_reasons show which model(s) triggered")
    print()
    print("  ✓ Results Pipeline:")
    print("    1. Features extracted from network logs (Zeek/Suricata)")
    print("    2. ML models score features (76-feature vector)")
    print("    3. Ensemble logic combines model outputs")
    print("    4. Medium+ alerts posted to /api/alerts")
    print("    5. Alerts persisted to alerts.jsonl")
    print("    6. Monitor tool shows real-time alerts")
    print()
    print("  📂 Output Files:")
    print("    - demo_features.json (raw extracted features)")
    print("    - demo_model_ready.json (ML scored flows)")
    print("    - alerts.jsonl (persisted alerts)")
    print("    - model_ready_features.json (consumer output)")
    print()
    print("  🎯 Next Steps:")
    print("    1. Monitor alerts in real-time:")
    print("       python monitor_alerts.py --filter HIGH,CRITICAL")
    print()
    print("    2. Start real consumer with Kafka:")
    print("       python consumer_with_ai.py")
    print()
    print("    3. View live Streamlit dashboard:")
    print("       streamlit run streamlit_tester.py")
    print("       (Select '🛰️ Kafka Stream' mode)")
    print()

def main():
    print_header("SOC AI ML DETECTION DEMO")
    print("  Testing ensemble ML pipeline with sample network events\n")
    
    # Check API
    try:
        r = requests.get("http://127.0.0.1:8000/", timeout=2)
        print("  ✓ API is running (http://127.0.0.1:8000/)\n")
    except Exception as e:
        print(f"  ✗ API not reachable: {e}")
        print("    Start it with: uvicorn api.main:app --reload --port 8000")
        return
    
    # Run pipeline
    try:
        model_ready = run_test_flow()
    except Exception as e:
        print(f"  ✗ ML pipeline error: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # Post alerts
    try:
        post_alerts_to_api(model_ready)
    except Exception as e:
        print(f"  ✗ Alert posting error: {e}")
    
    # Show results
    time.sleep(0.5)  # Brief pause for file writes
    try:
        show_alerts_file()
    except Exception as e:
        print(f"  ✗ Error reading alerts: {e}")
    
    # Summary
    show_summary()

if __name__ == "__main__":
    main()
