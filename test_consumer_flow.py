#!/usr/bin/env python3
"""
Quick test script to simulate Kafka consumer flow and see results immediately.
Generates sample network events and runs them through the ML pipeline.

Usage:
    python test_consumer_flow.py
"""

import os
import sys
import json
import numpy as np
from datetime import datetime

# Add project to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import DATA_PROCESSED, MODELS_DIR
from consumer_with_ai import (
    FlowFeatureExtractor,
    write_features,
    write_model_ready_features,
    load_ai_scorer,
    map_pipeline_json_to_model_features,
    score_model_ready_features,
)

def generate_sample_zeek_conn_log():
    """Generate a sample Zeek conn.log record (normal traffic)."""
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

def generate_sample_zeek_dns_log():
    """Generate a sample Zeek dns.log record."""
    return {
        "ts": 1686480000.0,
        "uid": "CyNax51vW6mVZ1Uul9",
        "id.orig_h": "192.168.1.100",
        "id.resp_h": "8.8.8.8",
        "id.orig_p": 53421,
        "id.resp_p": 53,
        "proto": "udp",
        "query": "google.com",
        "qtype": 1,
        "qtype_name": "A",
        "rcode": 0,
        "rcode_name": "NOERROR",
        "AA": False,
        "TC": False,
        "RD": True,
        "RA": True,
        "Z": 0,
        "answers": ["142.251.41.14"],
        "TTLs": [300],
        "rejected": False,
    }

def generate_attack_zeek_conn_log():
    """Generate a sample Zeek conn.log record that looks like an attack."""
    return {
        "ts": 1686480060.0,
        "uid": "CyNax51vW6mVZ1Uul8",
        "id.orig_h": "192.168.1.150",
        "id.resp_h": "10.0.0.5",
        "id.orig_p": 12345,
        "id.resp_p": 22,  # SSH
        "proto": "tcp",
        "service": "ssh",
        "duration": 0.001,
        "orig_bytes": 50,
        "resp_bytes": 20,
        "orig_pkts": 500,  # Very high packet count = suspicious
        "resp_pkts": 100,
        "conn_state": "S0",  # Only SYN sent, no response
        "history": "S",
        "orig_ip_bytes": 25000,
        "resp_ip_bytes": 2000,
        "missed_bytes": 0,
        "local_orig": True,
        "local_resp": False,
    }

def test_normal_traffic():
    """Test with normal DNS traffic."""
    print("\n" + "="*70)
    print("TEST 1: Normal DNS Traffic")
    print("="*70)
    
    extractor = FlowFeatureExtractor()
    
    # Process conn and dns logs
    conn_log = generate_sample_zeek_conn_log()
    dns_log = generate_sample_zeek_dns_log()
    
    extractor.process_log_line(conn_log, log_source="zeek", log_type="conn")
    extractor.process_log_line(dns_log, log_source="zeek", log_type="dns")
    
    # Extract features
    features = write_features(extractor, output_file="test_features_normal.json")
    print(f"✓ Extracted {len(features)} flow(s)")
    print(f"  Flow: {features[0]['src_ip']} -> {features[0]['dst_ip']}")
    
    # Score with ML
    model_ready = write_model_ready_features(features, output_file="test_model_ready_normal.json")
    if model_ready and model_ready[0].get("ai_score"):
        score = model_ready[0]["ai_score"]
        print(f"✓ ML Score: {score['risk_label']} (risk={score['risk_score']:.4f})")
        print(f"  Attack Type: {score['attack_type']}")
        print(f"  Confidence: {score['attack_confidence']:.4f}")
    else:
        print("✗ No ML score (models may not be loaded)")

def test_attack_traffic():
    """Test with attack-like traffic (SSH brute force pattern)."""
    print("\n" + "="*70)
    print("TEST 2: Attack-Like Traffic (SSH brute force)")
    print("="*70)
    
    extractor = FlowFeatureExtractor()
    
    # Process attack conn log
    attack_log = generate_attack_zeek_conn_log()
    extractor.process_log_line(attack_log, log_source="zeek", log_type="conn")
    
    # Extract features
    features = write_features(extractor, output_file="test_features_attack.json")
    print(f"✓ Extracted {len(features)} flow(s)")
    print(f"  Flow: {features[0]['src_ip']} -> {features[0]['dst_ip']}")
    print(f"  Packet count: {features[0]['src_pkts']} pkts (suspicious!)")
    
    # Score with ML
    model_ready = write_model_ready_features(features, output_file="test_model_ready_attack.json")
    if model_ready and model_ready[0].get("ai_score"):
        score = model_ready[0]["ai_score"]
        print(f"✓ ML Score: {score['risk_label']} (risk={score['risk_score']:.4f})")
        print(f"  Attack Type: {score['attack_type']}")
        print(f"  Confidence: {score['attack_confidence']:.4f}")
    else:
        print("✗ No ML score (models may not be loaded)")

def test_direct_feature_scoring():
    """Test direct feature vector scoring (no feature extraction)."""
    print("\n" + "="*70)
    print("TEST 3: Direct Feature Vector Scoring")
    print("="*70)
    
    # Load scorer
    scorer = load_ai_scorer()
    if not scorer:
        print("✗ Could not load AI scorer. Run: python run_pipeline.py")
        return
    
    print(f"✓ AI Scorer loaded with {len(scorer['feature_names'])} features")
    
    # Create a synthetic feature vector
    feature_names = scorer['feature_names']
    synthetic_features = {name: 0.0 for name in feature_names}
    
    # Set some suspicious values
    synthetic_features['src_pkts'] = 500.0
    synthetic_features['syn_count'] = 100.0
    synthetic_features['rst_count'] = 50.0
    synthetic_features['duration'] = 0.001
    
    # Score it
    ai_score = score_model_ready_features(synthetic_features)
    if ai_score:
        print(f"✓ Synthetic event scored:")
        print(f"  Risk Score: {ai_score['risk_score']:.4f}")
        print(f"  Risk Label: {ai_score['risk_label']}")
        print(f"  Attack Type: {ai_score['attack_type']}")
        print(f"  Binary Risk: {ai_score['binary_risk']:.4f}")
        print(f"  IF Score: {ai_score['if_score']:.4f}")
    else:
        print("✗ Scoring failed")

def list_output_files():
    """Show what files were created and where."""
    print("\n" + "="*70)
    print("OUTPUT FILES CREATED")
    print("="*70)
    
    base_dir = os.path.dirname(os.path.abspath(__file__))
    files = [
        "test_features_normal.json",
        "test_model_ready_normal.json",
        "test_features_attack.json",
        "test_model_ready_attack.json",
        "extracted_features.json",
        "model_ready_features.json",
    ]
    
    for fname in files:
        fpath = os.path.join(base_dir, fname)
        if os.path.exists(fpath):
            size = os.path.getsize(fpath)
            print(f"✓ {fpath} ({size} bytes)")
            # Show snippet
            with open(fpath) as f:
                data = json.load(f)
                if isinstance(data, list) and len(data) > 0:
                    print(f"  └─ {len(data)} record(s), first: {json.dumps(data[0], indent=2)[:150]}...")
        else:
            print(f"  {fname} (not created)")

def main():
    print("\n" + "="*70)
    print("SOC AI CONSUMER PIPELINE — TEST FLOW")
    print("="*70)
    print("\nThis test simulates the Kafka consumer → ML pipeline")
    print("without needing a real Kafka broker.\n")
    
    # Check if models are available
    try:
        load_ai_scorer()
    except Exception as e:
        print(f"\n⚠️  WARNING: Models not loaded: {e}")
        print("   Run 'python run_pipeline.py' first to train models\n")
    
    # Run tests
    test_normal_traffic()
    test_attack_traffic()
    test_direct_feature_scoring()
    
    # Show outputs
    list_output_files()
    
    print("\n" + "="*70)
    print("NEXT STEPS:")
    print("="*70)
    print("1. Review the JSON output files:")
    print("   - test_features_normal.json (extracted features)")
    print("   - test_model_ready_normal.json (ML-scored results)")
    print("\n2. Open Streamlit dashboard:")
    print("   streamlit run streamlit_tester.py")
    print("\n3. Start the real consumer:")
    print("   python consumer_with_ai.py")
    print("\n4. Send Kafka messages from Zeek/Suricata")
    print("\n5. Monitor results in:")
    print("   - Streamlit (live dashboard)")
    print("   - alerts.jsonl (persistent alerts)")
    print("   - model_ready_features.json (all scores)")
    print("="*70 + "\n")

if __name__ == "__main__":
    main()
