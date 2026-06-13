import time
import json
import requests
import datetime
from consumer_with_ai import FlowFeatureExtractor, write_features, write_model_ready_features

def stream_real_data(file_path, limit=5000, delay=0.5):
    print(f"Streaming real data from {file_path}...")
    extractor = FlowFeatureExtractor()
    
    with open(file_path, 'r', encoding='utf-8') as f:
        count = 0
        for line in f:
            if not line.strip(): continue
            try:
                record = json.loads(line)
            except: continue
            
            # Determine if it's Suricata or Zeek based on the payload format
            if 'event_type' in record or 'alert' in record:
                source = 'suricata'
                log_type = None
            elif 'ts' in record and 'id.orig_h' in record:
                source = 'zeek'
                log_type = record.get('service', 'conn')
            else:
                source = 'suricata'
                log_type = None
            
            extractor.process_log_line(record, log_source=source, log_type=log_type)
            count += 1
            
            # Every 50 lines, update the models and output files (to simulate batching)
            if count % 50 == 0:
                features = write_features(extractor)
                model_ready = write_model_ready_features(features)
                print(f"Processed {count} real network logs. Current active flows in memory: {len(features)}")
                
                # Push the latest alert to the API if it's suspicious
                if model_ready:
                    latest = model_ready[-1]
                    score = latest.get('ai_score', {})
                    if score and score.get('risk_score', 0) >= 0.2:
                        alert = {
                            "src_ip": latest.get('src_ip'), 
                            "dst_ip": latest.get('dst_ip'),
                            "src_port": latest.get('src_port'), 
                            "dst_port": latest.get('dst_port'),
                            "protocol": latest.get('protocol'), 
                            "risk_score": score.get("risk_score"),
                            "risk_label": score.get("risk_label"), 
                            "attack_type": score.get("attack_type"),
                            "attack_confidence": score.get("attack_confidence"), 
                            "if_score": score.get("if_score"),
                            "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat()
                        }
                        try:
                            requests.post('http://127.0.0.1:8001/api/alerts', json=alert, timeout=1)
                        except: pass
                
                time.sleep(delay)  # Wait a bit to simulate real-time streaming
                
            if limit and count >= limit:
                break
    print("Done streaming real data.")

if __name__ == "__main__":
    stream_real_data("live_network.log", limit=5000, delay=1.0)
