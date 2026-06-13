# 📊 Where to See Results from Kafka Consumer Pipeline

## Architecture Overview

```
Kafka Topics (Zeek/Suricata logs)
    ↓
consumer_with_ai.py (reads + scores)
    ↓
Multiple Output Locations:
  1. JSON Files (local disk)
  2. API Endpoints (for dashboards)
  3. Streamlit Dashboard (live UI)
  4. Direct database (future)
```

---

## 🗂️ **Location 1: JSON Files on Disk**

### `extracted_features.json` (RAW Features)
- **Path**: `C:\Users\Maheswar\Music\soc_ai_model\extracted_features.json`
- **Content**: Raw flow-level features extracted from Zeek/Suricata logs
- **Updated**: Every time a Kafka message is processed
- **Format**: Array of flow objects
```json
[
  {
    "src_ip": "192.168.1.10",
    "dst_ip": "8.8.8.8",
    "src_port": 53421,
    "dst_port": 53,
    "protocol": "udp",
    "duration": 0.123,
    "src_bytes": 256,
    "dst_bytes": 512,
    "src_pkts": 2,
    "dst_pkts": 2,
    "syn_count": 0,
    "ack_count": 0,
    ...
  }
]
```

### `model_ready_features.json` (ML Scored)
- **Path**: `C:\Users\Maheswar\Music\soc_ai_model\model_ready_features.json`
- **Content**: Features mapped to 76 ML model features + **AI score results**
- **Updated**: Every time a Kafka message is processed
- **Format**: Array of flow objects with AI predictions
```json
[
  {
    "src_ip": "192.168.1.10",
    "dst_ip": "8.8.8.8",
    "src_port": 53421,
    "dst_port": 53,
    "protocol": "udp",
    "model_features": { ... 76 features ... },
    "ai_score": {
      "risk_score": 0.1234,
      "risk_label": "LOW",
      "binary_risk": 0.0512,
      "attack_type": "Normal",
      "attack_confidence": 0.95,
      "if_score": 0.08,
      "features_used": 76
    }
  }
]
```

### `live_network.log` (Raw Log Stream)
- **Path**: `C:\Users\Maheswar\Music\soc_ai_model\live_network.log`
- **Content**: Newline-delimited raw JSON from Kafka (one message per line)
- **Updated**: Every message from Kafka
- **Use**: Debugging, audit trail, re-ingestion

### `alerts.jsonl` (Scored Alerts - NDJSON)
- **Path**: `C:\Users\Maheswar\Music\soc_ai_model\alerts.jsonl`
- **Content**: Newline-delimited scored alerts (one JSON per line)
- **Updated**: When alerts are posted to `/api/alerts`
- **Format**: 
```
{"src_ip": "192.168.1.10", "risk_score": 0.85, "risk_label": "HIGH", "timestamp": "2026-06-11T10:30:45Z"}
{"src_ip": "192.168.1.11", "risk_score": 0.25, "risk_label": "LOW", "timestamp": "2026-06-11T10:30:46Z"}
```

---

## 🌐 **Location 2: API Endpoints** (Real-time queries)

### Check Latest Scores via API
```bash
# Get API status
curl http://localhost:8000/

# Expected response:
# {
#   "status": "SOC AI/ML API running",
#   "models": {
#     "isolation_forest": true,
#     "lstm": true,
#     "xgboost": true
#   }
# }
```

### Score a Single Event (Manual)
```bash
curl -X POST http://localhost:8000/score/event \
  -H "Content-Type: application/json" \
  -d '{
    "features": [0.1, 0.2, 0.3, ...],
    "event_id": "evt_001",
    "source_ip": "192.168.1.1",
    "dest_ip": "8.8.8.8"
  }'
```

### View Model Stats
```bash
curl http://localhost:8000/stats/model
```

### View Risk Thresholds
```bash
curl http://localhost:8000/thresholds

# Response:
# {
#   "low": 0.1,
#   "medium": 0.2,
#   "high": 0.4,
#   "critical": 0.6
# }
```

---

## 📊 **Location 3: Streamlit Dashboard** (Live UI with Graphics)

### Run Streamlit
```bash
streamlit run streamlit_tester.py
```

### Select "🛰️ Kafka Stream" Mode
- Configure Kafka broker (default: `localhost:9092`)
- Configure topic (default: `soc_events`)
- Click "▶ Start Consumer"

### What You'll See
- **Total Received**: Count of messages processed
- **Incoming Rate**: Messages per second
- **Running**: Yes/No indicator
- **Progress Bar**: If you set "Expected total messages"
- **Results Table**: Latest 200 messages with:
  - `time`: Timestamp
  - `payload`: Original Kafka message
  - `risk_score`: ML model risk (0-1)
  - `risk_label`: CRITICAL / HIGH / MEDIUM / LOW / NORMAL

---

## 🔍 **Location 4: How to Read Results in Real-Time**

### Option A: Watch JSON Files (PowerShell)
```powershell
# Watch extracted_features.json for changes
Get-Content -Path "extracted_features.json" -Wait

# Or use VS Code's "Live Preview" extension
```

### Option B: Tail alerts.jsonl (PowerShell)
```powershell
# Show last 10 alerts
Get-Content "alerts.jsonl" -Tail 10

# Watch for new alerts
Get-Content -Path "alerts.jsonl" -Wait -Tail 10
```

### Option C: Parse and Filter Alerts (PowerShell)
```powershell
# Show all HIGH/CRITICAL alerts in the last 100 lines
Get-Content "alerts.jsonl" | ConvertFrom-Json | Where-Object { $_.risk_label -in "HIGH", "CRITICAL" } | Format-Table
```

### Option D: Python Script to Monitor
```python
import json
import time

def monitor_alerts():
    last_pos = 0
    while True:
        try:
            with open("alerts.jsonl", "r") as f:
                f.seek(last_pos)
                for line in f:
                    if line.strip():
                        alert = json.loads(line)
                        print(f"[{alert.get('risk_label')}] {alert.get('src_ip')} -> {alert.get('dst_ip')} (score: {alert.get('risk_score')})")
                last_pos = f.tell()
        except FileNotFoundError:
            pass
        time.sleep(1)

if __name__ == "__main__":
    monitor_alerts()
```

---

## 🔌 **Location 5: Database (Future Integration)**

Currently, results are stored in files. To integrate with a database:

1. **Option 1**: PostgreSQL/MongoDB
   - Create `alerts` table/collection
   - API inserts to DB instead of files
   
2. **Option 2**: Elasticsearch
   - Index alerts for full-text search
   - Real-time dashboard via Kibana
   
3. **Option 3**: InfluxDB/TimescaleDB
   - Time-series storage
   - Aggregation queries (max risk per hour, etc.)

---

## 📈 **Data Flow Recap**

```
1. Kafka Topics
   ↓
2. consumer_with_ai.py (reads + extracts + scores)
   ↓
3. Output Files:
   ├─ extracted_features.json (raw)
   ├─ model_ready_features.json (scored)
   ├─ live_network.log (audit trail)
   └─ alerts.jsonl (high-risk only)
   ↓
4. API Endpoints (if endpoints are called):
   ├─ /api/ingest (receives raw logs)
   └─ /api/alerts (receives scored alerts)
   ↓
5. Streamlit Dashboard (live UI)
   └─ Shows real-time alerts with charts
   ↓
6. SOC Response
   └─ Analyst views Streamlit → decides action
```

---

## 🎯 **Quick Start: See Results Immediately**

1. **Terminal 1**: Start API
   ```bash
   uvicorn api.main:app --reload --port 8000
   ```

2. **Terminal 2**: Start consumer
   ```bash
   python consumer_with_ai.py
   ```

3. **Terminal 3**: Monitor alerts in real-time
   ```bash
   Get-Content -Path "alerts.jsonl" -Wait -Tail 10
   ```

4. **Terminal 4 (or Browser)**: Open Streamlit
   ```bash
   streamlit run streamlit_tester.py
   # Then select "🛰️ Kafka Stream" mode
   ```

5. **Send test messages to Kafka** (from another machine or producer):
   ```bash
   # Example: Send JSON event to topic "soc_events"
   echo '{"src_ip":"192.168.1.1","dst_ip":"8.8.8.8","duration":0.5}' | kafka-console-producer --broker-list localhost:9092 --topic soc_events
   ```

6. **Watch all 4 places simultaneously**:
   - ✅ `alerts.jsonl` grows with new lines
   - ✅ `model_ready_features.json` updates with scores
   - ✅ Streamlit dashboard shows results table
   - ✅ Terminal 1 logs show API activity

---

## 🐛 **Troubleshooting: No Results Appearing?**

| Symptom | Cause | Fix |
|---------|-------|-----|
| `model_ready_features.json` empty | Models not loaded | Run `python run_pipeline.py` first |
| Kafka messages not processed | Consumer not running | `python consumer_with_ai.py` |
| Streamlit stuck on "No messages" | Topic wrong or broker offline | Check broker address in UI |
| Files exist but are empty | No Kafka messages sent | Send test messages to Kafka |
| API not responding | uvicorn not running | `uvicorn api.main:app --reload --port 8000` |

---

## 📝 **Example: Full End-to-End Result**

### Input (Kafka message):
```json
{
  "id.orig_h": "192.168.1.10",
  "id.resp_h": "8.8.8.8",
  "id.orig_p": 53421,
  "id.resp_p": 53,
  "proto": "udp",
  "duration": 0.123,
  "orig_bytes": 256,
  "resp_bytes": 512,
  "orig_pkts": 2,
  "resp_pkts": 2
}
```

### Step 1: `extracted_features.json`
```json
{
  "src_ip": "192.168.1.10",
  "dst_ip": "8.8.8.8",
  "duration": 0.123,
  "src_bytes": 256,
  "dst_bytes": 512,
  "src_pkts": 2,
  "dst_pkts": 2,
  "syn_count": 0,
  "ack_count": 0,
  ...
}
```

### Step 2: `model_ready_features.json`
```json
{
  "src_ip": "192.168.1.10",
  "dst_ip": "8.8.8.8",
  "model_features": { "feature_1": 0.123, "feature_2": 0.456, ... },
  "ai_score": {
    "risk_score": 0.1234,
    "risk_label": "LOW",
    "attack_type": "Normal",
    "attack_confidence": 0.95
  }
}
```

### Step 3: Streamlit Table Row
```
time: 2026-06-11 10:30:45
payload: {...}
risk_score: 0.1234
risk_label: LOW
```

### Step 4: If Risk >= Threshold → `alerts.jsonl`
```json
{"src_ip": "192.168.1.10", "dst_ip": "8.8.8.8", "risk_score": 0.1234, "risk_label": "LOW"}
```

---

## 🎓 **Summary**

| Channel | Best For | Update Frequency | Access Method |
|---------|----------|------------------|----------------|
| `extracted_features.json` | Debugging feature extraction | Per message | File read, Python, Excel |
| `model_ready_features.json` | Validating ML pipeline | Per message | File read, Python, Excel |
| `alerts.jsonl` | Archiving and alerting | Per alert | File tail, grep, Python, DB |
| `live_network.log` | Audit trail and replay | Per Kafka message | File tail, tee to syslog |
| Streamlit Dashboard | Live monitoring | Real-time | Browser |
| API Endpoints | Programmatic access | On-demand | curl, Python requests, SDK |

**Recommended**: Start with **Streamlit Dashboard** for visual feedback, then add **alerts.jsonl** monitoring for automation.
