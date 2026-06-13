# SOC AI/ML Project - Knowledge Transfer

## 1. Project Overview

This repository implements a SOC threat detection pipeline combining:

- **Flow-based anomaly detection** using Isolation Forest
- **Temporal behavior encoding** using an LSTM
- **Binary attack classification** using XGBoost
- **Attack type classification** using a second XGBoost model
- **Ensemble logic** that escalates when any model detects risk
- **FastAPI** serving layer for scoring requests
- **Kafka + consumer** ingestion from Zeek/Suricata log streams
- **Streamlit dashboard** for interactive testing and live Kafka stream monitoring

The focus is on converting raw network telemetry into flow-level features, mapping to the ML model contract, scoring, and alerting.

---

## 2. High-Level Architecture

```
Gateway / Network Machine
   ↓
Zeek + Suricata collect network telemetry
   ↓
Producer sends JSON logs to Kafka topics
   ↓
Kafka stores/streams logs
   ↓
consumer_with_ai.py reads Kafka topics
   ↓
FlowFeatureExtractor builds flow-level features
   ↓
Features are mapped to the 76 ML model features
   ↓
scaler.pkl scales the features
   ↓
Isolation Forest gives anomaly score
   ↓
LSTM gives temporal/behavior features
   ↓
XGBoost binary model gives attack risk
   ↓
XGBoost attack-type model predicts DDoS / brute force / scan / etc.
   ↓
Fusion layer creates final risk score
   ↓
Output goes to API / dashboard / SOC response
```

---

## 3. Core Repository Structure

```
.
├── api/
│   └── main.py                 # FastAPI serving and ingest endpoints
├── data/
│   ├── raw/                    # Raw dataset files
│   └── processed/              # Preprocessed data and scalers
├── models/
│   ├── isolation_forest/       # iso_forest.pkl
│   ├── lstm/                   # lstm_model.pt
│   └── xgboost/                # xgb_model.pkl + attack-type / fusion artifacts
├── pipeline/
│   ├── preprocess.py           # Data preprocessing
│   ├── train_isolation_forest.py
│   ├── train_lstm.py
│   └── train_xgboost.py
├── consumer_with_ai.py         # Kafka consumer + extractor + scoring + alert posting
├── streamlit_tester.py         # Streamlit testing UI + Kafka Stream mode
├── monitor_alerts.py           # Real-time alerts monitor
├── run_pipeline.py             # Master pipeline runner
├── demo_detection.py           # Demo detection script
├── run_detection_test.py       # Detection test script
├── config.py                   # Paths + model configs + thresholds
├── requirements.txt
└── README.md
```

---

## 4. Main Components

### 4.1 `config.py`

Contains all global settings:

- paths for raw and processed data
- `MODELS_DIR`
- `DATA_RAW`, `DATA_PROCESSED`
- Isolation Forest / LSTM / XGBoost hyperparameters
- `THRESHOLDS` for risk levels
- feature lists used by the pipeline

### 4.2 `run_pipeline.py`

Master runner that performs:

1. preprocessing (`pipeline/preprocess.py`)
2. training Isolation Forest
3. training LSTM
4. training XGBoost

It skips each step if outputs already exist.

### 4.3 `pipeline/preprocess.py`

Handles dataset loading, cleaning, and feature preparation. Prepares training data for all models and saves to `data/processed/`.

### 4.4 `pipeline/train_isolation_forest.py`

Builds an Isolation Forest anomaly detector over the flow feature dataset and saves:

- `models/isolation_forest/iso_forest.pkl`
- `data/processed/if_scores_train.npy`
- `data/processed/if_scores_test.npy`

### 4.5 `pipeline/train_lstm.py`

Trains an LSTM to generate temporal feature embeddings from sequential log data.

- Saves `models/lstm/lstm_model.pt`
- Creates `data/processed/log_sequences.npy`

### 4.6 `pipeline/train_xgboost.py`

Trains the main XGBoost attack classifier and auxiliary attack-type model.

Saves:

- `models/xgboost/xgb_model.pkl`
- `models/xgboost/xgb_attack_type.pkl`
- `models/xgboost/attack_type_names.pkl`
- `models/xgboost/fusion_config.pkl`
- `models/xgboost/optimal_threshold.pkl`
- `models/xgboost/model_stats.json`

### 4.7 `consumer_with_ai.py`

This is the core runtime component for production ingestion.

Key responsibilities:

- consumes Kafka topics:
  - `Zeek_conn_log`
  - `Zeek_dns_log`
  - `Zeek_ssl_log`
  - `Zeek_http_log`
  - `Suricata`
- extracts flow-level features using `FlowFeatureExtractor`
- maps extracted features to the model's 76-feature contract
- scales features with `scaler.pkl`
- computes Isolation Forest anomaly score
- generates LSTM temporal features
- scores binary attack risk with XGBoost
- classifies attack type with secondary XGBoost
- applies ensemble logic and returns a final risk score
- posts medium+ alerts to `POST /api/alerts`
- writes outputs to:
  - `extracted_features.json`
  - `model_ready_features.json`
  - `live_network.log`

### 4.8 `api/main.py`

FastAPI service exposing:

- `GET /` — API health and model status
- `GET /health` — simple health check
- `POST /score/event` — score a single event
- `POST /score/batch` — batch scoring
- `GET /stats/model` — model metrics
- `GET /thresholds` — thresholds
- `POST /api/ingest` — receive raw logs and persist to `live_network.log`
- `POST /api/alerts` — receive scored alerts and persist to `alerts.jsonl`

The API loads models at startup:

- `models/xgboost/xgb_model.pkl`
- `models/xgboost/xgb_attack_type.pkl`
- `models/isolation_forest/iso_forest.pkl`
- `models/lstm/lstm_model.pt`
- `data/processed/scaler.pkl`
- `data/processed/feature_names.pkl`

### 4.9 `streamlit_tester.py`

Interactive test UI with modes:

- Manual feature entry
- JSON feature entry
- Preset examples
- Bulk CSV upload
- Feature guide
- **Kafka Stream** mode for live Kafka ingestion

The Kafka Stream mode supports:

- bootstrap servers and topic configuration
- start / stop consumer controls
- message rate and total received counters
- latest event table display

### 4.10 `monitor_alerts.py`

A helper script to tail `alerts.jsonl` in real-time and display colored alerts. Supports filtering by risk level and summary reporting.

### 4.11 `demo_detection.py` / `run_detection_test.py`

Scripts for quickly validating the pipeline without a live Kafka source.

`run_detection_test.py`:

- generates sample flows
- scores them through the pipeline
- posts medium+ alerts to the API
- verifies `alerts.jsonl` contents

---

## 5. Data Flow and Output Files

### Important files produced at runtime

- `live_network.log` — raw ingested JSON logs (audit trail)
- `extracted_features.json` — raw flow features extracted from Kafka messages
- `model_ready_features.json` — mapped 76-model feature vectors + ML output
- `alerts.jsonl` — newline-delimited alert records posted by the consumer
- `demo_features.json` / `demo_model_ready.json` — demo run outputs

### Model artifacts

- `models/isolation_forest/iso_forest.pkl`
- `models/lstm/lstm_model.pt`
- `models/xgboost/xgb_model.pkl`
- `models/xgboost/xgb_attack_type.pkl`
- `models/xgboost/attack_type_names.pkl`
- `models/xgboost/fusion_config.pkl`
- `models/xgboost/optimal_threshold.pkl`

### Processed data

- `data/processed/X_train.npy`
- `data/processed/X_test.npy`
- `data/processed/y_train.npy`
- `data/processed/y_test.npy`
- `data/processed/log_sequences.npy`
- `data/processed/scaler.pkl`
- `data/processed/feature_names.pkl`

---

## 6. Running the Project

### 6.1 Environment setup

```powershell
cd C:\Users\Maheswar\Music\soc_ai_model
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 6.2 Train / prepare models

```powershell
python run_pipeline.py
```

This will run preprocessing, train Isolation Forest, LSTM, and XGBoost, and save all models and artifacts.

### 6.3 Start the API

```powershell
uvicorn api.main:app --reload --port 8000
```

If port 8000 is unavailable, use another port:

```powershell
uvicorn api.main:app --reload --port 8001
```

### 6.4 Start the Kafka-aware consumer

```powershell
python consumer_with_ai.py
```

### 6.5 Start the Streamlit dashboard

```powershell
streamlit run streamlit_tester.py
```

Then select **`🛰️ Kafka Stream`** mode in the sidebar.

### 6.6 Monitor alerts

```powershell
python monitor_alerts.py --filter HIGH,CRITICAL
```

---

## 7. Kafka and Ingestion Notes

### Topics consumed

- `Zeek_conn_log`
- `Zeek_dns_log`
- `Zeek_ssl_log`
- `Zeek_http_log`
- `Suricata`

### Message format

The consumer expects JSON log records from Zeek/Suricata. It extracts fields such as:

- `id.orig_h`, `id.resp_h`, `id.orig_p`, `id.resp_p`, `proto`
- `duration`, `orig_bytes`, `resp_bytes`, `orig_pkts`, `resp_pkts`
- DNS fields, HTTP fields, TLS fields, alert severity

### Feature mapping

`map_pipeline_json_to_model_features()` maps raw flow fields to the model's feature contract and derives items such as:

- `Average Packet Size`
- `Fwd Segment Size Avg`
- `Bwd Segment Size Avg`
- `Packet Length Variance`
- `Down/Up Ratio`

These mapped fields are what the XGBoost model ultimately consumes.

---

## 8. Ensemble Logic and Detection Behavior

### Current scoring rules

The pipeline uses an ensemble with three signals:

1. **Isolation Forest anomaly score**
2. **XGBoost binary risk score**
3. **XGBoost attack type confidence**

### Escalation rule

If any model triggers risk, the pipeline escalates the final score and records the cause in `ensemble_reasons`.

This means:

- structural anomalies are treated as suspicious even if the binary classifier returns normal
- attack-type confidence can raise risk for known categories like DDoS or Infiltration
- explained reasons are stored on every alert

### Thresholds

By default, these thresholds are defined in `config.py`:

- `low`: 0.1
- `medium`: 0.2
- `high`: 0.4
- `critical`: 0.6

The consumer posts alerts only for `medium` and above.

---

## 9. Useful Scripts

- `python run_pipeline.py` — full training and pipeline build
- `python consumer_with_ai.py` — live Kafka consumer and scoring runtime
- `python demo_detection.py` — demo pipeline run and alert posting
- `python run_detection_test.py` — quick test run generating sample detections
- `python monitor_alerts.py --filter HIGH,CRITICAL` — watch alerts in real time
- `streamlit run streamlit_tester.py` — interactive dashboard and Kafka stream UI

---

## 10. Troubleshooting

### API connection fails

- Ensure `uvicorn` is running on the expected port
- If port 8000 is already bound, use `--port 8001`
- Confirm with a GET request on `/` or `/health`

### `alerts.jsonl` missing

- The file is created only after `POST /api/alerts` succeeds
- Use `run_detection_test.py` or a real consumer that posts alerts
- Ensure the API is reachable and `consumer_with_ai.py` is posting successfully

### Model loading issues

- If `scaler.pkl`, `feature_names.pkl`, or model files are missing, rerun `python run_pipeline.py`
- Check `models/` and `data/processed/` for required files

### Kafka support in Streamlit

- Install `kafka-python` if necessary
- Use the `🛰️ Kafka Stream` mode in `streamlit_tester.py`
- Set bootstrap servers, topic, and click start/stop

---

## 11. Next Improvements

Suggested future work:

- Add a dedicated frontend dashboard beyond Streamlit
- Persist alerts to a database (Postgres / Elasticsearch)
- Add WebSocket or SSE for real-time UI updates
- Add payload-level signature detection for web attacks
- Improve feature mapping for Zeek/Suricata to better distinguish content-based threats
- Add unit tests for `consumer_with_ai.py` and API endpoints

---

## 12. Team Handoff Notes

### What to know first

- `consumer_with_ai.py` is the live runtime ingestion engine
- `api/main.py` is the main scoring and alert ingestion API
- `run_pipeline.py` trains and builds the models
- `streamlit_tester.py` is the local QA dashboard

### If you need to debug

1. Confirm `python run_pipeline.py` completed successfully
2. Confirm `uvicorn api.main:app --reload --port 8000` is running
3. Confirm `consumer_with_ai.py` is running and connected to Kafka
4. Check `alerts.jsonl` for persisted alerts
5. Use `monitor_alerts.py` for live observation

### Important file locations

- `models/` — saved model artifacts
- `data/processed/` — training inputs and scaler
- `alerts.jsonl` — alert log store
- `live_network.log` — raw ingested log stream
- `model_ready_features.json` — final scored feature vectors

---

## 13. Contact / Handoff

If you need help with data mapping or productionization, start with the Kafka consumer and the feature mapping logic in `consumer_with_ai.py`.

If the detection quality is low for web attacks, the first place to tune is the ensemble logic and the training dataset for `train_xgboost.py`.
