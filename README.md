# SOC AI/ML Pipeline
### Isolation Forest + LSTM + XGBoost for SOC Alert Detection

---

## Project Structure

```
soc_ai_model/
├── data/
│   ├── raw/                   ← Place ALL downloaded datasets here
│   └── processed/             ← Auto-generated after preprocessing
├── models/
│   ├── isolation_forest/      ← iso_forest.pkl
│   ├── lstm/                  ← lstm_model.pt
│   └── xgboost/               ← xgb_model.pkl + shap_explainer.pkl
├── pipeline/
│   ├── preprocess.py          ← Data loading & cleaning
│   ├── train_isolation_forest.py
│   ├── train_lstm.py
│   └── train_xgboost.py
├── api/
│   └── main.py                ← FastAPI serving layer
├── config.py                  ← All settings
├── run_pipeline.py            ← MASTER RUNNER
└── requirements.txt
```

---

## Step 1 — Place Your Datasets

Copy all downloaded files into `data/raw/`:

```
data/raw/
├── Data.csv                          ← CIC-UNSW
├── Label.csv                         ← CIC-UNSW
├── CICFlowMeter_out.csv              ← CIC-UNSW
├── MERGED_CSV.zip                    ← CIC-IoT-2023
├── cic_ids_2018/                     ← Folder with all 8 daily CSVs
│   ├── Friday-02-03-2018_TrafficForML_CICFlowMeter.csv
│   ├── Friday-16-02-2018_TrafficForML_CICFlowMeter.csv
│   └── ... (all 8 files)
├── BGL.log                           ← Loghub (extract from BGL.tar.gz)
├── SSH.log                           ← Loghub (extract from SSH.tar.gz)
├── HDFS_2k.log                       ← Loghub (extract from HDFS_2.tar.gz)
└── redteam.txt                       ← LANL (extract from redteam.txt.gz)
```

---

## Step 2 — Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Step 3 — Run Full Pipeline

```bash
python run_pipeline.py
```

This will:
1. Preprocess all datasets
2. Train Isolation Forest
3. Train LSTM
4. Train XGBoost (combining all signals)
5. Generate SHAP explanations

---

## Step 4 — Start the API

```bash
uvicorn api.main:app --reload --port 8000
```

API Docs: http://localhost:8000/docs

---

## Step 5 — Test the API

```bash
curl -X POST http://localhost:8000/score/event \
  -H "Content-Type: application/json" \
  -d '{"features": [0.1, 0.5, 1.2, ...], "event_id": "evt_001", "source_ip": "192.168.1.1"}'
```

---

## How the 3 Models Work Together

```
Network Event / Log
        ↓
Isolation Forest  →  Anomaly Score (0-1)
        ↓
LSTM              →  32 Temporal Features
        ↓
XGBoost           →  Final Risk Score (0-1)
        ↓
SOC Dashboard     →  CRITICAL / HIGH / MEDIUM / LOW / NORMAL
```

---

## Risk Thresholds

| Level    | Score   | Action              |
|----------|---------|---------------------|
| CRITICAL | ≥ 0.90  | Immediate response  |
| HIGH     | ≥ 0.70  | Investigate now     |
| MEDIUM   | ≥ 0.50  | Review within 1hr   |
| LOW      | ≥ 0.30  | Monitor             |
| NORMAL   | < 0.30  | No action needed    |
