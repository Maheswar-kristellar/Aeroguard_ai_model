# ============================================================
# SOC AI/ML Pipeline - Configuration
# ============================================================

import os

# ---- Paths ----
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_RAW = os.path.join(BASE_DIR, "data", "raw")
DATA_PROCESSED = os.path.join(BASE_DIR, "data", "processed")
MODELS_DIR = os.path.join(BASE_DIR, "models")

# ---- Dataset File Names (place your files in data/raw/) ----
DATASETS = {
    "cic_unsw_data":    "Data.csv",
    "cic_unsw_label":   "Label.csv",
    "cic_flowmeter":    "CICFlowMeter_out.csv",
    "cic_iot_merged":   "MERGED_CSV.zip",
    "cic_ids_2018":     "cic_ids_2018_combined.csv",   # after combining all days
    "bgl_log":          "BGL.log",
    "ssh_log":          "SSH.log",
    "hdfs_log":         "HDFS_2k.log",
    "lanl_redteam":     "redteam.txt",
    "lanl_auth":        "auth.txt",
}

# ---- Isolation Forest ----
IF_CONFIG = {
    "n_estimators": 300,
    "contamination": 0.01,      # ~1% anomaly rate
    "max_samples": "auto",
    "random_state": 42,
    "n_jobs": -1,
}

# ---- LSTM ----
LSTM_CONFIG = {
    "seq_len": 30,              # 30 timesteps per sequence
    "input_size": 14,           # features per timestep
    "hidden_size": 64,
    "num_layers": 2,
    "output_features": 32,
    "dropout": 0.3,
    "batch_size": 256,
    "epochs": 30,
    "learning_rate": 1e-3,
    "pos_weight": 99.0,         # class imbalance weight
}

# ---- XGBoost ----
# scale_pos_weight = normal_count / attack_count
# From our dataset: 45001 normal / 16234 attacks = 2.77
XGB_CONFIG = {
    "n_estimators": 500,
    "max_depth": 6,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "scale_pos_weight": 2.77,   # Fixed: actual class ratio
    "min_child_weight": 3,      # Lowered to detect more attacks
    "gamma": 0.1,               # Lowered for better recall
    "reg_alpha": 0.1,
    "eval_metric": "aucpr",     # Changed to PR-AUC (better for imbalanced)
    "use_label_encoder": False,
    "random_state": 42,
    "early_stopping_rounds": 50,
}

# ---- Risk Score Thresholds ----
# Lowered to catch more attacks (was missing almost all)
THRESHOLDS = {
    "low":      0.1,
    "medium":   0.2,
    "high":     0.4,
    "critical": 0.6,
}

# ---- Feature Lists ----
CIC_UNSW_FEATURES = [
    "dur", "proto", "service", "state",
    "spkts", "dpkts", "sbytes", "dbytes",
    "rate", "sttl", "dttl", "sload", "dload",
    "sloss", "dloss", "sinpkt", "dinpkt",
    "sjit", "djit", "swin", "stcpb", "dtcpb",
    "dwin", "tcprtt", "synack", "ackdat",
    "smean", "dmean", "trans_depth",
    "response_body_len", "ct_srv_src",
    "ct_state_ttl", "ct_dst_ltm", "ct_src_dport_ltm",
    "ct_dst_sport_ltm", "ct_dst_src_ltm",
    "is_ftp_login", "ct_ftp_cmd", "ct_flw_http_mthd",
    "ct_src_ltm", "ct_srv_dst", "is_sm_ips_ports",
]

LSTM_SEQ_FEATURES = [
    "duration", "src_bytes", "dst_bytes",
    "wrong_fragment", "urgent", "hot",
    "num_failed_logins", "logged_in",
    "num_compromised", "count",
]