# ============================================================
# SOC AI/ML Pipeline - Data Preprocessing
# ============================================================

import os
import glob
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import joblib
import zipfile
import warnings
warnings.filterwarnings("ignore")

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DATA_RAW, DATA_PROCESSED, DATASETS, CIC_UNSW_FEATURES, LSTM_SEQ_FEATURES, LSTM_CONFIG

os.makedirs(DATA_PROCESSED, exist_ok=True)


# ============================================================
# 1. LOAD CIC-UNSW DATASET (Isolation Forest + XGBoost)
# ============================================================

def load_cic_unsw():
    print("\n[1/4] Loading CIC-UNSW dataset...")

    data_path  = os.path.join(DATA_RAW, DATASETS["cic_unsw_data"])
    label_path = os.path.join(DATA_RAW, DATASETS["cic_unsw_label"])
    flow_path  = os.path.join(DATA_RAW, DATASETS["cic_flowmeter"])

    df_data  = pd.read_csv(data_path,  low_memory=False, dtype=np.float32)
    df_label = pd.read_csv(label_path, low_memory=False)

    df = pd.concat([df_data, df_label], axis=1)

    # Standardise label column
    label_col = [c for c in df.columns if "label" in c.lower() or "attack" in c.lower()]
    if label_col:
        df.rename(columns={label_col[0]: "label"}, inplace=True)
    else:
        raise ValueError("No label column found in dataset!")

    # Binary encode: 0 = normal, 1 = attack
    if df["label"].dtype == object:
        df["label"] = (df["label"].str.lower() != "normal").astype(int)
    else:
        df["label"] = df["label"].astype(int)

    print(f"   CIC-UNSW shape: {df.shape}")
    print(f"   Label distribution:\n{df['label'].value_counts()}")
    return df


# ============================================================
# 2. LOAD CIC-IDS-2018 DATASET (XGBoost supervised)
# ============================================================

def load_cic_ids_2018():
    print("\n[2/4] Loading CIC-IDS-2018 dataset (chunked)...")

    combined_path = os.path.join(DATA_RAW, DATASETS["cic_ids_2018"])
    pattern       = os.path.join(DATA_RAW, "cic_ids_2018", "*.csv")
    files         = glob.glob(pattern)

    if not files:
        print("   CIC-IDS-2018 files not found. Skipping.")
        return None

    CHUNK_SIZE = 100000   # 100k rows per chunk → ~80MB RAM
    all_chunks = []
    total_rows = 0

    for f in files:
        print(f"   Processing: {os.path.basename(f)}")
        file_chunks = 0
        try:
            for chunk in pd.read_csv(
                f, low_memory=False, encoding="latin1",
                dtype=np.float32, chunksize=CHUNK_SIZE
            ):
                # Clean column names
                chunk.columns = chunk.columns.str.strip().str.replace(" ", "_").str.lower()

                # Label encoding per chunk
                if "label" in chunk.columns:
                    try:
                        chunk["label"] = chunk["label"].astype(str)
                        chunk["label"] = (chunk["label"].str.lower() != "benign").astype(int)
                    except:
                        pass

                # Drop bad rows
                chunk.replace([np.inf, -np.inf], np.nan, inplace=True)
                chunk.dropna(axis=1, thresh=len(chunk)*0.5, inplace=True)
                num_cols = chunk.select_dtypes(include=[np.number]).columns
                chunk[num_cols] = chunk[num_cols].fillna(0)

                all_chunks.append(chunk)
                file_chunks += len(chunk)
                total_rows  += len(chunk)

        except Exception as e:
            print(f"   Skipped {f}: {e}")

        print(f"     → {file_chunks:,} rows processed")

    if not all_chunks:
        return None

    print(f"   Combining {len(all_chunks)} chunks ({total_rows:,} total rows)...")
    df = pd.concat(all_chunks, ignore_index=True)
    print(f"   ✅ CIC-IDS-2018 shape: {df.shape}")
    return df


# ============================================================
# 3. LOAD CIC IoT 2023 DATASET
# ============================================================

def load_cic_iot_2023():
    print("\n[3/4] Loading CIC-IoT-2023 dataset (chunked)...")

    zip_path     = os.path.join(DATA_RAW, DATASETS["cic_iot_merged"])
    extract_path = os.path.join(DATA_RAW, "cic_iot_2023")

    if not os.path.exists(extract_path):
        os.makedirs(extract_path, exist_ok=True)
        if os.path.exists(zip_path):
            print("   Extracting MERGED_CSV.zip...")
            with zipfile.ZipFile(zip_path, "r") as z:
                z.extractall(extract_path)
        else:
            print("   MERGED_CSV.zip not found. Skipping.")
            return None

    csv_files = glob.glob(os.path.join(extract_path, "**/*.csv"), recursive=True)
    if not csv_files:
        print("   No CSV files found inside zip.")
        return None

    CHUNK_SIZE = 100000  # 100k rows per chunk → ~50MB RAM
    all_chunks = []
    total_rows = 0

    for f in csv_files:
        print(f"   Processing: {os.path.basename(f)}")
        try:
            for chunk in pd.read_csv(
                f, low_memory=False,
                dtype=np.float32, chunksize=CHUNK_SIZE
            ):
                # Standardize column names
                chunk.columns = chunk.columns.str.strip().str.lower().str.replace(" ", "_")

                # Label encoding per chunk
                label_col = [c for c in chunk.columns if "label" in c.lower()]
                if label_col:
                    chunk.rename(columns={label_col[0]: "label"}, inplace=True)
                    try:
                        chunk["label"] = (chunk["label"].astype(str).str.lower() != "benign").astype(int)
                    except:
                        pass

                # Clean chunk
                chunk.replace([np.inf, -np.inf], np.nan, inplace=True)
                num_cols = chunk.select_dtypes(include=[np.number]).columns
                chunk[num_cols] = chunk[num_cols].fillna(0)

                all_chunks.append(chunk)
                total_rows += len(chunk)

        except Exception as e:
            print(f"   Skipped {f}: {e}")

    if not all_chunks:
        return None

    print(f"   Combining {len(all_chunks)} chunks ({total_rows:,} total rows)...")
    df = pd.concat(all_chunks, ignore_index=True)
    print(f"   ✅ CIC-IoT-2023 shape: {df.shape}")
    return df


# ============================================================
# 4. LOAD LOG DATASETS (LSTM sequences)
# ============================================================

def load_log_data():
    print("\n[4/4] Loading log datasets for LSTM...")

    logs = {}
    log_files = {
        "bgl":  os.path.join(DATA_RAW, DATASETS["bgl_log"]),
        "ssh":  os.path.join(DATA_RAW, DATASETS["ssh_log"]),
        "hdfs": os.path.join(DATA_RAW, DATASETS["hdfs_log"]),
    }

    for name, path in log_files.items():
        if os.path.exists(path):
            with open(path, "r", errors="ignore") as f:
                lines = f.readlines()
            logs[name] = lines
            print(f"   {name.upper()}: {len(lines):,} log lines loaded")
        else:
            print(f"   {name.upper()}: file not found at {path}")

    return logs


# ============================================================
# 5. CLEAN & FEATURE ENGINEER
# ============================================================

def clean_dataframe(df, dataset_name="dataset"):
    print(f"\n   Cleaning {dataset_name}...")
    original_shape = df.shape

    # Drop duplicates
    df.drop_duplicates(inplace=True)

    # Replace inf with NaN
    df.replace([np.inf, -np.inf], np.nan, inplace=True)

    # Drop columns with >50% missing
    thresh = len(df) * 0.5
    df.dropna(axis=1, thresh=thresh, inplace=True)

    # Fill remaining NaN with median
    num_cols = df.select_dtypes(include=[np.number]).columns
    df[num_cols] = df[num_cols].fillna(df[num_cols].median())

    # Encode categorical columns
    cat_cols = df.select_dtypes(include=["object"]).columns.tolist()
    if "label" in cat_cols:
        cat_cols.remove("label")

    le = LabelEncoder()
    for col in cat_cols:
        df[col] = le.fit_transform(df[col].astype(str))

    print(f"   {original_shape} -> {df.shape} after cleaning")
    return df


def engineer_features(df):
    """Add derived features useful for SOC anomaly detection."""
    if "sbytes" in df.columns and "dbytes" in df.columns:
        df["bytes_ratio"] = df["sbytes"] / (df["dbytes"] + 1)
    if "spkts" in df.columns and "dpkts" in df.columns:
        df["pkts_ratio"] = df["spkts"] / (df["dpkts"] + 1)
    if "dur" in df.columns and "sbytes" in df.columns:
        df["bytes_per_sec"] = df["sbytes"] / (df["dur"] + 1e-6)
    return df


# ============================================================
# 6. SCALE & SPLIT
# ============================================================

def scale_and_split(df, label_col="label", test_size=0.2, dataset_name=None):
    print(f"\n   Scaling and splitting...")

    y = df[label_col].values
    X = df.drop(columns=[label_col])

    # Keep only numeric
    X = X.select_dtypes(include=[np.number])

    # Use float32 to save memory
    X = X.astype(np.float32)

    # Chunked fit for large datasets
    scaler = StandardScaler()
    CHUNK = 100000
    if len(X) > CHUNK:
        print(f"   Fitting scaler in chunks on {len(X):,} rows...")
        for i in range(0, len(X), CHUNK):
            scaler.partial_fit(X.iloc[i:i+CHUNK])
        X_scaled = np.vstack([
            scaler.transform(X.iloc[i:i+CHUNK])
            for i in range(0, len(X), CHUNK)
        ])
    else:
        X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y,
        test_size=test_size,
        stratify=y,
        random_state=42
    )

    # Save scaler and feature names
    if dataset_name:
        joblib.dump(scaler, os.path.join(DATA_PROCESSED, f"scaler_{dataset_name}.pkl"))
        joblib.dump(list(X.columns), os.path.join(DATA_PROCESSED, f"feature_names_{dataset_name}.pkl"))
    
    joblib.dump(scaler, os.path.join(DATA_PROCESSED, "scaler.pkl"))
    joblib.dump(list(X.columns), os.path.join(DATA_PROCESSED, "feature_names.pkl"))

    print(f"   Train: {X_train.shape} | Test: {X_test.shape}")
    print(f"   Attack rate — Train: {y_train.mean():.3f} | Test: {y_test.mean():.3f}")

    return X_train, X_test, y_train, y_test


# ============================================================
# 7. BUILD LSTM SEQUENCES FROM LOG DATA
# ============================================================

def parse_log_to_sequences(log_lines, seq_len=30):
    """
    Convert raw log lines into numerical sequences for LSTM.
    Each log line is featurized by: length, digit count, uppercase count,
    special char count, keyword flags (error, fail, attack, root, etc.)
    """
    KEYWORDS = ["error", "fail", "attack", "root", "sudo",
                "invalid", "refused", "denied", "overflow", "exploit"]

    sequences = []
    for line in log_lines:
        line_lower = line.lower()
        features = [
            len(line),
            sum(c.isdigit() for c in line),
            sum(c.isupper() for c in line),
            sum(not c.isalnum() for c in line),
        ] + [int(kw in line_lower) for kw in KEYWORDS]
        sequences.append(features)  # 14 features per line

    # Pad or truncate into fixed-length windows
    X_seq = []
    for i in range(0, len(sequences) - seq_len, seq_len // 2):
        window = sequences[i: i + seq_len]
        if len(window) == seq_len:
            X_seq.append(window)

    return np.array(X_seq, dtype=np.float32)  # (n, seq_len, 14)


# ============================================================
# 8. MAIN PREPROCESSING RUNNER
# ============================================================

def run_preprocessing():
    print("=" * 60)
    print("  SOC AI/ML Pipeline — Data Preprocessing")
    print("=" * 60)

    results = {}

    # --- CIC-UNSW ---
    try:
        df_unsw = load_cic_unsw()
        df_unsw = clean_dataframe(df_unsw, "CIC-UNSW")
        df_unsw = engineer_features(df_unsw)
        X_train, X_test, y_train, y_test = scale_and_split(df_unsw, dataset_name="cic_unsw")

        np.save(os.path.join(DATA_PROCESSED, "X_train.npy"), X_train)
        np.save(os.path.join(DATA_PROCESSED, "X_test.npy"),  X_test)
        np.save(os.path.join(DATA_PROCESSED, "y_train.npy"), y_train)
        np.save(os.path.join(DATA_PROCESSED, "y_test.npy"),  y_test)

        results["cic_unsw"] = {"X_train": X_train, "X_test": X_test,
                                "y_train": y_train, "y_test": y_test}
        print("   ✅ CIC-UNSW saved to data/processed/")
    except Exception as e:
        print(f"   ⚠️  CIC-UNSW failed: {e}")

    # --- CIC-IDS-2018 ---
    try:
        df_ids = load_cic_ids_2018()
        if df_ids is not None:
            df_ids = clean_dataframe(df_ids, "CIC-IDS-2018")
            X_tr, X_te, y_tr, y_te = scale_and_split(df_ids, dataset_name="cic_ids2018")
            np.save(os.path.join(DATA_PROCESSED, "ids2018_X_train.npy"), X_tr)
            np.save(os.path.join(DATA_PROCESSED, "ids2018_X_test.npy"),  X_te)
            np.save(os.path.join(DATA_PROCESSED, "ids2018_y_train.npy"), y_tr)
            np.save(os.path.join(DATA_PROCESSED, "ids2018_y_test.npy"),  y_te)
            results["cic_ids2018"] = {"X_train": X_tr, "X_test": X_te,
                                       "y_train": y_tr, "y_test": y_te}
            print("   ✅ CIC-IDS-2018 saved to data/processed/")
    except Exception as e:
        print(f"   ⚠️  CIC-IDS-2018 failed: {e}")

    # --- CIC-IoT-2023 ---
    try:
        df_iot = load_cic_iot_2023()
        if df_iot is not None:
            df_iot = clean_dataframe(df_iot, "CIC-IoT-2023")
            X_tr, X_te, y_tr, y_te = scale_and_split(df_iot, dataset_name="cic_iot")
            np.save(os.path.join(DATA_PROCESSED, "iot_X_train.npy"), X_tr)
            np.save(os.path.join(DATA_PROCESSED, "iot_X_test.npy"),  X_te)
            np.save(os.path.join(DATA_PROCESSED, "iot_y_train.npy"), y_tr)
            np.save(os.path.join(DATA_PROCESSED, "iot_y_test.npy"),  y_te)
            results["cic_iot"] = {"X_train": X_tr, "X_test": X_te,
                                   "y_train": y_tr, "y_test": y_te}
            print("   ✅ CIC-IoT-2023 saved to data/processed/")
    except Exception as e:
        print(f"   ⚠️  CIC-IoT-2023 failed: {e}")

    # --- Log Data for LSTM ---
    try:
        logs = load_log_data()
        all_seqs = []
        for name, lines in logs.items():
            seqs = parse_log_to_sequences(lines, seq_len=LSTM_CONFIG["seq_len"])
            all_seqs.append(seqs)
            print(f"   {name.upper()} sequences: {seqs.shape}")

        if all_seqs:
            X_log = np.vstack(all_seqs)
            np.save(os.path.join(DATA_PROCESSED, "log_sequences.npy"), X_log)
            results["log_sequences"] = X_log
            print(f"   ✅ Log sequences saved: {X_log.shape}")
    except Exception as e:
        print(f"   ⚠️  Log data failed: {e}")

    print("\n" + "=" * 60)
    print("  Preprocessing Complete!")
    print("=" * 60)
    return results


if __name__ == "__main__":
    run_preprocessing()
