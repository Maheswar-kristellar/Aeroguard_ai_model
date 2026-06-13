# ============================================================
# SOC AI/ML — Dataset Distribution & Remainder Counter
# ============================================================
import os
import numpy as np

# Define processing path relative to current folder location
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PROCESSED = os.path.join(CURRENT_DIR, "data", "processed") # Update to match your config paths

print("\n" + "="*65)
print("  SOC DATASET SAMPLE COUNT AUDIT")
print("="*65)

# Group setups based on your code structure
dataset_prefixes = {
    "CIC-UNSW": "",
    "CIC-IDS-2018": "ids2018_",
    "CIC-IoT-2023": "iot_"
}

grand_total_samples = 0
grand_total_training = 0
grand_total_testing = 0

for friendly_name, prefix in dataset_prefixes.items():
    print(f"\n📊 Evaluating Dataset: {friendly_name}")
    print("─" * 45)
    
    x_train_file = os.path.join(DATA_PROCESSED, f"{prefix}X_train.npy")
    x_test_file  = os.path.join(DATA_PROCESSED, f"{prefix}X_test.npy")
    
    if os.path.exists(x_train_file) and os.path.exists(x_test_file):
        # Load safely using memory map arrays to prevent system slowdowns
        X_train = np.load(x_train_file, mmap_mode='r')
        X_test  = np.load(x_test_file, mmap_mode='r')
        
        train_count = len(X_train)
        test_count  = len(X_test)
        dataset_total = train_count + test_count
        
        grand_total_training += train_count
        grand_total_testing += test_count
        grand_total_samples += dataset_total
        
        print(f"  ├── Used for Training:    {train_count:,} records")
        print(f"  ├── Left for Testing:     {test_count:,} records")
        print(f"  └── Dataset Total Pool:   {dataset_total:,} records")
    else:
        print(f"  ❌ Missing Processed Arrays (Check if data preprocessing pipeline ran successfully)")

print("\n" + "="*65)
print("  GLOBAL NETWORK DATA METRICS SUMMARY")
print("="*65)
print(f" Total Network Records Across All Targets:  {grand_total_samples:,}")
print(f" Total Allocated to Model Training Tasks:  {grand_total_training:,}")
print(f" Total Remaining for Validation Tests:     {grand_total_testing:,}")
print("="*65 + "\n")