import os
import pandas as pd
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Set paths
DATASET_DIR = Path(__file__).resolve().parent.parent / 'dataset'
DYSGRAPHIA_DIR = DATASET_DIR / 'dysgraphia'
NORMAL_DIR = DATASET_DIR / 'normal'

print("=" * 60)
print("TESTING REFACTORED CNN DATA PIPELINE")
print("=" * 60)

def load_sequences(dysgraphia_dir, normal_dir, min_length=10):
    sequences = []
    labels = []
    required_cols = ['ax', 'ay', 'az', 'gx', 'gy', 'gz']
    
    for file in dysgraphia_dir.glob('*.csv'):
        try:
            df = pd.read_csv(file)
            if all(col in df.columns for col in required_cols) and len(df) >= min_length:
                seq = df[required_cols].values.astype(np.float32)
                sequences.append(seq)
                labels.append(1)
        except Exception as e:
            print(f"Error: {file.name}")
    
    for file in normal_dir.glob('*.csv'):
        try:
            df = pd.read_csv(file)
            if all(col in df.columns for col in required_cols) and len(df) >= min_length:
                seq = df[required_cols].values.astype(np.float32)
                sequences.append(seq)
                labels.append(0)
        except Exception as e:
            print(f"Error: {file.name}")
    
    return sequences, np.array(labels)

# Load data
print("\n1. Loading sequences...")
sequences, y = load_sequences(DYSGRAPHIA_DIR, NORMAL_DIR)
print(f"   ✓ Loaded {len(sequences)} files")
print(f"   ✓ Class distribution: Normal={np.sum(y==0)}, Dysgraphia={np.sum(y==1)}")

# Resample function
print("\n2. Resampling to fixed length (256 timesteps)...")
TARGET_LEN = 256

def resample_recording(seq, target_len):
    seq = np.asarray(seq, dtype=np.float32)
    if len(seq) < 2:
        return np.empty((0, seq.shape[1]), dtype=np.float32)
    t = np.linspace(0, 1, len(seq), dtype=np.float32)
    t_new = np.linspace(0, 1, target_len, dtype=np.float32)
    channels = []
    for i in range(seq.shape[1]):
        channels.append(np.interp(t_new, t, seq[:, i]))
    return np.stack(channels, axis=1).astype(np.float32)

X_resampled = []
for seq in sequences:
    resampled = resample_recording(seq, TARGET_LEN)
    if resampled.shape[0] == TARGET_LEN:
        X_resampled.append(resampled)

X_resampled = np.array(X_resampled, dtype=np.float32)
print(f"   ✓ Resampled array shape: {X_resampled.shape}")
print(f"   ✓ Each file now has: {TARGET_LEN} timesteps × 6 axes")

# Split data
print("\n3. File-level stratified split...")
from sklearn.model_selection import train_test_split

TEST_SIZE = 0.2
VAL_SIZE_FROM_TRAIN = 0.2

X_trainval, X_test, y_trainval, y_test = train_test_split(
    X_resampled, y, test_size=TEST_SIZE, random_state=42, stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_trainval, y_trainval, test_size=VAL_SIZE_FROM_TRAIN, random_state=42, stratify=y_trainval
)

print(f"   ✓ Train: {len(X_train)} files ({np.sum(y_train==0)} normal, {np.sum(y_train==1)} dysgraphia)")
print(f"   ✓ Val:   {len(X_val)} files ({np.sum(y_val==0)} normal, {np.sum(y_val==1)} dysgraphia)")
print(f"   ✓ Test:  {len(X_test)} files ({np.sum(y_test==0)} normal, {np.sum(y_test==1)} dysgraphia)")

# Minority-only augmentation
print("\n4. Minority-class augmentation...")
X_aug = list(X_train)
y_aug = list(y_train)

minority_mask = y_train == 1
X_minority = X_train[minority_mask]

if len(X_minority) > 0:
    for x_min in X_minority:
        jitter_seq = x_min + np.random.normal(0, 0.02, size=x_min.shape).astype(np.float32)
        X_aug.append(jitter_seq)
        y_aug.append(1)
        scale_seq = x_min * np.random.uniform(0.9, 1.1, size=(1, x_min.shape[1])).astype(np.float32)
        X_aug.append(scale_seq)
        y_aug.append(1)

X_aug = np.array(X_aug, dtype=np.float32)
y_aug = np.array(y_aug, dtype=np.int32)
print(f"   ✓ After augmentation: {len(X_aug)} files ({np.sum(y_aug==0)} normal, {np.sum(y_aug==1)} dysgraphia)")

print("\n" + "=" * 60)
print("✓ DATA PIPELINE TEST PASSED!")
print("=" * 60)
print("\nNext step: Run notebook with 'jupyter nbconvert --execute cnn_model.ipynb'")
