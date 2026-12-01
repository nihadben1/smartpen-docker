"""
feature_extractor.py
--------------------
Exact mirror of the feature extraction used during training.
Must NEVER be modified without retraining the model.

Features per axis (6 axes × 9 features = 54 total):
  mean, std, min, max, median, p25, p75, energy, range
"""

import numpy as np


SENSOR_AXES = ["ax", "ay", "az", "gx", "gy", "gz"]
FEATURES_PER_AXIS = 9   # must match training
TOTAL_FEATURES = len(SENSOR_AXES) * FEATURES_PER_AXIS  # 54


def extract_features_single(window: np.ndarray) -> np.ndarray:
    """
    Extract features from a single window.

    Parameters
    ----------
    window : np.ndarray, shape (window_size, 6)
        One sliding window of IMU data [ax, ay, az, gx, gy, gz].

    Returns
    -------
    np.ndarray, shape (54,)
        Feature vector ready for SVM inference.
    """
    if window.shape[1] != 6:
        raise ValueError(f"Expected 6 sensor columns, got {window.shape[1]}")

    features = []
    for i in range(window.shape[1]):
        signal = window[:, i]

        features.append(np.mean(signal))
        features.append(np.std(signal))
        features.append(np.min(signal))
        features.append(np.max(signal))
        features.append(np.median(signal))
        features.append(np.percentile(signal, 25))
        features.append(np.percentile(signal, 75))
        features.append(np.sum(signal ** 2))          # energy
        features.append(np.max(signal) - np.min(signal))  # range

    return np.array(features, dtype=np.float32)


def extract_features_batch(X_windows: np.ndarray) -> np.ndarray:
    """
    Batch version — same logic used in model.ipynb during training.

    Parameters
    ----------
    X_windows : np.ndarray, shape (N, window_size, 6)

    Returns
    -------
    np.ndarray, shape (N, 54)
    """
    return np.array([extract_features_single(w) for w in X_windows])