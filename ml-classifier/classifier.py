"""
classifier.py
-------------
Re-usable training script (mirrors model.ipynb logic).
Run this to train + save the model in one shot.

Usage:
    python classifier.py
"""

import json
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold, GridSearchCV, train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import joblib

from feature_extractor import extract_features_batch

warnings.filterwarnings("ignore")
np.random.seed(42)

# ── Config ─────────────────────────────────────────────────────────────
DATASET_PATH = Path("../dataset")
ARTIFACTS    = Path("artifacts")
ARTIFACTS.mkdir(exist_ok=True)

CONFIG = {
    "window_size": 47,
    "step_size":   23,
    "cv_folds":    5,
    "param_grid": {
        "svm__C":      [0.1, 1, 10, 100],
        "svm__kernel": ["rbf", "linear"],
        "svm__gamma":  ["scale", "auto"],
    },
    "random_state": 42,
}

REQUIRED = ["ax", "ay", "az", "gx", "gy", "gz"]


# ── Data loading ────────────────────────────────────────────────────────
def load_sequences():
    X_list, y_list = [], []
    for label, folder in [(1, "dysgraphia"), (0, "normal")]:
        for f in (DATASET_PATH / folder).glob("*.csv"):
            try:
                df = pd.read_csv(f)
                df.columns = df.columns.str.strip().str.lower()
                if not all(c in df.columns for c in REQUIRED):
                    continue
                df = df[REQUIRED].apply(pd.to_numeric, errors="coerce").dropna()
                if len(df) < 20:
                    continue
                X_list.append(df.values.astype(float))
                y_list.append(label)
            except Exception as e:
                print(f"⚠️  {f.name}: {e}")
    return X_list, np.array(y_list)


def create_windows(X_list, y, ws, ss):
    X_win, y_win = [], []
    for seq, label in zip(X_list, y):
        for start in range(0, len(seq) - ws + 1, ss):
            X_win.append(seq[start:start + ws])
            y_win.append(label)
    return np.array(X_win), np.array(y_win)


# ── Train ───────────────────────────────────────────────────────────────
def train():
    print("📂 Loading sequences…")
    X_list, y = load_sequences()
    print(f"   {len(X_list)} sequences  |  classes: {dict(zip(*np.unique(y, return_counts=True)))}")

    ws, ss = CONFIG["window_size"], CONFIG["step_size"]
    X_win, y_win = create_windows(X_list, y, ws, ss)
    print(f"🪟  Windows: {len(X_win)}  shape: {X_win.shape}")

    X_feat = extract_features_batch(X_win)
    print(f"🔢 Features: {X_feat.shape}")

    X_tr, X_te, y_tr, y_te = train_test_split(
        X_feat, y_win, test_size=0.2,
        random_state=CONFIG["random_state"], stratify=y_win
    )

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("svm",    SVC(probability=True)),
    ])

    grid = GridSearchCV(
        pipeline, CONFIG["param_grid"],
        cv=StratifiedKFold(n_splits=CONFIG["cv_folds"], shuffle=True,
                           random_state=CONFIG["random_state"]),
        scoring="f1", n_jobs=-1, verbose=1,
    )

    print("⚙️  GridSearchCV fitting…")
    grid.fit(X_tr, y_tr)
    print(f"   Best params : {grid.best_params_}")
    print(f"   Best CV F1  : {grid.best_score_:.4f}")

    best = grid.best_estimator_
    y_pred = best.predict(X_te)
    print("\n" + classification_report(y_te, y_pred))
    print(confusion_matrix(y_te, y_pred))

    # ── Save ──────────────────────────────────────────────────────────
    joblib.dump(best, ARTIFACTS / "svm_model.joblib")
    meta = {
        "window_size": ws,
        "step_size":   ss,
        "n_features":  54,
        "classes":     {0: "Normal", 1: "Dysgraphia"},
        "axes":        REQUIRED,
        "best_params": grid.best_params_,
        "best_cv_f1":  grid.best_score_,
    }
    (ARTIFACTS / "model_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"\n✅ Model  → {ARTIFACTS}/svm_model.joblib")
    print(f"✅ Meta   → {ARTIFACTS}/model_meta.json")


if __name__ == "__main__":
    train()