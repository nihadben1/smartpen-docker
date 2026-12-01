import json
import joblib
import numpy as np
from pathlib import Path

# ── Paste / import your trained grid object here ──────────────────────────
# In model.ipynb, after grid.fit(...), call:
#   from export_model import save_model
#   save_model(grid.best_estimator_, window_size=47, step_size=23)

ARTIFACTS_DIR = Path(__file__).parent / "artifacts"
ARTIFACTS_DIR.mkdir(exist_ok=True)

MODEL_PATH = ARTIFACTS_DIR / "svm_model.joblib"
META_PATH  = ARTIFACTS_DIR / "model_meta.json"


def save_model(pipeline, window_size: int, step_size: int):
    """
    Persist the trained sklearn Pipeline and metadata.

    Parameters
    ----------
    pipeline    : fitted sklearn Pipeline (scaler + SVM)
    window_size : int  — must match CONFIG used in training
    step_size   : int  — must match CONFIG used in training
    """
    joblib.dump(pipeline, MODEL_PATH)

    meta = {
        "window_size": window_size,
        "step_size": step_size,
        "n_features": 54,
        "classes": {0: "Normal", 1: "Dysgraphia"},
        "axes": ["ax", "ay", "az", "gx", "gy", "gz"],
    }
    META_PATH.write_text(json.dumps(meta, indent=2))

    print(f"✅ Model saved  → {MODEL_PATH}")
    print(f"✅ Meta saved   → {META_PATH}")


def load_model():
    """Load persisted model + metadata. Used by realtime_predict.py."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. "
            "Run export_model.save_model(...) after training first."
        )
    pipeline = joblib.load(MODEL_PATH)
    meta     = json.loads(META_PATH.read_text())
    return pipeline, meta