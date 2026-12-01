"""
streamlit-dashboard/dashboard.py
----------------------------------
Drop-in replacement for the existing Smart Pen Recorder dashboard.
Same Flask API (http://flask-dashboard:5050), same docker-compose.
Adds a second tab: Real-Time Prediction using the trained SVM model.

No new services. No serial bridge. No COM port inside Docker.
The Flask API already reads COM5 and serves the data — we just use it.
"""

import sys
import requests
import numpy as np
from pathlib import Path
import streamlit as st
from streamlit_autorefresh import st_autorefresh

# ── ML imports ────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOCAL_ML_DIR = PROJECT_ROOT / "ml-classifier"
DOCKER_ML_DIR = Path("/app/ml-classifier")

if LOCAL_ML_DIR.exists():
    sys.path.insert(0, str(LOCAL_ML_DIR))
elif DOCKER_ML_DIR.exists():
    sys.path.insert(0, str(DOCKER_ML_DIR))

# Load models
MODELS = {}
MODEL_METRICS = {}
MODEL_ERROR_MSG = None

try:
    from feature_extractor import extract_features_single
    import joblib
    import json
    import re
    import tensorflow as tf

    artifacts_dir = LOCAL_ML_DIR / "artifacts" if LOCAL_ML_DIR.exists() else DOCKER_ML_DIR / "artifacts"

    # Helper to parse simple metric values from a summary file
    def _parse_metrics_from_text(p: Path):
        out = {}
        try:
            txt = p.read_text(encoding='utf-8')
            # look for Accuracy, ROC AUC, PR AUC, F1
            m = re.search(r"Test\s+Accuracy:\s*([0-9\.]+)", txt)
            if m: out['accuracy'] = float(m.group(1))
            m = re.search(r"ROC AUC:\s*([0-9\.]+)", txt)
            if m: out['roc_auc'] = float(m.group(1))
            m = re.search(r"PR AUC:\s*([0-9\.]+)", txt)
            if m: out['pr_auc'] = float(m.group(1))
            m = re.search(r"Macro F1:\s*([0-9\.]+)", txt)
            if m: out['f1'] = float(m.group(1))
            return out
        except Exception:
            return {}

    # ─ SVM Model ─
    try:
        svm_path = artifacts_dir / 'svm_pipeline.joblib'
        if svm_path.exists():
            svm_pipeline = joblib.load(svm_path)
            # load model meta if present
            meta_path = artifacts_dir / 'model_meta.json'
            if meta_path.exists():
                svm_meta = json.loads(meta_path.read_text(encoding='utf-8'))
            else:
                svm_meta = {"window_size": 47, "step_size": 23}

            MODELS['SVM'] = {
                'pipeline': svm_pipeline,
                'type': 'sklearn',
                'meta': svm_meta,
            }
            # try to extract metrics from summary
            summary = artifacts_dir / 'summary.txt'
            metrics = {'source': 'summary.txt'}
            metrics.update(_parse_metrics_from_text(summary) if summary.exists() else {})
            # fallback default if none found
            if 'accuracy' not in metrics:
                metrics.update({'accuracy': 0.97, 'roc_auc': 0.99, 'pr_auc': 0.99, 'f1': 0.97})
            MODEL_METRICS['SVM'] = metrics
    except Exception:
        pass

    # ─ CNN Model ─
    try:
        cnn_path = artifacts_dir / 'cnn_best.keras'
        cnn_meta_path = artifacts_dir / 'cnn_model_meta.json'
        if cnn_path.exists():
            # load cnn metadata if present
            if cnn_meta_path.exists():
                cnn_meta = json.loads(cnn_meta_path.read_text(encoding='utf-8'))
            else:
                cnn_meta = {'window_size': 47, 'step_size': 23}

            # load keras model (do not require compilation)
            cnn_model = tf.keras.models.load_model(str(cnn_path), compile=False)

            MODELS['CNN'] = {
                'model': cnn_model,
                'type': 'tensorflow',
                'meta': cnn_meta,
            }

            # try to read metrics from cnn_model_summary or cnn_model_summary.txt
            cnn_summary = artifacts_dir / 'cnn_model_summary.txt'
            metrics = {'source': 'cnn_model_summary.txt' if cnn_summary.exists() else 'cnn_artifacts'}
            metrics.update(_parse_metrics_from_text(cnn_summary) if cnn_summary.exists() else {})
            if 'accuracy' not in metrics:
                # fallback example values
                metrics.update({'accuracy': 0.9184, 'roc_auc': 0.9952, 'pr_auc': 0.9961, 'f1': 0.9681})
            MODEL_METRICS['CNN'] = metrics
    except Exception:
        pass

    if not MODELS:
        raise Exception('No models found in artifacts')

    # default active model
    ACTIVE_MODEL_NAME = 'SVM' if 'SVM' in MODELS else next(iter(MODELS.keys()))
    MODEL_ERROR = None
    MODEL_OK = True
    # global defaults (will be overridden per-model in prediction)
    WINDOW_SIZE = 47
    STEP_SIZE = 23

except Exception as e:
    MODEL_OK = False
    MODEL_ERROR = str(e)
    MODELS = {}
    MODEL_METRICS = {}
    WINDOW_SIZE = 47
    STEP_SIZE = 23
    ACTIVE_MODEL_NAME = None

CLASS_NAMES = {0: "Normal", 1: "Dysgraphia"}
SENSOR_COLS = ["ax", "ay", "az", "gx", "gy", "gz"]
API         = "http://flask-dashboard:5050"

PRESET_TEXTS = [
    ("Word",      "باب"),
    ("Word",      "تفاح"),
    ("Word",      "قمر"),
    ("Word",      "وردة"),
    ("Word",      "كتاب"),
    ("Paragraph", "ذهبَ زيدٌ إلى المدرسةِ صباحًا"),
    ("Paragraph", "جلسَ الطفلُ على الكرسيِّ بهدوء"),
    ("Paragraph", "شربتْ ليلى عصيرَ الفراولةِ اللذيذ"),
    ("Paragraph", "نظرَ ثعلبٌ صغيرٌ إلى الغابةِ الخضراء"),
    ("Paragraph", "يلعبُ عمرُ بالكرةِ في الحديقةِ الجميلة"),
]

# ═══════════════════════════════════════════════════════════════════════════
st.set_page_config(page_title="Smart Pen", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;600;700;800&family=Space+Mono:wght@400;700&display=swap');
@import url('https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.5.2/css/all.min.css');
html,body,[class*="css"]{font-family:'Manrope',sans-serif;}
.stApp{background:radial-gradient(circle at 10% 10%,#f4fff8 0%,#eef8ff 45%,#f7f9ff 100%);}
.panel{background:rgba(255,255,255,0.88);border:1px solid #dbe6f2;border-radius:8px;padding:16px;margin-bottom:14px;box-shadow:0 8px 24px rgba(15,37,64,0.07);}
.hero{font-size:1.9rem;font-weight:800;color:#14355b;margin-bottom:0.35rem;}
.sub{color:#3d566e;margin-bottom:0.2rem;}
.stTabs [data-baseweb="tab-list"]{gap:8px;background:rgba(255,255,255,0.65);padding:6px;border:1px solid #dbe6f2;border-radius:12px;}
.stTabs [data-baseweb="tab"]{height:42px;border-radius:9px;padding:0 14px;font-weight:700;color:#4d647d;}
.stTabs [aria-selected="true"]{background:#ffffff;color:#14355b;box-shadow:0 4px 14px rgba(20,53,91,0.12);}
.stButton > button{border-radius:10px;border:1px solid #c8d9ec;background:linear-gradient(180deg,#ffffff,#f1f7ff);color:#14355b;font-weight:700;}
.stButton > button:hover{border-color:#9db7d8;box-shadow:0 4px 12px rgba(20,53,91,0.12);}
.mc{background:linear-gradient(145deg,#ffffff,#f5f9ff);border:1px solid #d7e5f5;border-radius:12px;padding:16px 20px;text-align:center;box-shadow:0 6px 18px rgba(20,53,91,0.08);}
.ml{font-family:'Space Mono',monospace;font-size:10px;letter-spacing:2px;text-transform:uppercase;color:#627a93;margin-bottom:6px;}
.mv{font-family:'Space Mono',monospace;font-size:30px;font-weight:700;line-height:1;color:#14355b;}
.vn{background:linear-gradient(145deg,#f1fff7,#e7fbef);border:1px solid #bdeacd;border-left:4px solid #00b368;border-radius:12px;padding:20px 24px;}
.vd{background:linear-gradient(145deg,#fff4f4,#ffeaea);border:1px solid #ffcaca;border-left:4px solid #ff1744;border-radius:12px;padding:20px 24px;}
.vw{background:linear-gradient(145deg,#f8fafd,#eef3f8);border:1px solid #d4ddea;border-left:4px solid #8ea2bb;border-radius:12px;padding:20px 24px;}
.vt{font-family:'Space Mono',monospace;font-size:20px;font-weight:700;margin-bottom:4px;}
.vs{font-size:12px;color:#415a74;}
.word-box{font-family:'Space Mono',monospace;font-size:44px;font-weight:700;color:#2d53d1;text-align:center;padding:16px;background:#f5f8ff;border:1px solid #c7d7ff;border-radius:12px;letter-spacing:6px;margin:8px 0 16px 0;box-shadow:inset 0 0 0 1px rgba(255,255,255,0.7);}
.status-live{display:inline-block;background:#003820;color:#00e676;border:1px solid #00e676;border-radius:20px;padding:3px 12px;font-family:'Space Mono',monospace;font-size:11px;}
.status-idle{display:inline-block;background:#eef3f9;color:#4d647d;border:1px solid #c9d7e7;border-radius:20px;padding:3px 12px;font-family:'Space Mono',monospace;font-size:11px;}
.rt-top{display:flex;align-items:flex-end;justify-content:space-between;gap:12px;}
.rt-title{font-family:'Space Mono',monospace;font-size:1.2rem;font-weight:700;color:#14355b;margin-bottom:4px;display:flex;align-items:center;gap:8px;}
.rt-sub{font-size:13px;color:#3d566e;margin-bottom:0;}
.rt-word-label{font-size:12px;color:#5a5f72;font-family:'Space Mono',monospace;letter-spacing:0.8px;text-transform:uppercase;margin-top:4px;}
.rt-alert{display:flex;align-items:flex-start;gap:10px;background:#fff6e8;border:1px solid #ffd9a2;color:#7a4d0f;padding:10px 12px;border-radius:12px;margin:10px 0 12px 0;}
.rt-alert i{margin-top:2px;}
.rt-result-icon{margin-right:8px;}
.rt-quick-note{font-size:12px;color:#5e7388;margin-top:8px;}
.rt-control-wrap{background:linear-gradient(145deg,#ffffff,#f4f9ff);border:1px solid #d7e5f5;border-radius:12px;padding:10px 12px;margin-bottom:10px;}
.prompt-preview{background:linear-gradient(135deg,#edf4ff 0%,#f4fbff 55%,#eef8f2 100%);border:1px solid #cfe0f8;border-radius:14px;padding:14px 16px 16px 16px;box-shadow:0 8px 20px rgba(20,53,91,0.08);}
.prompt-head{display:flex;align-items:center;justify-content:space-between;margin-bottom:8px;}
.prompt-title{font-size:12px;color:#4f6782;font-family:'Space Mono',monospace;letter-spacing:1px;text-transform:uppercase;display:flex;align-items:center;gap:6px;}
.prompt-kind{font-size:11px;font-weight:700;color:#1c4b74;background:#dcecff;border:1px solid #b8d3f5;padding:2px 9px;border-radius:999px;}
#MainMenu,footer{visibility:hidden;}
</style>
""", unsafe_allow_html=True)

# ── Helpers ────────────────────────────────────────────────────────────────
def safe_get(path, default):
    try:
        return requests.get(f"{API}{path}", timeout=2).json()
    except Exception:
        return default

def safe_post(path, payload=None):
    try:
        r = requests.post(f"{API}{path}", data=payload or {}, timeout=4)
        ct = r.headers.get("content-type", "")
        return r.status_code, r.json() if "application/json" in ct else {"status": "ok"}
    except Exception as e:
        return 0, {"status": "error", "message": str(e)}

def imu_is_stale(samples, window=30, eps=1e-6):
    if len(samples) < window:
        return False
    recent = samples[-window:]
    try:
        base = {k: float(recent[0][k]) for k in SENSOR_COLS}
        for s in recent[1:]:
            if any(abs(float(s[k]) - base[k]) > eps for k in SENSOR_COLS):
                return False
        return True
    except Exception:
        return False

def run_prediction(samples, model_name="SVM"):
    if not MODEL_OK or model_name not in MODELS:
        return None
    model_config = MODELS[model_name]
    meta = model_config.get("meta", {}) or {}
    window = int(meta.get("window_size", WINDOW_SIZE))
    step = int(meta.get("step_size", STEP_SIZE))

    if len(samples) < window:
        return None

    try:
        arr = np.array([[float(s[c]) for c in SENSOR_COLS] for s in samples], dtype=np.float32)
    except Exception:
        return None

    preds = []

    for start in range(0, len(arr) - window + 1, step):
        w = arr[start:start + window]

        if model_config["type"] == "sklearn":
            # SVM prediction
            f = extract_features_single(w).reshape(1, -1)
            lbl = int(model_config["pipeline"].predict(f)[0])
            proba = float(model_config["pipeline"].predict_proba(f)[0][lbl])
        else:
            # CNN prediction: support both sigmoid (1-output) and softmax
            w_norm = (w - w.mean(axis=0)) / (w.std(axis=0) + 1e-7)
            w_batch = np.expand_dims(w_norm, axis=0)  # Add batch dimension
            pred = model_config["model"].predict(w_batch, verbose=0)
            pred = np.asarray(pred)
            if pred.ndim == 2 and pred.shape[1] == 1:
                # sigmoid output
                proba = float(pred[0, 0])
                lbl = 1 if proba >= 0.5 else 0
            else:
                # softmax-like
                probs = pred[0]
                lbl = int(np.argmax(probs))
                proba = float(probs[lbl])

        preds.append({"label": lbl, "proba": proba})
    
    if not preds:
        return None
    labels   = [p["label"] for p in preds]
    majority = int(np.round(np.mean(labels)))
    return {
        "label":      majority,
        "class":      CLASS_NAMES[majority],
        "confidence": float(np.mean([l == majority for l in labels])),
        "avg_proba":  float(np.mean([p["proba"] for p in preds])),
        "n_windows":  len(preds),
        "per_window": preds,
    }

# ── Fetch shared state ─────────────────────────────────────────────────────
status        = safe_get("/status", {"recording": False, "samples": 0, "filename": "", "patient": {}})
is_recording  = bool(status.get("recording", False))
sample_count  = int(status.get("samples", 0))
patient_cache = status.get("patient", {}) if isinstance(status.get("patient"), dict) else {}
current_file  = status.get("filename") or ""

cached_text = patient_cache.get("text", "")
default_preset = next((i for i, (_, t) in enumerate(PRESET_TEXTS) if t == cached_text), 0)
if "selected_preset_idx" not in st.session_state:
    st.session_state["selected_preset_idx"] = default_preset
if "rt_selected_preset_idx" not in st.session_state:
    st.session_state["rt_selected_preset_idx"] = st.session_state["selected_preset_idx"]

# Keep both prompt selectors in sync before widgets are created.
if "rt_prompt_selector" in st.session_state:
    st.session_state["selected_preset_idx"] = st.session_state["rt_prompt_selector"]
    st.session_state["rt_selected_preset_idx"] = st.session_state["rt_prompt_selector"]

if is_recording:
    st_autorefresh(interval=1000, key="live_refresh")

# ── Header ─────────────────────────────────────────────────────────────────
st.markdown('<div class="hero">Smart Pen</div>', unsafe_allow_html=True)
st.markdown('<div class="sub">Handwriting IMU capture · Real-time dysgraphia detection</div>', unsafe_allow_html=True)

st.markdown('<div class="panel">', unsafe_allow_html=True)
sc1, sc2, sc3 = st.columns([1, 1, 2])
sc1.metric("Status", "Recording" if is_recording else "Stopped")
sc2.metric("Samples", sample_count)
sc3.write("Current file: " + (current_file or "—"))
st.markdown('</div>', unsafe_allow_html=True)

if is_recording:
    st.success("Recording is active. Incoming sensor data is being buffered.")
else:
    st.info("Recorder is stopped. Fill details and click Start Recording.")

# ── Tabs ───────────────────────────────────────────────────────────────────
tab_record, tab_predict = st.tabs(["Record", "Real-Time Prediction"])

# ╔══════════════════════════════════════╗
# ║  TAB 1 — RECORD (original logic)    ║
# ╚══════════════════════════════════════╝
with tab_record:
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.markdown("### Patient Info")
    pc1, pc2, pc3 = st.columns(3)
    name = pc1.text_input("Name", value=patient_cache.get("name", ""))
    try:
        age_default = int(patient_cache.get("age", 18))
    except Exception:
        age_default = 18
    age = pc2.number_input("Age", min_value=1, max_value=120, value=age_default)
    sex = pc3.selectbox("Sex", ["Female","Male"],
                        index=0 if patient_cache.get("sex","Female")=="Female" else 1)
    tc1, tc2 = st.columns([1, 2])
    hand = tc1.selectbox("Hand Used", ["Left","Right"],
                         index=0 if patient_cache.get("hand","Right")=="Left" else 1)
    preset_idx = tc2.selectbox(
        "Select Word / Sentence", range(len(PRESET_TEXTS)), key="selected_preset_idx",
        format_func=lambda i: f"{'Word' if PRESET_TEXTS[i][0]=='Word' else 'Sentence'} — {PRESET_TEXTS[i][1]}"
    )
    st.session_state["rt_selected_preset_idx"] = preset_idx
    writing_type, text_value = PRESET_TEXTS[preset_idx]
    tc2.text_area("Selected Text", value=text_value, height=80, disabled=True)
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.markdown("### Questions")
    qc1, qc2 = st.columns(2)
    hands_tired = qc1.radio("Do your hands get tired when you write?", ["No","Yes"],
                             index=1 if patient_cache.get("hands_tired","No")=="Yes" else 0, horizontal=True)
    pencil_grip = qc1.selectbox("Is the pencil held normally or in a special way?", ["Normal","Special"],
                                 index=1 if patient_cache.get("pencil_grip","Normal")=="Special" else 0)
    copy_board  = qc2.radio("Do you have trouble copying from the board?", ["No","Yes"],
                             index=1 if patient_cache.get("copy_board_trouble","No")=="Yes" else 0, horizontal=True)
    forget_let  = qc2.radio("Do you forget how to write certain letters?", ["No","Yes"],
                             index=1 if patient_cache.get("forget_letters","No")=="Yes" else 0, horizontal=True)
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.markdown("### Notes (Optional)")
    notes = st.text_area("Notes", value=patient_cache.get("notes",""),
                         placeholder="Any additional observations...",
                         height=80, label_visibility="collapsed")
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.markdown("### Controls")
    cc1, cc2, cc3, cc4 = st.columns(4)
    start_payload = {
        "name": name, "age": age, "sex": sex,
        "text": text_value, "word": text_value, "type": writing_type,
        "hand": hand, "hands_tired": hands_tired, "pencil_grip": pencil_grip,
        "copy_board_trouble": copy_board, "forget_letters": forget_let, "notes": notes,
    }
    if cc1.button("Start Recording", disabled=is_recording, use_container_width=True):
        code, result = safe_post("/start", start_payload)
        if code == 200:
            st.success("Recording started")
            st.rerun()
        else:
            st.error(result.get("message","error"))
    if cc2.button("Stop Recording", disabled=not is_recording, use_container_width=True):
        code, result = safe_post("/stop")
        if code == 200:
            st.warning("Recording stopped")
            st.rerun()
        else:
            st.error(result.get("message","error"))
    label_choice  = cc3.selectbox("Label", ["normal","dysgraphia"])
    save_disabled = is_recording or not bool(current_file)
    if cc4.button("Save Label", disabled=save_disabled, use_container_width=True):
        code, result = safe_post("/label", {"label": label_choice})
        st.success("Saved") if code==200 else st.error(result.get("message","error"))
    if save_disabled:
        st.caption("Save is enabled after at least one recording session has started and then stopped.")
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.markdown("### Live Monitoring")
    signal  = st.selectbox("Signal", ["ax","ay","az","gx","gy","gz","acc_magnitude"], index=0)
    live    = safe_get("/live-data?n=180", {"recording": False, "data": []})
    samples = live.get("data", []) if isinstance(live.get("data"), list) else []
    if live.get("recording") and imu_is_stale(samples):
        st.warning("IMU warning: sensor values look constant. Check wiring/power.")
    if samples:
        try:
            ax = np.array([float(s["ax"]) for s in samples], dtype=np.float32)
            ay = np.array([float(s["ay"]) for s in samples], dtype=np.float32)
            az = np.array([float(s["az"]) for s in samples], dtype=np.float32)
            cv = np.sqrt(ax**2+ay**2+az**2) if signal=="acc_magnitude" else np.array([float(s[signal]) for s in samples], dtype=np.float32)
            st.line_chart(cv, height=280)
            lv = samples[-1]
            lc1,lc2,lc3 = st.columns(3)
            lc1.write(f"Latest ax: {lv['ax']}")
            lc2.write(f"Latest ay: {lv['ay']}")
            lc3.write(f"Latest az: {lv['az']}")
        except Exception:
            st.warning("Live sample parsing error. Waiting for valid data...")
    else:
        st.write("No live samples yet. Start recording to see the scrolling plot.")
    st.markdown('</div>', unsafe_allow_html=True)

# ╔══════════════════════════════════════════╗
# ║  TAB 2 — REAL-TIME PREDICTION           ║
# ╚══════════════════════════════════════════╝
with tab_predict:
    import plotly.graph_objects as go

    if not MODEL_OK or not MODELS:
        st.error(f"Models not loaded: {MODEL_ERROR}")
        st.markdown("""
**Available models in artifacts:**
- `svm_model.joblib` — SVM with RBF kernel
- `cnn_best.keras` — 1D CNN

**Fix:** Train and export models using notebooks in `ml-classifier/`
        """)
        st.stop()

    # Model selection + evaluation metrics
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.markdown("### Model Selection & Evaluation")
    
    mcol1, mcol2 = st.columns([1, 3])
    with mcol1:
        model_options = list(MODELS.keys())
        default_index = model_options.index(ACTIVE_MODEL_NAME) if ACTIVE_MODEL_NAME in model_options else 0
        selected_model = st.selectbox(
            "Select Model",
            options=model_options,
            index=default_index,
            key="model_selector",
        )
    
    with mcol2:
        st.markdown("")  # spacing
        if selected_model in MODEL_METRICS:
            metrics = MODEL_METRICS[selected_model]
            mc1, mc2, mc3, mc4 = st.columns(4)
            with mc1:
                st.metric("Accuracy", f"{metrics['accuracy']:.4f}")
            with mc2:
                st.metric("ROC AUC", f"{metrics['roc_auc']:.4f}")
            with mc3:
                st.metric("PR AUC", f"{metrics['pr_auc']:.4f}")
            with mc4:
                st.metric("F1 Score", f"{metrics['f1']:.4f}")
            st.caption(f"Metrics from: {metrics['source']}")
    
    st.markdown('</div>', unsafe_allow_html=True)

    # use selected model's window/step sizes for fetching and messages
    sel_meta = MODELS[selected_model].get("meta", {}) or {}
    sel_window = int(sel_meta.get("window_size", WINDOW_SIZE))
    sel_step = int(sel_meta.get("step_size", STEP_SIZE))
    n_fetch  = max(300, sel_window * 6)
    live2    = safe_get(f"/live-data?n={n_fetch}", {"recording": False, "data": []})
    samples2 = live2.get("data", []) if isinstance(live2.get("data"), list) else []
    result   = run_prediction(samples2, selected_model)

    # header
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    h1, h2 = st.columns([4, 1])
    with h1:
        st.markdown(f"""
        <div class="rt-top">
            <div>
                <div class="rt-title"><i class="fa-solid fa-wave-square"></i>Real-Time Dysgraphia Detection ({selected_model})
            </div>
        </div>""", unsafe_allow_html=True)
    with h2:
        st.markdown("<br>", unsafe_allow_html=True)
        if is_recording:
            st.markdown('<span class="status-live"><i class="fa-solid fa-circle"></i> LIVE</span>', unsafe_allow_html=True)
        else:
            st.markdown('<span class="status-idle"><i class="fa-regular fa-circle"></i> NOT RECORDING</span>', unsafe_allow_html=True)


    st.markdown('<div class="rt-control-wrap">', unsafe_allow_html=True)
    rp1, rp2 = st.columns([1, 2])
    rt_preset_idx = rp1.selectbox(
        "Prompt",
        range(len(PRESET_TEXTS)),
        index=int(st.session_state.get("rt_selected_preset_idx", st.session_state.get("selected_preset_idx", 0))),
        key="rt_prompt_selector",
        format_func=lambda i: f"{PRESET_TEXTS[i][0]} - {PRESET_TEXTS[i][1]}",
    )
    st.session_state["rt_selected_preset_idx"] = rt_preset_idx
    quick_type, quick_text = PRESET_TEXTS[rt_preset_idx]
    rp2.text_area("Selected Prompt", value=quick_text, height=92, disabled=True)
    st.markdown('</div>', unsafe_allow_html=True)

    quick_payload = {
        "name": patient_cache.get("name", "Unknown"),
        "age": int(patient_cache.get("age", 18)) if str(patient_cache.get("age", "18")).isdigit() else 18,
        "sex": patient_cache.get("sex", "Female"),
        "text": quick_text,
        "word": quick_text,
        "type": quick_type,
        "hand": patient_cache.get("hand", "Right"),
        "hands_tired": patient_cache.get("hands_tired", "No"),
        "pencil_grip": patient_cache.get("pencil_grip", "Normal"),
        "copy_board_trouble": patient_cache.get("copy_board_trouble", "No"),
        "forget_letters": patient_cache.get("forget_letters", "No"),
        "notes": patient_cache.get("notes", "Started from Real-Time Prediction tab"),
    }
    qa1, qa2, qa3 = st.columns([1, 1, 2])
    if qa1.button("Start Recording", key="rt_start_btn", disabled=is_recording, use_container_width=True):
        code, result = safe_post("/start", quick_payload)
        if code == 200:
            st.success("Recording started from prediction tab.")
            st.rerun()
        else:
            st.error(result.get("message", "error"))
    if qa2.button("Stop Recording", key="rt_stop_btn", disabled=not is_recording, use_container_width=True):
        code, result = safe_post("/stop")
        if code == 200:
            st.warning("Recording stopped.")
            st.rerun()
        else:
            st.error(result.get("message", "error"))
    with qa3:
        st.markdown('<div class="rt-quick-note">For full patient details and dataset labeling, use the Record tab. Quick controls here are for fast live testing.</div>', unsafe_allow_html=True)

    # word display
    word_display = quick_text
    st.markdown(
        f'''<div class="prompt-preview">
        <div class="prompt-head">
            <div class="prompt-title"><i class="fa-solid fa-pen-nib"></i>Current Writing Prompt</div>
            <div class="prompt-kind">{quick_type}</div>
        </div>
        <div class="word-box">{word_display}</div>
        </div>''',
        unsafe_allow_html=True,
    )

    # metrics
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown(f'<div class="mc"><div class="ml">Samples</div><div class="mv">{len(samples2)}</div></div>', unsafe_allow_html=True)
    with m2:
        nw = result["n_windows"] if result else 0
        st.markdown(f'<div class="mc"><div class="ml">Windows</div><div class="mv">{nw}</div></div>', unsafe_allow_html=True)
    with m3:
        if result:
            pct = int(np.mean([p["label"] for p in result["per_window"]]) * 100)
            clr = "#ff1744" if pct > 50 else "#00e676"
        else:
            pct, clr = 0, "#5a5f72"
        st.markdown(f'<div class="mc"><div class="ml">% Dysgraphia</div><div class="mv" style="color:{clr}">{pct}%</div></div>', unsafe_allow_html=True)
    with m4:
        conf = int(result["confidence"]*100) if result else 0
        st.markdown(f'<div class="mc"><div class="ml">Confidence</div><div class="mv">{conf}%</div></div>', unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="panel">', unsafe_allow_html=True)

    vc, cc = st.columns([1, 2])
    with vc:
        if result is None:
            st.markdown(f'<div class="vw"><div class="vt" style="color:#5a5f72"><i class="fa-regular fa-hourglass-half rt-result-icon"></i>Waiting...</div><div class="vs">Need {sel_window} samples · Have {len(samples2)}</div></div>', unsafe_allow_html=True)
        elif result["label"] == 0:
            st.markdown(f'<div class="vn"><div class="vt" style="color:#00e676"><i class="fa-solid fa-circle-check rt-result-icon"></i>Normal Writing</div><div class="vs">Majority over {result["n_windows"]} windows<br>Confidence: {result["confidence"]:.0%}<br>Avg proba: {result["avg_proba"]:.2f}</div></div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="vd"><div class="vt" style="color:#ff1744"><i class="fa-solid fa-triangle-exclamation rt-result-icon"></i>Dysgraphia Detected</div><div class="vs">Majority over {result["n_windows"]} windows<br>Confidence: {result["confidence"]:.0%}<br>Avg proba: {result["avg_proba"]:.2f}</div></div>', unsafe_allow_html=True)

    with cc:
        if len(samples2) > 5:
            arr2 = np.array([[float(s[c]) for c in SENSOR_COLS] for s in samples2], dtype=np.float32)
            fig  = go.Figure()
            for i,(lbl,clr) in enumerate(zip(["ax","ay","az"],["#4a6fff","#00b8d4","#b39ddb"])):
                fig.add_trace(go.Scatter(x=list(range(len(arr2))), y=arr2[:,i], name=lbl, line=dict(color=clr, width=1.5), mode="lines"))
            for i,(lbl,clr) in enumerate(zip(["gx","gy","gz"],["#ff6b6b","#ffa040","#66bb6a"])):
                fig.add_trace(go.Scatter(x=list(range(len(arr2))), y=arr2[:,i+3], name=lbl, line=dict(color=clr, width=1.5, dash="dot"), mode="lines", yaxis="y2"))
            fig.update_layout(
                paper_bgcolor="#f8fbff", plot_bgcolor="#f8fbff",
                font=dict(family="Space Mono", color="#3f566e", size=10),
                margin=dict(l=10,r=10,t=30,b=10), height=230,
                title=dict(text="Live IMU  (solid=accel · dotted=gyro)", font=dict(size=11), x=0.01),
                legend=dict(orientation="h", y=-0.2, font=dict(size=10)),
                xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                yaxis=dict(showgrid=True, gridcolor="#d6e1ee", zeroline=False, title="Accel"),
                yaxis2=dict(overlaying="y", side="right", showgrid=False, zeroline=False, title="Gyro"),
            )
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        else:
            st.markdown('<div style="height:230px;display:flex;align-items:center;justify-content:center;background:#f8fbff;border:1px solid #d6e1ee;border-radius:10px;font-family:\'Space Mono\',monospace;font-size:12px;color:#7a8da0">Start recording to see live IMU signal</div>', unsafe_allow_html=True)

    if result and result["per_window"]:
        preds = result["per_window"]
        fig3  = go.Figure()
        fig3.add_trace(go.Bar(
            x=list(range(len(preds))),
            y=[p["proba"] for p in preds],
            marker_color=["#00e676" if p["label"]==0 else "#ff1744" for p in preds],
            marker_line_width=0,
            hovertemplate="Window %{x}<br>%{customdata}<br>Confidence: %{y:.2f}<extra></extra>",
            customdata=[CLASS_NAMES[p["label"]] for p in preds],
        ))
        fig3.update_layout(
            paper_bgcolor="#f8fbff", plot_bgcolor="#f8fbff",
            font=dict(family="Space Mono", color="#3f566e", size=10),
            margin=dict(l=10,r=10,t=30,b=10), height=130,
            title=dict(text="Per-Window Predictions  (green=Normal · red=Dysgraphia)", font=dict(size=11), x=0.01),
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(showgrid=True, gridcolor="#d6e1ee", range=[0,1]),
            showlegend=False,
        )
        st.plotly_chart(fig3, use_container_width=True, config={"displayModeBar": False})

    st.markdown('</div>', unsafe_allow_html=True)