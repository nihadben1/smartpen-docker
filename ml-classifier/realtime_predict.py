"""
realtime_predict.py
-------------------
Real-time dysgraphia detection from a live IMU stream.

Modes
-----
1. Simulation  (default)   : fake sensor data, no hardware needed
2. Serial / ESP32          : reads CSV lines from a serial port
3. TCP socket              : ESP32 sends data over Wi-Fi

Run
---
    # Simulation
    python realtime_predict.py

    # Real ESP32 via serial
    python realtime_predict.py --mode serial --port COM3 --baud 115200

    # Real ESP32 via Wi-Fi TCP
    python realtime_predict.py --mode tcp --host 192.168.1.100 --tcp-port 8888

Architecture
------------
    Sensor  →  SensorSource  →  RingBuffer (deque)
                                    ↓  (every step_size new samples)
                              FeatureExtractor
                                    ↓
                              SVM Pipeline (scaler + SVM)
                                    ↓
                              MajorityVoter  →  Console / callback
"""

import argparse
import time
import sys
import threading
from collections import deque
from pathlib import Path
import numpy as np

# ── Local imports ─────────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))
from feature_extractor import extract_features_single
from export_model import load_model


# ═════════════════════════════════════════════════════════════════════════
# 1.  RING BUFFER
# ═════════════════════════════════════════════════════════════════════════
class IMUBuffer:
    """
    Thread-safe sliding-window buffer.

    Accumulates raw IMU rows.  Every `step_size` new rows it fires a
    prediction by calling `on_window(window_array)`.
    """

    def __init__(self, window_size: int, step_size: int, on_window):
        self.window_size = window_size
        self.step_size   = step_size
        self.on_window   = on_window
        self._buf        = deque(maxlen=window_size)
        self._new_count  = 0          # samples since last prediction
        self._lock       = threading.Lock()

    def push(self, row: np.ndarray):
        """
        Add one IMU sample [ax, ay, az, gx, gy, gz].
        Fires on_window() when enough new data has arrived.
        """
        with self._lock:
            self._buf.append(row)
            self._new_count += 1

            if (len(self._buf) == self.window_size
                    and self._new_count >= self.step_size):
                window = np.array(self._buf)          # (window_size, 6)
                self._new_count = 0
                self.on_window(window)


# ═════════════════════════════════════════════════════════════════════════
# 2.  MAJORITY VOTER  (optional smoothing)
# ═════════════════════════════════════════════════════════════════════════
class MajorityVoter:
    """
    Smooths predictions over a short history.

    Returns the majority label from the last `window` predictions,
    together with a confidence score.
    """

    def __init__(self, history: int = 5):
        self._hist = deque(maxlen=history)

    def vote(self, label: int, proba: float) -> tuple[int, float]:
        self._hist.append(label)
        majority = int(np.round(np.mean(self._hist)))
        confidence = np.mean([p == majority for p in self._hist])
        return majority, confidence


# ═════════════════════════════════════════════════════════════════════════
# 3.  PREDICTOR
# ═════════════════════════════════════════════════════════════════════════
CLASS_NAMES = {0: "Normal ✅", 1: "Dysgraphia ⚠️"}

class DysgraphiaPredictor:
    """
    Wraps the trained SVM pipeline.
    Receives a window → extracts features → returns prediction.
    """

    def __init__(self, model_path=None):
        self.pipeline, self.meta = load_model()
        self.voter = MajorityVoter(history=5)
        print(f"✅ Model loaded │ window={self.meta['window_size']} "
              f"step={self.meta['step_size']} features={self.meta['n_features']}")

    def predict(self, window: np.ndarray) -> dict:
        features = extract_features_single(window).reshape(1, -1)
        label    = int(self.pipeline.predict(features)[0])
        proba    = float(self.pipeline.predict_proba(features)[0][label])

        smoothed_label, confidence = self.voter.vote(label, proba)

        return {
            "raw_label":    label,
            "raw_proba":    proba,
            "label":        smoothed_label,
            "confidence":   confidence,
            "class_name":   CLASS_NAMES[smoothed_label],
        }


# ═════════════════════════════════════════════════════════════════════════
# 4.  SENSOR SOURCES
# ═════════════════════════════════════════════════════════════════════════

def _parse_csv_line(line: str) -> np.ndarray | None:
    """Parse a comma-separated line → float[6] or None."""
    try:
        parts = line.strip().split(",")
        if len(parts) < 6:
            return None
        return np.array(parts[:6], dtype=np.float32)
    except ValueError:
        return None


class SimulationSource:
    """
    Generates fake IMU data for offline testing.
    Alternates between Normal and Dysgraphia patterns every 5 seconds.
    """

    def __init__(self, hz: int = 50):
        self.hz       = hz
        self.interval = 1.0 / hz
        self._t       = 0.0

    def stream(self, buffer: IMUBuffer, stop_event: threading.Event):
        print(f"🎲 Simulation mode  │  {self.hz} Hz")
        while not stop_event.is_set():
            t = self._t
            # Dysgraphia pattern: high-frequency jitter
            if int(t / 5) % 2 == 1:
                row = np.array([
                    np.sin(t * 3.0) + np.random.normal(0, 0.3),
                    np.cos(t * 4.0) + np.random.normal(0, 0.3),
                    np.sin(t * 2.5) + np.random.normal(0, 0.3),
                    np.random.normal(0, 2.0),
                    np.random.normal(0, 2.0),
                    np.random.normal(0, 2.0),
                ], dtype=np.float32)
            # Normal pattern: smooth movement
            else:
                row = np.array([
                    np.sin(t * 0.5) * 0.5 + np.random.normal(0, 0.05),
                    np.cos(t * 0.5) * 0.5 + np.random.normal(0, 0.05),
                    0.1 + np.random.normal(0, 0.02),
                    np.random.normal(0, 0.2),
                    np.random.normal(0, 0.2),
                    np.random.normal(0, 0.2),
                ], dtype=np.float32)

            buffer.push(row)
            self._t += self.interval
            time.sleep(self.interval)


class SerialSource:
    """
    Reads CSV lines from an ESP32/Arduino over USB-serial.

    Arduino must send one line per sample:
        ax,ay,az,gx,gy,gz\\n
    e.g.:  0.12,-0.34,9.81,1.23,-0.56,0.78
    """

    def __init__(self, port: str, baud: int = 115200):
        self.port = port
        self.baud = baud

    def stream(self, buffer: IMUBuffer, stop_event: threading.Event):
        import serial  # pip install pyserial
        print(f"🔌 Serial mode  │  {self.port}  @  {self.baud} baud")
        with serial.Serial(self.port, self.baud, timeout=1) as ser:
            while not stop_event.is_set():
                raw = ser.readline().decode("utf-8", errors="ignore")
                row = _parse_csv_line(raw)
                if row is not None:
                    buffer.push(row)


class TCPSource:
    """
    Reads CSV lines from an ESP32 over Wi-Fi (TCP client).

    ESP32 acts as a TCP server: it sends lines  ax,ay,az,gx,gy,gz\\n
    """

    def __init__(self, host: str, port: int = 8888):
        self.host = host
        self.port = port

    def stream(self, buffer: IMUBuffer, stop_event: threading.Event):
        import socket
        print(f"📡 TCP mode  │  {self.host}:{self.port}")
        with socket.create_connection((self.host, self.port), timeout=5) as sock:
            f = sock.makefile("r")
            for line in f:
                if stop_event.is_set():
                    break
                row = _parse_csv_line(line)
                if row is not None:
                    buffer.push(row)


# ═════════════════════════════════════════════════════════════════════════
# 5.  RESULT CALLBACK
# ═════════════════════════════════════════════════════════════════════════
_last_print_time = 0.0

def print_result(result: dict, min_interval: float = 0.5):
    """Throttled console output — prints at most once per `min_interval` seconds."""
    global _last_print_time
    now = time.time()
    if now - _last_print_time < min_interval:
        return
    _last_print_time = now
    print(
        f"[{time.strftime('%H:%M:%S')}]  "
        f"{result['class_name']}  │  "
        f"conf={result['confidence']:.0%}  │  "
        f"raw_proba={result['raw_proba']:.2f}"
    )


# ═════════════════════════════════════════════════════════════════════════
# 6.  ENTRY POINT
# ═════════════════════════════════════════════════════════════════════════
def run(args):
    predictor = DysgraphiaPredictor()

    meta = predictor.meta
    window_size = meta["window_size"]
    step_size   = meta["step_size"]

    def on_window(window: np.ndarray):
        result = predictor.predict(window)
        print_result(result)
        # 👉 Add your own callback here:
        #    send to Flask API, write to DB, trigger haptic feedback …

    buffer = IMUBuffer(window_size, step_size, on_window)
    stop   = threading.Event()

    # ── Choose source ────────────────────────────────────────────────
    if args.mode == "serial":
        source = SerialSource(args.port, args.baud)
    elif args.mode == "tcp":
        source = TCPSource(args.host, args.tcp_port)
    else:
        source = SimulationSource(hz=args.hz)

    print(f"\n{'─'*55}")
    print(f"  Smart Pen  │  Real-time Dysgraphia Detection")
    print(f"  Window={window_size}  Step={step_size}  Features=54")
    print(f"{'─'*55}\n")

    t = threading.Thread(target=source.stream, args=(buffer, stop), daemon=True)
    t.start()

    try:
        while True:
            time.sleep(0.1)
    except KeyboardInterrupt:
        print("\n🛑 Stopped.")
        stop.set()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Smart Pen – Real-time Inference")
    parser.add_argument("--mode",     default="simulation",
                        choices=["simulation", "serial", "tcp"])
    parser.add_argument("--port",     default="COM3",  help="Serial port (e.g. /dev/ttyUSB0)")
    parser.add_argument("--baud",     default=115200,  type=int)
    parser.add_argument("--host",     default="192.168.1.100", help="ESP32 IP for TCP mode")
    parser.add_argument("--tcp-port", default=8888,    type=int)
    parser.add_argument("--hz",       default=50,      type=int,
                        help="Simulated sample rate")
    args = parser.parse_args()
    run(args)