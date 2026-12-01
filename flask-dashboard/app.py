from flask import Flask, request
from datetime import datetime
import csv
import os
import socket
import threading
import time

app = Flask(__name__)


recording = False
filename = None
sample_count = 0
data_buffer = []
state_lock = threading.Lock()
tcp_ready = False  # Flag: TCP listener is bound and ready

HOST = "0.0.0.0"
PORT = 9000   # TCP port (ESP32)

INDEX_HEADERS = [
    "filename",
    "name",
    "age",
    "sex",
    "text",
    "type",
    "label",
    "hand",
    "hands_tired",
    "pencil_grip",
    "copy_board_trouble",
    "forget_letters",
    "recorded_at",
    "record_duration_sec",
    "notes",
    "samples"
]

patient_info = {
    "name": "",
    "age": "",
    "sex": "",
    "text": "",
    "type": "Word",
    "word": "",
    "hand": "Right",
    "hands_tired": "No",
    "pencil_grip": "Normal",
    "copy_board_trouble": "No",
    "forget_letters": "No",
    "label": "",
    "recorded_at": "",
    "record_start_time": None,
    "record_duration_sec": 0,
    "notes": ""
}

BASE = "dataset"
TEMP = os.path.join(BASE, "temp")
NORMAL = os.path.join(BASE, "normal")
DYS = os.path.join(BASE, "dysgraphia")

INDEX_FILE = os.path.join(BASE, "index.csv")

os.makedirs(TEMP, exist_ok=True)
os.makedirs(NORMAL, exist_ok=True)
os.makedirs(DYS, exist_ok=True)

def ensure_index_file():
    if not os.path.exists(INDEX_FILE):
        with open(INDEX_FILE, "w", newline="", encoding="utf-8") as idx:
            csv.writer(idx).writerow(INDEX_HEADERS)
        return

    with open(INDEX_FILE, "r", encoding="utf-8") as idx:
        first_line = idx.readline().strip()

    expected = ",".join(INDEX_HEADERS)
    if first_line == expected:
        return

    legacy_backup = INDEX_FILE.replace(".csv", "_legacy.csv")
    if not os.path.exists(legacy_backup):
        os.replace(INDEX_FILE, legacy_backup)
    with open(INDEX_FILE, "w", newline="", encoding="utf-8") as idx:
        csv.writer(idx).writerow(INDEX_HEADERS)


ensure_index_file()



def tcp_listener():
    global recording, sample_count, tcp_ready

    while True:
        try:
            server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            # On Windows, prefer exclusive bind so a second app instance cannot split ESP traffic.
            if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                server.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            else:
                server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            server.bind((HOST, PORT))
            server.listen(5)
            print(f"✅ TCP Server listening on {HOST}:{PORT}")
            tcp_ready = True  # Signal that TCP is ready before accepting requests
        except OSError as exc:
            print(f"⚠️ TCP bind/listen failed on {HOST}:{PORT}: {exc}")
            if getattr(exc, "winerror", None) == 10048:
                print("↪ Port 9000 is already in use. Another backend instance is likely running.")
                print("↪ Stop duplicate app.py processes and run only one instance.")
                return
            print("↪ Retrying TCP listener in 5 seconds...")
            time.sleep(5)
            continue

        try:
            while True:
                try:
                    conn, addr = server.accept()
                except OSError as exc:
                    print(f"⚠️ TCP accept failed: {exc}")
                    continue

                print(f"🔥 ESP32 connected: {addr}")
                buffer = ""

                try:
                    with conn:
                        while True:
                            try:
                                raw_data = conn.recv(1024)
                            except ConnectionResetError:
                                print("⚠️ ESP32 connection reset")
                                break
                            except OSError as exc:
                                print(f"⚠️ TCP recv failed: {exc}")
                                break

                            if not raw_data:
                                print("⚠️ ESP32 disconnected")
                                break

                            data = raw_data.decode("utf-8", errors="ignore")
                            buffer += data

                            while "\n" in buffer:
                                line, buffer = buffer.split("\n", 1)
                                line = line.strip()

                                if not line:
                                    continue

                                values = line.split(",")
                                if len(values) != 8:
                                    continue

                                sample = {
                                    "hand_raw": values[0],
                                    "t_ms": values[1],
                                    "ax": values[2],
                                    "ay": values[3],
                                    "az": values[4],
                                    "gx": values[5],
                                    "gy": values[6],
                                    "gz": values[7]
                                }

                                with state_lock:
                                    if recording:
                                        data_buffer.append(sample)
                                        sample_count += 1
                except OSError as exc:
                    print(f"⚠️ TCP client handling failed: {exc}")
        finally:
            try:
                server.close()
            except OSError:
                pass



@app.post("/start")
def start():
    global recording, filename, sample_count, patient_info, data_buffer

    text_value = request.form.get("text") or request.form.get("word") or ""

    now = datetime.now()
    patient_info["name"] = request.form.get("name", "")
    patient_info["age"] = request.form.get("age", "")
    patient_info["sex"] = request.form.get("sex", "")
    patient_info["text"] = text_value
    patient_info["word"] = text_value
    patient_info["type"] = request.form.get("type", "Word")
    patient_info["hand"] = request.form.get("hand", "Right")
    patient_info["hands_tired"] = request.form.get("hands_tired", "No")
    patient_info["pencil_grip"] = request.form.get("pencil_grip", "Normal")
    patient_info["copy_board_trouble"] = request.form.get("copy_board_trouble", "No")
    patient_info["forget_letters"] = request.form.get("forget_letters", "No")
    patient_info["notes"] = request.form.get("notes", "")
    patient_info["label"] = ""
    patient_info["recorded_at"] = now.strftime("%Y-%m-%d %H:%M:%S")
    patient_info["record_start_time"] = now
    patient_info["record_duration_sec"] = 0

    name = request.form.get("name", "test")

    ts = now.strftime("%Y%m%d_%H%M%S")
    filename = os.path.join(TEMP, f"{name}_{ts}.csv")

    with state_lock:
        data_buffer.clear()
        recording = True
        sample_count = 0

    print("🎬 Recording started")
    return {"status": "ok", "recording": True}



@app.post("/stop")
def stop():
    global recording, patient_info

    with state_lock:
        recording = False

    if patient_info["record_start_time"]:
        duration = (datetime.now() - patient_info["record_start_time"]).total_seconds()
        patient_info["record_duration_sec"] = int(duration)

    print("⏹ Recording stopped")
    return {"status": "stopped", "recording": False}



@app.post("/label")
def label():

    global filename, patient_info, data_buffer

    patient_info["label"] = request.form.get("label", "")

    if not filename:
        return {"status": "error", "message": "No recording to label"}, 400

    if patient_info["label"] not in {"normal", "dysgraphia"}:
        return {"status": "error", "message": "Invalid label"}, 400

    if patient_info["label"] == "normal":
        dest = os.path.join(NORMAL, os.path.basename(filename))
    else:
        dest = os.path.join(DYS, os.path.basename(filename))

    with state_lock:
        samples_snapshot = list(data_buffer)

    with open(dest, "w", newline="", encoding="utf-8") as out_csv:
        writer = csv.writer(out_csv)
        writer.writerow([
            "Name",
            "Age",
            "Sex",
            "Text",
            "Type",
            "Label",
            "Hand",
            "HandsTired",
            "PencilGrip",
            "CopyBoardTrouble",
            "ForgetLetters",
            "RecordedAt",
            "RecordDuration_sec",
            "Notes",
            "HandID_Raw",
            "t_ms",
            "ax",
            "ay",
            "az",
            "gx",
            "gy",
            "gz"
        ])

        for sample in samples_snapshot:
            writer.writerow([
                patient_info["name"],
                patient_info["age"],
                patient_info["sex"],
                patient_info["text"],
                patient_info["type"],
                patient_info["label"],
                patient_info["hand"],
                patient_info["hands_tired"],
                patient_info["pencil_grip"],
                patient_info["copy_board_trouble"],
                patient_info["forget_letters"],
                patient_info["recorded_at"],
                patient_info["record_duration_sec"],
                patient_info["notes"],
                sample["hand_raw"],
                sample["t_ms"],
                sample["ax"],
                sample["ay"],
                sample["az"],
                sample["gx"],
                sample["gy"],
                sample["gz"]
            ])

    with open(INDEX_FILE, "a", newline="", encoding="utf-8") as idx:
        writer = csv.writer(idx)
        writer.writerow([
            os.path.basename(dest),
            patient_info["name"],
            patient_info["age"],
            patient_info["sex"],
            patient_info["text"],
            patient_info["type"],
            patient_info["label"],
            patient_info["hand"],
            patient_info["hands_tired"],
            patient_info["pencil_grip"],
            patient_info["copy_board_trouble"],
            patient_info["forget_letters"],
            patient_info["recorded_at"],
            patient_info["record_duration_sec"],
            patient_info["notes"],
            len(samples_snapshot)
        ])

    print("📊 Added to index.csv")

    with state_lock:
        data_buffer.clear()
    filename = dest

    print("saved to", patient_info["label"])

    return {"status": "saved"}


@app.get("/status")
def status():
    with state_lock:
        current_recording = recording
        current_samples = sample_count

    return {
        "recording": current_recording,
        "samples": current_samples,
        "filename": os.path.basename(filename) if filename else "",
        "patient": patient_info
    }


@app.get("/live-data")
def live_data():
    try:
        n = int(request.args.get("n", 150))
    except ValueError:
        n = 150

    n = max(10, min(n, 500))

    with state_lock:
        recent = data_buffer[-n:]
        current_recording = recording

    return {
        "recording": current_recording,
        "count": len(recent),
        "data": recent
    }


if __name__ == "__main__":
    # Start TCP in background
    tcp_thread = threading.Thread(target=tcp_listener, daemon=True)
    tcp_thread.start()
    
    # Wait for TCP listener to be ready before starting Flask
    # (fixes issue where first /start request doesn't capture data)
    print("Waiting for TCP listener to be ready...")
    import sys
    while not tcp_ready:
        time.sleep(0.1)
    print("✅ TCP ready, starting Flask...")

    # Start Flask
    app.run(host="0.0.0.0", port=5050, debug=False)