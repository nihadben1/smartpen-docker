# SmartPen: Dysgraphia Detection (Dockerized)

An embedded system and machine-learning pipeline that captures handwriting movement with a sensor pen and helps detect **dysgraphia** in children.
The software stack runs as a **multi-container Docker Compose application**.

> Master's project, Abdelhamid Mehri Constantine 2 University. Built by **Nihad Bentaleb** and **Brahim Mahboub**.
> The dataset and trained models are private and not included in this repository.

## Architecture

```mermaid
flowchart LR
    subgraph Pen["Sensor pen"]
        ESP["ESP32 + MPU-6050<br/>6-axis IMU"]
    end

    ESP -- "Wi-Fi / TCP :9000" --> FLASK
    BRIDGE["serial-bridge<br/>(USB fallback, host)"] -- "TCP :9000" --> FLASK

    subgraph Docker["Docker Compose · smartpen-net (bridge network)"]
        FLASK["flask-dashboard<br/>data collection + REST API :5050"]
        UI["streamlit-dashboard<br/>web UI :8501"]
        ML["ml-classifier<br/>SVM training"]
        RT["realtime-predictor<br/>live inference"]
    end

    FLASK -- "writes CSV" --> VOL[("dataset volume")]
    VOL -- "read-only" --> ML
    ML -- "model artifacts" --> ART[("artifacts/")]
    ART -- "read-only mount" --> UI
    ART -- "read-only mount" --> RT
    UI -- "HTTP :5050" --> FLASK
```

| Service | Role | Port |
|---|---|---|
| `flask-dashboard` | Receives the pen's sensor stream over TCP, labels recordings and stores them as CSV; exposes a REST API | 9000 (TCP), 5050 (HTTP) |
| `streamlit-dashboard` | Web interface to record sessions and view predictions | 8501 |
| `ml-classifier` | Extracts features from sliding windows and trains an SVM (grid search, stratified k-fold) | n/a |
| `realtime-predictor` | Live inference: sliding-window buffer, then features, then SVM, then majority vote (simulation, serial or TCP input) | n/a |

### Docker setup in detail
- **Isolated network:** all services share a user-defined bridge network (`smartpen-net`) and reach each other by service name (for example `http://flask-dashboard:5050`).
- **Volumes:** the dataset lives in a bind-mounted named volume, written by `flask-dashboard` and mounted **read-only** in `ml-classifier`. Model artifacts are mounted **read-only** into the UI.
- **Health check and start order:** `flask-dashboard` has a health check, and the other services wait until it is healthy (`depends_on: condition: service_healthy`).
- **Restart policies:** long-running services use `unless-stopped`. The training job uses `no`, so it runs once and exits.
- **Compose profiles:** the real-time predictor is optional and only starts with `--profile realtime`, after a model has been trained.
- **Small, reproducible images:** `python:3.10-slim` base images, `--no-cache-dir` installs with retries, and `.dockerignore` files that keep notebooks and data out of the build context.
- **No secrets in the repo:** Wi-Fi credentials live in `firmware/smartpen/secrets.h`, which is git-ignored. A template is provided.

## Quick start

Requirements: Docker with Docker Compose v2. You also need the Arduino IDE to flash the pen.

```bash
git clone https://github.com/nihadben1/smartpen-docker.git
cd smartpen-docker

mkdir -p dataset/dysgraphia dataset/normal dataset/temp
docker compose up -d --build
docker compose ps
```

Then open **http://localhost:8501**.

```bash
docker compose logs -f flask-dashboard   # follow incoming sensor data
docker compose run --rm ml-classifier    # (re)train the model on your dataset
docker compose --profile realtime up -d  # start live inference (needs a trained model)
docker compose down                      # stop everything
```

### Flashing the pen
1. Copy `firmware/smartpen/secrets.example.h` to `firmware/smartpen/secrets.h`.
2. Fill in your Wi-Fi name, password and the IP address of the machine running Docker.
3. Open `firmware/smartpen/smartpen.ino` in the Arduino IDE and upload it to the ESP32.

USB fallback: run `python serial-bridge/bridge.py` on the host after setting `COM_PORT`.

## Machine learning
- **Features:** sliding windows over the six IMU channels (`ax, ay, az, gx, gy, gz`).
- **Models compared:** SVM (scikit-learn pipeline with scaling and grid search) and a 1D CNN (TensorFlow/Keras). The notebooks are in `ml-classifier/notebooks/`, with outputs cleared.

<p>
  <img src="docs/images/cnn_04_training_history.png" alt="CNN training history: loss, accuracy and AUC" width="90%"/>
</p>

## Project structure
```
.
├── docker-compose.yml
├── flask-dashboard/       # TCP ingest + REST API (Dockerfile, app.py)
├── streamlit-dashboard/   # web UI (Dockerfile, dashboard.py)
├── ml-classifier/         # training service + notebooks
├── serial-bridge/         # USB-to-TCP bridge (runs on the host)
├── firmware/smartpen/     # ESP32 sketch + secrets template
├── scripts/               # dataset utilities and pipeline test
└── dataset/               # empty here (private data)
```
