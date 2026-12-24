# ATG_ObjectTracking

A modular, Render-deployable AI Vision & Multi-Object Tracking platform modeled after **Sightline / `odt`**. It combines **Ultralytics YOLO11 / YOLOv8** (detect, segment, classify), pure-Python/NumPy/SciPy **ByteTrack & BoT-SORT**, **OpenCV**, a **FastAPI + dark obsidian single-page AI Vision Web Workspace**, an optional preserved **Streamlit** studio (`app.py`), and **SQLAlchemy 2.0** (PostgreSQL-ready with automatic SQLite fallback).

No paid APIs, external databases, or GPU are required.

---

## Architecture

```
Task_04/
├── render.yaml                            # Render Blueprint (rootDir: ATG_ObjectTracking)
├── .github/workflows/render-keepalive.yml # Scheduled /health monitor (*/12 * * * *)
├── .gitignore
└── ATG_ObjectTracking/
    ├── render.yaml                        # Synced Blueprint copy
    ├── .env.example
    ├── requirements.txt                   # Local dev (includes streamlit, pytest, httpx)
    ├── requirements-prod.txt              # Lean Render prod (CPU PyTorch, headless OpenCV)
    ├── setup.sql                          # Optional PostgreSQL DDL
    ├── run.py                             # Local launcher -> http://127.0.0.1:8500
    ├── server.py                          # FastAPI REST/WebSocket API + web workspace
    ├── health.py                          # Non-blocking GET /health helper
    ├── backend_config.py                  # Central env & thread-cap config
    ├── db.py                              # SQLAlchemy 2.0 ORM + SQLite fallback
    ├── app.py                             # Optional local Streamlit UI
    ├── engine/
    │   ├── models.py                      # YOLO11/YOLOv8 catalog, lazy cache, benchmark
    │   ├── tracker.py                     # Pure NumPy/SciPy ByteTrack & BoT-SORT
    │   ├── analytics.py                   # Lines, zones, dwell, speed, density, heatmaps
    │   ├── pipeline.py                    # VisionPipeline, synthetic demo, SessionManager
    │   └── exports.py                     # CSV, JSON, and Markdown exporters
    ├── web/index.html                     # Dark obsidian AI Vision Web Workspace
    ├── tests/test_platform.py             # pytest suite
    └── test_core.py                       # Standalone offline core verification
```

### Key Design Choices
- **Zero `lap` / `cython_bbox` / `filterpy` build failures:** ByteTrack (2-stage high/low-confidence Kalman filter + SciPy Hungarian matching) and BoT-SORT (ByteTrack + HSV appearance histogram Re-ID & Lucas-Kanade global motion compensation) are implemented purely with Python, NumPy, SciPy, and OpenCV.
- **512 MB Render free-tier ready:** CPU threads capped (`OMP_NUM_THREADS=1`, `torch.set_num_threads(1)`), default `imgsz=416`, lazy model loading on first inference, frame-by-frame video streaming (no full decoded video buffering in RAM), and instant non-blocking `GET /health`.
- **PostgreSQL or SQLite seamlessly:** `db.py` auto-normalizes `postgres://` and `postgresql://` to `postgresql+psycopg://` and falls back to `sqlite:///<DATA_DIR>/sightline.db` when `VISION_ALLOW_SQLITE_FALLBACK=1`.
- **Measured vs calibrated speed:** Every report clearly separates directly measured centroid pixel speed (`px/s`) from calibrated `km/h` estimates computed using `pixels_per_meter`.

---

## Local Setup & Quickstart

```bash
cd ATG_ObjectTracking
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

### 1. Run the Primary FastAPI + Dark Web Workspace
```bash
python run.py
# or:
python -m uvicorn server:app --host 127.0.0.1 --port 8500
```
Open `http://127.0.0.1:8500`.

### 2. Run the Optional Local Streamlit UI
```bash
streamlit run app.py
```

### 3. Run Verification & Tests
```bash
python test_core.py
python -m pytest tests/test_platform.py -v --tb=short
```

---

## API Endpoints

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/health` | Instant non-blocking health check (`{"status": "ok", "service": "atg-object-tracking", "model_loaded": bool}`) |
| `GET` | `/` | Dark obsidian AI Vision Web Workspace (`web/index.html`) |
| `GET` | `/api/config` | Active configuration, DB backend info, model presets & zones |
| `GET` | `/api/hardware` | Hardware profile & recommended CPU tuning |
| `GET` | `/api/models` | YOLO11 / YOLOv8 detect, segment & classify catalog |
| `POST` | `/api/models/benchmark` | On-demand CPU inference benchmark |
| `POST` | `/api/track/frame` | Single frame tracking (JSON base64 or multipart upload) |
| `WS` | `/ws/track` | Real-time webcam tracking stream (falls back to HTTP in UI) |
| `POST` | `/api/track/video` | Upload MP4/AVI/MOV or launch built-in synthetic demo scene |
| `POST` | `/api/sessions/{id}/control` | `pause`, `resume`, `stop`, or `reset` |
| `GET` | `/api/sessions` | List saved sessions |
| `GET` | `/api/sessions/{id}` | Session details, analytics summary & recent events |
| `DELETE` | `/api/sessions/{id}` | Delete session and generated artifacts |
| `GET` | `/api/sessions/{id}/video` | Download/stream annotated MP4 |
| `GET` | `/api/sessions/{id}/heatmap` | Spatial heatmap PNG (`?format=json` for normalized matrix) |
| `GET` | `/api/sessions/{id}/export?format=csv\|json\|md` | Export analytics report |
| `GET/POST` | `/api/zones` | List or create/update zone & virtual-line presets |
| `DELETE` | `/api/zones/{id}` | Delete a zone preset |
| `GET` | `/api/events` | Recent alerts & appearance/disappearance/crossing events |

---

## Render Blueprint Deployment

1. Push the repository (`Task_04/`) to GitHub.
2. In Render, choose **New -> Blueprint** and select this repository.
3. Render automatically reads `render.yaml` at the repo root (`rootDir: ATG_ObjectTracking`, single free web service `objecttracking-api`, **no** managed `databases:` block so it never hits Render's 1-free-database limit).
4. `VISION_ALLOW_SQLITE_FALLBACK=1` enables zero-config persistence inside `data/sightline.db`. To attach an external PostgreSQL database later, simply set `DATABASE_URL` in Render's Environment tab (both `postgres://` and `postgresql://` URLs are auto-normalized to `postgresql+psycopg://`).

---

## GitHub Actions Keep-Alive Setup

To keep the Render free-tier web service responsive, `.github/workflows/render-keepalive.yml` pings `/health` every 12 minutes (`*/12 * * * *`) with bounded retries, exponential backoff, a concurrency guard, and a GitHub Step Summary table.

Add these repository variables under **Settings -> Secrets and variables -> Actions -> Variables**:
- `RENDER_BACKEND_URL` — e.g. `https://objecttracking-api.onrender.com`
- `RENDER_HEALTH_PATH` — optional, defaults to `/health`
