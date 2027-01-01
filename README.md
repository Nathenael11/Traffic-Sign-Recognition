# RoadVision Live — Real-Time Traffic Sign & Traffic Light Recognition (`YOLO26N` + ONNX)

> **Live Web App:** [traffic-sign-recognition-b6cv.onrender.com](https://traffic-sign-recognition-b6cv.onrender.com)  
> **GitHub Repository:** [github.com/Nathenael11/Traffic-Sign-Recognition](https://github.com/Nathenael11/Traffic-Sign-Recognition)  
> **Authors:** Abem Shewalem, Feneti Tefera, Kalkidan Getachew, Nathenael Ermias · *Haramaya University, Dept. of Computer Science*

---

## 1. Project Overview & Motivation

**RoadVision Live** is a real-time, mobile-friendly Progressive Web App (PWA) for **live camera detection of `63` international traffic signs and `4` traffic light states (`Red`, `Yellow`, `Green`, `Off`)** inside vehicles and parking environments.

### Upgrades Since the 50% Milestone
| Feature | 50% Milestone Prototype | Final Production System |
| :--- | :--- | :--- |
| **Training Dataset** | `600` GTSDB images (`43` signs) | **`6,490` real & multi-scale images** (`12,529` labeled boxes, **`67` classes**) |
| **Traffic Light Detection** | None (`0` classes) | **4 vehicular states** (`Red`, `Yellow`, `Green`, `Off`) from 3 real datasets |
| **Model & File Size** | Early `YOLOv8` / `YOLO26s` (`38.26 MB`) | **`YOLO26N`** End-to-End **NMS-Free ONNX** (**`9.93 MB`**, `[1, 1000, 6]`) |
| **Scanning Mode** | Static single/batch image uploads | **Live camera only** (mobile-first dock, voice alerts, HD zoom) |
| **Where AI Runs** | Heavy server upload per frame | **On-device browser Web Worker** (`SIMD WASM` / `WebGPU` + Cloud fallback) |
| **Outdoor Distance Support** | Blurry VGA `640×480` stream | **`1280×720` HD + continuous autofocus + `2×` Center ROI Zoom** |

---

## 2. Datasets Used (`6,490` Train / `896` Val / `500` Test Images)

Instead of relying on one small or regional dataset, [`Traffic_Sign_Recognition_YOLO26.ipynb`](./Traffic_Sign_Recognition_YOLO26.ipynb) automatically downloads and merges **four real-world public datasets** from Hugging Face into unified **`0–66` YOLO labels**:

| Source Dataset | Hugging Face Repository | Role & Splits | Key Preprocessing Rules |
| :--- | :--- | :--- | :--- |
| **StreetSignSet** *(63 Sign Classes)* | [`AlessandroFerrante/StreetSignSet`](https://huggingface.co/datasets/AlessandroFerrante/StreetSignSet) | **`4,000` train** / `500` val / `~160` test (`6,863` sign boxes) | Stratified sampling picks rare classes first (up to `45` per class) across **Priority (`3`)**, **Prohibitory (`25`)**, **Warning (`18`)**, **Mandatory (`11`)**, and **Information (`6`)** signs. |
| **LISA Traffic Lights** | [`dronefreak/LISA-Traffic-Lights`](https://huggingface.co/datasets/dronefreak/LISA-Traffic-Lights) | **`650` train** / `100` val / `100` test base frames (+ zoom crops) | US day/night intersections; subsampled (`idx % 4 == 0`) with Yellow balancing → **Red (`63`), Yellow (`64`), Green (`65`)**. |
| **S²TLD** *(1080×1920)* | [`yangxue/S2TLD`](https://huggingface.co/datasets/yangxue/S2TLD) | Chronological **`76%` train / `12%` val / `12%` test** (+ zoom crops) | HD urban **vertical 3-bulb street housings** + vehicle taillight hard negatives (from `1,222` `.jpg`/`.xml` scenes, time-split to prevent clip leakage). |
| **TLoNY** *(Traffic Lights of New York)* | [`mehmetkeremturkcan/traffic-lights-of-new-york`](https://huggingface.co/datasets/mehmetkeremturkcan/traffic-lights-of-new-york) | Fixed `data/images/` (`val.txt` / `85–15%` split + zoom crops) | High-resolution urban lights adding **`Traffic light (Off)` (`519` train boxes)** while **excluding pedestrian crosswalk icons (`5–7`)**. |

### Why Multi-Scale Zoomed Traffic Light Crops (`save_full_and_zoom_crop`)?
In raw dashcam frames (`1280×960` or `1920×1080`), distant traffic lights are tiny (`10–35 px`), causing models to miss close-up webcam or parking tests. During dataset preparation, every scene whose traffic light spans `< 30%` of the frame automatically receives an additional **randomly jittered close/medium zoom crop**, teaching `YOLO26N` to detect traffic lights at both highway distance and close range.

---

## 3. Model & Training Pipeline (`Traffic_Sign_Recognition_YOLO26.ipynb`)

The training notebook runs cleanly end-to-end on a free **Google Colab T4 GPU**:

1. **Step 1 — Setup:** Installs `ultralytics`, `onnx`, `onnxruntime`, `onnxslim`, and `huggingface_hub`; verifies T4 CUDA GPU.
2. **Step 2 — Sign Download:** Pulls `StreetSignSet` (`63` classes, IDs `0–62`).
3. **Step 3 — Multi-Source Traffic Lights:** Downloads & converts `LISA`, `S2TLD`, and `TLoNY` (`63: Red`, `64: Yellow`, `65: Green`, `66: Off`), generates zoomed crops, and asserts all 4 light states have `> 0` training boxes.
4. **Step 4 — Stratified `67`-Class Merge:** Builds `/content/world_traffic_yolo/dataset.yaml` totaling **`6,490` train (`12,529` boxes: `6,863` signs + `5,666` lights)**, **`896` val**, and **`500` test** images.
5. **Step 5 — `YOLO26N` Training:** Trains `yolo26n.pt` (`epochs=55`, `patience=15`, `imgsz=640`, `batch=16`, `cache=False`, **`fliplr=0.0`** so left/right turn arrows never flip labels).
6. **Step 6 — Test Evaluation:** Evaluates on `500` unseen test images across all classes.
7. **Step 7 — End-to-End ONNX Export:** Exports `best.onnx` with **`end2end=True`** (`9.93 MB`, output `[1, 1000, 6]` with built-in NMS) and writes [`models/model_metrics.json`](./models/model_metrics.json).
8. **Step 8 — Model Download:** Downloads `best.onnx` and `model_metrics.json` for deployment.

### Why `YOLO26 Nano` (`yolo26n.pt`)?
- **STAL (Small-Target-Aware Label Assignment) & DFL-Free Head:** Better recall on small roadside signs and poles.
- **Built-In NMS-Free Output (`[1, 1000, 6]`):** Outputs final `[x1, y1, x2, y2, confidence, class_id]` boxes directly without slow JavaScript `8,400`-anchor NMS sorting.
- **Nearly 4× Smaller & Higher mAP:** Reduced weight size from `38.26 MB` (`YOLO26S`) to **`9.93 MB`** (`YOLO26N`) while lifting overall `mAP@0.5` from `73.08%` → **`74.64%`**.

---

## 4. System Architecture (How the Live Web App Works)

```mermaid
flowchart LR
    Cam["Phone / Laptop Camera (720p HD + Autofocus)"] --> Loop["Sequential Non-Stacking Loop (Outdoor Auto / 2x Zoom)"]
    Loop --> Worker["Background Web Worker (onnxWorker.ts)"]
    Worker --> Exec{"Execution Backend"}
    Exec -- "Mobile Phone" --> Wasm["SIMD WASM (No GPU Hang)"]
    Exec -- "Desktop GPU" --> WebGpu["WebGPU Benchmarked + 4.5s Watchdog"]
    Wasm --> Onnx["best.onnx (9.93 MB, [1, 1000, 6]) + SHA-256 Cache"]
    WebGpu --> Onnx
    Onnx --> Hud["Hardware Video + Overlay Boxes + Signal HUD + Voice TTS"]
    Loop -. "Optional Fallback" .-> Cloud["FastAPI POST /api/predict/frame (Render Docker)"]
    Cloud -.-> Hud
```

### Engineering Solutions for Smooth Car & Mobile Performance
- **Zero-Lag Camera Preview:** Native `<video>` renders at hardware frame rate (`0%` JS video copying) while a grid-aligned transparent `<canvas>` redraws bounding boxes only on new detections.
- **Non-Stacking Sequential Scan Loop:** Processes strictly `1` frame at a time with breathing pauses (`55 ms` WASM / `18 ms` WebGPU) so mobile buttons, sliders, and touch UI stay fluid.
- **Off-Thread Worker & Cache Versioning:** `onnxBrowserDetector.ts` transfers raw `1.6 MB` RGBA buffers off-thread, uses a precomputed lookup table (`INV255_LUT`) into a reused `Float32Array`, and auto-updates `best.onnx` in Cache Storage via SHA-256 `model_version` from `/api/info`.
- **Mobile-Safe Execution & `4.5 s` Watchdog:** Mobile devices default cleanly to **`SIMD WASM`** (avoiding mobile GPU `TopK` stalls); desktops run a `2`-frame WebGPU warmup benchmark (`<= 115 ms`), and a `4.5 s` timeout watchdog auto-recovers to WASM if any GPU frame stalls.
- **Outdoor Distance & Sensitivity Controls:** Captures **`1280×720` HD** with continuous autofocus; **`Outdoor Auto`** alternates **`Wide 1x`** and **`2× Zoom`** (`1:1` 640px center ROI crop) cleanly, while **`2× Zoom`** provides a dashed aiming reticle for distant poles (`15–30 m`). Default confidence is **`15%`** with an automatic **`10%`** sensitivity floor for traffic light classes (`63–66`).

---

## 5. Evaluation & Benchmark Results

### Held-Out Test Set (`500` Images — [`models/model_metrics.json`](./models/model_metrics.json))
| Metric | Value | Notes |
| :--- | :--- | :--- |
| **Overall `mAP@0.5`** | **`74.64%`** | Across evaluated test classes |
| **Overall `mAP@0.5:0.95`** | **`64.58%`** | Strict multi-threshold IoU overlap |
| **Precision / Recall** | **`74.02%` / `65.14%`** | Balanced false-positive vs detection coverage |
| **Traffic Light `mAP@0.5`** | **Red `66.3%` · Yellow `57.6%` · Green `53.1%`** | Train boxes: Red `2,108`, Yellow `777`, Green `2,262`, Off `519` |
| **Top Sign Classes (`1.00 mAP@0.5`)** | `Stop`, `Priority Road`, `No Stopping`, `Speed Limit 70`, `Crosswalk Warning`, `Left Curve`, `Go Straight` | Priority average `94.2%`, Prohibitory `76.8%`, Mandatory `76.0%` |

> *Note on `0.0%` entries in per-class test metrics:* Only `46 / 63` `StreetSignSet` classes appear in the fixed `160`-image test split, and `LISA` test labels do not include `Off`. Those classes still have dedicated training examples (`519` for `Traffic light (Off)`).

### Outdoor Distance & Backlight Comparison (`best.onnx` Verification)
| Roadside Test Condition | Wide `640×360` VGA | `720p HD` + `2×` Center ROI Zoom |
| :--- | :--- | :--- |
| Real Street Signs (`forb_no_entry-315..318`) | `[]` (`0` detections) | **`0.33 – 0.98`** (`No Entry` / `No Parking`) |
| Dark Backlit Outdoor Frame (`0.45×` brightness) | `[]` (`0` detections) | **`0.39 – 0.98`** confidence |

---

## 6. Project Structure & API Endpoints

```text
├── backend/
│   ├── main.py              # FastAPI server, Cache-Control, /health, /api/info, /api/predict/frame
│   ├── onnx_detector.py     # End-to-end [1,1000,6] decoder, 2x ROI crop, soft traffic-light floor
│   ├── requirements.txt     # Backend Python dependencies
│   └── test_main.py         # Automated pytest suite (10 passing tests)
├── frontend/
│   ├── src/App.jsx          # 720p HD live scanner UI, Outdoor Auto / 2x Zoom, Voice TTS
│   ├── src/utils/
│   │   ├── onnxBrowserDetector.ts  # Off-thread RGBA capture, ROI math, 4.5s watchdog
│   │   └── onnxWorker.ts           # Web Worker ONNX session (WASM / WebGPU + Cache API)
│   └── vite.config.ts       # Static JSEP WASM/MJS copy configuration
├── models/
│   ├── best.onnx            # Exported YOLO26N end-to-end ONNX model (9.93 MB)
│   └── model_metrics.json   # Dataset & 67-class evaluation metrics
├── Traffic_Sign_Recognition_YOLO26.ipynb  # End-to-end Google Colab training notebook
├── Dockerfile               # Multi-stage Node 20 + Python 3.11 production container
└── render.yaml              # Render web service configuration
```

### API Routes (`backend/main.py`)
- **`GET /health`**: Service health status, active ONNX output shape, `nms_free` flag, and loaded class count.
- **`GET /api/info`**: Model metrics, SHA-256 `model_version`, `model_url` (`/models/best.onnx`), and all `67` class names.
- **`POST /api/predict/frame`**: Accepts a camera frame (`file`), `confidence` (`0.15`), `include_image` (`false`), and `view_scale` (`1.0–3.0`) for cloud fallback inference.

---

## 7. Quick Guide for Live Car & Parking Demo

1. Open [traffic-sign-recognition-b6cv.onrender.com](https://traffic-sign-recognition-b6cv.onrender.com) and wait for the top badge to read **`WASM Fast`** (phone) or **`WebGPU Fast`** (desktop).
2. Tap **Start Live Scan** (uses the **Rear** camera at `720p` HD and `15%` confidence threshold).
3. Choose the matching view mode from the bottom pill:
   - **`Outdoor Auto` *(Default)*:** Automatically balances wide road scanning and `2×` center zoom.
   - **`2× Zoom`:** Locks the telephoto dashed target box for physical signs and lights `15–30 m` down a road.
   - **`Wide 1x` / `Close-Up`:** Best for close street views or close-up screen tests.
4. Toggle **`Voice ON`** for spoken real-time driver warnings.

---

## 8. Local Setup & Verification Tests

### Backend API & Pytest (`10 / 10` passing)
```bash
cd backend
pip install -r requirements.txt
pytest test_main.py -v
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

### Frontend Build & Linter (`tsc -b`, `vite build`, `oxlint` `0` errors)
```bash
cd frontend
npm install
npm run build
npm run lint
npm run dev
```
