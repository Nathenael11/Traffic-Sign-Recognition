# RoadVision Live — Real-Time Traffic Sign & Traffic Light Recognition (`YOLO26N` + ONNX)

> **Live Demo:** [traffic-sign-recognition-b6cv.onrender.com](https://traffic-sign-recognition-b6cv.onrender.com)  
> **GitHub:** [github.com/Nathenael11/Traffic-Sign-Recognition](https://github.com/Nathenael11/Traffic-Sign-Recognition)  
> **Authors:** Abem Shewalem, Feneti Tefera, Kalkidan Getachew, Nathenael Ermias · *Haramaya University, Dept. of Computer Science*

---

## 1. Project Overview

**RoadVision Live** is a real-time, mobile-friendly web application that detects and classifies **`63` traffic signs** and **`4` traffic light states** (`Red`, `Yellow`, `Green`, `Off`) directly from a live phone or laptop camera.

### Key Highlights
- **Model:** Ultralytics **YOLO26 Nano** (`yolo26n.pt`) exported to a **`9.93 MB` end-to-end NMS-free ONNX** model (`best.onnx`, output shape `[1, 1000, 6]`).
- **Dataset Size:** **`6,490` training images** (`12,529` labeled objects), **`896` validation**, and **`500` test** images across **`67` total classes**.
- **Live Camera Experience:** Runs directly in the browser using the cached ONNX model (with FastAPI cloud fallback), voice alerts, rear/front camera toggle, and `2× Zoom` for distant road signs.

---

## 2. Datasets Used (`67` Classes Total)

Instead of a single small dataset, [`Traffic_Sign_Recognition_YOLO26.ipynb`](./Traffic_Sign_Recognition_YOLO26.ipynb) combines **four real-world datasets** from Hugging Face:

| Source Dataset | Hugging Face Repository | Role in Project | What It Covers |
| :--- | :--- | :--- | :--- |
| **StreetSignSet** | [`AlessandroFerrante/StreetSignSet`](https://huggingface.co/datasets/AlessandroFerrante/StreetSignSet) | Traffic Signs (**Classes `0–62`**) | `4,000` train / `500` val / `~160` test images across **Priority, Speed Limit, Prohibitory, Warning, Mandatory, and Information** signs. |
| **LISA Traffic Lights** | [`dronefreak/LISA-Traffic-Lights`](https://huggingface.co/datasets/dronefreak/LISA-Traffic-Lights) | Traffic Lights (**Classes `63–65`**) | Balanced day and night intersection driving frames (`650` train / `100` val / `100` test base scenes + zoomed crops) for **Red, Yellow, and Green**. |
| **S²TLD (`1080×1920`)** | [`yangxue/S2TLD`](https://huggingface.co/datasets/yangxue/S2TLD) | Vertical Street Lights (**Classes `63–66`**) | High-resolution urban scenes featuring vertical 3-bulb street traffic lights and vehicle taillight negatives. |
| **TLoNY** *(Traffic Lights of New York)* | [`mehmetkeremturkcan/traffic-lights-of-new-york`](https://huggingface.co/datasets/mehmetkeremturkcan/traffic-lights-of-new-york) | City Traffic Lights (**Classes `63–66`**) | High-resolution urban traffic light photos adding **`Traffic light (Off)`** (`519` training boxes) and crisp close/medium views. |

> During dataset preparation (`Step 3` of the notebook), zoomed crops are automatically created around small traffic lights so the model learns to detect lights both far down the street and close up.

---

## 3. System Architecture

```mermaid
flowchart LR
    Cam["Phone / Laptop Camera"] --> App["RoadVision Live Web App"]
    App --> Engine{"Inference Engine"}
    Engine -- "Default" --> Browser["Browser ONNX Runtime (best.onnx, 9.93 MB)"]
    Engine -- "Fallback" --> Api["FastAPI Cloud API (/api/predict/frame)"]
    Browser --> Out["Live Bounding Boxes, Signal Banner & Voice Alerts"]
    Api --> Out
```

### How It Works
1. **Live Camera Capture:** Opens the rear (or front) camera directly in the browser with `Outdoor Auto`, `2× Zoom` (for distant signs), `Wide 1x`, and `Close-Up` view options.
2. **Fast Inference (`best.onnx`):** Runs `YOLO26N` locally inside the browser once cached (or sends single frames to the FastAPI backend if Cloud mode is selected).
3. **Instant Driver Feedback:** Draws color-coded bounding boxes, displays **`RED — STOP`**, **`YELLOW — CAUTION`**, or **`GREEN — GO`** banners at the top, and can speak detected signs aloud (**`Voice ON`**).

---

## 4. Training Pipeline ([`Traffic_Sign_Recognition_YOLO26.ipynb`](./Traffic_Sign_Recognition_YOLO26.ipynb))

Executed end-to-end on Google Colab (T4 GPU):
1. **Setup:** Installs `ultralytics`, `onnx`, `onnxruntime`, and `huggingface_hub`.
2. **Download Signs (`StreetSignSet`):** Loads all `63` sign classes (`0–62`).
3. **Download & Format Lights (`LISA` + `S²TLD` + `TLoNY`):** Unifies vehicular light labels (`63: Red`, `64: Yellow`, `65: Green`, `66: Off`) and adds multi-scale zoomed crops.
4. **Merge `67`-Class Dataset:** Combines `6,490` training images (`6,863` sign boxes + `5,666` light boxes), `896` validation images, and `500` test images into `dataset.yaml`.
5. **Train `YOLO26 Nano`:** Runs `yolo26n.pt` (`epochs=55`, `imgsz=640`, `fliplr=0.0` so left/right directional signs keep their true labels).
6. **Evaluate & Export:** Evaluates on the `500` unseen test images and exports **`best.onnx`** (`end2end=True`) and **`model_metrics.json`**.

---

## 5. Model Evaluation Results ([`models/model_metrics.json`](./models/model_metrics.json))

| Metric | Result (`500` Test Images) |
| :--- | :--- |
| **Model Architecture** | **`YOLO26N`** (`best.onnx`, `9.93 MB`, NMS-Free `[1, 1000, 6]`) |
| **Overall `mAP@0.5`** | **`74.64%`** |
| **Overall `mAP@0.5:0.95`** | **`64.58%`** |
| **Precision** | **`74.02%`** |
| **Recall** | **`65.14%`** |
| **Traffic Light `mAP@0.5`** | **Red `66.3%` · Yellow `57.6%` · Green `53.1%`** (`Off`: `519` train boxes) |

---

## 6. Project Structure

```text
├── backend/
│   ├── main.py                              # FastAPI routes (/health, /api/info, /api/predict/frame)
│   ├── onnx_detector.py                     # ONNX Runtime inference & 67-class decoder
│   ├── requirements.txt                     # Python backend dependencies
│   └── test_main.py                         # Automated pytest suite (10 passing tests)
├── frontend/
│   ├── src/App.jsx                          # Live mobile camera scanner UI & voice alerts
│   └── src/utils/                           # Browser ONNX worker & frame preprocessing
├── models/
│   ├── best.onnx                            # Trained YOLO26N end-to-end ONNX model (9.93 MB)
│   └── model_metrics.json                   # Training summary & per-class test metrics
├── Traffic_Sign_Recognition_YOLO26.ipynb    # Google Colab training & ONNX export notebook
├── Dockerfile                               # Multi-stage Docker build for production
└── render.yaml                              # Render web deployment config
```

---

## 7. Quick Start (Local Development)

### Backend (`FastAPI`)
```bash
cd backend
pip install -r requirements.txt
pytest test_main.py -v
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

### Frontend (`React + Vite + ONNX Runtime Web`)
```bash
cd frontend
npm install
npm run build
npm run dev
```
