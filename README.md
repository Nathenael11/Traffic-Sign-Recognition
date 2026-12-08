# RoadVision Live — Real-Time Traffic Sign & Traffic Light Scanner (YOLO26N + ONNX)

Live Web Demo: **[traffic-sign-recognition-b6cv.onrender.com](https://traffic-sign-recognition-b6cv.onrender.com)**  
GitHub Repository: **[github.com/Nathenael11/Traffic-Sign-Recognition](https://github.com/Nathenael11/Traffic-Sign-Recognition)**

Developed by **Nathenael Ermias & Group** (Haramaya University, Dept. of Computer Science)

---

## Overview

A lightweight, mobile-ready live camera scanning web app that detects and classifies **63 international traffic sign classes** and **4 traffic light states** (`Red`, `Yellow`, `Green`, `Off`) in real time.

### Key Architecture
- **Fast End-to-End Model (`YOLO26N`)**: Uses **Ultralytics YOLO26 Nano (`yolo26n.pt`)** exported to **`9.93 MB` End-to-End NMS-Free ONNX `(1, 1000, 6)`** (**74.64% overall `mAP@0.5`**) for high-speed live inference.
- **Multi-Source Multi-Scale Dataset (`6,490` Training Images / `896` Val / `500` Test)**:
  - **Traffic Signs (`63` Classes)**: [`AlessandroFerrante/StreetSignSet`](https://huggingface.co/datasets/AlessandroFerrante/StreetSignSet) (`4,000` stratified training images covering international road signs).
  - **Traffic Lights (`4` States — Far & Close-Up)**: Combined [`dronefreak/LISA-Traffic-Lights`](https://huggingface.co/datasets/dronefreak/LISA-Traffic-Lights), [`yangxue/S2TLD`](https://huggingface.co/datasets/yangxue/S2TLD) (`1080×1920` vertical street housings), and [`mehmetkeremturkcan/traffic-lights-of-new-york`](https://huggingface.co/datasets/mehmetkeremturkcan/traffic-lights-of-new-york) with jittered zoomed close-up crops.
- **Zero-Lag Mobile Live Scanner**:
  - Hardware-composited `<video>` preview with lightweight transparent bounding-box overlay and non-stacking sequential worker scanning.
  - **On-Device Web Worker (`onnxruntime-web`)**: Automatic mobile-safe **SIMD WASM** on phones and benchmarked **WebGPU** (with `4.5s` watchdog fallback to WASM) on desktop, plus versioned Cache Storage support.
  - **Light Cloud API Fallback**: Downscaled JSON-only frame detection (`POST /api/predict/frame?include_image=false`).
  - **Traffic Light HUD & Voice Alerts**: Real-time `RED — STOP`, `YELLOW — CAUTION`, and `GREEN — GO` alerts with `Road 1x` / `Close-Up` / `Auto Scale` modes.

---

## Google Colab Training (`Traffic_Sign_Recognition_YOLO26.ipynb`)

Open [`Traffic_Sign_Recognition_YOLO26.ipynb`](./Traffic_Sign_Recognition_YOLO26.ipynb) in Google Colab (**T4 GPU**) and click **Runtime → Run all**:
1. Downloads `StreetSignSet`, `LISA Traffic Lights`, `S2TLD (1080x1920)`, and `TLoNY` directly from Hugging Face.
2. Merges `6,490` multi-scale training images across `67` classes.
3. Trains `yolo26n.pt` (`epochs=55`, `imgsz=640`, `fliplr=0.0`) and exports NMS-free `best.onnx` + `model_metrics.json`.

---

## Local Setup & Development

### 1. Backend API (FastAPI + ONNX Runtime)
```bash
cd backend
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

### 2. Frontend Live Scanner (React + Vite + ONNX Runtime Web)
```bash
cd frontend
npm install
npm run dev
```
