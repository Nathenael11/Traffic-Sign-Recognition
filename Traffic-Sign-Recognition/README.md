# Real-Time Traffic Sign & Traffic Light Live Scanner (YOLO26 + ONNX)

Live Web Demo: **[traffic-sign-recognition-b6cv.onrender.com](https://traffic-sign-recognition-b6cv.onrender.com)**  
GitHub Repository: **[github.com/Nathenael11/Traffic-Sign-Recognition](https://github.com/Nathenael11/Traffic-Sign-Recognition)**  

Developed by **Nathenael Ermias & Group** (Haramaya University, Dept. of Computer Science)  
📧 Email: [nathnaelermais@gamil.com](mailto:nathnaelermais@gamil.com)  
🔗 LinkedIn: [Nathenael Ermias](https://www.linkedin.com/in/nathenael-ermias-753746428)

---

## Overview

This project is a lightweight, real-time live camera scanning web app that detects and classifies **63 international traffic sign classes** and **4 traffic light states** (`Red`, `Yellow`, `Green`, `Off`) directly from live video streams.

### Key Architecture & Upgrades
- **Best Industry Model (`YOLO26`)**: Uses **Ultralytics YOLO26 (`yolo26s.pt`)** featuring **STAL (Small-Target-Aware Label Assignment)** and **native End-to-End NMS-Free inference** `(1, 300, 6)` for tiny roadside signs and traffic lights.
- **World-Class Combined Dataset (3,000 Real Training Images)**:
  - **Traffic Signs (`63` Classes)**: [`AlessandroFerrante/StreetSignSet`](https://huggingface.co/datasets/AlessandroFerrante/StreetSignSet) (7,300+ multi-country road sign images; 2,200 stratified train / 400 val / 160 test).
  - **Traffic Lights (`4` States)**: [`dronefreak/LISA-Traffic-Lights`](https://huggingface.co/datasets/dronefreak/LISA-Traffic-Lights) (43,000+ day & night driving frames) + [`mehmetkeremturkcan/traffic-lights-of-new-york`](https://huggingface.co/datasets/mehmetkeremturkcan/traffic-lights-of-new-york) (NYC street & pedestrian lights; ~950 train / ~180 val / 150 test).
- **Live-Only Lightweight Scanning**: File/batch uploading was removed in favor of a focused live camera scanner supporting:
  - **On-Device Browser Inference (`onnxruntime-web` WASM)**: Runs `best.onnx` directly inside the phone/laptop browser using a preallocated `640×640` tensor buffer with zero video upload bandwidth.
  - **Light Cloud API Fallback**: Downscaled `640px` JSON-only frame API (`POST /api/predict/frame?include_image=false`).
  - **Eco / Balanced / Max Scan Pacing** and mobile **Rear / Front Camera** switching.
- **Traffic Light Status HUD**: Real-time `RED — STOP`, `YELLOW — CAUTION`, and `GREEN — GO` signal banners and color-coded overlays.

---

## Google Colab Training (`Traffic_Sign_Recognition_YOLO26.ipynb`)

Open [`Traffic_Sign_Recognition_YOLO26.ipynb`](./Traffic_Sign_Recognition_YOLO26.ipynb) in Google Colab (**T4 GPU**) and click **Run all** — **no manual ZIP upload required**:
1. Downloads `StreetSignSet` (63 sign classes) and balanced `LISA Traffic Lights` + `TLoNY` (Red/Yellow/Green/Off) directly from Hugging Face.
2. Merges 3,000 real training images (`550` val, `310` test) across 67 classes.
3. Trains `yolo26s.pt` (`epochs=60`, `imgsz=640`, `fliplr=0.0`).
4. Exports simplified `best.onnx` and `model_metrics.json` for `models/`.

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
