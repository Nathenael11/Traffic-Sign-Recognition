import io
import os
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from main import app, detector
from onnx_detector import CLASS_NAMES, format_sign_label

client = TestClient(app)


def create_test_frame():
    img = Image.new("RGB", (640, 480), color=(128, 128, 128))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    buf.seek(0)
    return buf


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["author"] == "Nathenael Ermias"
    assert data["target_class_count"] == 67


def test_info_endpoint():
    response = client.get("/api/info")
    assert response.status_code == 200
    data = response.json()
    assert "map50" in data
    assert "fps" in data
    assert data["model_url"] == "/models/best.onnx"
    assert len(data["supported_classes"]) == 67
    assert data["traffic_light_classes"] == [
        "Traffic light (Red)",
        "Traffic light (Yellow)",
        "Traffic light (Green)",
        "Traffic light (Off)",
    ]


def test_upload_endpoints_removed():
    img_buf = create_test_frame()
    assert client.post("/api/predict", files={"file": ("t.jpg", img_buf, "image/jpeg")}).status_code in (404, 405)
    img_buf.seek(0)
    assert client.post("/api/predict/batch", files={"files": ("t.jpg", img_buf, "image/jpeg")}).status_code in (404, 405)


def test_predict_frame_light_json_only():
    img_buf = create_test_frame()
    response = client.post(
        "/api/predict/frame?confidence=0.2",
        files={"file": ("frame.jpg", img_buf, "image/jpeg")}
    )
    assert response.status_code == 200
    data = response.json()
    assert "detections" in data
    assert "traffic_light_count" in data
    assert "traffic_sign_count" in data
    assert "fps" in data
    assert data["annotated_image"] is None


def test_predict_frame_invalid_file_type():
    invalid_file = io.BytesIO(b"Not an image")
    response = client.post(
        "/api/predict/frame",
        files={"file": ("bad.txt", invalid_file, "text/plain")}
    )
    assert response.status_code == 400


def test_yolo26_nms_free_decoder_with_streetsignset_and_traffic_light():
    # Simulate YOLO26 (1, 300, 6) output: [x1, y1, x2, y2, conf, class_id]
    raw = np.zeros((1, 300, 6), dtype=np.float32)
    raw[0, 0] = [100.0, 120.0, 160.0, 200.0, 0.88, 63.0]  # Traffic light (Red)
    raw[0, 1] = [300.0, 180.0, 350.0, 230.0, 0.72, 8.0]   # forb_speed_over_50
    raw[0, 2] = [210.0, 110.0, 240.0, 150.0, 0.13, 65.0]  # Traffic light (Green) within soft light floor
    raw[0, 3] = [410.0, 110.0, 450.0, 150.0, 0.13, 8.0]   # Sign below 0.20 main threshold (filtered out)

    decoded = detector._decode_predictions(
        raw, orig_w=640, orig_h=480, ratio=1.0, dw=0.0, dh=80.0, conf_thresh=0.2, iou_thresh=0.45
    )
    assert len(decoded) == 3
    assert decoded[0][2] == 63
    assert CLASS_NAMES[decoded[0][2]] == "Traffic light (Red)"
    assert decoded[1][2] == 8
    assert CLASS_NAMES[decoded[1][2]] == "forb_speed_over_50"
    assert decoded[2][2] == 65
    assert CLASS_NAMES[decoded[2][2]] == "Traffic light (Green)"
    assert format_sign_label(CLASS_NAMES[8]) == "Speed Limit 50 km/h"


def test_telephoto_roi_crop_mapping():
    dummy_hd = np.zeros((720, 1280, 3), dtype=np.uint8)
    roi, sx, sy, eff_scale = detector._extract_roi_crop(dummy_hd, 2.0)
    assert roi.shape[:2] == (360, 640)
    assert (sx, sy, eff_scale) == (320, 180, 1.0)


def test_models_static_mount():
    model_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "best.onnx")
    if os.path.exists(model_path):
        response = client.head("/models/best.onnx")
        assert response.status_code == 200
        assert "max-age=" in response.headers.get("cache-control", "")


def test_root_no_cache_header():
    dist_index = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "frontend", "dist", "index.html")
    if os.path.exists(dist_index):
        res = client.get("/")
        assert res.status_code == 200
        assert "no-cache" in res.headers.get("cache-control", "")


def test_ort_wasm_assets_mime_types():
    dist_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "frontend", "dist", "ort-wasm")
    if os.path.exists(dist_dir):
        mjs_res = client.head("/ort-wasm/ort-wasm-simd-threaded.jsep.mjs")
        assert mjs_res.status_code == 200
        assert "javascript" in mjs_res.headers.get("content-type", "")
        wasm_res = client.head("/ort-wasm/ort-wasm-simd-threaded.jsep.wasm")
        assert wasm_res.status_code == 200
        assert "wasm" in wasm_res.headers.get("content-type", "")
