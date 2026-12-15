import base64
import json
import os
import time
import cv2
import numpy as np
from PIL import Image

try:
    import onnxruntime as ort
except ImportError:
    ort = None

LEGACY_GTSDB_43_CLASSES = [
    'Speed limit (20km/h)', 'Speed limit (30km/h)', 'Speed limit (50km/h)', 'Speed limit (60km/h)',
    'Speed limit (70km/h)', 'Speed limit (80km/h)', 'End of speed limit (80km/h)', 'Speed limit (100km/h)',
    'Speed limit (120km/h)', 'No passing', 'No passing for heavy vehicles', 'Right-of-way at intersection',
    'Priority road', 'Yield', 'Stop', 'No vehicles', 'Heavy vehicles prohibited', 'No entry',
    'General caution', 'Dangerous curve left', 'Dangerous curve right', 'Double curve', 'Bumpy road',
    'Slippery road', 'Road narrows right', 'Road work', 'Traffic signals', 'Pedestrians',
    'Children crossing', 'Bicycles crossing', 'Beware of ice/snow', 'Wild animals crossing',
    'End of speed and passing limits', 'Turn right ahead', 'Turn left ahead', 'Ahead only',
    'Go straight or right', 'Go straight or left', 'Keep right', 'Keep left', 'Roundabout mandatory',
    'End of no passing', 'End of no passing for heavy vehicles'
]

STREET_SIGN_63_CLASSES = [
    'prio_give_way', 'prio_stop', 'prio_priority_road', 'forb_speed_over_5', 'forb_speed_over_10',
    'forb_speed_over_20', 'forb_speed_over_30', 'forb_speed_over_40', 'forb_speed_over_50',
    'forb_speed_over_60', 'forb_speed_over_70', 'forb_speed_over_80', 'forb_speed_over_90',
    'forb_speed_over_100', 'forb_speed_over_110', 'forb_speed_over_120', 'forb_speed_over_130',
    'forb_no_entry', 'forb_no_parking', 'forb_no_stopping', 'forb_overtake_car',
    'forb_overtake_trucks', 'forb_trucks', 'forb_turn_left', 'forb_turn_right',
    'forb_weight_over_3.5t', 'forb_weight_over_7.5t', 'forb_u_turn', 'info_bus_station',
    'info_crosswalk', 'info_highway', 'info_one_way', 'info_parking', 'info_taxi_parking',
    'warn_children', 'warn_construction', 'warn_crosswalk', 'warn_cyclists',
    'warn_left_curve', 'warn_right_curve', 'warn_domestic_animals', 'warn_other_dangers',
    'warn_poor_road_surface', 'warn_roundabout', 'warn_sharp_left_curve', 'warn_sharp_right_curve',
    'warn_slippery_road', 'warn_hump', 'warn_traffic_light', 'warn_tram',
    'warn_two_way_traffic', 'warn_wild_animals', 'mand_bike_lane', 'mand_go_left',
    'mand_go_left_right', 'mand_go_right', 'mand_go_straight', 'mand_go_straight_left',
    'mand_go_straight_right', 'mand_pass_left', 'mand_pass_left_right', 'mand_pass_right',
    'mand_roundabout'
]

TRAFFIC_LIGHT_CLASSES = [
    'Traffic light (Red)',
    'Traffic light (Yellow)',
    'Traffic light (Green)',
    'Traffic light (Off)',
]

CLASS_NAMES = STREET_SIGN_63_CLASSES + TRAFFIC_LIGHT_CLASSES
TRAFFIC_LIGHT_START_ID = len(STREET_SIGN_63_CLASSES)

SIGNAL_BGR_COLORS = {
    'red': (48, 48, 245),
    'yellow': (36, 191, 251),
    'green': (153, 211, 52),
    'off': (180, 180, 180),
}

np.random.seed(42)
CLASS_COLORS = np.random.randint(50, 255, size=(len(CLASS_NAMES), 3), dtype=np.uint8).tolist()


def format_sign_label(raw_name: str) -> str:
    """Turn StreetSignSet identifiers like 'forb_speed_over_50' into clean readable labels."""
    if raw_name.startswith('forb_speed_over_'):
        speed = raw_name.replace('forb_speed_over_', '')
        return f"Speed Limit {speed} km/h"
    special = {
        'prio_give_way': 'Yield / Give Way',
        'prio_stop': 'Stop',
        'prio_priority_road': 'Priority Road',
        'forb_no_entry': 'No Entry',
        'forb_no_parking': 'No Parking',
        'forb_no_stopping': 'No Stopping',
        'forb_overtake_car': 'No Passing (Cars)',
        'forb_overtake_trucks': 'No Passing (Trucks)',
        'forb_trucks': 'Trucks Prohibited',
        'forb_turn_left': 'No Left Turn',
        'forb_turn_right': 'No Right Turn',
        'forb_weight_over_3.5t': 'Max Weight 3.5t',
        'forb_weight_over_7.5t': 'Max Weight 7.5t',
        'forb_u_turn': 'No U-Turn',
    }
    if raw_name in special:
        return special[raw_name]
    for prefix in ('info_', 'warn_', 'mand_', 'prio_', 'forb_'):
        if raw_name.startswith(prefix):
            return raw_name[len(prefix):].replace('_', ' ').title()
    return raw_name


def classify_detection(cid: int, raw_name: str):
    """Return (category, signal_state, bgr_color) dynamically by class name or ID."""
    lower = raw_name.lower()
    if lower.startswith('traffic light'):
        if 'red' in lower:
            return ('traffic_light', 'red', SIGNAL_BGR_COLORS['red'])
        if 'yellow' in lower:
            return ('traffic_light', 'yellow', SIGNAL_BGR_COLORS['yellow'])
        if 'green' in lower:
            return ('traffic_light', 'green', SIGNAL_BGR_COLORS['green'])
        return ('traffic_light', 'off', SIGNAL_BGR_COLORS['off'])

    color = CLASS_COLORS[cid % len(CLASS_COLORS)]
    return ('traffic_sign', None, (int(color[0]), int(color[1]), int(color[2])))


class GTSDBDetector:
    """ONNX inference wrapper supporting both YOLO26 NMS-free (1, 300, 6) and legacy YOLO outputs."""

    def __init__(self, model_path: str, metrics_path: str = None):
        self.model_path = model_path
        self.metrics_path = metrics_path
        self.session = None
        self.input_name = None
        self.output_names = None
        self.output_shape = None
        self.nms_free = False
        self.img_size = 640
        self.active_classes = list(CLASS_NAMES)
        self._load_active_classes()
        self._load_model()

    def _load_active_classes(self):
        if self.metrics_path and os.path.exists(self.metrics_path):
            try:
                with open(self.metrics_path, 'r', encoding='utf-8') as f:
                    meta = json.load(f)
                classes = meta.get('classes')
                if isinstance(classes, list) and len(classes) > 0:
                    self.active_classes = classes
                    return
            except Exception as e:
                print(f"[WARN] Could not read metrics classes: {e}")

    def _load_model(self):
        if not os.path.exists(self.model_path):
            print(f"[WARN] Model path {self.model_path} does not exist.")
            return
        if ort is None:
            print("[WARN] ONNX Runtime is not installed.")
            return

        providers = ['CPUExecutionProvider']
        if 'CUDAExecutionProvider' in ort.get_available_providers():
            providers.insert(0, 'CUDAExecutionProvider')

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(self.model_path, opts, providers=providers)
        input_meta = self.session.get_inputs()[0]
        self.input_name = input_meta.name
        if len(input_meta.shape) == 4 and isinstance(input_meta.shape[2], int):
            self.img_size = int(input_meta.shape[2])

        outputs_meta = self.session.get_outputs()
        self.output_names = [o.name for o in outputs_meta]
        self.output_shape = outputs_meta[0].shape if outputs_meta else None
        self.nms_free = bool(self.output_shape and len(self.output_shape) == 3 and self.output_shape[-1] == 6)

        # Fallback class count sync if active_classes wasn't loaded from metrics
        if not self.nms_free and self.output_shape and len(self.output_shape) == 3:
            c_dim = min(d for d in self.output_shape[1:] if isinstance(d, int))
            if c_dim == 47 and len(self.active_classes) != 43:
                self.active_classes = list(LEGACY_GTSDB_43_CLASSES)

        print(f"[INFO] ONNX Session initialized from {self.model_path} (output={self.output_shape}, nms_free={self.nms_free}, classes={len(self.active_classes)})")

    def letterbox(self, img, new_shape=(640, 640), color=(114, 114, 114), view_scale: float = 1.0):
        shape = img.shape[:2]
        if isinstance(new_shape, int):
            new_shape = (new_shape, new_shape)

        clamped_scale = max(0.25, min(1.0, float(view_scale)))
        r = min(new_shape[0] / shape[0], new_shape[1] / shape[1]) * clamped_scale
        new_unpad = (max(1, int(round(shape[1] * r))), max(1, int(round(shape[0] * r))))
        dw, dh = (new_shape[1] - new_unpad[0]) / 2.0, (new_shape[0] - new_unpad[1]) / 2.0

        if shape[::-1] != new_unpad:
            img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)

        top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
        left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
        img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
        return img, r, (dw, dh)

    @staticmethod
    def _extract_roi_crop(img, view_scale: float):
        h, w = img.shape[:2]
        zoom = max(0.25, min(3.0, float(view_scale)))
        if zoom <= 1.0:
            return img, 0, 0, zoom
        cw = max(64, int(round(w / zoom)))
        ch = max(64, int(round(h / zoom)))
        sx = int(round((w - cw) / 2.0))
        sy = int(round((h - ch) / 2.0))
        return img[sy:sy + ch, sx:sx + cw], sx, sy, 1.0

    def _to_bgr_array(self, img_input):
        if isinstance(img_input, str):
            orig_bgr = cv2.imread(img_input)
            if orig_bgr is None:
                raise ValueError(f"Could not read image from path: {img_input}")
            return orig_bgr
        if isinstance(img_input, Image.Image):
            rgb = img_input.convert("RGB")
            return cv2.cvtColor(np.array(rgb), cv2.COLOR_RGB2BGR)
        if isinstance(img_input, np.ndarray):
            if img_input.ndim == 2:
                return cv2.cvtColor(img_input, cv2.COLOR_GRAY2BGR)
            if img_input.shape[2] == 4:
                return cv2.cvtColor(img_input, cv2.COLOR_RGBA2BGR)
            return img_input.copy()
        raise ValueError("Invalid image input type.")

    def _decode_predictions(self, raw_output, orig_w, orig_h, ratio, dw, dh, conf_thresh, iou_thresh):
        preds = np.asarray(raw_output)
        if preds.ndim == 3:
            preds = preds[0]

        light_thresh = min(conf_thresh, max(0.10, conf_thresh * 0.6))
        floor_thresh = min(conf_thresh, light_thresh)

        # Format 1: YOLO26 End-to-End NMS-Free output -> (N, 6): [x1, y1, x2, y2, conf, class_id]
        if preds.ndim == 2 and preds.shape[1] == 6:
            valid = preds[preds[:, 4] >= floor_thresh]
            results = []
            for row in valid:
                x1_pad, y1_pad, x2_pad, y2_pad, conf, cid_raw = row
                cid = int(round(float(cid_raw)))
                req_thresh = light_thresh if cid >= TRAFFIC_LIGHT_START_ID else conf_thresh
                if float(conf) < req_thresh:
                    continue

                if max(x2_pad, y2_pad) <= 1.5:
                    x1_pad *= self.img_size
                    y1_pad *= self.img_size
                    x2_pad *= self.img_size
                    y2_pad *= self.img_size

                x1 = max(0, min(orig_w - 1, int(round((x1_pad - dw) / ratio))))
                y1 = max(0, min(orig_h - 1, int(round((y1_pad - dh) / ratio))))
                x2 = max(x1 + 1, min(orig_w, int(round((x2_pad - dw) / ratio))))
                y2 = max(y1 + 1, min(orig_h, int(round((y2_pad - dh) / ratio))))
                results.append(([x1, y1, x2 - x1, y2 - y1], float(conf), cid))
            return results

        # Format 2: Legacy anchor-free output -> (4+C, N) or (N, 4+C)
        if preds.shape[0] < preds.shape[1]:
            preds = preds.T

        scores_mat = preds[:, 4:]
        if scores_mat.size == 0:
            return []

        if np.max(scores_mat) > 1.0 or np.min(scores_mat) < 0.0:
            scores_mat = 1.0 / (1.0 + np.exp(-np.clip(scores_mat, -60.0, 60.0)))

        class_ids_all = np.argmax(scores_mat, axis=1)
        max_scores = scores_mat[np.arange(len(scores_mat)), class_ids_all]
        keep = max_scores >= floor_thresh
        if not np.any(keep):
            return []

        kept_boxes = preds[keep, :4]
        kept_scores = max_scores[keep]
        kept_cids = class_ids_all[keep]

        boxes, confidences, class_ids = [], [], []
        for (cx, cy, w, h), sc, cid in zip(kept_boxes, kept_scores, kept_cids):
            cid_int = int(cid)
            score_f = float(sc)
            req_thresh = light_thresh if cid_int >= TRAFFIC_LIGHT_START_ID else conf_thresh
            if score_f < req_thresh:
                continue

            x1 = max(0, min(orig_w - 1, int(round(((cx - w / 2.0) - dw) / ratio))))
            y1 = max(0, min(orig_h - 1, int(round(((cy - h / 2.0) - dh) / ratio))))
            x2 = max(x1 + 1, min(orig_w, int(round(((cx + w / 2.0) - dw) / ratio))))
            y2 = max(y1 + 1, min(orig_h, int(round(((cy + h / 2.0) - dh) / ratio))))
            boxes.append([x1, y1, x2 - x1, y2 - y1])
            confidences.append(score_f)
            class_ids.append(cid_int)

        if not boxes:
            return []

        indices = cv2.dnn.NMSBoxes(boxes, confidences, floor_thresh, iou_thresh)
        if len(indices) == 0:
            return []
        if isinstance(indices, (tuple, np.ndarray)):
            indices = np.asarray(indices).flatten()
        return [(boxes[i], confidences[i], class_ids[i]) for i in indices]

    def predict(
        self,
        img_input,
        conf_thresh: float = 0.15,
        iou_thresh: float = 0.45,
        include_image: bool = True,
        view_scale: float = 1.0,
    ):
        if self.session is None:
            self._load_model()
            if self.session is None:
                raise RuntimeError("ONNX model session not initialized. Train and export best.onnx first.")

        orig_bgr = self._to_bgr_array(img_input)
        orig_h, orig_w = orig_bgr.shape[:2]
        t_start = time.perf_counter()

        roi_bgr, roi_sx, roi_sy, eff_scale = self._extract_roi_crop(orig_bgr, view_scale)
        roi_h, roi_w = roi_bgr.shape[:2]
        padded_img, ratio, (dw, dh) = self.letterbox(roi_bgr, (self.img_size, self.img_size), view_scale=eff_scale)
        rgb_img = cv2.cvtColor(padded_img, cv2.COLOR_BGR2RGB)
        input_tensor = np.expand_dims(np.transpose(rgb_img.astype(np.float32) / 255.0, (2, 0, 1)), axis=0)

        t_onnx_0 = time.perf_counter()
        outputs = self.session.run(self.output_names, {self.input_name: input_tensor})
        onnx_latency_ms = round((time.perf_counter() - t_onnx_0) * 1000, 2)

        decoded = self._decode_predictions(outputs[0], roi_w, roi_h, ratio, dw, dh, conf_thresh, iou_thresh)
        if roi_sx or roi_sy:
            decoded = [([bx + roi_sx, by + roi_sy, bw, bh], sc, cid) for (bx, by, bw, bh), sc, cid in decoded]

        detections = []
        traffic_light_count = 0
        traffic_sign_count = 0
        active_signal = None
        best_signal_conf = -1.0

        annotated_img = orig_bgr.copy() if include_image else None

        # When decoding synthetic/YOLO26 67-class outputs directly, resolve against full 67-class list if cid >= len(active_classes)
        for (x, y, w, h), conf, cid in decoded:
            if 0 <= cid < len(self.active_classes):
                raw_name = self.active_classes[cid]
            elif 0 <= cid < len(CLASS_NAMES):
                raw_name = CLASS_NAMES[cid]
            else:
                raw_name = f"Class {cid}"

            display_name = format_sign_label(raw_name)
            category, signal_state, color_bgr = classify_detection(cid, raw_name)

            if category == "traffic_light":
                traffic_light_count += 1
                if conf > best_signal_conf:
                    best_signal_conf = conf
                    active_signal = signal_state
            else:
                traffic_sign_count += 1

            detections.append({
                "class_id": cid,
                "raw_class_name": raw_name,
                "class_name": display_name,
                "category": category,
                "signal_state": signal_state,
                "confidence": round(float(conf), 4),
                "confidence_percent": f"{round(float(conf) * 100, 1)}%",
                "bbox": [x, y, w, h],
                "box_pascal": [x, y, x + w, y + h]
            })

            if annotated_img is not None:
                thickness = max(2, int(round(min(orig_w, orig_h) / 350)))
                cv2.rectangle(annotated_img, (x, y), (x + w, y + h), color_bgr, thickness)
                label_text = f"{display_name}: {round(conf * 100, 1)}%"
                font_scale = max(0.55, min(orig_w, orig_h) / 900)
                font_thickness = max(1, int(font_scale * 2))
                (text_w, text_h), baseline = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness)
                cv2.rectangle(annotated_img, (x, max(0, y - text_h - baseline - 4)), (x + text_w + 4, y), color_bgr, -1)
                cv2.putText(annotated_img, label_text, (x + 2, max(text_h, y - baseline - 2)),
                            cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), font_thickness, cv2.LINE_AA)

        total_latency_ms = round((time.perf_counter() - t_start) * 1000, 2)
        fps = round(1000.0 / max(total_latency_ms, 0.1), 2)

        data_uri = None
        if annotated_img is not None:
            _, buffer = cv2.imencode(".jpg", annotated_img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            base64_str = base64.b64encode(buffer).decode("utf-8")
            data_uri = f"data:image/jpeg;base64,{base64_str}"

        return {
            "detections": detections,
            "count": len(detections),
            "traffic_light_count": traffic_light_count,
            "traffic_sign_count": traffic_sign_count,
            "active_signal": active_signal,
            "onnx_latency_ms": onnx_latency_ms,
            "latency_ms": total_latency_ms,
            "fps": fps,
            "image_size": [orig_w, orig_h],
            "annotated_image": data_uri
        }
