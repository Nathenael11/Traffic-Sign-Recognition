import * as ort from 'onnxruntime-web/wasm';

export const DEFAULT_CLASS_NAMES: string[] = [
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
  'mand_roundabout',
  'Traffic light (Red)', 'Traffic light (Yellow)', 'Traffic light (Green)', 'Traffic light (Off)'
];

export type SignalState = 'red' | 'yellow' | 'green' | 'off' | null;

export interface DetectionItem {
  class_id: number;
  raw_class_name: string;
  class_name: string;
  category: 'traffic_light' | 'traffic_sign';
  signal_state: SignalState;
  confidence: number;
  confidence_percent: string;
  bbox: [number, number, number, number];
}

export interface ScanResult {
  detections: DetectionItem[];
  count: number;
  traffic_light_count: number;
  traffic_sign_count: number;
  active_signal: SignalState;
  onnx_latency_ms: number;
  latency_ms: number;
  fps: number;
  nms_free: boolean;
}

const SPECIAL_SIGN_LABELS: Record<string, string> = {
  prio_give_way: 'Yield / Give Way',
  prio_stop: 'Stop',
  prio_priority_road: 'Priority Road',
  forb_no_entry: 'No Entry',
  forb_no_parking: 'No Parking',
  forb_no_stopping: 'No Stopping',
  forb_overtake_car: 'No Passing (Cars)',
  forb_overtake_trucks: 'No Passing (Trucks)',
  forb_trucks: 'Trucks Prohibited',
  forb_turn_left: 'No Left Turn',
  forb_turn_right: 'No Right Turn',
  'forb_weight_over_3.5t': 'Max Weight 3.5t',
  'forb_weight_over_7.5t': 'Max Weight 7.5t',
  forb_u_turn: 'No U-Turn',
};

export function formatClassLabel(rawName: string): string {
  if (rawName.startsWith('forb_speed_over_')) {
    return `Speed Limit ${rawName.replace('forb_speed_over_', '')} km/h`;
  }
  if (SPECIAL_SIGN_LABELS[rawName]) {
    return SPECIAL_SIGN_LABELS[rawName];
  }
  for (const prefix of ['info_', 'warn_', 'mand_', 'prio_', 'forb_']) {
    if (rawName.startsWith(prefix)) {
      return rawName
        .slice(prefix.length)
        .replace(/_/g, ' ')
        .replace(/\b\w/g, (ch) => ch.toUpperCase());
    }
  }
  return rawName;
}

function getTrafficLightState(rawName: string): SignalState {
  const lower = rawName.toLowerCase();
  if (!lower.startsWith('traffic light')) return null;
  if (lower.includes('red')) return 'red';
  if (lower.includes('yellow')) return 'yellow';
  if (lower.includes('green')) return 'green';
  return 'off';
}

function computeIoU(a: [number, number, number, number], b: [number, number, number, number]): number {
  const ax2 = a[0] + a[2];
  const ay2 = a[1] + a[3];
  const bx2 = b[0] + b[2];
  const by2 = b[1] + b[3];

  const ix1 = Math.max(a[0], b[0]);
  const iy1 = Math.max(a[1], b[1]);
  const ix2 = Math.min(ax2, bx2);
  const iy2 = Math.min(ay2, by2);

  const iw = Math.max(0, ix2 - ix1);
  const ih = Math.max(0, iy2 - iy1);
  const inter = iw * ih;
  const union = a[2] * a[3] + b[2] * b[3] - inter;
  return union > 0 ? inter / union : 0;
}

function applyNMS(
  boxes: [number, number, number, number][],
  scores: number[],
  classIds: number[],
  iouThresh: number
): Array<{ bbox: [number, number, number, number]; conf: number; cid: number }> {
  const order = scores.map((_, idx) => idx).sort((i, j) => scores[j] - scores[i]);
  const kept: Array<{ bbox: [number, number, number, number]; conf: number; cid: number }> = [];
  const suppressed = new Uint8Array(order.length);

  for (let i = 0; i < order.length; i++) {
    if (suppressed[i]) continue;
    const idxA = order[i];
    const boxA = boxes[idxA];
    kept.push({ bbox: boxA, conf: scores[idxA], cid: classIds[idxA] });

    for (let j = i + 1; j < order.length; j++) {
      if (suppressed[j]) continue;
      const idxB = order[j];
      if (computeIoU(boxA, boxes[idxB]) > iouThresh) {
        suppressed[j] = 1;
      }
    }
  }
  return kept;
}

export class OnnxBrowserDetector {
  private session: ort.InferenceSession | null = null;
  private inputName = 'images';
  private outputName = 'output0';
  private inputSize = 640;
  private isNmsFree = false;
  private loadingPromise: Promise<void> | null = null;

  private prepCanvas: HTMLCanvasElement;
  private prepCtx: CanvasRenderingContext2D;
  private inputBuffer: Float32Array;

  constructor() {
    this.prepCanvas = document.createElement('canvas');
    this.prepCanvas.width = this.inputSize;
    this.prepCanvas.height = this.inputSize;
    const ctx = this.prepCanvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) {
      throw new Error('Could not initialize 2D preprocessing canvas.');
    }
    this.prepCtx = ctx;
    this.inputBuffer = new Float32Array(3 * this.inputSize * this.inputSize);
  }

  public isReady(): boolean {
    return this.session !== null;
  }

  public getIsNmsFree(): boolean {
    return this.isNmsFree;
  }

  public async init(modelUrl = '/models/best.onnx'): Promise<void> {
    if (this.session) return;
    if (this.loadingPromise) return this.loadingPromise;

    this.loadingPromise = (async () => {
      ort.env.wasm.wasmPaths = '/ort-wasm/';
      ort.env.wasm.numThreads = 1;
      ort.env.wasm.proxy = false;

      const session = await ort.InferenceSession.create(modelUrl, {
        executionProviders: ['wasm'],
        graphOptimizationLevel: 'all',
      });

      this.inputName = session.inputNames[0] || 'images';
      this.outputName = session.outputNames[0] || 'output0';

      const inputMeta = (session as unknown as { inputMetadata?: Record<string, { dimensions?: number[] }> })
        .inputMetadata?.[this.inputName];
      const dims = inputMeta?.dimensions;
      if (dims && dims.length === 4 && typeof dims[2] === 'number' && dims[2] > 0) {
        this.inputSize = dims[2];
        this.prepCanvas.width = this.inputSize;
        this.prepCanvas.height = this.inputSize;
        this.inputBuffer = new Float32Array(3 * this.inputSize * this.inputSize);
      }

      const outMeta = (session as unknown as { outputMetadata?: Record<string, { dimensions?: number[] }> })
        .outputMetadata?.[this.outputName];
      const outDims = outMeta?.dimensions;
      this.isNmsFree = Boolean(outDims && outDims.length === 3 && outDims[2] === 6);
      this.session = session;
    })();

    try {
      await this.loadingPromise;
    } catch (err) {
      this.loadingPromise = null;
      throw err;
    }
  }

  public async detectVideoFrame(
    video: HTMLVideoElement,
    confThresh = 0.2,
    classNames: string[] = DEFAULT_CLASS_NAMES,
    iouThresh = 0.45
  ): Promise<ScanResult> {
    if (!this.session) {
      await this.init();
    }
    const session = this.session!;
    const vw = video.videoWidth;
    const vh = video.videoHeight;
    const size = this.inputSize;
    const tStart = performance.now();

    const ratio = Math.min(size / vw, size / vh);
    const newW = Math.round(vw * ratio);
    const newH = Math.round(vh * ratio);
    const dw = (size - newW) / 2;
    const dh = (size - newH) / 2;

    this.prepCtx.fillStyle = '#727272';
    this.prepCtx.fillRect(0, 0, size, size);
    this.prepCtx.drawImage(video, 0, 0, vw, vh, Math.round(dw), Math.round(dh), newW, newH);

    const imgData = this.prepCtx.getImageData(0, 0, size, size).data;
    const planeSize = size * size;
    const buf = this.inputBuffer;
    const inv255 = 1 / 255;

    for (let i = 0, p = 0; i < planeSize; i++, p += 4) {
      buf[i] = imgData[p] * inv255;
      buf[planeSize + i] = imgData[p + 1] * inv255;
      buf[2 * planeSize + i] = imgData[p + 2] * inv255;
    }

    const inputTensor = new ort.Tensor('float32', buf, [1, 3, size, size]);
    const tOrt0 = performance.now();
    const results = await session.run({ [this.inputName]: inputTensor });
    const onnxLatencyMs = Math.round((performance.now() - tOrt0) * 100) / 100;

    const outTensor = results[this.outputName];
    const data = outTensor.data as Float32Array;
    const dims = outTensor.dims;

    let decoded: Array<{ bbox: [number, number, number, number]; conf: number; cid: number }> = [];

    if (dims.length === 3 && dims[2] === 6) {
      this.isNmsFree = true;
      const rows = dims[1];
      for (let i = 0; i < rows; i++) {
        const off = i * 6;
        const conf = data[off + 4];
        if (conf < confThresh) continue;

        let x1Pad = data[off];
        let y1Pad = data[off + 1];
        let x2Pad = data[off + 2];
        let y2Pad = data[off + 3];
        if (Math.max(x2Pad, y2Pad) <= 1.5) {
          x1Pad *= size;
          y1Pad *= size;
          x2Pad *= size;
          y2Pad *= size;
        }

        const x1 = Math.max(0, Math.min(vw - 1, Math.round((x1Pad - dw) / ratio)));
        const y1 = Math.max(0, Math.min(vh - 1, Math.round((y1Pad - dh) / ratio)));
        const x2 = Math.max(x1 + 1, Math.min(vw, Math.round((x2Pad - dw) / ratio)));
        const y2 = Math.max(y1 + 1, Math.min(vh, Math.round((y2Pad - dh) / ratio)));
        decoded.push({
          bbox: [x1, y1, x2 - x1, y2 - y1],
          conf,
          cid: Math.round(data[off + 5]),
        });
      }
    } else if (dims.length === 3) {
      const channelsFirst = dims[1] < dims[2];
      const numBoxes = channelsFirst ? dims[2] : dims[1];
      const numAttrs = channelsFirst ? dims[1] : dims[2];
      const numClasses = numAttrs - 4;

      const rawBoxes: [number, number, number, number][] = [];
      const rawScores: number[] = [];
      const rawCids: number[] = [];

      for (let i = 0; i < numBoxes; i++) {
        let bestCid = 0;
        let bestScore = -Infinity;

        for (let c = 0; c < numClasses; c++) {
          const val = channelsFirst
            ? data[(4 + c) * numBoxes + i]
            : data[i * numAttrs + 4 + c];
          if (val > bestScore) {
            bestScore = val;
            bestCid = c;
          }
        }

        if (bestScore > 1 || bestScore < 0) {
          bestScore = 1 / (1 + Math.exp(-Math.max(-60, Math.min(60, bestScore))));
        }
        if (bestScore < confThresh) continue;

        const cx = channelsFirst ? data[i] : data[i * numAttrs];
        const cy = channelsFirst ? data[numBoxes + i] : data[i * numAttrs + 1];
        const w = channelsFirst ? data[2 * numBoxes + i] : data[i * numAttrs + 2];
        const h = channelsFirst ? data[3 * numBoxes + i] : data[i * numAttrs + 3];

        const x1 = Math.max(0, Math.min(vw - 1, Math.round(((cx - w / 2) - dw) / ratio)));
        const y1 = Math.max(0, Math.min(vh - 1, Math.round(((cy - h / 2) - dh) / ratio)));
        const bw = Math.min(vw - x1, maxPositive(Math.round(w / ratio)));
        const bh = Math.min(vh - y1, maxPositive(Math.round(h / ratio)));

        rawBoxes.push([x1, y1, bw, bh]);
        rawScores.push(bestScore);
        rawCids.push(bestCid);
      }

      if (rawBoxes.length > 0) {
        decoded = applyNMS(rawBoxes, rawScores, rawCids, iouThresh);
      }
    }

    let tlCount = 0;
    let tsCount = 0;
    let activeSignal: SignalState = null;
    let bestSignalConf = -1;

    const detections: DetectionItem[] = decoded.map(({ bbox, conf, cid }) => {
      const rawName = cid >= 0 && cid < classNames.length ? classNames[cid] : `Class ${cid}`;
      const signalState = getTrafficLightState(rawName);
      const isTrafficLight = signalState !== null;

      if (isTrafficLight) {
        tlCount++;
        if (conf > bestSignalConf) {
          bestSignalConf = conf;
          activeSignal = signalState;
        }
      } else {
        tsCount++;
      }

      return {
        class_id: cid,
        raw_class_name: rawName,
        class_name: formatClassLabel(rawName),
        category: isTrafficLight ? 'traffic_light' : 'traffic_sign',
        signal_state: signalState,
        confidence: Math.round(conf * 10000) / 10000,
        confidence_percent: `${(conf * 100).toFixed(1)}%`,
        bbox,
      };
    });

    const totalMs = Math.round((performance.now() - tStart) * 100) / 100;
    const fps = Math.round((1000 / Math.max(totalMs, 1)) * 10) / 10;

    return {
      detections,
      count: detections.length,
      traffic_light_count: tlCount,
      traffic_sign_count: tsCount,
      active_signal: activeSignal,
      onnx_latency_ms: onnxLatencyMs,
      latency_ms: totalMs,
      fps,
      nms_free: this.isNmsFree,
    };
  }
}

function maxPositive(val: number): number {
  return val > 1 ? val : 1;
}
