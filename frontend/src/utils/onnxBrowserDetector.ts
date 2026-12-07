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

export class OnnxBrowserDetector {
  private worker: Worker | null = null;
  private ready = false;
  private inputSize = 640;
  private isNmsFree = false;
  private loadingPromise: Promise<void> | null = null;
  private reqCounter = 0;
  private pending = new Map<number, { resolve: (v: { decoded: Array<{ bbox: [number, number, number, number]; conf: number; cid: number }>; onnxLatencyMs: number; isNmsFree: boolean }) => void; reject: (e: Error) => void }>();

  private prepCanvas: HTMLCanvasElement;
  private prepCtx: CanvasRenderingContext2D;

  constructor() {
    this.prepCanvas = document.createElement('canvas');
    this.prepCanvas.width = this.inputSize;
    this.prepCanvas.height = this.inputSize;
    const ctx = this.prepCanvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) {
      throw new Error('Could not initialize 2D preprocessing canvas.');
    }
    this.prepCtx = ctx;
  }

  public isReady(): boolean {
    return this.ready;
  }

  public getIsNmsFree(): boolean {
    return this.isNmsFree;
  }

  public async init(modelUrl = '/models/best.onnx', onProgress?: (pct: number) => void): Promise<void> {
    if (this.ready) return;
    if (this.loadingPromise) return this.loadingPromise;

    this.loadingPromise = new Promise<void>((resolve, reject) => {
      try {
        const worker = new Worker(new URL('./onnxWorker.ts', import.meta.url), { type: 'module' });
        this.worker = worker;

        worker.onmessage = (ev: MessageEvent) => {
          const msg = ev.data;
          if (msg.type === 'progress') {
            if (onProgress) onProgress(msg.percent);
            return;
          }
          if (msg.type === 'ready') {
            this.inputSize = msg.inputSize || 640;
            this.isNmsFree = Boolean(msg.isNmsFree);
            this.prepCanvas.width = this.inputSize;
            this.prepCanvas.height = this.inputSize;
            this.ready = true;
            resolve();
            return;
          }
          if (msg.type === 'init_error') {
            this.ready = false;
            this.loadingPromise = null;
            reject(new Error(msg.error || 'Worker initialization failed'));
            return;
          }
          if (msg.type === 'result') {
            const p = this.pending.get(msg.id);
            if (p) {
              this.pending.delete(msg.id);
              p.resolve({ decoded: msg.decoded, onnxLatencyMs: msg.onnxLatencyMs, isNmsFree: msg.isNmsFree });
            }
            return;
          }
          if (msg.type === 'infer_error') {
            const p = this.pending.get(msg.id);
            if (p) {
              this.pending.delete(msg.id);
              p.reject(new Error(msg.error || 'Worker inference error'));
            }
          }
        };

        worker.onerror = (err) => {
          this.ready = false;
          this.loadingPromise = null;
          reject(new Error(err.message || 'Worker failed to load'));
        };

        worker.postMessage({ type: 'init', modelUrl });
      } catch (err) {
        this.loadingPromise = null;
        reject(err);
      }
    });

    return this.loadingPromise;
  }

  public async detectVideoFrame(
    video: HTMLVideoElement,
    confThresh = 0.25,
    classNames: string[] = DEFAULT_CLASS_NAMES,
    iouThresh = 0.45
  ): Promise<ScanResult> {
    if (!this.ready || !this.worker) {
      await this.init();
    }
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
    const buf = new Float32Array(3 * planeSize);
    const inv255 = 1 / 255;

    for (let i = 0, p = 0; i < planeSize; i++, p += 4) {
      buf[i] = imgData[p] * inv255;
      buf[planeSize + i] = imgData[p + 1] * inv255;
      buf[2 * planeSize + i] = imgData[p + 2] * inv255;
    }

    const reqId = ++this.reqCounter;
    const { decoded, onnxLatencyMs, isNmsFree } = await new Promise<{
      decoded: Array<{ bbox: [number, number, number, number]; conf: number; cid: number }>;
      onnxLatencyMs: number;
      isNmsFree: boolean;
    }>((resolve, reject) => {
      this.pending.set(reqId, { resolve, reject });
      this.worker!.postMessage(
        { type: 'infer', id: reqId, buffer: buf.buffer, vw, vh, ratio, dw, dh, confThresh, iouThresh },
        [buf.buffer]
      );
    });

    this.isNmsFree = isNmsFree;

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
      nms_free: isNmsFree,
    };
  }

  public dispose(): void {
    if (this.worker) {
      this.worker.terminate();
      this.worker = null;
    }
    this.ready = false;
    this.loadingPromise = null;
    this.pending.clear();
  }
}
