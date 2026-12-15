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
export type ExecutionMode = 'auto' | 'wasm' | 'webgpu';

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
  provider: 'webgpu' | 'wasm';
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

export function isLikelyMobileDevice(): boolean {
  if (typeof navigator === 'undefined') return false;
  if (/Android|webOS|iPhone|iPad|iPod|BlackBerry|IEMobile|Opera Mini/i.test(navigator.userAgent)) {
    return true;
  }
  return typeof window !== 'undefined' && navigator.maxTouchPoints > 1 && window.innerWidth <= 1024;
}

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

const INFER_WATCHDOG_MS = 4500;
const INIT_WATCHDOG_MS = 45000;

export class OnnxBrowserDetector {
  private worker: Worker | null = null;
  private ready = false;
  private inputSize = 640;
  private isNmsFree = false;
  private provider: 'webgpu' | 'wasm' = 'wasm';
  private forcedWasm = false;
  private lastModelUrl = '/models/best.onnx';
  private lastModelVersion = '';
  private lastBackendMode: ExecutionMode = 'auto';
  private lastOnProgress?: (pct: number) => void;
  private loadingPromise: Promise<void> | null = null;
  private reqCounter = 0;
  private pending = new Map<
    number,
    {
      resolve: (v: {
        decoded: Array<{ bbox: [number, number, number, number]; conf: number; cid: number }>;
        onnxLatencyMs: number;
        isNmsFree: boolean;
        provider: 'webgpu' | 'wasm';
      }) => void;
      reject: (e: Error) => void;
      timer: ReturnType<typeof setTimeout>;
    }
  >();

  private prepCanvas: HTMLCanvasElement;
  private prepCtx: CanvasRenderingContext2D;

  constructor() {
    this.prepCanvas = document.createElement('canvas');
    this.prepCanvas.width = this.inputSize;
    this.prepCanvas.height = this.inputSize;
    const ctx = this.prepCanvas.getContext('2d', { alpha: false, willReadFrequently: true });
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

  public getProvider(): 'webgpu' | 'wasm' {
    return this.provider;
  }

  private resolveWorkerPref(backendMode: ExecutionMode): ExecutionMode {
    if (this.forcedWasm) return 'wasm';
    if (backendMode === 'auto') {
      // Mobile GPUs frequently stall on WebGPU compute/TopK partitioning; use fast SIMD WASM by default on phones
      return isLikelyMobileDevice() ? 'wasm' : 'auto';
    }
    return backendMode;
  }

  public async init(
    modelUrl = this.lastModelUrl,
    onProgress?: (pct: number) => void,
    modelVersion = this.lastModelVersion,
    backendMode: ExecutionMode = this.lastBackendMode
  ): Promise<void> {
    this.lastModelUrl = modelUrl;
    this.lastModelVersion = modelVersion;
    this.lastBackendMode = backendMode;
    if (onProgress) this.lastOnProgress = onProgress;

    if (this.ready) return;
    if (this.loadingPromise) return this.loadingPromise;

    const workerPref = this.resolveWorkerPref(backendMode);
    const progressCb = onProgress || this.lastOnProgress;

    this.loadingPromise = new Promise<void>((resolve, reject) => {
      const initTimer = setTimeout(() => {
        this.dispose();
        reject(new Error('Model initialization timed out'));
      }, INIT_WATCHDOG_MS);

      try {
        const worker = new Worker(new URL('./onnxWorker.ts', import.meta.url), { type: 'module' });
        this.worker = worker;

        worker.onmessage = (ev: MessageEvent) => {
          const msg = ev.data;
          if (msg.type === 'progress') {
            if (progressCb) progressCb(msg.percent);
            return;
          }
          if (msg.type === 'ready') {
            clearTimeout(initTimer);
            this.inputSize = msg.inputSize || 640;
            this.isNmsFree = Boolean(msg.isNmsFree);
            this.provider = msg.provider === 'webgpu' ? 'webgpu' : 'wasm';
            this.prepCanvas.width = this.inputSize;
            this.prepCanvas.height = this.inputSize;
            this.ready = true;
            resolve();
            return;
          }
          if (msg.type === 'init_error') {
            clearTimeout(initTimer);
            this.ready = false;
            this.loadingPromise = null;
            reject(new Error(msg.error || 'Worker initialization failed'));
            return;
          }
          if (msg.type === 'result') {
            const p = this.pending.get(msg.id);
            if (p) {
              clearTimeout(p.timer);
              this.pending.delete(msg.id);
              p.resolve({
                decoded: msg.decoded,
                onnxLatencyMs: msg.onnxLatencyMs,
                isNmsFree: msg.isNmsFree,
                provider: msg.provider === 'webgpu' ? 'webgpu' : 'wasm',
              });
            }
            return;
          }
          if (msg.type === 'infer_error') {
            const p = this.pending.get(msg.id);
            if (p) {
              clearTimeout(p.timer);
              this.pending.delete(msg.id);
              p.reject(new Error(msg.error || 'Worker inference error'));
            }
          }
        };

        worker.onerror = (err) => {
          clearTimeout(initTimer);
          this.ready = false;
          this.loadingPromise = null;
          reject(new Error(err.message || 'Worker failed to load'));
        };

        worker.postMessage({ type: 'init', modelUrl, modelVersion, backendPref: workerPref });
      } catch (err) {
        clearTimeout(initTimer);
        this.loadingPromise = null;
        reject(err);
      }
    });

    return this.loadingPromise;
  }

  public resetBackend(backendMode: ExecutionMode, forceWasm = false): void {
    this.lastBackendMode = backendMode;
    this.forcedWasm = forceWasm;
    this.dispose();
  }

  private recoverStalledWorker(): void {
    this.forcedWasm = true;
    this.lastBackendMode = 'wasm';
    this.dispose();
  }

  public async detectVideoFrame(
    video: HTMLVideoElement,
    confThresh = 0.15,
    classNames: string[] = DEFAULT_CLASS_NAMES,
    iouThresh = 0.45,
    viewScale = 1.0,
    lightConfThresh?: number
  ): Promise<ScanResult> {
    if (!this.ready || !this.worker) {
      await this.init();
    }
    const vw = video.videoWidth;
    const vh = video.videoHeight;
    const size = this.inputSize;
    const tStart = performance.now();

    const clampedScale = Math.max(0.4, Math.min(3.0, viewScale));
    let sx = 0;
    let sy = 0;
    let sw = vw;
    let sh = vh;
    if (clampedScale > 1.0) {
      sw = Math.max(64, Math.round(vw / clampedScale));
      sh = Math.max(64, Math.round(vh / clampedScale));
      sx = Math.round((vw - sw) / 2);
      sy = Math.round((vh - sh) / 2);
    }

    const letterScale = clampedScale < 1.0 ? clampedScale : 1.0;
    const ratio = Math.min(size / sw, size / sh) * letterScale;
    const newW = Math.max(1, Math.round(sw * ratio));
    const newH = Math.max(1, Math.round(sh * ratio));
    const dw = (size - newW) / 2;
    const dh = (size - newH) / 2;

    if (newW < size || newH < size) {
      this.prepCtx.fillStyle = '#727272';
      this.prepCtx.fillRect(0, 0, size, size);
    }
    this.prepCtx.drawImage(video, sx, sy, sw, sh, Math.round(dw), Math.round(dh), newW, newH);

    // Transfer raw RGBA bytes (1.6 MB) to the worker where NCHW Float32 normalization uses a reusable buffer
    const imgData = this.prepCtx.getImageData(0, 0, size, size);
    const rgbaBuffer = imgData.data.buffer as ArrayBuffer;

    const lightIdx = classNames.findIndex((name) => name.toLowerCase().startsWith('traffic light'));
    const lightStartCid = lightIdx >= 0 ? lightIdx : 63;
    const effLightThresh = lightConfThresh ?? Math.min(confThresh, Math.max(0.1, confThresh * 0.6));

    const reqId = ++this.reqCounter;
    const { decoded, onnxLatencyMs, isNmsFree, provider } = await new Promise<{
      decoded: Array<{ bbox: [number, number, number, number]; conf: number; cid: number }>;
      onnxLatencyMs: number;
      isNmsFree: boolean;
      provider: 'webgpu' | 'wasm';
    }>((resolve, reject) => {
      const timer = setTimeout(() => {
        this.pending.delete(reqId);
        this.recoverStalledWorker();
        reject(new Error('Inference stalled on device GPU; switching to safe WASM mode.'));
      }, INFER_WATCHDOG_MS);

      this.pending.set(reqId, { resolve, reject, timer });
      this.worker!.postMessage(
        {
          type: 'infer',
          id: reqId,
          rgbaBuffer,
          vw: sw,
          vh: sh,
          ratio,
          dw,
          dh,
          confThresh,
          iouThresh,
          lightConfThresh: effLightThresh,
          lightStartCid,
        },
        [rgbaBuffer]
      );
    });

    this.isNmsFree = isNmsFree;
    this.provider = provider;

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

      const mappedBox: [number, number, number, number] = sx || sy
        ? [bbox[0] + sx, bbox[1] + sy, bbox[2], bbox[3]]
        : bbox;

      return {
        class_id: cid,
        raw_class_name: rawName,
        class_name: formatClassLabel(rawName),
        category: isTrafficLight ? 'traffic_light' : 'traffic_sign',
        signal_state: signalState,
        confidence: Math.round(conf * 10000) / 10000,
        confidence_percent: `${(conf * 100).toFixed(1)}%`,
        bbox: mappedBox,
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
      provider: this.provider,
    };
  }

  public dispose(): void {
    for (const p of this.pending.values()) {
      clearTimeout(p.timer);
      p.reject(new Error('Worker disposed'));
    }
    this.pending.clear();
    if (this.worker) {
      this.worker.terminate();
      this.worker = null;
    }
    this.ready = false;
    this.loadingPromise = null;
  }
}
