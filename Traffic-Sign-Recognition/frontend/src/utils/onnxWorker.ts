import * as ort from 'onnxruntime-web';

const workerScope = self as unknown as {
  postMessage: (msg: unknown, transfer?: Transferable[]) => void;
  onmessage: ((ev: MessageEvent) => void) | null;
};

let session: ort.InferenceSession | null = null;
let inputName = 'images';
let outputName = 'output0';
let inputSize = 640;
let isNmsFree = false;
let activeProvider: 'webgpu' | 'wasm' = 'wasm';
let cachedModelUrl = '/models/best.onnx';
let cachedModelVersion = '';
let webgpuDisabled = false;
let inputFloatBuf: Float32Array | null = null;

// Precomputed uint8 [0..255] -> normalized float32 [0..1] lookup table
const INV255_LUT = new Float32Array(256);
for (let i = 0; i < 256; i++) {
  INV255_LUT[i] = i / 255;
}

function fillNchwFromRgba(rgba: Uint8Array, planeSize: number): Float32Array {
  const needed = 3 * planeSize;
  if (!inputFloatBuf || inputFloatBuf.length !== needed) {
    inputFloatBuf = new Float32Array(needed);
  }
  const out = inputFloatBuf;
  const gOff = planeSize;
  const bOff = 2 * planeSize;

  for (let i = 0, p = 0; i < planeSize; i++, p += 4) {
    out[i] = INV255_LUT[rgba[p]];
    out[gOff + i] = INV255_LUT[rgba[p + 1]];
    out[bOff + i] = INV255_LUT[rgba[p + 2]];
  }
  return out;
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

function pushDecodedRawBox(
  cx: number,
  cy: number,
  w: number,
  h: number,
  score: number,
  cid: number,
  vw: number,
  vh: number,
  ratio: number,
  dw: number,
  dh: number,
  rawBoxes: [number, number, number, number][],
  rawScores: number[],
  rawCids: number[]
): void {
  const x1 = Math.max(0, Math.min(vw - 1, Math.round(((cx - w / 2) - dw) / ratio)));
  const y1 = Math.max(0, Math.min(vh - 1, Math.round(((cy - h / 2) - dh) / ratio)));
  const x2 = Math.max(x1 + 1, Math.min(vw, Math.round(((cx + w / 2) - dw) / ratio)));
  const y2 = Math.max(y1 + 1, Math.min(vh, Math.round(((cy + h / 2) - dh) / ratio)));

  rawBoxes.push([x1, y1, x2 - x1, y2 - y1]);
  rawScores.push(score);
  rawCids.push(cid);
}

async function putModelCacheSafe(
  cacheName: string,
  modelUrl: string,
  modelVersion: string,
  buf: ArrayBuffer
): Promise<void> {
  try {
    const cache = await caches.open(cacheName);
    await cache.put(
      modelUrl,
      new Response(buf.slice(0), {
        headers: {
          'Content-Type': 'application/octet-stream',
          'X-Model-Version': modelVersion,
        },
      })
    );
  } catch {
    // Ignore cache write errors in private or quota-restricted contexts
  }
}

async function fetchModelBytesWithCache(modelUrl: string, modelVersion = ''): Promise<ArrayBuffer> {
  const cacheName = 'traffic-scanner-onnx-v1';
  let staleCache = false;
  try {
    const cache = await caches.open(cacheName);
    const cached = await cache.match(modelUrl);
    if (cached && cached.ok) {
      const cachedVer = cached.headers.get('X-Model-Version') || '';
      if (!modelVersion || cachedVer === modelVersion) {
        workerScope.postMessage({ type: 'progress', percent: 100, cached: true });
        return await cached.arrayBuffer();
      }
      staleCache = true;
    }
  } catch {
    // Cache Storage unavailable in private mode; continue with network fetch
  }

  const response = await fetch(modelUrl, staleCache ? { cache: 'no-store' } : undefined);
  if (!response.ok) {
    throw new Error(`Failed to fetch model (${response.status})`);
  }

  const total = Number(response.headers.get('Content-Length') || 0);
  if (!response.body || !total) {
    const buf = await response.arrayBuffer();
    workerScope.postMessage({ type: 'progress', percent: 100, cached: false });
    await putModelCacheSafe(cacheName, modelUrl, modelVersion, buf);
    return buf;
  }

  const reader = response.body.getReader();
  const chunks: Uint8Array[] = [];
  let received = 0;
  let lastPct = -1;

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    if (value) {
      chunks.push(value);
      received += value.length;
      const pct = Math.min(99, Math.round((received / total) * 100));
      if (pct !== lastPct) {
        lastPct = pct;
        workerScope.postMessage({ type: 'progress', percent: pct, cached: false });
      }
    }
  }

  const full = new Uint8Array(received);
  let offset = 0;
  for (const chunk of chunks) {
    full.set(chunk, offset);
    offset += chunk.length;
  }

  await putModelCacheSafe(cacheName, modelUrl, modelVersion, full.buffer);
  workerScope.postMessage({ type: 'progress', percent: 100, cached: false });
  return full.buffer;
}

function readSessionMeta(created: ort.InferenceSession): {
  inName: string;
  outName: string;
  inSize: number;
  nmsFree: boolean;
} {
  const inName = created.inputNames[0] || 'images';
  const outName = created.outputNames[0] || 'output0';
  let inSize = 640;

  const inputMeta = (created as unknown as { inputMetadata?: Record<string, { dimensions?: number[] }> })
    .inputMetadata?.[inName];
  const dims = inputMeta?.dimensions;
  if (dims && dims.length === 4 && typeof dims[2] === 'number' && dims[2] > 0) {
    inSize = dims[2];
  }

  const outMeta = (created as unknown as { outputMetadata?: Record<string, { dimensions?: number[] }> })
    .outputMetadata?.[outName];
  const outDims = outMeta?.dimensions;
  const nmsFree = Boolean(outDims && outDims.length === 3 && outDims[2] === 6);
  return { inName, outName, inSize, nmsFree };
}

async function warmupSession(sess: ort.InferenceSession, inName: string, outName: string, size: number, runs: number): Promise<number> {
  const dummy = new Float32Array(3 * size * size);
  let lastMs = 0;
  for (let i = 0; i < runs; i++) {
    const t0 = performance.now();
    const tIn = new ort.Tensor('float32', dummy, [1, 3, size, size]);
    let res: ort.InferenceSession.ReturnType | null = null;
    try {
      res = await sess.run({ [inName]: tIn });
      await res[outName].getData(true);
      lastMs = performance.now() - t0;
    } finally {
      try {
        tIn.dispose();
        if (res) {
          for (const k of Object.keys(res)) res[k]?.dispose();
        }
      } catch {
        // ignore cleanup errors
      }
    }
  }
  return lastMs;
}

async function createBestSession(
  modelBuffer: ArrayBuffer,
  backendPref: 'auto' | 'wasm' | 'webgpu'
): Promise<{ created: ort.InferenceSession; provider: 'webgpu' | 'wasm' }> {
  const tryWebGpu = backendPref !== 'wasm' && !webgpuDisabled;
  const gpu = (navigator as unknown as {
    gpu?: { requestAdapter?: () => Promise<unknown | null> };
  })?.gpu;

  if (tryWebGpu && gpu?.requestAdapter) {
    let createdGpu: ort.InferenceSession | null = null;
    try {
      const adapter = await gpu.requestAdapter();
      if (adapter) {
        createdGpu = await ort.InferenceSession.create(modelBuffer.slice(0), {
          executionProviders: ['webgpu'],
          graphOptimizationLevel: 'all',
        });
        const meta = readSessionMeta(createdGpu);
        // Compile shaders and measure steady-state frame #2; if slow in 'auto' mode, fall back cleanly to SIMD WASM
        const steadyMs = await warmupSession(createdGpu, meta.inName, meta.outName, meta.inSize, 2);
        if (backendPref === 'webgpu' || steadyMs <= 115) {
          return { created: createdGpu, provider: 'webgpu' };
        }
        webgpuDisabled = true;
        await createdGpu.release();
        createdGpu = null;
      }
    } catch {
      webgpuDisabled = true;
      if (createdGpu) {
        try {
          await createdGpu.release();
        } catch {
          // ignore release errors
        }
      }
    }
  }

  const created = await ort.InferenceSession.create(modelBuffer, {
    executionProviders: ['wasm'],
    graphOptimizationLevel: 'all',
  });
  const meta = readSessionMeta(created);
  await warmupSession(created, meta.inName, meta.outName, meta.inSize, 1);
  return { created, provider: 'wasm' };
}

async function initializeSession(
  modelUrl: string,
  modelVersion: string,
  backendPref: 'auto' | 'wasm' | 'webgpu'
): Promise<void> {
  ort.env.wasm.wasmPaths = '/ort-wasm/';
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.proxy = false;

  const modelBuffer = await fetchModelBytesWithCache(modelUrl, modelVersion);
  const { created, provider } = await createBestSession(modelBuffer, backendPref);
  const meta = readSessionMeta(created);

  activeProvider = provider;
  inputName = meta.inName;
  outputName = meta.outName;
  inputSize = meta.inSize;
  isNmsFree = meta.nmsFree;
  session = created;
}

async function runModelOnce(inputArray: Float32Array): Promise<{
  data: Float32Array;
  dims: readonly number[];
  onnxLatencyMs: number;
}> {
  const t0 = performance.now();
  const inputTensor = new ort.Tensor('float32', inputArray, [1, 3, inputSize, inputSize]);
  let results: ort.InferenceSession.ReturnType | null = null;
  try {
    results = await session!.run({ [inputName]: inputTensor });
    const outTensor = results[outputName];
    const data = (await outTensor.getData(true)) as Float32Array;
    const dims = outTensor.dims;
    const onnxLatencyMs = Math.round((performance.now() - t0) * 100) / 100;
    return { data, dims, onnxLatencyMs };
  } finally {
    try {
      inputTensor.dispose();
      if (results) {
        for (const key of Object.keys(results)) {
          results[key]?.dispose();
        }
      }
    } catch {
      // Ignore cleanup errors on already-released tensors
    }
  }
}

workerScope.onmessage = async (ev: MessageEvent) => {
  const msg = ev.data;

  if (msg.type === 'init') {
    cachedModelUrl = msg.modelUrl || '/models/best.onnx';
    cachedModelVersion = msg.modelVersion || '';
    const requestedPref: 'auto' | 'wasm' | 'webgpu' = msg.backendPref || 'auto';
    try {
      if (requestedPref === 'wasm') {
        webgpuDisabled = true;
      } else if (requestedPref === 'webgpu') {
        webgpuDisabled = false;
      }

      if (!session) {
        await initializeSession(cachedModelUrl, cachedModelVersion, requestedPref);
      }
      workerScope.postMessage({ type: 'ready', inputSize, isNmsFree, provider: activeProvider });
    } catch (err) {
      workerScope.postMessage({
        type: 'init_error',
        error: err instanceof Error ? err.message : String(err),
      });
    }
    return;
  }

  if (msg.type === 'infer') {
    if (!session) {
      workerScope.postMessage({ type: 'infer_error', id: msg.id, error: 'Model not initialized' });
      return;
    }

    try {
      const planeSize = inputSize * inputSize;
      const inputArray = msg.rgbaBuffer
        ? fillNchwFromRgba(new Uint8Array(msg.rgbaBuffer), planeSize)
        : new Float32Array(msg.buffer);

      let inferOut;
      try {
        inferOut = await runModelOnce(inputArray);
      } catch (runErr) {
        if (activeProvider === 'webgpu' && !webgpuDisabled) {
          webgpuDisabled = true;
          try {
            await session.release();
          } catch {
            // Ignore release errors on broken session
          }
          session = null;
          await initializeSession(cachedModelUrl, cachedModelVersion, 'wasm');
          inferOut = await runModelOnce(inputArray);
        } else {
          throw runErr;
        }
      }

      const { data, dims, onnxLatencyMs } = inferOut;
      const {
        vw,
        vh,
        ratio,
        dw,
        dh,
        confThresh,
        iouThresh,
        lightConfThresh,
        lightStartCid = 63,
      } = msg;

      const effLightThresh = typeof lightConfThresh === 'number' ? lightConfThresh : confThresh;
      const floorThresh = Math.min(confThresh, effLightThresh);

      let decoded: Array<{ bbox: [number, number, number, number]; conf: number; cid: number }> = [];

      if (dims.length === 3 && dims[2] === 6) {
        isNmsFree = true;
        const rows = dims[1];
        for (let i = 0; i < rows; i++) {
          const off = i * 6;
          const conf = data[off + 4];
          if (conf < floorThresh) continue;

          const cid = Math.round(data[off + 5]);
          const reqThresh = cid >= lightStartCid ? effLightThresh : confThresh;
          if (conf < reqThresh) continue;

          let x1Pad = data[off];
          let y1Pad = data[off + 1];
          let x2Pad = data[off + 2];
          let y2Pad = data[off + 3];
          if (Math.max(x2Pad, y2Pad) <= 1.5) {
            x1Pad *= inputSize;
            y1Pad *= inputSize;
            x2Pad *= inputSize;
            y2Pad *= inputSize;
          }

          const x1 = Math.max(0, Math.min(vw - 1, Math.round((x1Pad - dw) / ratio)));
          const y1 = Math.max(0, Math.min(vh - 1, Math.round((y1Pad - dh) / ratio)));
          const x2 = Math.max(x1 + 1, Math.min(vw, Math.round((x2Pad - dw) / ratio)));
          const y2 = Math.max(y1 + 1, Math.min(vh, Math.round((y2Pad - dh) / ratio)));
          decoded.push({
            bbox: [x1, y1, x2 - x1, y2 - y1],
            conf,
            cid,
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

        if (channelsFirst) {
          const classBase = 4 * numBoxes;
          for (let i = 0; i < numBoxes; i++) {
            let bestCid = 0;
            let bestScore = -Infinity;
            let ptr = classBase + i;

            for (let c = 0; c < numClasses; c++, ptr += numBoxes) {
              const val = data[ptr];
              if (val > bestScore) {
                bestScore = val;
                bestCid = c;
              }
            }

            if (bestScore > 1 || bestScore < 0) {
              bestScore = 1 / (1 + Math.exp(-Math.max(-60, Math.min(60, bestScore))));
            }
            if (bestScore < floorThresh) continue;

            const reqThresh = bestCid >= lightStartCid ? effLightThresh : confThresh;
            if (bestScore < reqThresh) continue;

            pushDecodedRawBox(
              data[i],
              data[numBoxes + i],
              data[2 * numBoxes + i],
              data[3 * numBoxes + i],
              bestScore,
              bestCid,
              vw,
              vh,
              ratio,
              dw,
              dh,
              rawBoxes,
              rawScores,
              rawCids
            );
          }
        } else {
          for (let i = 0; i < numBoxes; i++) {
            const rowBase = i * numAttrs;
            let bestCid = 0;
            let bestScore = -Infinity;

            for (let c = 0; c < numClasses; c++) {
              const val = data[rowBase + 4 + c];
              if (val > bestScore) {
                bestScore = val;
                bestCid = c;
              }
            }

            if (bestScore > 1 || bestScore < 0) {
              bestScore = 1 / (1 + Math.exp(-Math.max(-60, Math.min(60, bestScore))));
            }
            if (bestScore < floorThresh) continue;

            const reqThresh = bestCid >= lightStartCid ? effLightThresh : confThresh;
            if (bestScore < reqThresh) continue;

            pushDecodedRawBox(
              data[rowBase],
              data[rowBase + 1],
              data[rowBase + 2],
              data[rowBase + 3],
              bestScore,
              bestCid,
              vw,
              vh,
              ratio,
              dw,
              dh,
              rawBoxes,
              rawScores,
              rawCids
            );
          }
        }

        if (rawBoxes.length > 0) {
          decoded = applyNMS(rawBoxes, rawScores, rawCids, iouThresh);
        }
      }

      workerScope.postMessage({
        type: 'result',
        id: msg.id,
        decoded,
        onnxLatencyMs,
        isNmsFree,
        provider: activeProvider,
      });
    } catch (err) {
      workerScope.postMessage({
        type: 'infer_error',
        id: msg.id,
        error: err instanceof Error ? err.message : String(err),
      });
    }
  }
};
