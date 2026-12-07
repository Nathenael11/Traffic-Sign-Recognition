import * as ort from 'onnxruntime-web/wasm';

const workerScope = self as unknown as {
  postMessage: (msg: unknown, transfer?: Transferable[]) => void;
  onmessage: ((ev: MessageEvent) => void) | null;
};

let session: ort.InferenceSession | null = null;
let inputName = 'images';
let outputName = 'output0';
let inputSize = 640;
let isNmsFree = false;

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

async function fetchModelBytesWithCache(modelUrl: string): Promise<ArrayBuffer> {
  const cacheName = 'traffic-scanner-onnx-v1';
  try {
    const cache = await caches.open(cacheName);
    const cached = await cache.match(modelUrl);
    if (cached && cached.ok) {
      workerScope.postMessage({ type: 'progress', percent: 100, cached: true });
      return await cached.arrayBuffer();
    }
  } catch {
    // Cache Storage unavailable in private mode; continue with network fetch
  }

  const response = await fetch(modelUrl);
  if (!response.ok) {
    throw new Error(`Failed to fetch model (${response.status})`);
  }

  const total = Number(response.headers.get('Content-Length') || 0);
  if (!response.body || !total) {
    const buf = await response.arrayBuffer();
    workerScope.postMessage({ type: 'progress', percent: 100, cached: false });
    try {
      const cache = await caches.open(cacheName);
      await cache.put(modelUrl, new Response(buf.slice(0), { headers: { 'Content-Type': 'application/octet-stream' } }));
    } catch {
      // ignore cache write failure
    }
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

  try {
    const cache = await caches.open(cacheName);
    await cache.put(modelUrl, new Response(full.buffer.slice(0), { headers: { 'Content-Type': 'application/octet-stream' } }));
  } catch {
    // ignore cache write failure
  }

  workerScope.postMessage({ type: 'progress', percent: 100, cached: false });
  return full.buffer;
}

workerScope.onmessage = async (ev: MessageEvent) => {
  const msg = ev.data;

  if (msg.type === 'init') {
    try {
      if (!session) {
        ort.env.wasm.wasmPaths = '/ort-wasm/';
        ort.env.wasm.numThreads = 1;
        ort.env.wasm.proxy = false;

        const modelBuffer = await fetchModelBytesWithCache(msg.modelUrl || '/models/best.onnx');
        const created = await ort.InferenceSession.create(modelBuffer, {
          executionProviders: ['wasm'],
          graphOptimizationLevel: 'all',
        });

        inputName = created.inputNames[0] || 'images';
        outputName = created.outputNames[0] || 'output0';

        const inputMeta = (created as unknown as { inputMetadata?: Record<string, { dimensions?: number[] }> })
          .inputMetadata?.[inputName];
        const dims = inputMeta?.dimensions;
        if (dims && dims.length === 4 && typeof dims[2] === 'number' && dims[2] > 0) {
          inputSize = dims[2];
        }

        const outMeta = (created as unknown as { outputMetadata?: Record<string, { dimensions?: number[] }> })
          .outputMetadata?.[outputName];
        const outDims = outMeta?.dimensions;
        isNmsFree = Boolean(outDims && outDims.length === 3 && outDims[2] === 6);
        session = created;
      }

      workerScope.postMessage({ type: 'ready', inputSize, isNmsFree });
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
      const t0 = performance.now();
      const inputArray = new Float32Array(msg.buffer);
      const inputTensor = new ort.Tensor('float32', inputArray, [1, 3, inputSize, inputSize]);
      const results = await session.run({ [inputName]: inputTensor });
      const onnxLatencyMs = Math.round((performance.now() - t0) * 100) / 100;

      const outTensor = results[outputName];
      const data = outTensor.data as Float32Array;
      const dims = outTensor.dims;
      const { vw, vh, ratio, dw, dh, confThresh, iouThresh } = msg;

      let decoded: Array<{ bbox: [number, number, number, number]; conf: number; cid: number }> = [];

      if (dims.length === 3 && dims[2] === 6) {
        isNmsFree = true;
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
          const bw = Math.min(vw - x1, Math.max(1, Math.round(w / ratio)));
          const bh = Math.min(vh - y1, Math.max(1, Math.round(h / ratio)));

          rawBoxes.push([x1, y1, bw, bh]);
          rawScores.push(bestScore);
          rawCids.push(bestCid);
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
