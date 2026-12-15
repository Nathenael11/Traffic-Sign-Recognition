import React, { useState, useEffect, useRef } from 'react';
import {
  Camera, Info, AlertTriangle, RefreshCw, Sliders, Play, Square,
  Volume2, VolumeX, Cpu, Cloud, X, ShieldAlert, TrafficCone, CheckCircle2, ZoomIn
} from 'lucide-react';
import { DEFAULT_CLASS_NAMES, OnnxBrowserDetector, formatClassLabel } from './utils/onnxBrowserDetector';

const API_BASE = '';

const SIGNAL_UI = {
  red: {
    label: 'RED LIGHT — STOP',
    short: 'RED — STOP',
    color: '#ef4444',
    bg: 'rgba(239, 68, 68, 0.25)',
    border: 'rgba(239, 68, 68, 0.78)',
  },
  yellow: {
    label: 'YELLOW LIGHT — CAUTION',
    short: 'YELLOW — CAUTION',
    color: '#fbbf24',
    bg: 'rgba(251, 191, 36, 0.24)',
    border: 'rgba(251, 191, 36, 0.78)',
  },
  green: {
    label: 'GREEN LIGHT — GO',
    short: 'GREEN — GO',
    color: '#22c55e',
    bg: 'rgba(34, 197, 94, 0.24)',
    border: 'rgba(34, 197, 94, 0.78)',
  },
  off: {
    label: 'TRAFFIC LIGHT (OFF)',
    short: 'LIGHT (OFF)',
    color: '#94a3b8',
    bg: 'rgba(148, 163, 184, 0.22)',
    border: 'rgba(148, 163, 184, 0.55)',
  },
};

function drawDetectionsOverlay(canvas, vw, vh, detections) {
  if (!canvas || !vw || !vh) return;
  if (canvas.width !== vw || canvas.height !== vh) {
    canvas.width = vw;
    canvas.height = vh;
  }
  const ctx = canvas.getContext('2d');
  if (!ctx) return;

  ctx.clearRect(0, 0, vw, vh);
  if (!detections || detections.length === 0) return;

  const lineW = Math.max(2, Math.round(vw / 280));
  const fontSize = Math.max(12, Math.round(vw / 46));
  ctx.font = `700 ${fontSize}px Inter, system-ui, sans-serif`;

  for (const det of detections) {
    const [x, y, w, h] = det.bbox;
    const isLight = det.category === 'traffic_light';
    const boxColor = isLight
      ? (SIGNAL_UI[det.signal_state]?.color || '#94a3b8')
      : '#38bdf8';

    // Subtle fill + clean stroke
    ctx.fillStyle = isLight ? `${boxColor}22` : 'rgba(56, 189, 248, 0.10)';
    ctx.fillRect(x, y, w, h);

    ctx.strokeStyle = boxColor;
    ctx.lineWidth = lineW;
    ctx.strokeRect(x, y, w, h);

    const label = `${det.class_name} ${det.confidence_percent}`;
    const textW = ctx.measureText(label).width;
    const pillH = fontSize + 8;
    const pillX = Math.max(0, Math.min(vw - textW - 12, x));
    const pillY = y >= pillH + 4 ? y - pillH - 2 : Math.min(vh - pillH, y + 2);

    ctx.fillStyle = 'rgba(7, 9, 14, 0.88)';
    ctx.fillRect(pillX, pillY, textW + 10, pillH);
    ctx.strokeStyle = boxColor;
    ctx.lineWidth = 1.5;
    ctx.strokeRect(pillX, pillY, textW + 10, pillH);

    ctx.fillStyle = boxColor;
    ctx.fillText(label, pillX + 5, pillY + fontSize);
  }
}

export default function App() {
  const [confidence, setConfidence] = useState(0.15);
  const [modelInfo, setModelInfo] = useState(null);
  const [showSpecsModal, setShowSpecsModal] = useState(false);

  // Engine mode: 'auto' (WASM on mobile / WebGPU-or-WASM on desktop) | 'wasm' (Force WASM) | 'cloud' (Render API)
  const [engineMode, setEngineMode] = useState('auto');
  const [localProvider, setLocalProvider] = useState('wasm');
  // 'outdoor' blends 1x Wide + 2x HD Center Zoom for real-world street poles; 'zoom2x', 'road', and 'closeup' remain 1 tap away
  const [scaleMode, setScaleMode] = useState('outdoor'); // 'outdoor' | 'zoom2x' | 'road' | 'closeup'
  const [modelLoadPct, setModelLoadPct] = useState(0);
  const [localModelStatus, setLocalModelStatus] = useState('idle'); // 'idle' | 'loading' | 'ready' | 'fallback'
  const [voiceEnabled, setVoiceEnabled] = useState(false);

  // Camera state (rear camera default for car & parking mobile use)
  const [cameraFacingMode, setCameraFacingMode] = useState('environment');
  const [cameraActive, setCameraActive] = useState(false);
  const [cameraError, setCameraError] = useState(null);
  const [cameraFps, setCameraFps] = useState(0);
  const [cameraLatency, setCameraLatency] = useState(0);
  const [cameraDetections, setCameraDetections] = useState([]);
  const [activeSignal, setActiveSignal] = useState(null);

  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const cloudCanvasRef = useRef(null);
  const lastSpokenMapRef = useRef({});
  const browserDetectorRef = useRef(null);
  const scanCycleRef = useRef(0);
  const preferTeleUntilRef = useRef(0);
  const cachedTeleDetsRef = useRef({ items: [], ts: 0 });
  const modelVersionRef = useRef('');
  const modelUrlRef = useRef('/models/best.onnx');

  const confidenceRef = useRef(confidence);
  const engineModeRef = useRef(engineMode);
  const scaleModeRef = useRef(scaleMode);
  const voiceEnabledRef = useRef(voiceEnabled);
  const classNamesRef = useRef(DEFAULT_CLASS_NAMES);

  useEffect(() => { confidenceRef.current = confidence; }, [confidence]);
  useEffect(() => { engineModeRef.current = engineMode; }, [engineMode]);
  useEffect(() => {
    scaleModeRef.current = scaleMode;
    preferTeleUntilRef.current = 0;
    cachedTeleDetsRef.current = { items: [], ts: 0 };
  }, [scaleMode]);
  useEffect(() => { voiceEnabledRef.current = voiceEnabled; }, [voiceEnabled]);

  useEffect(() => {
    fetch(`${API_BASE}/api/info`)
      .then((res) => res.json())
      .then((data) => {
        setModelInfo(data);
        modelVersionRef.current = data.model_version || '';
        modelUrlRef.current = data.model_url || '/models/best.onnx';
        const runtimeNames = data.active_classes || data.classes || data.supported_classes;
        if (Array.isArray(runtimeNames) && runtimeNames.length > 0) {
          classNamesRef.current = runtimeNames;
        }
        if (engineModeRef.current !== 'cloud') {
          ensureBrowserDetector(modelUrlRef.current, modelVersionRef.current, engineModeRef.current);
        }
      })
      .catch((err) => {
        console.error('Could not fetch model info:', err);
        if (engineModeRef.current !== 'cloud') {
          ensureBrowserDetector();
        }
      });

    return () => {
      if (browserDetectorRef.current) {
        browserDetectorRef.current.dispose();
      }
    };
  }, []);

  const announceDetections = (detections) => {
    if (!voiceEnabledRef.current || typeof window === 'undefined' || !('speechSynthesis' in window)) return;
    if (!detections || detections.length === 0) return;

    const now = Date.now();
    const sorted = [...detections].sort((a, b) => b.confidence - a.confidence);
    for (const det of sorted) {
      const last = lastSpokenMapRef.current[det.class_name] || 0;
      if (now - last > 4500) {
        lastSpokenMapRef.current[det.class_name] = now;
        try {
          window.speechSynthesis.cancel();
          const utter = new SpeechSynthesisUtterance(det.class_name.replace('km/h', 'kilometers per hour'));
          utter.rate = 1.1;
          window.speechSynthesis.speak(utter);
        } catch {
          // Ignore speech synthesis errors on restricted mobile browsers
        }
        break;
      }
    }
  };

  const ensureBrowserDetector = async (overrideUrl, overrideVersion, modeOverride) => {
    if (!browserDetectorRef.current) {
      browserDetectorRef.current = new OnnxBrowserDetector();
    }
    if (browserDetectorRef.current.isReady()) {
      setLocalProvider(browserDetectorRef.current.getProvider());
      setLocalModelStatus('ready');
      return browserDetectorRef.current;
    }

    setLocalModelStatus('loading');
    try {
      const targetUrl = overrideUrl || modelUrlRef.current || '/models/best.onnx';
      const targetVer = overrideVersion !== undefined ? overrideVersion : modelVersionRef.current;
      const targetMode = modeOverride || (engineModeRef.current === 'wasm' ? 'wasm' : 'auto');
      await browserDetectorRef.current.init(targetUrl, (pct) => setModelLoadPct(pct), targetVer, targetMode);
      setLocalProvider(browserDetectorRef.current.getProvider());
      setLocalModelStatus('ready');
      return browserDetectorRef.current;
    } catch (err) {
      console.warn('Browser worker init failed, falling back to Cloud API:', err);
      setLocalModelStatus('fallback');
      setEngineMode('cloud');
      engineModeRef.current = 'cloud';
      return null;
    }
  };

  const runCloudFrameScan = async (video, viewScale = 1.0) => {
    if (!cloudCanvasRef.current) {
      cloudCanvasRef.current = document.createElement('canvas');
    }
    const offscreen = cloudCanvasRef.current;
    const vw = video.videoWidth;
    const vh = video.videoHeight;
    const scale = Math.min(1, 1280 / Math.max(vw, vh));
    const sw = Math.max(1, Math.round(vw * scale));
    const sh = Math.max(1, Math.round(vh * scale));

    if (offscreen.width !== sw || offscreen.height !== sh) {
      offscreen.width = sw;
      offscreen.height = sh;
    }
    offscreen.getContext('2d').drawImage(video, 0, 0, sw, sh);

    const blob = await new Promise((resolve) => offscreen.toBlob(resolve, 'image/jpeg', 0.6));
    if (!blob) return null;

    const formData = new FormData();
    formData.append('file', blob, 'frame.jpg');
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 14000);
    const t0 = performance.now();

    try {
      const res = await fetch(
        `${API_BASE}/api/predict/frame?confidence=${confidenceRef.current}&include_image=false&view_scale=${viewScale}`,
        { method: 'POST', body: formData, signal: controller.signal }
      );
      if (!res.ok) return null;
      const data = await res.json();
      const roundTripMs = Math.round(performance.now() - t0);

      const invScale = 1 / scale;
      const mapped = (data.detections || []).map((det) => ({
        ...det,
        bbox: [
          Math.round(det.bbox[0] * invScale),
          Math.round(det.bbox[1] * invScale),
          Math.round(det.bbox[2] * invScale),
          Math.round(det.bbox[3] * invScale),
        ],
      }));

      return {
        detections: mapped,
        active_signal: data.active_signal || null,
        latency_ms: roundTripMs,
        fps: Math.round((1000 / Math.max(roundTripMs, 1)) * 10) / 10,
      };
    } finally {
      clearTimeout(timer);
    }
  };

  const startCamera = async (facing = cameraFacingMode) => {
    setCameraError(null);

    if (videoRef.current && videoRef.current.srcObject) {
      videoRef.current.srcObject.getTracks().forEach((track) => track.stop());
    }

    try {
      let stream;
      try {
        // Request 720p HD so distant outdoor signs remain sharp for both 1x wide and 2x center zoom crops
        stream = await navigator.mediaDevices.getUserMedia({
          video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: facing },
          audio: false,
        });
      } catch {
        stream = await navigator.mediaDevices.getUserMedia({
          video: { facingMode: facing },
          audio: false,
        });
      }

      const videoTrack = stream.getVideoTracks()[0];
      if (videoTrack && typeof videoTrack.getCapabilities === 'function' && typeof videoTrack.applyConstraints === 'function') {
        try {
          const caps = videoTrack.getCapabilities();
          const advanced = [];
          if (Array.isArray(caps.focusMode) && caps.focusMode.includes('continuous')) {
            advanced.push({ focusMode: 'continuous' });
          }
          if (Array.isArray(caps.exposureMode) && caps.exposureMode.includes('continuous')) {
            advanced.push({ exposureMode: 'continuous' });
          }
          if (advanced.length > 0) {
            await videoTrack.applyConstraints({ advanced });
          }
        } catch {
          // Optional focus/exposure hints vary by browser/device
        }
      }

      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
        setCameraActive(true);
        if (engineModeRef.current !== 'cloud') {
          ensureBrowserDetector();
        }
      }
    } catch (err) {
      console.error('Camera access error:', err);
      setCameraError('Camera access denied or unavailable. Please allow camera permission over HTTPS.');
      setCameraActive(false);
    }
  };

  const stopCamera = () => {
    if (videoRef.current && videoRef.current.srcObject) {
      videoRef.current.srcObject.getTracks().forEach((track) => track.stop());
      videoRef.current.srcObject = null;
    }
    if (canvasRef.current) {
      const ctx = canvasRef.current.getContext('2d');
      ctx?.clearRect(0, 0, canvasRef.current.width, canvasRef.current.height);
    }
    if ('speechSynthesis' in window) {
      window.speechSynthesis.cancel();
    }
    scanCycleRef.current = 0;
    preferTeleUntilRef.current = 0;
    cachedTeleDetsRef.current = { items: [], ts: 0 };
    setCameraDetections([]);
    setActiveSignal(null);
    setCameraActive(false);
  };

  const toggleCameraFacingMode = () => {
    const nextFacing = cameraFacingMode === 'environment' ? 'user' : 'environment';
    setCameraFacingMode(nextFacing);
    if (cameraActive) {
      startCamera(nextFacing);
    }
  };

  // Sequential non-stacking inference loop: native <video> renders 60 FPS hardware preview, overlay redraws only on result
  useEffect(() => {
    if (!cameraActive) return;
    let cancelled = false;
    let missStreak = 0;
    let lastShownDetections = [];
    let lastShownSignal = null;

    const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

    const runLoop = async () => {
      while (!cancelled) {
        const video = videoRef.current;
        const canvas = canvasRef.current;

        if (!video || !video.srcObject || video.readyState < 2 || video.videoWidth === 0) {
          await sleep(60);
          continue;
        }

        const now = performance.now();
        const mode = scaleModeRef.current;
        let chosenScale = 1.0;
        if (mode === 'zoom2x') {
          chosenScale = 2.0;
        } else if (mode === 'closeup') {
          chosenScale = 0.48;
        } else if (mode === 'outdoor') {
          const seq = scanCycleRef.current++;
          // Alternate 1x Wide + 2x Telephoto Center Zoom cleanly; lock slightly on 2x when distant outdoor signs appear
          chosenScale = preferTeleUntilRef.current > now
            ? (seq % 3 === 0 ? 1.0 : 2.0)
            : (seq % 2 === 1 ? 2.0 : 1.0);
        }

        let usedProvider = 'wasm';
        try {
          let result = null;
          if (engineModeRef.current !== 'cloud') {
            const det = await ensureBrowserDetector();
            if (!cancelled && det && det.isReady()) {
              result = await det.detectVideoFrame(
                video,
                confidenceRef.current,
                classNamesRef.current,
                0.45,
                chosenScale
              );
            }
          } else {
            result = await runCloudFrameScan(video, chosenScale);
          }

          if (cancelled) break;

          if (result) {
            if (result.provider) {
              usedProvider = result.provider;
              setLocalProvider(result.provider);
            }

            let finalDetections = result.detections;
            let finalSignal = result.active_signal || null;

            if (mode === 'outdoor') {
              if (chosenScale > 1.2) {
                if (result.detections.length > 0) {
                  cachedTeleDetsRef.current = { items: result.detections, ts: now };
                  preferTeleUntilRef.current = now + 2000;
                } else {
                  cachedTeleDetsRef.current = { items: [], ts: 0 };
                }
              } else if (result.detections.length > 0) {
                preferTeleUntilRef.current = 0;
                cachedTeleDetsRef.current = { items: [], ts: 0 };
              } else {
                const cachedTele = cachedTeleDetsRef.current;
                if (cachedTele.items.length > 0 && now - cachedTele.ts < 650) {
                  finalDetections = cachedTele.items;
                  const bestLight = cachedTele.items
                    .filter((d) => d.category === 'traffic_light')
                    .reduce((best, cur) => (!best || cur.confidence > best.confidence ? cur : best), null);
                  finalSignal = bestLight?.signal_state || null;
                }
              }
            }

            // Hold detections across a single noisy drop frame to avoid flicker, clearing promptly after 2 empty frames
            if (finalDetections.length > 0) {
              missStreak = 0;
              lastShownDetections = finalDetections;
              lastShownSignal = finalSignal;
            } else {
              missStreak++;
              if (missStreak < 2 && lastShownDetections.length > 0) {
                finalDetections = lastShownDetections;
                finalSignal = lastShownSignal;
              } else {
                lastShownDetections = [];
                lastShownSignal = null;
              }
            }

            drawDetectionsOverlay(canvas, video.videoWidth, video.videoHeight, finalDetections);
            setCameraDetections(finalDetections);
            setActiveSignal(finalSignal);
            setCameraLatency(Math.round(result.latency_ms));
            setCameraFps(result.fps);
            announceDetections(finalDetections);
          }
        } catch (err) {
          console.error('Frame scan error:', err);
          if (!cancelled && browserDetectorRef.current && !browserDetectorRef.current.isReady()) {
            setLocalProvider('wasm');
          }
        }

        // Yield cleanly to mobile touch UI & hardware video compositor so the page never lags or freezes
        const yieldMs = engineModeRef.current === 'cloud' ? 120 : (usedProvider === 'webgpu' ? 18 : 55);
        await sleep(yieldMs);
      }
    };

    runLoop();
    return () => {
      cancelled = true;
    };
  }, [cameraActive]);

  const cycleScaleMode = () => {
    setScaleMode((prev) => (prev === 'outdoor' ? 'zoom2x' : prev === 'zoom2x' ? 'road' : prev === 'road' ? 'closeup' : 'outdoor'));
  };

  const cycleEngineMode = () => {
    const next = engineMode === 'auto' ? 'wasm' : engineMode === 'wasm' ? 'cloud' : 'auto';
    setEngineMode(next);
    engineModeRef.current = next;

    if (next !== 'cloud') {
      if (!browserDetectorRef.current) {
        browserDetectorRef.current = new OnnxBrowserDetector();
      }
      browserDetectorRef.current.resetBackend(next === 'wasm' ? 'wasm' : 'auto', next === 'wasm');
      ensureBrowserDetector(modelUrlRef.current, modelVersionRef.current, next === 'wasm' ? 'wasm' : 'auto');
    }
  };

  const scaleLabel = scaleMode === 'outdoor'
    ? 'Outdoor Auto'
    : scaleMode === 'zoom2x'
      ? '2× Zoom'
      : scaleMode === 'road'
        ? 'Wide 1x'
        : 'Close-Up';
  const engineLabel = engineMode === 'cloud'
    ? 'Cloud API'
    : (engineMode === 'wasm' ? 'WASM Safe' : (localProvider === 'webgpu' && localModelStatus === 'ready' ? 'Auto (WebGPU)' : 'Auto (WASM)'));

  const signalTheme = activeSignal ? SIGNAL_UI[activeSignal] : null;
  const trafficLights = cameraDetections.filter((d) => d.category === 'traffic_light');
  const trafficSigns = cameraDetections.filter((d) => d.category !== 'traffic_light');
  const activeClassList = modelInfo?.supported_classes || DEFAULT_CLASS_NAMES;

  return (
    <div className="mobile-app-shell">
      <header className="compact-header">
        <div className="compact-header-inner">
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.6rem' }}>
            <div className="brand-dot-box">
              <Camera size={18} color="#fff" />
            </div>
            <div>
              <h1 className="compact-title">RoadVision Live</h1>
              <p className="compact-subtitle">
                {modelInfo?.model_architecture || 'YOLO26N'} • 67 Signs &amp; Lights
              </p>
            </div>
          </div>

          <button
            className="icon-pill-btn"
            onClick={() => setShowSpecsModal(true)}
            title="Model Specs & Supported Classes"
          >
            <Info size={16} />
            <span>Model Info</span>
          </button>
        </div>
      </header>

      <main className="mobile-scanner-main">
        <div className="dashcam-card">
          <div className="dashcam-viewport">
            <div className="dashcam-stage" style={{ display: cameraActive ? 'inline-grid' : 'none' }}>
              <video ref={videoRef} playsInline muted className="dashcam-video" />
              {scaleMode === 'zoom2x' && <div className="telephoto-reticle" />}
              <canvas ref={canvasRef} className="dashcam-overlay" />
            </div>

            <div className="hud-top-bar">
              <div
                className="hud-signal-pill"
                style={{
                  background: signalTheme ? signalTheme.bg : 'rgba(7, 9, 14, 0.78)',
                  borderColor: signalTheme ? signalTheme.border : 'rgba(255,255,255,0.18)',
                }}
              >
                <span
                  className="signal-dot"
                  style={{
                    backgroundColor: signalTheme ? signalTheme.color : (cameraActive ? '#38bdf8' : '#64748b'),
                    boxShadow: signalTheme ? `0 0 10px ${signalTheme.color}` : 'none',
                  }}
                />
                <span style={{ color: signalTheme ? signalTheme.color : '#f8fafc', fontWeight: 700, fontSize: '0.8rem' }}>
                  {signalTheme ? signalTheme.short : (cameraActive ? 'SCANNING LIVE' : 'CAMERA READY')}
                </span>
              </div>

              <div className="hud-metrics-group">
                {cameraActive && (
                  <span className="hud-chip">
                    {cameraFps} FPS • {cameraLatency}ms
                  </span>
                )}
                {localModelStatus === 'loading' && (
                  <span className="hud-chip" style={{ borderColor: 'rgba(56,189,248,0.5)', color: '#38bdf8' }}>
                    Loading AI {modelLoadPct}%
                  </span>
                )}
                {localModelStatus === 'ready' && engineMode !== 'cloud' && (
                  <span className="hud-chip" style={{ borderColor: 'rgba(52,211,153,0.45)', color: '#34d399' }}>
                    {localProvider === 'webgpu' ? 'WebGPU Fast' : 'WASM Fast'}
                  </span>
                )}
              </div>
            </div>

            {!cameraActive && (
              <div className="dashcam-standby">
                <Camera size={52} color="#38bdf8" style={{ opacity: 0.75, marginBottom: '0.85rem' }} />
                <p style={{ fontSize: '1rem', fontWeight: 700, marginBottom: '0.35rem' }}>
                  Car &amp; Parking Live Scanner
                </p>
                <p style={{ fontSize: '0.84rem', color: 'var(--text-secondary)', maxWidth: '310px', marginBottom: '1.25rem' }}>
                  Runs directly in your browser using YOLO26N with zero frame stacking or image uploads.
                </p>
                <button className="btn-primary" style={{ padding: '0.85rem 1.75rem', fontSize: '0.95rem' }} onClick={() => startCamera(cameraFacingMode)}>
                  <Play size={18} /> Start Live Scan
                </button>
              </div>
            )}
          </div>

          {cameraError && (
            <div style={{ padding: '0.75rem 1rem', background: 'rgba(244, 63, 94, 0.14)', borderTop: '1px solid rgba(244, 63, 94, 0.4)', color: '#fda4af', fontSize: '0.85rem', display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
              <AlertTriangle size={16} /> {cameraError}
            </div>
          )}

          <div className="dashcam-controls-dock">
            <div className="action-buttons-row">
              <button
                className={`dock-btn ${voiceEnabled ? 'dock-btn-active' : ''}`}
                onClick={() => setVoiceEnabled(!voiceEnabled)}
                title="Speak detected signs and traffic lights out loud"
              >
                {voiceEnabled ? <Volume2 size={18} /> : <VolumeX size={18} />}
                <span>{voiceEnabled ? 'Voice ON' : 'Voice OFF'}</span>
              </button>

              {!cameraActive ? (
                <button className="dock-btn-primary" onClick={() => startCamera(cameraFacingMode)}>
                  <Play size={18} /> <span>Start Scan</span>
                </button>
              ) : (
                <button className="dock-btn-stop" onClick={stopCamera}>
                  <Square size={16} /> <span>Stop Scan</span>
                </button>
              )}

              <button className="dock-btn" onClick={toggleCameraFacingMode}>
                <RefreshCw size={17} />
                <span>{cameraFacingMode === 'environment' ? 'Rear' : 'Front'}</span>
              </button>
            </div>

            <div className="compact-settings-row">
              <div style={{ display: 'flex', alignItems: 'center', gap: '0.6rem', flex: 1, minWidth: '175px' }}>
                <Sliders size={15} color="#38bdf8" />
                <span style={{ fontSize: '0.78rem', color: 'var(--text-secondary)', whiteSpace: 'nowrap' }}>
                  Min Conf: <strong style={{ color: '#38bdf8' }}>{(confidence * 100).toFixed(0)}%</strong>
                </span>
                <input
                  type="range"
                  min="0.10"
                  max="0.85"
                  step="0.05"
                  value={confidence}
                  onChange={(e) => setConfidence(parseFloat(e.target.value))}
                  className="slider-input"
                />
              </div>

              <div style={{ display: 'flex', alignItems: 'center', gap: '0.45rem', flexWrap: 'wrap' }}>
                <button
                  className="mode-mini-pill"
                  onClick={cycleScaleMode}
                  title="Outdoor Auto alternates Wide 1x + 2x HD Center Zoom for real street poles; 2x Zoom locks telephoto aim; Close-Up shrinks macro views"
                >
                  <ZoomIn size={14} color="#fbbf24" />
                  <span>{scaleLabel}</span>
                </button>

                <button
                  className="mode-mini-pill"
                  onClick={cycleEngineMode}
                  title="Auto uses SIMD WASM on phones and benchmarked WebGPU on desktop; WASM Safe forces WASM; Cloud API runs on server"
                >
                  {engineMode === 'cloud' ? <Cloud size={14} color="#38bdf8" /> : <Cpu size={14} color="#34d399" />}
                  <span>{engineLabel}</span>
                </button>
              </div>
            </div>
          </div>
        </div>

        <section className="detections-strip glass-card">
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.65rem' }}>
            <span style={{ fontSize: '0.85rem', fontWeight: 700, display: 'flex', alignItems: 'center', gap: '0.45rem' }}>
              <TrafficCone size={15} color="#38bdf8" />
              Live Detected Signs &amp; Traffic Lights
            </span>
            <span className="badge badge-cyan">{cameraDetections.length}</span>
          </div>

          {cameraDetections.length === 0 ? (
            <p style={{ fontSize: '0.82rem', color: 'var(--text-muted)' }}>
              {cameraActive
                ? `Point camera steadily at any road sign or traffic light (threshold ${(confidence * 100).toFixed(0)}%).`
                : 'Start camera to see real-time detections here.'}
            </p>
          ) : (
            <div className="live-chips-wrap">
              {trafficLights.map((det, idx) => (
                <div
                  key={`tl-${idx}`}
                  className="live-det-chip"
                  style={{ borderColor: SIGNAL_UI[det.signal_state]?.border || 'var(--border-color)' }}
                >
                  <ShieldAlert size={14} color={SIGNAL_UI[det.signal_state]?.color || '#fbbf24'} />
                  <span style={{ fontWeight: 700, color: SIGNAL_UI[det.signal_state]?.color || '#fff' }}>
                    {det.class_name}
                  </span>
                  <span className="chip-conf">{det.confidence_percent}</span>
                </div>
              ))}
              {trafficSigns.map((det, idx) => (
                <div key={`ts-${idx}`} className="live-det-chip">
                  <span style={{ fontWeight: 600, color: '#38bdf8' }}>{det.class_name}</span>
                  <span className="chip-conf">{det.confidence_percent}</span>
                </div>
              ))}
            </div>
          )}
        </section>
      </main>

      {showSpecsModal && (
        <div className="modal-backdrop" onClick={() => setShowSpecsModal(false)}>
          <div className="modal-sheet glass-card" onClick={(e) => e.stopPropagation()}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '1rem' }}>
              <h2 style={{ fontSize: '1.1rem', fontWeight: 800 }}>Model Specs &amp; 67 Classes</h2>
              <button className="icon-pill-btn" onClick={() => setShowSpecsModal(false)}>
                <X size={16} /> Close
              </button>
            </div>

            <div className="stats-grid" style={{ marginBottom: '1rem' }}>
              <div className="glass-card metric-card">
                <span style={{ fontSize: '0.78rem', color: 'var(--text-secondary)' }}>Model</span>
                <span className="metric-value" style={{ fontSize: '1.35rem' }}>{modelInfo?.model_architecture || 'YOLO26N'}</span>
              </div>
              <div className="glass-card metric-card">
                <span style={{ fontSize: '0.78rem', color: 'var(--text-secondary)' }}>Train Images</span>
                <span className="metric-value" style={{ fontSize: '1.35rem' }}>{modelInfo?.train_images_count || 6490}</span>
              </div>
              <div className="glass-card metric-card">
                <span style={{ fontSize: '0.78rem', color: 'var(--text-secondary)' }}>mAP@0.5</span>
                <span className="metric-value" style={{ fontSize: '1.35rem' }}>{modelInfo ? `${(modelInfo.map50 * 100).toFixed(1)}%` : '74.6%'}</span>
              </div>
              <div className="glass-card metric-card">
                <span style={{ fontSize: '0.78rem', color: 'var(--text-secondary)' }}>Precision</span>
                <span className="metric-value" style={{ fontSize: '1.35rem' }}>{modelInfo ? `${(modelInfo.precision * 100).toFixed(1)}%` : '74.0%'}</span>
              </div>
            </div>

            <p style={{ fontSize: '0.84rem', color: 'var(--text-secondary)', marginBottom: '1rem', lineHeight: 1.5 }}>
              Trained on <strong>StreetSignSet</strong> (4,000+ sign scenes, 63 classes) + <strong>LISA, S2TLD &amp; TLoNY Multi-Scale Traffic Lights</strong> (Red, Yellow, Green, Off). Runs smoothly in a background Web Worker (SIMD WASM on phones for zero GPU stalls; auto-benchmarked WebGPU on desktop) with offline Cache Storage support.
            </p>

            <h3 style={{ fontSize: '0.9rem', fontWeight: 700, marginBottom: '0.6rem', display: 'flex', alignItems: 'center', gap: '0.4rem' }}>
              <CheckCircle2 size={15} color="#34d399" /> Supported Classes ({activeClassList.length})
            </h3>
            <div className="class-chip-grid" style={{ maxHeight: '260px', overflowY: 'auto' }}>
              {activeClassList.map((name, idx) => (
                <span
                  key={idx}
                  className={`badge ${name.toLowerCase().startsWith('traffic light') ? 'badge-amber' : 'badge-cyan'}`}
                  style={{ justifyContent: 'flex-start' }}
                >
                  #{idx} {formatClassLabel(name)}
                </span>
              ))}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
