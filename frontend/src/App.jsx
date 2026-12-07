import React, { useState, useEffect, useRef } from 'react';
import {
  Camera, Info, AlertTriangle, RefreshCw, Sliders, Play, Square,
  Volume2, VolumeX, Cpu, Cloud, X, ShieldAlert, TrafficCone, CheckCircle2
} from 'lucide-react';
import { DEFAULT_CLASS_NAMES, OnnxBrowserDetector, formatClassLabel } from './utils/onnxBrowserDetector';

const API_BASE = '';

const SIGNAL_UI = {
  red: {
    label: 'RED LIGHT — STOP',
    short: 'RED — STOP',
    color: '#ef4444',
    bg: 'rgba(239, 68, 68, 0.22)',
    border: 'rgba(239, 68, 68, 0.7)',
  },
  yellow: {
    label: 'YELLOW LIGHT — CAUTION',
    short: 'YELLOW — CAUTION',
    color: '#fbbf24',
    bg: 'rgba(251, 191, 36, 0.22)',
    border: 'rgba(251, 191, 36, 0.7)',
  },
  green: {
    label: 'GREEN LIGHT — GO',
    short: 'GREEN — GO',
    color: '#22c55e',
    bg: 'rgba(34, 197, 94, 0.22)',
    border: 'rgba(34, 197, 94, 0.7)',
  },
  off: {
    label: 'TRAFFIC LIGHT (OFF)',
    short: 'LIGHT (OFF)',
    color: '#94a3b8',
    bg: 'rgba(148, 163, 184, 0.2)',
    border: 'rgba(148, 163, 184, 0.5)',
  },
};

export default function App() {
  const [confidence, setConfidence] = useState(0.25);
  const [modelInfo, setModelInfo] = useState(null);
  const [showSpecsModal, setShowSpecsModal] = useState(false);

  // Scanning engine ('local' = On-Device Web Worker WASM, 'cloud' = Light Cloud fallback)
  const [scanEngine, setScanEngine] = useState('local');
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
  const renderLoopRef = useRef(null);
  const latestDetectionsRef = useRef([]);
  const isInferringRef = useRef(false);
  const lastInferTimeRef = useRef(0);
  const lastSpokenMapRef = useRef({});
  const browserDetectorRef = useRef(null);

  const confidenceRef = useRef(confidence);
  const scanEngineRef = useRef(scanEngine);
  const voiceEnabledRef = useRef(voiceEnabled);
  const classNamesRef = useRef(DEFAULT_CLASS_NAMES);

  useEffect(() => { confidenceRef.current = confidence; }, [confidence]);
  useEffect(() => { scanEngineRef.current = scanEngine; }, [scanEngine]);
  useEffect(() => { voiceEnabledRef.current = voiceEnabled; }, [voiceEnabled]);

  useEffect(() => {
    fetch(`${API_BASE}/api/info`)
      .then((res) => res.json())
      .then((data) => {
        setModelInfo(data);
        const runtimeNames = data.active_classes || data.classes || data.supported_classes;
        if (Array.isArray(runtimeNames) && runtimeNames.length > 0) {
          classNamesRef.current = runtimeNames;
        }
      })
      .catch((err) => console.error('Could not fetch model info:', err));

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
    // Speak highest confidence detection not spoken in the last 4.5 seconds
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

  const ensureBrowserDetector = async () => {
    if (!browserDetectorRef.current) {
      browserDetectorRef.current = new OnnxBrowserDetector();
    }
    if (browserDetectorRef.current.isReady()) {
      setLocalModelStatus('ready');
      return browserDetectorRef.current;
    }

    setLocalModelStatus('loading');
    try {
      const modelUrl = modelInfo?.model_url || '/models/best.onnx';
      await browserDetectorRef.current.init(modelUrl, (pct) => setModelLoadPct(pct));
      setLocalModelStatus('ready');
      return browserDetectorRef.current;
    } catch (err) {
      console.warn('Browser WASM worker init failed, falling back to Cloud API:', err);
      setLocalModelStatus('fallback');
      setScanEngine('cloud');
      scanEngineRef.current = 'cloud';
      return null;
    }
  };

  // Light Cloud API fallback with AbortController timeout so requests never stack
  const runCloudFrameScan = async (video) => {
    if (!cloudCanvasRef.current) {
      cloudCanvasRef.current = document.createElement('canvas');
    }
    const offscreen = cloudCanvasRef.current;
    const vw = video.videoWidth;
    const vh = video.videoHeight;
    const scale = Math.min(1, 640 / Math.max(vw, vh));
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
        `${API_BASE}/api/predict/frame?confidence=${confidenceRef.current}&include_image=false`,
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
        stream = await navigator.mediaDevices.getUserMedia({
          video: { width: { ideal: 960 }, height: { ideal: 540 }, facingMode: facing },
          audio: false,
        });
      } catch {
        stream = await navigator.mediaDevices.getUserMedia({
          video: { facingMode: facing },
          audio: false,
        });
      }

      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
        setCameraActive(true);
        if (scanEngineRef.current === 'local') {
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
    if (renderLoopRef.current) {
      cancelAnimationFrame(renderLoopRef.current);
    }
    if ('speechSynthesis' in window) {
      window.speechSynthesis.cancel();
    }
    latestDetectionsRef.current = [];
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

  // Smooth 60 FPS video render + non-blocking worker inference
  useEffect(() => {
    if (!cameraActive) return;
    let cancelled = false;

    const tick = () => {
      if (cancelled) return;
      const video = videoRef.current;
      const canvas = canvasRef.current;

      if (video && canvas && video.readyState >= 2 && video.videoWidth > 0) {
        if (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight) {
          canvas.width = video.videoWidth;
          canvas.height = video.videoHeight;
        }
        const ctx = canvas.getContext('2d');
        ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

        for (const det of latestDetectionsRef.current) {
          const [x, y, w, h] = det.bbox;
          const isLight = det.category === 'traffic_light';
          const boxColor = isLight
            ? (SIGNAL_UI[det.signal_state]?.color || '#94a3b8')
            : '#38bdf8';

          ctx.strokeStyle = boxColor;
          ctx.lineWidth = Math.max(2, Math.round(canvas.width / 300));
          ctx.strokeRect(x, y, w, h);

          const label = `${det.class_name} ${det.confidence_percent}`;
          ctx.font = '700 14px Inter, sans-serif';
          const textW = ctx.measureText(label).width;
          const textY = Math.max(22, y - 6);
          ctx.fillStyle = boxColor;
          ctx.fillRect(x, textY - 17, textW + 10, 21);
          ctx.fillStyle = '#07090e';
          ctx.fillText(label, x + 5, textY - 2);
        }

        const now = performance.now();
        if (!isInferringRef.current && now - lastInferTimeRef.current >= 90) {
          isInferringRef.current = true;
          lastInferTimeRef.current = now;

          (async () => {
            try {
              let result = null;
              if (scanEngineRef.current === 'local') {
                const det = await ensureBrowserDetector();
                if (det && det.isReady()) {
                  result = await det.detectVideoFrame(
                    video,
                    confidenceRef.current,
                    classNamesRef.current
                  );
                }
              } else {
                result = await runCloudFrameScan(video);
              }

              if (!cancelled && result) {
                latestDetectionsRef.current = result.detections;
                setCameraDetections(result.detections);
                setActiveSignal(result.active_signal || null);
                setCameraLatency(Math.round(result.latency_ms));
                setCameraFps(result.fps);
                announceDetections(result.detections);
              }
            } catch (err) {
              console.error('Frame scan error:', err);
            } finally {
              isInferringRef.current = false;
            }
          })();
        }
      }

      renderLoopRef.current = requestAnimationFrame(tick);
    };

    renderLoopRef.current = requestAnimationFrame(tick);
    return () => {
      cancelled = true;
      if (renderLoopRef.current) cancelAnimationFrame(renderLoopRef.current);
    };
  }, [cameraActive]);

  const signalTheme = activeSignal ? SIGNAL_UI[activeSignal] : null;
  const trafficLights = cameraDetections.filter((d) => d.category === 'traffic_light');
  const trafficSigns = cameraDetections.filter((d) => d.category !== 'traffic_light');
  const activeClassList = modelInfo?.supported_classes || DEFAULT_CLASS_NAMES;

  return (
    <div className="mobile-app-shell">
      {/* Compact Top App Bar */}
      <header className="compact-header">
        <div className="compact-header-inner">
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.6rem' }}>
            <div className="brand-dot-box">
              <Camera size={18} color="#fff" />
            </div>
            <div>
              <h1 className="compact-title">RoadVision Live</h1>
              <p className="compact-subtitle">
                {modelInfo?.model_architecture || 'YOLO26S'} • 67 Signs &amp; Lights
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

      {/* Main Live Camera Viewport */}
      <main className="mobile-scanner-main">
        <div className="dashcam-card">
          {/* Live Viewport Container */}
          <div className="dashcam-viewport">
            <video ref={videoRef} playsInline muted style={{ display: 'none' }} />
            <canvas
              ref={canvasRef}
              className="dashcam-canvas"
              style={{ display: cameraActive ? 'block' : 'none' }}
            />

            {/* Floating Top HUD Overlay */}
            <div className="hud-top-bar">
              <div
                className="hud-signal-pill"
                style={{
                  background: signalTheme ? signalTheme.bg : 'rgba(7, 9, 14, 0.72)',
                  borderColor: signalTheme ? signalTheme.border : 'rgba(255,255,255,0.16)',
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
                    Caching AI {modelLoadPct}%
                  </span>
                )}
                {localModelStatus === 'ready' && scanEngine === 'local' && (
                  <span className="hud-chip" style={{ borderColor: 'rgba(52,211,153,0.45)', color: '#34d399' }}>
                    On-Device Ready
                  </span>
                )}
              </div>
            </div>

            {!cameraActive && (
              <div className="dashcam-standby">
                <Camera size={52} color="#38bdf8" style={{ opacity: 0.7, marginBottom: '0.85rem' }} />
                <p style={{ fontSize: '1rem', fontWeight: 700, marginBottom: '0.35rem' }}>
                  Car &amp; Parking Live Scanner
                </p>
                <p style={{ fontSize: '0.84rem', color: 'var(--text-secondary)', maxWidth: '300px', marginBottom: '1.25rem' }}>
                  Uses your rear camera locally in your browser with zero lag or image uploads.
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

          {/* Thumb-Friendly Bottom Action Dock */}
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

            {/* Compact Slider & Engine Mode */}
            <div className="compact-settings-row">
              <div style={{ display: 'flex', alignItems: 'center', gap: '0.6rem', flex: 1, minWidth: '180px' }}>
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

              <button
                className="mode-mini-pill"
                onClick={() => setScanEngine(scanEngine === 'local' ? 'cloud' : 'local')}
                title="On-Device Worker runs locally on your phone; Cloud API runs on Render server"
              >
                {scanEngine === 'local' ? <Cpu size={14} color="#34d399" /> : <Cloud size={14} color="#38bdf8" />}
                <span>{scanEngine === 'local' ? 'On-Device (Fast)' : 'Cloud Fallback'}</span>
              </button>
            </div>
          </div>
        </div>

        {/* Live Detections Strip (Clean & Mobile Readable) */}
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

      {/* Optional Slide-Over Modal for Instructor Model Specs */}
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
                <span className="metric-value" style={{ fontSize: '1.35rem' }}>{modelInfo?.model_architecture || 'YOLO26S'}</span>
              </div>
              <div className="glass-card metric-card">
                <span style={{ fontSize: '0.78rem', color: 'var(--text-secondary)' }}>Train Images</span>
                <span className="metric-value" style={{ fontSize: '1.35rem' }}>{modelInfo?.train_images_count || 3000}</span>
              </div>
              <div className="glass-card metric-card">
                <span style={{ fontSize: '0.78rem', color: 'var(--text-secondary)' }}>mAP@0.5</span>
                <span className="metric-value" style={{ fontSize: '1.35rem' }}>{modelInfo ? `${(modelInfo.map50 * 100).toFixed(1)}%` : '73.1%'}</span>
              </div>
              <div className="glass-card metric-card">
                <span style={{ fontSize: '0.78rem', color: 'var(--text-secondary)' }}>Precision</span>
                <span className="metric-value" style={{ fontSize: '1.35rem' }}>{modelInfo ? `${(modelInfo.precision * 100).toFixed(1)}%` : '81.0%'}</span>
              </div>
            </div>

            <p style={{ fontSize: '0.84rem', color: 'var(--text-secondary)', marginBottom: '1rem', lineHeight: 1.5 }}>
              Trained on <strong>StreetSignSet</strong> (63 sign classes) + <strong>LISA &amp; TLoNY Traffic Lights</strong> (Red, Yellow, Green, Off). Runs inside a background Web Worker using ONNX Runtime Web WASM and caches locally for offline-grade responsiveness in cars and parking lots.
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
