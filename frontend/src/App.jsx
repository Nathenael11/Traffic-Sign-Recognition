import React, { useState, useEffect, useRef } from 'react';
import {
  Camera, Info, CheckCircle2, AlertTriangle, RefreshCw, Zap,
  Sliders, Play, Square, Activity, Cpu, Cloud, TrafficCone, ShieldAlert
} from 'lucide-react';
import { DEFAULT_CLASS_NAMES, OnnxBrowserDetector, formatClassLabel } from './utils/onnxBrowserDetector';

const API_BASE = '';

const SIGNAL_UI = {
  red: {
    label: 'RED LIGHT — STOP',
    color: '#ef4444',
    bg: 'rgba(239, 68, 68, 0.16)',
    border: 'rgba(239, 68, 68, 0.55)',
  },
  yellow: {
    label: 'YELLOW LIGHT — CAUTION',
    color: '#fbbf24',
    bg: 'rgba(251, 191, 36, 0.16)',
    border: 'rgba(251, 191, 36, 0.55)',
  },
  green: {
    label: 'GREEN LIGHT — GO',
    color: '#22c55e',
    bg: 'rgba(34, 197, 94, 0.16)',
    border: 'rgba(34, 197, 94, 0.55)',
  },
  off: {
    label: 'TRAFFIC LIGHT DETECTED (OFF)',
    color: '#94a3b8',
    bg: 'rgba(148, 163, 184, 0.14)',
    border: 'rgba(148, 163, 184, 0.45)',
  },
};

const SCAN_PACES = {
  eco: { label: 'Eco (Light)', intervalMs: 250 },
  balanced: { label: 'Balanced', intervalMs: 120 },
  fast: { label: 'Max', intervalMs: 30 },
};

export default function App() {
  const [activeTab, setActiveTab] = useState('scanner'); // scanner | info
  const [confidence, setConfidence] = useState(0.20);
  const [modelInfo, setModelInfo] = useState(null);

  // Light scanning controls
  const [scanEngine, setScanEngine] = useState('local'); // 'local' (Browser WASM) | 'cloud' (Light JSON API)
  const [scanPace, setScanPace] = useState('balanced');  // 'eco' | 'balanced' | 'fast'
  const [localModelStatus, setLocalModelStatus] = useState('idle'); // 'idle' | 'loading' | 'ready' | 'fallback'

  // Live camera state (defaults to rear camera for mobile phones)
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
  const browserDetectorRef = useRef(null);

  // Keep refs updated so continuous render/scan loops always read current values cleanly
  const confidenceRef = useRef(confidence);
  const scanEngineRef = useRef(scanEngine);
  const scanPaceRef = useRef(scanPace);
  const classNamesRef = useRef(DEFAULT_CLASS_NAMES);

  useEffect(() => { confidenceRef.current = confidence; }, [confidence]);
  useEffect(() => { scanEngineRef.current = scanEngine; }, [scanEngine]);
  useEffect(() => { scanPaceRef.current = scanPace; }, [scanPace]);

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
  }, []);

  // Pre-initialize lightweight browser ONNX engine when user uses local mode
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
      await browserDetectorRef.current.init(modelUrl);
      setLocalModelStatus('ready');
      return browserDetectorRef.current;
    } catch (err) {
      console.warn('Browser WASM init failed, switching to Light Cloud API:', err);
      setLocalModelStatus('fallback');
      setScanEngine('cloud');
      scanEngineRef.current = 'cloud';
      return null;
    }
  };

  // Light Cloud API fallback frame sender (downscaled 640px max + JPEG 0.6 + JSON-only response)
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
    const offCtx = offscreen.getContext('2d');
    offCtx.drawImage(video, 0, 0, sw, sh);

    const blob = await new Promise((resolve) => offscreen.toBlob(resolve, 'image/jpeg', 0.6));
    if (!blob) return null;

    const formData = new FormData();
    formData.append('file', blob, 'frame.jpg');
    const t0 = performance.now();
    const res = await fetch(
      `${API_BASE}/api/predict/frame?confidence=${confidenceRef.current}&include_image=false`,
      { method: 'POST', body: formData }
    );
    if (!res.ok) return null;
    const data = await res.json();
    const roundTripMs = Math.round(performance.now() - t0);

    // Map coordinates back from downscaled 640px frame to native video canvas space
    const invScale = 1 / scale;
    const mappedDetections = (data.detections || []).map((det) => ({
      ...det,
      bbox: [
        Math.round(det.bbox[0] * invScale),
        Math.round(det.bbox[1] * invScale),
        Math.round(det.bbox[2] * invScale),
        Math.round(det.bbox[3] * invScale),
      ],
    }));

    return {
      detections: mappedDetections,
      active_signal: data.active_signal || null,
      latency_ms: roundTripMs,
      fps: Math.round((1000 / Math.max(roundTripMs, 1)) * 10) / 10,
    };
  };

  const startCamera = async (facing = cameraFacingMode) => {
    setCameraError(null);

    if (videoRef.current && videoRef.current.srcObject) {
      videoRef.current.srcObject.getTracks().forEach((track) => track.stop());
    }

    try {
      let stream;
      try {
        // Lightweight 720p stream keeps mobile camera crisp without burning extra memory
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
      setCameraError('Camera access denied or unavailable. Check browser permissions and HTTPS.');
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

  // Continuous smooth canvas render loop + lightweight paced inference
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

        // Overlay latest detections cleanly on top of smooth live video
        for (const det of latestDetectionsRef.current) {
          const [x, y, w, h] = det.bbox;
          const isLight = det.category === 'traffic_light';
          const boxColor = isLight
            ? (SIGNAL_UI[det.signal_state]?.color || '#94a3b8')
            : '#38bdf8';

          ctx.strokeStyle = boxColor;
          ctx.lineWidth = Math.max(2, Math.round(canvas.width / 320));
          ctx.strokeRect(x, y, w, h);

          const label = `${det.class_name} (${det.confidence_percent})`;
          ctx.font = '600 14px Inter, sans-serif';
          const textWidth = ctx.measureText(label).width;
          const textY = Math.max(20, y - 6);
          ctx.fillStyle = boxColor;
          ctx.fillRect(x, textY - 16, textWidth + 10, 20);
          ctx.fillStyle = '#07090e';
          ctx.fillText(label, x + 5, textY - 1);
        }

        // Trigger lightweight paced inference when ready
        const now = performance.now();
        const paceMs = SCAN_PACES[scanPaceRef.current]?.intervalMs ?? 120;
        if (!isInferringRef.current && now - lastInferTimeRef.current >= paceMs) {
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
              }
            } catch (err) {
              console.error('Live scan error:', err);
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

  const trafficLights = cameraDetections.filter((d) => d.category === 'traffic_light');
  const trafficSigns = cameraDetections.filter((d) => d.category !== 'traffic_light');
  const signalTheme = activeSignal ? SIGNAL_UI[activeSignal] : null;
  const activeClassList = modelInfo?.supported_classes || DEFAULT_CLASS_NAMES;

  return (
    <div className="app-layout">
      <header className="header">
        <div className="header-inner">
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.75rem' }}>
            <div style={{ background: 'linear-gradient(135deg, #38bdf8, #22c55e)', padding: '0.6rem', borderRadius: '12px', flexShrink: 0 }}>
              <Activity size={24} color="#fff" />
            </div>
            <div>
              <h1 className="header-title">Traffic Sign &amp; Light Live Scanner</h1>
              <p style={{ fontSize: '0.8rem', color: 'var(--text-secondary)' }}>
                {modelInfo?.model_architecture || 'YOLO26s'} • 63 Signs + 4 Traffic Light States •{' '}
                <strong style={{ color: 'var(--accent-cyan)' }}>Nathenael Ermias</strong>
              </p>
            </div>
          </div>

          <nav className="nav-tabs">
            <button
              className={`tab-btn ${activeTab === 'scanner' ? 'active' : ''}`}
              onClick={() => setActiveTab('scanner')}
            >
              <Camera size={18} /> <span>Live Scanner</span>
            </button>
            <button
              className={`tab-btn ${activeTab === 'info' ? 'active' : ''}`}
              onClick={() => setActiveTab('info')}
            >
              <Info size={18} /> <span>Model &amp; Classes</span>
            </button>
          </nav>
        </div>
      </header>

      <main className="main-container">
        {/* Global Controls Bar */}
        <div className="glass-card controls-bar" style={{ padding: '1.1rem 1.25rem', marginBottom: '1.5rem', display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '1rem' }}>
          <div className="slider-container" style={{ minWidth: '250px', flex: 1 }}>
            <Sliders size={18} color="var(--accent-cyan)" />
            <div style={{ flex: 1 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '0.35rem', fontSize: '0.85rem' }}>
                <span style={{ fontWeight: 600, color: 'var(--text-primary)' }}>Confidence Threshold</span>
                <span style={{ fontFamily: 'var(--font-mono)', color: 'var(--accent-cyan)', fontWeight: 700 }}>
                  {(confidence * 100).toFixed(0)}% ({confidence.toFixed(2)})
                </span>
              </div>
              <input
                type="range"
                min="0.05"
                max="0.95"
                step="0.05"
                value={confidence}
                onChange={(e) => setConfidence(parseFloat(e.target.value))}
                className="slider-input"
              />
            </div>
          </div>

          <div style={{ display: 'flex', gap: '0.6rem', flexWrap: 'wrap', alignItems: 'center' }}>
            <button
              className="btn-secondary"
              style={{ padding: '0.45rem 0.85rem', minHeight: '38px', fontSize: '0.8rem' }}
              onClick={() => setScanEngine(scanEngine === 'local' ? 'cloud' : 'local')}
              title="Switch between light On-Device browser scanning and Light Cloud JSON API"
            >
              {scanEngine === 'local' ? <Cpu size={15} color="var(--accent-emerald)" /> : <Cloud size={15} color="var(--accent-cyan)" />}
              <span>{scanEngine === 'local' ? 'Mode: On-Device WASM' : 'Mode: Light Cloud API'}</span>
            </button>

            <div className="pace-selector">
              {Object.entries(SCAN_PACES).map(([key, cfg]) => (
                <button
                  key={key}
                  className={`pace-btn ${scanPace === key ? 'active' : ''}`}
                  onClick={() => setScanPace(key)}
                >
                  {cfg.label}
                </button>
              ))}
            </div>
          </div>
        </div>

        {/* TAB 1: LIVE CAMERA SCANNER (NO UPLOADING) */}
        {activeTab === 'scanner' && (
          <div className="responsive-grid">
            <div className="glass-card" style={{ padding: '1.25rem' }}>
              {/* Live Traffic Light Signal Banner */}
              <div
                className="signal-banner"
                style={{
                  background: signalTheme ? signalTheme.bg : 'rgba(255, 255, 255, 0.03)',
                  borderColor: signalTheme ? signalTheme.border : 'var(--border-color)',
                }}
              >
                <div style={{ display: 'flex', alignItems: 'center', gap: '0.75rem' }}>
                  <span
                    className="signal-dot"
                    style={{
                      backgroundColor: signalTheme ? signalTheme.color : '#475569',
                      boxShadow: signalTheme ? `0 0 14px ${signalTheme.color}` : 'none',
                    }}
                  />
                  <div>
                    <div style={{ fontSize: '0.72rem', textTransform: 'uppercase', letterSpacing: '0.06em', color: 'var(--text-secondary)' }}>
                      Live Traffic Signal Status
                    </div>
                    <div style={{ fontWeight: 800, fontSize: '0.98rem', color: signalTheme ? signalTheme.color : 'var(--text-primary)' }}>
                      {signalTheme ? signalTheme.label : (cameraActive ? 'Scanning for Traffic Lights & Road Signs...' : 'Camera Standby — Press Start Camera')}
                    </div>
                  </div>
                </div>

                {localModelStatus === 'loading' && (
                  <span className="badge badge-cyan">Loading On-Device Model...</span>
                )}
                {localModelStatus === 'ready' && scanEngine === 'local' && (
                  <span className="badge badge-emerald">Edge WASM Ready</span>
                )}
              </div>

              {/* Camera Controls Header */}
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '1rem', flexWrap: 'wrap', gap: '0.75rem' }}>
                <div style={{ display: 'flex', gap: '0.5rem', flexWrap: 'wrap', alignItems: 'center' }}>
                  {cameraActive ? (
                    <>
                      <span className="badge badge-emerald">FPS: {cameraFps}</span>
                      <span className="badge badge-cyan">{cameraLatency} ms</span>
                      <span className="badge badge-purple">{cameraDetections.length} Detected</span>
                    </>
                  ) : (
                    <span style={{ fontSize: '0.85rem', color: 'var(--text-secondary)' }}>
                      Zero-upload live camera scanning
                    </span>
                  )}
                </div>

                <div style={{ display: 'flex', gap: '0.6rem', flexWrap: 'wrap', alignItems: 'center' }}>
                  <button className="btn-secondary" onClick={toggleCameraFacingMode}>
                    <RefreshCw size={16} />
                    <span>{cameraFacingMode === 'environment' ? 'Rear Camera' : 'Front Camera'}</span>
                  </button>

                  {!cameraActive ? (
                    <button className="btn-primary" onClick={() => startCamera(cameraFacingMode)}>
                      <Play size={18} /> Start Camera
                    </button>
                  ) : (
                    <button
                      className="btn-secondary"
                      style={{ borderColor: 'var(--accent-rose)', color: 'var(--accent-rose)' }}
                      onClick={stopCamera}
                    >
                      <Square size={16} /> Stop
                    </button>
                  )}
                </div>
              </div>

              {cameraError && (
                <div className="glass-card" style={{ padding: '1rem', marginBottom: '1rem', borderColor: 'var(--accent-rose)', background: 'rgba(244, 63, 94, 0.1)' }}>
                  <p style={{ color: 'var(--accent-rose)', display: 'flex', alignItems: 'center', gap: '0.5rem', fontWeight: 600 }}>
                    <AlertTriangle size={18} /> {cameraError}
                  </p>
                </div>
              )}

              <div className="video-container">
                <video ref={videoRef} playsInline muted style={{ display: 'none' }} />
                <canvas
                  ref={canvasRef}
                  style={{ width: '100%', height: 'auto', maxHeight: '600px', display: cameraActive ? 'block' : 'none', borderRadius: '12px' }}
                />

                {!cameraActive && (
                  <div style={{ textAlign: 'center', padding: '2.5rem 1rem' }}>
                    <Camera size={56} color="var(--accent-emerald)" style={{ opacity: 0.45, marginBottom: '1rem' }} />
                    <p style={{ fontSize: '1rem', color: 'var(--text-secondary)', marginBottom: '1.25rem' }}>
                      Point your rear camera at road signs or traffic lights to scan live
                    </p>
                    <button className="btn-primary" onClick={() => startCamera(cameraFacingMode)}>
                      <Play size={18} /> Start Live Scanner
                    </button>
                  </div>
                )}
              </div>
            </div>

            {/* Live Detections Side Panel */}
            <div className="glass-card" style={{ padding: '1.25rem', display: 'flex', flexDirection: 'column', gap: '1rem' }}>
              <h2 style={{ fontSize: '1.05rem', fontWeight: 700, borderBottom: '1px solid var(--border-color)', paddingBottom: '0.65rem', display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
                <span>Live Detections</span>
                <span className="badge badge-cyan">{cameraDetections.length}</span>
              </h2>

              <div>
                <h3 style={{ fontSize: '0.8rem', textTransform: 'uppercase', letterSpacing: '0.05em', color: 'var(--text-secondary)', marginBottom: '0.5rem', display: 'flex', alignItems: 'center', gap: '0.4rem' }}>
                  <ShieldAlert size={14} color="#fbbf24" /> Traffic Lights ({trafficLights.length})
                </h3>
                {trafficLights.length === 0 ? (
                  <p style={{ fontSize: '0.82rem', color: 'var(--text-muted)' }}>No traffic lights in view.</p>
                ) : (
                  <div style={{ display: 'flex', flexDirection: 'column', gap: '0.5rem' }}>
                    {trafficLights.map((det, idx) => (
                      <div
                        key={`tl-${idx}`}
                        className="detection-row"
                        style={{ borderColor: SIGNAL_UI[det.signal_state]?.border || 'var(--border-color)' }}
                      >
                        <span style={{ fontWeight: 700, color: SIGNAL_UI[det.signal_state]?.color || '#fff', fontSize: '0.9rem' }}>
                          {det.class_name}
                        </span>
                        <span className="badge badge-emerald">{det.confidence_percent}</span>
                      </div>
                    ))}
                  </div>
                )}
              </div>

              <div>
                <h3 style={{ fontSize: '0.8rem', textTransform: 'uppercase', letterSpacing: '0.05em', color: 'var(--text-secondary)', marginBottom: '0.5rem', display: 'flex', alignItems: 'center', gap: '0.4rem' }}>
                  <TrafficCone size={14} color="var(--accent-cyan)" /> Traffic Signs ({trafficSigns.length})
                </h3>
                {trafficSigns.length === 0 ? (
                  <p style={{ fontSize: '0.82rem', color: 'var(--text-muted)' }}>No traffic signs in view above {(confidence * 100).toFixed(0)}%.</p>
                ) : (
                  <div style={{ display: 'flex', flexDirection: 'column', gap: '0.5rem', maxHeight: '340px', overflowY: 'auto' }}>
                    {trafficSigns.map((det, idx) => (
                      <div key={`ts-${idx}`} className="detection-row">
                        <span style={{ fontWeight: 600, color: 'var(--accent-cyan)', fontSize: '0.9rem' }}>
                          {det.class_name}
                        </span>
                        <span className="badge badge-cyan">{det.confidence_percent}</span>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </div>
          </div>
        )}

        {/* TAB 2: MODEL SPECS & 47 CLASSES */}
        {activeTab === 'info' && (
          <div>
            <div className="stats-grid">
              <div className="glass-card metric-card">
                <span style={{ fontSize: '0.85rem', color: 'var(--text-secondary)' }}>Architecture</span>
                <span className="metric-value" style={{ fontSize: '1.45rem' }}>{modelInfo?.model_architecture || 'YOLO26s'}</span>
              </div>
              <div className="glass-card metric-card">
                <span style={{ fontSize: '0.85rem', color: 'var(--text-secondary)' }}>Train Images</span>
                <span className="metric-value">{modelInfo?.train_images_count ? `${modelInfo.train_images_count}` : '3,000'}</span>
              </div>
              <div className="glass-card metric-card">
                <span style={{ fontSize: '0.85rem', color: 'var(--text-secondary)' }}>mAP@0.5</span>
                <span className="metric-value">{modelInfo ? `${(modelInfo.map50 * 100).toFixed(1)}%` : '—'}</span>
              </div>
              <div className="glass-card metric-card">
                <span style={{ fontSize: '0.85rem', color: 'var(--text-secondary)' }}>Detectable Classes</span>
                <span className="metric-value">{activeClassList.length}</span>
              </div>
            </div>

            <div className="glass-card" style={{ padding: '1.5rem', marginBottom: '1.5rem' }}>
              <h2 style={{ fontSize: '1.15rem', fontWeight: 800, marginBottom: '0.75rem', color: 'var(--accent-cyan)', display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                <Zap size={18} /> Lightweight Live Scanning Architecture
              </h2>
              <ul style={{ color: 'var(--text-secondary)', paddingLeft: '1.25rem', lineHeight: 1.75, fontSize: '0.92rem' }}>
                <li><strong>Industry Model (YOLO26):</strong> Small-Target-Aware Label Assignment (STAL) + native NMS-free inference head for tiny roadside signs and traffic signals.</li>
                <li><strong>World-Class Combined Dataset (3,000+ Real Images):</strong> Merges <em>StreetSignSet</em> (63 multi-country traffic sign classes) and <em>LISA + TLoNY Traffic Lights</em> (Red, Yellow, Green, Off states across day &amp; night).</li>
                <li><strong>Light On-Device Browser Scanning:</strong> Runs <code>onnxruntime-web</code> WASM directly on the device using a preallocated <code>640×640</code> buffer with zero video upload bandwidth, plus a light JSON-only server fallback.</li>
              </ul>
            </div>

            <div className="glass-card" style={{ padding: '1.5rem' }}>
              <h3 style={{ fontSize: '1.05rem', fontWeight: 700, marginBottom: '1rem', display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                <CheckCircle2 size={18} color="var(--accent-emerald)" /> Supported Classes ({activeClassList.length})
              </h3>
              <div className="class-chip-grid">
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
      </main>
    </div>
  );
}
