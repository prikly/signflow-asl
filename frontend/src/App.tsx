import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Header } from "./components/Header";
import { CameraStage } from "./components/CameraStage";
import { TranscriptPanel, type SentenceRecord } from "./components/TranscriptPanel";
import { ControlsBar } from "./components/ControlsBar";
import { ASLReferenceModal } from "./components/ASLReferenceModal";
import { ModelMetricsModal, type ModelMetadata } from "./components/ModelMetricsModal";
import { tuplesToLandmarks, type Landmark } from "./ml/features";
import { ASLOnnxPredictor, type PredictionResult } from "./ml/onnxPredictor";
import { HandTracker, drawHandSkeleton } from "./ml/handTracker";
import { DEMO_SEQUENCE_WORDS, SAMPLE_LANDMARKS } from "./ml/sampleLandmarks";
import { correctWord, polishSentence, suggestWords } from "./nlp/sentenceBuilder";

function playCommitChime(): void {
  try {
    const ctx = new AudioContext();
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = "sine";
    osc.frequency.setValueAtTime(660, ctx.currentTime);
    osc.frequency.exponentialRampToValueAtTime(880, ctx.currentTime + 0.08);
    gain.gain.setValueAtTime(0.06, ctx.currentTime);
    gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.14);
    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start();
    osc.stop(ctx.currentTime + 0.15);
  } catch {
    // Audio playback optional
  }
}

export default function App() {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const trackerRef = useRef<HandTracker | null>(null);
  const predictorRef = useRef<ASLOnnxPredictor | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const rafRef = useRef<number | null>(null);
  const demoTimerRef = useRef<number | null>(null);

  // Dwell-hold & auto-space state machine refs (avoids React render lag in animation loop)
  const holdRef = useRef<{
    letter: string | null;
    startedAt: number;
    committed: boolean;
    lastCommittedLetter: string | null;
    lastCommittedAt: number;
    lastHandSeenAt: number;
    autoSpaced: boolean;
  }>({
    letter: null,
    startedAt: 0,
    committed: false,
    lastCommittedLetter: null,
    lastCommittedAt: 0,
    lastHandSeenAt: performance.now(),
    autoSpaced: false,
  });

  const [loadingModels, setLoadingModels] = useState(true);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [cameraError, setCameraError] = useState<string | null>(null);
  const [metadata, setMetadata] = useState<ModelMetadata | null>(null);

  const [cameraActive, setCameraActive] = useState(false);
  const [demoActive, setDemoActive] = useState(false);
  const [demoLabel, setDemoLabel] = useState<string | null>(null);
  const [fps, setFps] = useState(0);
  const [handDetected, setHandDetected] = useState(false);
  const [prediction, setPrediction] = useState<PredictionResult | null>(null);
  const [holdProgress, setHoldProgress] = useState(0);
  const [autoSpaceProgress, setAutoSpaceProgress] = useState(0);
  const [justCommitted, setJustCommitted] = useState(false);

  // Sentence state
  const [currentWord, setCurrentWord] = useState("");
  const [sentenceWords, setSentenceWords] = useState<string[]>([]);
  const [history, setHistory] = useState<SentenceRecord[]>([]);

  // Settings
  const [showSettings, setShowSettings] = useState(false);
  const [showGuide, setShowGuide] = useState(false);
  const [showMetrics, setShowMetrics] = useState(false);
  const [holdDurationMs, setHoldDurationMs] = useState(850);
  const [confidenceThreshold, setConfidenceThreshold] = useState(0.6);
  const [autoSpaceMs, setAutoSpaceMs] = useState(1300);
  const [mirrorCamera, setMirrorCamera] = useState(true);
  const [showSkeleton, setShowSkeleton] = useState(true);
  const [soundEnabled, setSoundEnabled] = useState(true);
  const [autoSpeak, setAutoSpeak] = useState(false);

  // Keep latest settings accessible inside RAF loop
  const settingsRef = useRef({
    holdDurationMs,
    confidenceThreshold,
    autoSpaceMs,
    mirrorCamera,
    showSkeleton,
    soundEnabled,
  });
  settingsRef.current = {
    holdDurationMs,
    confidenceThreshold,
    autoSpaceMs,
    mirrorCamera,
    showSkeleton,
    soundEnabled,
  };

  const currentWordRef = useRef(currentWord);
  currentWordRef.current = currentWord;
  const sentenceWordsRef = useRef(sentenceWords);
  sentenceWordsRef.current = sentenceWords;

  // Derived NLP outputs
  const suggestions = useMemo(() => suggestWords(currentWord, 4), [currentWord]);
  const liveSentence = useMemo(
    () => polishSentence(sentenceWords, currentWord, false),
    [sentenceWords, currentWord]
  );

  // Redirect http://0.0.0.0 -> http://localhost so browser exposes getUserMedia camera API
  useEffect(() => {
    if (typeof window !== "undefined" && window.location.hostname === "0.0.0.0") {
      window.location.replace(window.location.href.replace("://0.0.0.0", "://localhost"));
    }
  }, []);

  // Load MediaPipe + ONNX + Metadata on mount
  useEffect(() => {
    let cancelled = false;
    async function init() {
      try {
        const tracker = new HandTracker();
        const predictor = new ASLOnnxPredictor();
        await Promise.all([
          tracker.load(),
          predictor.load("/models/asl_landmark_net.onnx"),
          fetch("/models/model_metadata.json")
            .then((r) => (r.ok ? r.json() : null))
            .then((data) => {
              if (!cancelled && data) setMetadata(data);
            })
            .catch(() => null),
        ]);
        if (cancelled) {
          tracker.dispose();
          return;
        }
        trackerRef.current = tracker;
        predictorRef.current = predictor;
        setLoadingModels(false);
      } catch (err) {
        if (!cancelled) {
          setLoadError(
            err instanceof Error ? err.message : "Failed to initialize ONNX/MediaPipe models."
          );
          setLoadingModels(false);
        }
      }
    }
    init();
    return () => {
      cancelled = true;
      if (rafRef.current) cancelAnimationFrame(rafRef.current);
      if (demoTimerRef.current) window.clearTimeout(demoTimerRef.current);
      streamRef.current?.getTracks().forEach((t) => t.stop());
      trackerRef.current?.dispose();
    };
  }, []);

  const speakText = useCallback((text: string) => {
    if (!text || typeof window === "undefined" || !("speechSynthesis" in window)) return;
    window.speechSynthesis.cancel();
    const utter = new SpeechSynthesisUtterance(text);
    utter.rate = 0.96;
    window.speechSynthesis.speak(utter);
  }, []);

  const triggerCommitFlash = useCallback(() => {
    setJustCommitted(true);
    if (settingsRef.current.soundEnabled) playCommitChime();
    window.setTimeout(() => setJustCommitted(false), 380);
  }, []);

  const commitWord = useCallback(() => {
    const raw = currentWordRef.current.trim();
    if (!raw) return;
    const fixed = correctWord(raw);
    setSentenceWords((prev) => [...prev, fixed]);
    setCurrentWord("");
  }, []);

  const acceptSuggestion = useCallback((word: string) => {
    setSentenceWords((prev) => [...prev, word]);
    setCurrentWord("");
    predictorRef.current?.resetSmoothing();
  }, []);

  const handleBackspace = useCallback(() => {
    if (currentWordRef.current.length > 0) {
      setCurrentWord((prev) => prev.slice(0, -1));
    } else if (sentenceWordsRef.current.length > 0) {
      setSentenceWords((prev) => prev.slice(0, -1));
    }
  }, []);

  const handleFinishSentence = useCallback(() => {
    const words = currentWordRef.current.trim()
      ? [...sentenceWordsRef.current, correctWord(currentWordRef.current)]
      : [...sentenceWordsRef.current];
    if (words.length === 0) return;
    const polished = polishSentence(words, "", true);
    const stamp = new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
    setHistory((prev) => [{ id: crypto.randomUUID(), text: polished, timestamp: stamp }, ...prev]);
    if (autoSpeak) speakText(polished);
    setSentenceWords([]);
    setCurrentWord("");
  }, [autoSpeak, speakText]);

  const handleClearAll = useCallback(() => {
    setCurrentWord("");
    setSentenceWords([]);
    predictorRef.current?.resetSmoothing();
  }, []);

  // Keyboard shortcuts
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement) return;
      if (showGuide || showMetrics) return;
      if (e.code === "Space") {
        e.preventDefault();
        commitWord();
      } else if (e.code === "Backspace") {
        e.preventDefault();
        handleBackspace();
      } else if (e.code === "Enter") {
        e.preventDefault();
        handleFinishSentence();
      } else if (e.code === "Escape") {
        handleClearAll();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [commitWord, handleBackspace, handleFinishSentence, handleClearAll, showGuide, showMetrics]);

  const stopDemo = useCallback(() => {
    if (demoTimerRef.current) {
      window.clearTimeout(demoTimerRef.current);
      demoTimerRef.current = null;
    }
    setDemoActive(false);
    setDemoLabel(null);
    setHandDetected(false);
    setHoldProgress(0);
    const canvas = canvasRef.current;
    if (canvas) {
      const ctx = canvas.getContext("2d");
      ctx?.clearRect(0, 0, canvas.width, canvas.height);
    }
  }, []);

  const stopCamera = useCallback(() => {
    if (rafRef.current) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
    streamRef.current?.getTracks().forEach((t) => t.stop());
    streamRef.current = null;
    if (videoRef.current) videoRef.current.srcObject = null;
    setCameraActive(false);
    setHandDetected(false);
    setHoldProgress(0);
    setAutoSpaceProgress(0);
    setFps(0);
    predictorRef.current?.resetSmoothing();
    const canvas = canvasRef.current;
    if (canvas) {
      const ctx = canvas.getContext("2d");
      ctx?.clearRect(0, 0, canvas.width, canvas.height);
    }
  }, []);

  const startCamera = useCallback(async () => {
    stopDemo();
    setCameraError(null);
    try {
      const legacyGetUserMedia = (
        navigator as Navigator & {
          webkitGetUserMedia?: (
            c: MediaStreamConstraints,
            ok: (s: MediaStream) => void,
            err: (e: unknown) => void
          ) => void;
          mozGetUserMedia?: (
            c: MediaStreamConstraints,
            ok: (s: MediaStream) => void,
            err: (e: unknown) => void
          ) => void;
        }
      );

      let getUserMediaFn: ((c: MediaStreamConstraints) => Promise<MediaStream>) | null = null;
      if (navigator.mediaDevices && typeof navigator.mediaDevices.getUserMedia === "function") {
        getUserMediaFn = (c) => navigator.mediaDevices.getUserMedia(c);
      } else if (typeof legacyGetUserMedia.webkitGetUserMedia === "function") {
        getUserMediaFn = (c) =>
          new Promise((resolve, reject) =>
            legacyGetUserMedia.webkitGetUserMedia!(c, resolve, reject)
          );
      } else if (typeof legacyGetUserMedia.mozGetUserMedia === "function") {
        getUserMediaFn = (c) =>
          new Promise((resolve, reject) =>
            legacyGetUserMedia.mozGetUserMedia!(c, resolve, reject)
          );
      }

      if (!getUserMediaFn) {
        if (typeof window !== "undefined" && !window.isSecureContext) {
          throw new Error(
            "INSECURE_CONTEXT: Browsers block camera access on this address. Open http://localhost:" +
              (window.location.port || "8000") +
              " (or use HTTPS) to enable the camera permission prompt."
          );
        }
        throw new Error(
          "Your browser does not support live webcam access. Try Chrome, Edge, Firefox, or Safari on http://localhost."
        );
      }

      let stream: MediaStream;
      try {
        stream = await getUserMediaFn({
          video: { facingMode: "user", width: { ideal: 1280 }, height: { ideal: 720 } },
          audio: false,
        });
      } catch (constraintErr) {
        if (constraintErr instanceof DOMException && constraintErr.name === "OverconstrainedError") {
          stream = await getUserMediaFn({ video: true, audio: false });
        } else {
          throw constraintErr;
        }
      }
      streamRef.current = stream;
      const video = videoRef.current!;
      video.srcObject = stream;
      await video.play();
      setCameraActive(true);
      holdRef.current.lastHandSeenAt = performance.now();

      let frameCount = 0;
      let lastFpsTick = performance.now();
      let busy = false;

      const loop = async (now: number) => {
        if (!streamRef.current) return;
        rafRef.current = requestAnimationFrame(loop);

        frameCount += 1;
        if (now - lastFpsTick >= 500) {
          setFps(Math.round((frameCount * 1000) / (now - lastFpsTick)));
          frameCount = 0;
          lastFpsTick = now;
        }

        const canvas = canvasRef.current;
        if (!canvas || !video.videoWidth || busy) return;
        if (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight) {
          canvas.width = video.videoWidth;
          canvas.height = video.videoHeight;
        }

        busy = true;
        try {
          const tracker = trackerRef.current;
          const predictor = predictorRef.current;
          const ctx = canvas.getContext("2d");
          if (!tracker || !predictor || !ctx) return;

          const lm = tracker.detectVideo(video, now);
          const cfg = settingsRef.current;
          const h = holdRef.current;

          if (!lm) {
            setHandDetected(false);
            setHoldProgress(0);
            ctx.clearRect(0, 0, canvas.width, canvas.height);
            h.letter = null;
            h.committed = false;
            predictor.resetSmoothing();

            if (currentWordRef.current.length > 0 && !h.autoSpaced) {
              const absent = now - h.lastHandSeenAt;
              setAutoSpaceProgress(Math.min(1, absent / cfg.autoSpaceMs));
              if (absent >= cfg.autoSpaceMs) {
                h.autoSpaced = true;
                setAutoSpaceProgress(0);
                commitWord();
              }
            } else {
              setAutoSpaceProgress(0);
            }
            return;
          }

          h.lastHandSeenAt = now;
          h.autoSpaced = false;
          setAutoSpaceProgress(0);
          setHandDetected(true);

          const motionBoost = tracker.detectMotionBoost(lm);
          const result = await predictor.predict(lm, { useSmoothing: true, motionBoost });
          setPrediction(result);

          let progress = 0;
          if (result.confidence >= cfg.confidenceThreshold) {
            if (h.letter !== result.letter) {
              h.letter = result.letter;
              h.startedAt = now;
              h.committed = false;
            } else if (!h.committed) {
              // Allow intentional double letters (e.g. L-L in HELLO) after brief hold cooldown
              progress = Math.min(1, (now - h.startedAt) / cfg.holdDurationMs);
              if (progress >= 1) {
                h.committed = true;
                h.lastCommittedLetter = result.letter;
                h.lastCommittedAt = now;
                setCurrentWord((prev) => prev + result.letter);
                triggerCommitFlash();
              }
            } else {
              progress = 1;
              if (now - h.lastCommittedAt > cfg.holdDurationMs + 900) {
                // Re-arm for double letter after extended steady hold
                h.startedAt = now;
                h.committed = false;
              }
            }
          } else {
            h.letter = null;
            h.committed = false;
          }

          setHoldProgress(progress);
          if (cfg.showSkeleton) {
            drawHandSkeleton(ctx, lm, canvas.width, canvas.height, {
              mirror: cfg.mirrorCamera,
              holdProgress: progress,
            });
          } else {
            ctx.clearRect(0, 0, canvas.width, canvas.height);
          }
        } finally {
          busy = false;
        }
      };

      rafRef.current = requestAnimationFrame(loop);
    } catch (err) {
      let message =
        "Camera access failed. Use Try Demo (No Camera) or Upload Photo instead.";
      if (err instanceof DOMException) {
        if (err.name === "NotAllowedError" || err.name === "PermissionDeniedError") {
          message =
            "Camera permission was blocked. Click the camera/lock icon in your browser address bar to allow access (and check macOS System Settings → Privacy & Security → Camera), then click Start Camera again.";
        } else if (err.name === "NotFoundError" || err.name === "DevicesNotFoundError") {
          message = "No webcam detected on this device. Connect a camera or use Try Demo / Upload Photo.";
        } else if (err.name === "NotReadableError" || err.name === "TrackStartError") {
          message =
            "Your camera is already in use by another app (e.g., Zoom, FaceTime, or another tab). Close it and try again.";
        } else if (err.message) {
          message = err.message;
        }
      } else if (err instanceof Error && err.message) {
        message = err.message;
      }
      setCameraError(message);
    }
  }, [commitWord, stopDemo, triggerCommitFlash]);

  const drawDemoLandmarks = useCallback(
    async (lm: Landmark[], label?: string) => {
      const canvas = canvasRef.current;
      const predictor = predictorRef.current;
      if (!canvas || !predictor) return;
      canvas.width = 960;
      canvas.height = 540;
      const ctx = canvas.getContext("2d");
      if (!ctx) return;

      // Center landmark gently inside demo canvas
      const centered: Landmark[] = lm.map((p) => ({
        x: 0.25 + p.x * 0.5,
        y: 0.12 + p.y * 0.76,
        z: p.z,
      }));
      const res = await predictor.predict(lm, { useSmoothing: false });
      setHandDetected(true);
      setPrediction(res);
      setDemoLabel(label ?? `Simulated sign: ${res.letter}`);
      drawHandSkeleton(ctx, centered, canvas.width, canvas.height, {
        mirror: false,
        accentColor: "#22d3ee",
        holdProgress: 0.8,
      });
      return res;
    },
    []
  );

  const startDemo = useCallback(async () => {
    stopCamera();
    stopDemo();
    setDemoActive(true);
    setCurrentWord("");
    setSentenceWords([]);

    const queue: Array<{ type: "letter" | "space" | "finish"; ch?: string }> = [];
    for (const word of DEMO_SEQUENCE_WORDS) {
      for (const ch of word) queue.push({ type: "letter", ch });
      queue.push({ type: "space" });
    }
    queue.push({ type: "finish" });

    let idx = 0;
    const step = async () => {
      if (idx >= queue.length) {
        setDemoLabel("Demo complete — try your camera!");
        setHandDetected(false);
        setHoldProgress(0);
        return;
      }
      const item = queue[idx++];
      if (item.type === "letter" && item.ch) {
        const raw = SAMPLE_LANDMARKS[item.ch];
        if (raw) {
          const lm = tuplesToLandmarks(raw);
          const res = await drawDemoLandmarks(lm, `Signing "${item.ch}" (real test sample)`);
          setHoldProgress(1);
          setCurrentWord((prev) => prev + (res?.letter ?? item.ch));
          triggerCommitFlash();
        }
        demoTimerRef.current = window.setTimeout(step, 520);
      } else if (item.type === "space") {
        setHandDetected(false);
        setHoldProgress(0);
        setDemoLabel("Hand lowered → word space");
        commitWord();
        demoTimerRef.current = window.setTimeout(step, 600);
      } else {
        setDemoLabel("Demo complete!");
        demoTimerRef.current = window.setTimeout(() => {
          setDemoActive(false);
        }, 1600);
      }
    };
    step();
  }, [commitWord, drawDemoLandmarks, stopCamera, stopDemo, triggerCommitFlash]);

  const handleSimulateLetter = useCallback(
    async (letter: string) => {
      const raw = SAMPLE_LANDMARKS[letter];
      if (!raw || !predictorRef.current) return;
      stopCamera();
      stopDemo();
      setDemoActive(true);
      const lm = tuplesToLandmarks(raw);
      const res = await drawDemoLandmarks(lm, `Test sample: ${letter}`);
      setHoldProgress(1);
      if (res) {
        setCurrentWord((prev) => prev + res.letter);
        triggerCommitFlash();
      }
    },
    [drawDemoLandmarks, stopCamera, stopDemo, triggerCommitFlash]
  );

  const handleUploadPhoto = useCallback(
    async (file: File) => {
      if (!trackerRef.current || !predictorRef.current) return;
      setCameraError(null);
      const url = URL.createObjectURL(file);
      const img = new Image();
      img.onload = async () => {
        try {
          const lm = trackerRef.current!.detectImage(img);
          if (!lm) {
            setCameraError("No hand detected in that photo. Try a clearer, well-lit hand sign.");
            return;
          }
          stopCamera();
          stopDemo();
          setDemoActive(true);
          const res = await drawDemoLandmarks(lm, `Photo: ${file.name}`);
          setHoldProgress(1);
          if (res) {
            setCurrentWord((prev) => prev + res.letter);
            triggerCommitFlash();
          }
        } finally {
          URL.revokeObjectURL(url);
        }
      };
      img.src = url;
    },
    [drawDemoLandmarks, stopCamera, stopDemo, triggerCommitFlash]
  );

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      <Header
        modelReady={!loadingModels && !loadError}
        accuracyPct={metadata ? metadata.accuracy * 100 : null}
        fps={fps}
        cameraActive={cameraActive}
        demoActive={demoActive}
        showSettings={showSettings}
        onToggleSettings={() => setShowSettings((v) => !v)}
        onOpenGuide={() => setShowGuide(true)}
        onOpenMetrics={() => setShowMetrics(true)}
      />

      <main className="mx-auto max-w-7xl px-4 py-6 sm:px-6">
        {showSettings && (
          <div className="mb-5">
            <ControlsBar
              holdDurationMs={holdDurationMs}
              confidenceThreshold={confidenceThreshold}
              autoSpaceMs={autoSpaceMs}
              mirrorCamera={mirrorCamera}
              showSkeleton={showSkeleton}
              soundEnabled={soundEnabled}
              onChangeHold={setHoldDurationMs}
              onChangeConfidence={setConfidenceThreshold}
              onChangeAutoSpace={setAutoSpaceMs}
              onToggleMirror={() => setMirrorCamera((v) => !v)}
              onToggleSkeleton={() => setShowSkeleton((v) => !v)}
              onToggleSound={() => setSoundEnabled((v) => !v)}
            />
          </div>
        )}

        <div className="grid gap-6 lg:grid-cols-12">
          <section className="lg:col-span-7">
            <CameraStage
              videoRef={videoRef}
              canvasRef={canvasRef}
              fileInputRef={fileInputRef}
              cameraActive={cameraActive}
              demoActive={demoActive}
              loadingModels={loadingModels}
              loadError={loadError}
              cameraError={cameraError}
              handDetected={handDetected}
              mirrorCamera={mirrorCamera}
              prediction={prediction}
              holdProgress={holdProgress}
              autoSpaceProgress={autoSpaceProgress}
              confidenceThreshold={confidenceThreshold}
              justCommitted={justCommitted}
              demoLabel={demoLabel}
              onStartCamera={startCamera}
              onStopCamera={stopCamera}
              onStartDemo={startDemo}
              onStopDemo={stopDemo}
              onToggleMirror={() => setMirrorCamera((v) => !v)}
              onUploadPhoto={handleUploadPhoto}
            />
          </section>

          <section className="lg:col-span-5">
            <TranscriptPanel
              prediction={prediction}
              handDetected={handDetected}
              holdProgress={holdProgress}
              justCommitted={justCommitted}
              confidenceThreshold={confidenceThreshold}
              currentWord={currentWord}
              suggestions={suggestions}
              liveSentence={liveSentence}
              history={history}
              autoSpeak={autoSpeak}
              onToggleAutoSpeak={() => setAutoSpeak((v) => !v)}
              onAcceptSuggestion={acceptSuggestion}
              onCommitWord={commitWord}
              onBackspace={handleBackspace}
              onFinishSentence={handleFinishSentence}
              onClearAll={handleClearAll}
              onSpeakText={speakText}
              onClearHistory={() => setHistory([])}
            />
          </section>
        </div>
      </main>

      <ASLReferenceModal
        open={showGuide}
        onClose={() => setShowGuide(false)}
        onSimulateLetter={handleSimulateLetter}
      />
      <ModelMetricsModal
        open={showMetrics}
        metadata={metadata}
        onClose={() => setShowMetrics(false)}
      />
    </div>
  );
}
