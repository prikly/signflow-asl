import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Header } from "./components/Header";
import { CameraStage } from "./components/CameraStage";
import {
  TranscriptPanel,
  type GlossToken,
  type SentenceRecord,
} from "./components/TranscriptPanel";
import { ControlsBar } from "./components/ControlsBar";
import { ASLReferenceModal } from "./components/ASLReferenceModal";
import { ModelMetricsModal, type ModelMetadata } from "./components/ModelMetricsModal";
import { tuplesToLandmarks, type Landmark } from "./ml/features";
import { ASLOnnxPredictor, type PredictionResult } from "./ml/onnxPredictor";
import {
  ASLWordOnnxPredictor,
  type DemoWordSequence,
  type WordModelMetadata,
  type WordPredictionResult,
} from "./ml/wordOnnxPredictor";
import type { ConversationFrameData } from "./ml/wordFeatures";
import {
  HandTracker,
  drawConversationSkeleton,
  drawHandSkeleton,
} from "./ml/handTracker";
import { SAMPLE_LANDMARKS } from "./ml/sampleLandmarks";
import { correctWord, suggestWords } from "./nlp/sentenceBuilder";
import { translateGlossToEnglish } from "./nlp/glossTranslator";

const DEMO_CONVERSATION: string[][] = [
  ["HELLO", "HOW", "YOU"],
  ["ME", "HUNGRY", "WANT", "EAT"],
  ["PLEASE", "HELP", "ME", "THANK YOU"],
];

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
  const wordPredictorRef = useRef<ASLWordOnnxPredictor | null>(null);
  const demoSeqsRef = useRef<Record<string, DemoWordSequence>>({});
  const streamRef = useRef<MediaStream | null>(null);
  const rafRef = useRef<number | null>(null);
  const demoTimerRef = useRef<number | null>(null);

  // Dwell-hold state machine for Fingerspelling mode
  const holdRef = useRef<{
    letter: string | null;
    startedAt: number;
    committed: boolean;
    lastCommittedAt: number;
    lastHandSeenAt: number;
    autoSpaced: boolean;
  }>({
    letter: null,
    startedAt: 0,
    committed: false,
    lastCommittedAt: 0,
    lastHandSeenAt: performance.now(),
    autoSpaced: false,
  });

  // Sliding-window buffer & commit gate for Conversational ASL mode
  const convRef = useRef<{
    buffer: ConversationFrameData[];
    lastInferAt: number;
    lastTopSign: string | null;
    agreeCount: number;
    lastCommittedSign: string | null;
    lastCommittedAt: number;
    lastActiveAt: number;
    autoFinished: boolean;
    latestPred: WordPredictionResult | null;
  }>({
    buffer: [],
    lastInferAt: 0,
    lastTopSign: null,
    agreeCount: 0,
    lastCommittedSign: null,
    lastCommittedAt: 0,
    lastActiveAt: performance.now(),
    autoFinished: false,
    latestPred: null,
  });

  const [mode, setMode] = useState<"conversation" | "fingerspell">("conversation");
  const modeRef = useRef(mode);
  modeRef.current = mode;

  const [loadingModels, setLoadingModels] = useState(true);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [cameraError, setCameraError] = useState<string | null>(null);
  const [metadata, setMetadata] = useState<ModelMetadata | null>(null);
  const [wordMetadata, setWordMetadata] = useState<WordModelMetadata | null>(null);

  const [cameraActive, setCameraActive] = useState(false);
  const [demoActive, setDemoActive] = useState(false);
  const [demoLabel, setDemoLabel] = useState<string | null>(null);
  const [fps, setFps] = useState(0);
  const [handDetected, setHandDetected] = useState(false);
  const [handsCount, setHandsCount] = useState(0);
  const [hasPose, setHasPose] = useState(false);

  const [prediction, setPrediction] = useState<PredictionResult | null>(null);
  const [wordPrediction, setWordPrediction] = useState<WordPredictionResult | null>(null);
  const [holdProgress, setHoldProgress] = useState(0);
  const [autoSpaceProgress, setAutoSpaceProgress] = useState(0);
  const [justCommitted, setJustCommitted] = useState(false);
  const [lastCommittedLabel, setLastCommittedLabel] = useState<string | null>(null);

  // Unified conversational gloss stream (mixes dynamic ASL signs + fingerspelled words!)
  const [currentWord, setCurrentWord] = useState("");
  const [glossTokens, setGlossTokens] = useState<GlossToken[]>([]);
  const [history, setHistory] = useState<SentenceRecord[]>([]);

  // Settings
  const [showSettings, setShowSettings] = useState(false);
  const [showGuide, setShowGuide] = useState(false);
  const [showMetrics, setShowMetrics] = useState(false);
  const [holdDurationMs, setHoldDurationMs] = useState(900);
  const [confidenceThreshold, setConfidenceThreshold] = useState(0.55);
  const [autoSpaceMs, setAutoSpaceMs] = useState(1400);
  const [mirrorCamera, setMirrorCamera] = useState(true);
  const [showSkeleton, setShowSkeleton] = useState(true);
  const [soundEnabled, setSoundEnabled] = useState(true);
  const [autoSpeak, setAutoSpeak] = useState(false);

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
  const glossTokensRef = useRef(glossTokens);
  glossTokensRef.current = glossTokens;

  // Derived NLP outputs
  const suggestions = useMemo(() => suggestWords(currentWord, 4), [currentWord]);
  const liveTranslation = useMemo(() => {
    const tokens = glossTokens.map((t) => t.text);
    if (currentWord.trim()) tokens.push(correctWord(currentWord));
    return translateGlossToEnglish(tokens, false);
  }, [glossTokens, currentWord]);

  // Redirect http://0.0.0.0 -> http://localhost so browser exposes getUserMedia camera API
  useEffect(() => {
    if (typeof window !== "undefined" && window.location.hostname === "0.0.0.0") {
      window.location.replace(window.location.href.replace("://0.0.0.0", "://localhost"));
    }
  }, []);

  // Load MediaPipe (2-hand + pose), A-Z ONNX, Conversational Word ONNX, metadata, and demo test clips
  useEffect(() => {
    let cancelled = false;
    async function init() {
      try {
        const tracker = new HandTracker();
        const alphaPred = new ASLOnnxPredictor();
        const wordPred = new ASLWordOnnxPredictor();

        const [alphaMeta, wMeta, demos] = await Promise.all([
          fetch("/models/model_metadata.json")
            .then((r) => (r.ok ? (r.json() as Promise<ModelMetadata>) : null))
            .catch(() => null),
          fetch("/models/word_model_metadata.json")
            .then((r) => (r.ok ? (r.json() as Promise<WordModelMetadata>) : null))
            .catch(() => null),
          fetch("/models/demo_word_sequences.json")
            .then((r) => (r.ok ? (r.json() as Promise<Record<string, DemoWordSequence>>) : {}))
            .catch(() => ({})),
          tracker.load(),
          alphaPred.load("/models/asl_landmark_net.onnx"),
          wordPred.load("/models/asl_word_net.onnx").catch(() => undefined),
        ]);

        if (cancelled) {
          tracker.dispose();
          return;
        }
        if (wMeta?.signs) wordPred.setSigns(wMeta.signs);
        trackerRef.current = tracker;
        predictorRef.current = alphaPred;
        wordPredictorRef.current = wordPred.isLoaded ? wordPred : null;
        demoSeqsRef.current = demos;
        if (alphaMeta) setMetadata(alphaMeta);
        if (wMeta) setWordMetadata(wMeta);
        setHasPose(tracker.hasPose);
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

  const triggerCommitFlash = useCallback((label?: string) => {
    setJustCommitted(true);
    if (label) setLastCommittedLabel(label);
    if (settingsRef.current.soundEnabled) playCommitChime();
    window.setTimeout(() => setJustCommitted(false), 420);
  }, []);

  const appendGlossSign = useCallback(
    (sign: string, source: "sign" | "spelled" = "sign") => {
      const clean = sign.trim().toUpperCase();
      if (!clean) return;
      setGlossTokens((prev) => {
        if (prev.length > 0 && prev[prev.length - 1].text === clean && source === "sign") {
          return prev;
        }
        return [...prev, { id: crypto.randomUUID(), text: clean, source }];
      });
      triggerCommitFlash(clean);
    },
    [triggerCommitFlash]
  );

  const commitWord = useCallback(() => {
    const raw = currentWordRef.current.trim();
    if (!raw) return;
    const fixed = correctWord(raw);
    appendGlossSign(fixed, "spelled");
    setCurrentWord("");
    // Seamlessly return to conversational mode after inserting a spelled word
    if (modeRef.current === "fingerspell") {
      setMode("conversation");
      convRef.current.buffer = [];
    }
  }, [appendGlossSign]);

  const acceptSuggestion = useCallback(
    (word: string) => {
      appendGlossSign(word, "spelled");
      setCurrentWord("");
      predictorRef.current?.resetSmoothing();
      setMode("conversation");
      convRef.current.buffer = [];
    },
    [appendGlossSign]
  );

  const handleRemoveGloss = useCallback((id: string) => {
    setGlossTokens((prev) => prev.filter((t) => t.id !== id));
  }, []);

  const handleBackspace = useCallback(() => {
    if (currentWordRef.current.length > 0) {
      setCurrentWord((prev) => prev.slice(0, -1));
    } else if (glossTokensRef.current.length > 0) {
      setGlossTokens((prev) => prev.slice(0, -1));
    }
  }, []);

  const handleFinishSentence = useCallback(() => {
    const tokens = glossTokensRef.current.map((t) => t.text);
    if (currentWordRef.current.trim()) tokens.push(correctWord(currentWordRef.current));
    if (tokens.length === 0) return;
    const result = translateGlossToEnglish(tokens, true);
    const stamp = new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
    setHistory((prev) => [
      {
        id: crypto.randomUUID(),
        text: result.translation,
        gloss: tokens.join(" "),
        timestamp: stamp,
      },
      ...prev,
    ]);
    if (autoSpeak && result.translation) speakText(result.translation);
    setGlossTokens([]);
    setCurrentWord("");
    convRef.current.buffer = [];
  }, [autoSpeak, speakText]);

  const handleClearAll = useCallback(() => {
    setCurrentWord("");
    setGlossTokens([]);
    setWordPrediction(null);
    convRef.current.buffer = [];
    convRef.current.lastCommittedSign = null;
    predictorRef.current?.resetSmoothing();
  }, []);

  const handleModeChange = useCallback((nextMode: "conversation" | "fingerspell") => {
    setMode(nextMode);
    setHoldProgress(0);
    setAutoSpaceProgress(0);
    convRef.current.buffer = [];
    convRef.current.agreeCount = 0;
    convRef.current.lastTopSign = null;
    trackerRef.current?.resetMotionState();
    predictorRef.current?.resetSmoothing();
  }, []);

  // Keyboard shortcuts
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement) return;
      if (showGuide || showMetrics) return;
      if (e.code === "Tab") {
        e.preventDefault();
        handleModeChange(modeRef.current === "conversation" ? "fingerspell" : "conversation");
      } else if (e.code === "Space" && modeRef.current === "fingerspell") {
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
  }, [
    commitWord,
    handleBackspace,
    handleClearAll,
    handleFinishSentence,
    handleModeChange,
    showGuide,
    showMetrics,
  ]);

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
    setHandsCount(0);
    setHoldProgress(0);
    setAutoSpaceProgress(0);
    setFps(0);
    convRef.current.buffer = [];
    trackerRef.current?.resetMotionState();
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
      const legacyGetUserMedia = navigator as Navigator & {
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
      };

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
      convRef.current.lastActiveAt = performance.now();
      convRef.current.buffer = [];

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
          const ctx = canvas.getContext("2d");
          if (!tracker || !ctx) return;
          const cfg = settingsRef.current;

          if (modeRef.current === "conversation") {
            const wordPred = wordPredictorRef.current;
            const frame = tracker.detectConversationFrame(video, now);
            const c = convRef.current;
            setHandsCount(frame.handsDetected);
            setHandDetected(frame.handsActive);

            const aspect = video.videoHeight > 0 ? video.videoWidth / video.videoHeight : 4 / 3;
            if (cfg.showSkeleton) {
              drawConversationSkeleton(ctx, frame, canvas.width, canvas.height, {
                mirror: cfg.mirrorCamera,
                aspect,
                progress: Math.min(1, c.buffer.length / 22),
              });
            } else {
              ctx.clearRect(0, 0, canvas.width, canvas.height);
            }

            if (frame.handsActive) {
              c.lastActiveAt = now;
              c.autoFinished = false;
              setAutoSpaceProgress(0);
              c.buffer.push(frame);
              if (c.buffer.length > 42) c.buffer.shift();
              setHoldProgress(Math.min(1, c.buffer.length / 24));

              // Sliding-window dynamic sign classification every ~180ms
              if (wordPred && c.buffer.length >= 12 && now - c.lastInferAt >= 180) {
                c.lastInferAt = now;
                const res = await wordPred.predictSequence(c.buffer);
                c.latestPred = res;
                setWordPrediction(res);

                if (res.confidence >= cfg.confidenceThreshold) {
                  if (c.lastTopSign === res.sign) {
                    c.agreeCount += 1;
                  } else {
                    c.lastTopSign = res.sign;
                    c.agreeCount = 1;
                  }
                  const cooldownOk =
                    c.lastCommittedSign !== res.sign ||
                    now - c.lastCommittedAt > cfg.holdDurationMs + 500;
                  if (c.agreeCount >= 2 && cooldownOk) {
                    c.lastCommittedSign = res.sign;
                    c.lastCommittedAt = now;
                    c.agreeCount = 0;
                    // Keep last 4 frames for smooth transition into next sign
                    c.buffer = c.buffer.slice(-4);
                    appendGlossSign(res.sign, "sign");
                  }
                } else {
                  c.agreeCount = 0;
                }
              }
            } else {
              // Hands lowered -> flush buffered sign if confident enough
              if (c.buffer.length >= 10 && wordPred && c.latestPred) {
                const res = c.latestPred;
                const cooldownOk =
                  c.lastCommittedSign !== res.sign || now - c.lastCommittedAt > cfg.holdDurationMs;
                if (res.confidence >= Math.max(0.42, cfg.confidenceThreshold - 0.1) && cooldownOk) {
                  c.lastCommittedSign = res.sign;
                  c.lastCommittedAt = now;
                  appendGlossSign(res.sign, "sign");
                }
              }
              c.buffer = [];
              c.agreeCount = 0;
              c.lastTopSign = null;
              c.latestPred = null;
              setHoldProgress(0);

              // Subtle pause bar when hands lowered with active sentence
              if (glossTokensRef.current.length > 0 && !c.autoFinished) {
                const absent = now - c.lastActiveAt;
                setAutoSpaceProgress(Math.min(1, absent / (cfg.autoSpaceMs + 1400)));
              } else {
                setAutoSpaceProgress(0);
              }
            }
          } else {
            // Fingerspelling A-Z mode
            const predictor = predictorRef.current;
            if (!predictor) return;
            const lm = tracker.detectVideo(video, now);
            const h = holdRef.current;

            if (!lm) {
              setHandDetected(false);
              setHandsCount(0);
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
            setHandsCount(1);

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
                progress = Math.min(1, (now - h.startedAt) / cfg.holdDurationMs);
                if (progress >= 1) {
                  h.committed = true;
                  h.lastCommittedAt = now;
                  setCurrentWord((prev) => prev + result.letter);
                  triggerCommitFlash(result.letter);
                }
              } else {
                progress = 1;
                if (now - h.lastCommittedAt > cfg.holdDurationMs + 900) {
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
          }
        } finally {
          busy = false;
        }
      };

      rafRef.current = requestAnimationFrame(loop);
    } catch (err) {
      let message = "Camera access failed. Use Try Demo (No Camera) or Upload Photo instead.";
      if (err instanceof DOMException) {
        if (err.name === "NotAllowedError" || err.name === "PermissionDeniedError") {
          message =
            "Camera permission was blocked. Click the camera/lock icon in your browser address bar to allow access (and check macOS System Settings → Privacy & Security → Camera), then click Start Camera again.";
        } else if (err.name === "NotFoundError" || err.name === "DevicesNotFoundError") {
          message =
            "No webcam detected on this device. Connect a camera or use Try Demo / Upload Photo.";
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
  }, [appendGlossSign, commitWord, stopDemo, triggerCommitFlash]);

  const playWordSequenceDemo = useCallback(
    async (sign: string, onDone?: () => void) => {
      const seq = demoSeqsRef.current[sign];
      const canvas = canvasRef.current;
      const wordPred = wordPredictorRef.current;
      if (!seq || !canvas || !wordPred) {
        onDone?.();
        return;
      }
      canvas.width = 960;
      canvas.height = 540;
      const ctx = canvas.getContext("2d");
      if (!ctx) {
        onDone?.();
        return;
      }

      const frames = seq.pose.map((pose, i) => ({
        pose,
        lh: seq.lh[i],
        rh: seq.rh[i],
        lp: seq.lp[i],
        rp: seq.rp[i],
      }));

      // Run LIVE ONNX prediction on the held-out real pose sequence
      const res = await wordPred.predictSequence(frames);
      setWordPrediction(res);
      setHandDetected(true);
      setHandsCount(2);
      setDemoLabel(`Signing "${sign}" (real test sequence)`);

      let fIdx = 0;
      const tick = () => {
        if (fIdx >= frames.length) {
          appendGlossSign(res.sign, "sign");
          setHoldProgress(1);
          demoTimerRef.current = window.setTimeout(() => {
            setHoldProgress(0);
            onDone?.();
          }, 360);
          return;
        }
        drawConversationSkeleton(ctx, frames[fIdx], canvas.width, canvas.height, {
          demoCenter: true,
          progress: fIdx / frames.length,
        });
        setHoldProgress((fIdx + 1) / frames.length);
        fIdx += 1;
        demoTimerRef.current = window.setTimeout(tick, 42);
      };
      tick();
    },
    [appendGlossSign]
  );

  const startDemo = useCallback(async () => {
    stopCamera();
    stopDemo();
    setMode("conversation");
    setDemoActive(true);
    setGlossTokens([]);
    setCurrentWord("");

    const phrases = DEMO_CONVERSATION.filter((p) => p.every((s) => Boolean(demoSeqsRef.current[s])));
    const queue = phrases.length > 0 ? phrases : [Object.keys(demoSeqsRef.current).slice(0, 3)];
    let pIdx = 0;
    let sIdx = 0;

    const next = () => {
      if (pIdx >= queue.length) {
        setDemoLabel("Conversational demo complete!");
        setHandDetected(false);
        demoTimerRef.current = window.setTimeout(() => setDemoActive(false), 1800);
        return;
      }
      const phrase = queue[pIdx];
      if (sIdx >= phrase.length) {
        // Save completed translated sentence to history, then start next phrase
        const translated = translateGlossToEnglish(phrase, true);
        const stamp = new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
        setHistory((prev) => [
          {
            id: crypto.randomUUID(),
            text: translated.translation,
            gloss: phrase.join(" "),
            timestamp: stamp,
          },
          ...prev,
        ]);
        pIdx += 1;
        sIdx = 0;
        demoTimerRef.current = window.setTimeout(() => {
          setGlossTokens([]);
          next();
        }, 1250);
        return;
      }
      const sign = phrase[sIdx++];
      playWordSequenceDemo(sign, next);
    };
    next();
  }, [playWordSequenceDemo, stopCamera, stopDemo]);

  const handleSimulateSign = useCallback(
    (sign: string) => {
      stopCamera();
      stopDemo();
      setMode("conversation");
      setDemoActive(true);
      playWordSequenceDemo(sign);
    },
    [playWordSequenceDemo, stopCamera, stopDemo]
  );

  const handleSimulateLetter = useCallback(
    async (letter: string) => {
      const raw = SAMPLE_LANDMARKS[letter];
      const canvas = canvasRef.current;
      const predictor = predictorRef.current;
      if (!raw || !canvas || !predictor) return;
      stopCamera();
      stopDemo();
      setMode("fingerspell");
      setDemoActive(true);
      canvas.width = 960;
      canvas.height = 540;
      const ctx = canvas.getContext("2d");
      if (!ctx) return;

      const lm: Landmark[] = tuplesToLandmarks(raw);
      const centered: Landmark[] = lm.map((p) => ({
        x: 0.25 + p.x * 0.5,
        y: 0.12 + p.y * 0.76,
        z: p.z,
      }));
      const res = await predictor.predict(lm, { useSmoothing: false });
      setHandDetected(true);
      setPrediction(res);
      setDemoLabel(`Fingerspelled sample: ${res.letter}`);
      drawHandSkeleton(ctx, centered, canvas.width, canvas.height, {
        mirror: false,
        accentColor: "#22d3ee",
        holdProgress: 0.85,
      });
      setHoldProgress(1);
      setCurrentWord((prev) => prev + res.letter);
      triggerCommitFlash(res.letter);
    },
    [stopCamera, stopDemo, triggerCommitFlash]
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
          setMode("fingerspell");
          setDemoActive(true);
          const canvas = canvasRef.current;
          if (!canvas) return;
          canvas.width = 960;
          canvas.height = 540;
          const ctx = canvas.getContext("2d");
          const res = await predictorRef.current!.predict(lm, { useSmoothing: false });
          setHandDetected(true);
          setPrediction(res);
          setDemoLabel(`Photo: ${file.name}`);
          if (ctx) {
            drawHandSkeleton(
              ctx,
              lm.map((p) => ({ x: 0.25 + p.x * 0.5, y: 0.12 + p.y * 0.76, z: p.z })),
              canvas.width,
              canvas.height,
              { mirror: false, accentColor: "#22d3ee", holdProgress: 0.9 }
            );
          }
          setCurrentWord((prev) => prev + res.letter);
          triggerCommitFlash(res.letter);
        } finally {
          URL.revokeObjectURL(url);
        }
      };
      img.src = url;
    },
    [stopCamera, stopDemo, triggerCommitFlash]
  );

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      <Header
        modelReady={!loadingModels && !loadError}
        wordAccuracyPct={wordMetadata ? wordMetadata.accuracy * 100 : null}
        alphaAccuracyPct={metadata ? metadata.accuracy * 100 : null}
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
              mode={mode}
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
              mode={mode}
              onChangeMode={handleModeChange}
              videoRef={videoRef}
              canvasRef={canvasRef}
              fileInputRef={fileInputRef}
              cameraActive={cameraActive}
              demoActive={demoActive}
              loadingModels={loadingModels}
              loadError={loadError}
              cameraError={cameraError}
              handDetected={handDetected}
              handsCount={handsCount}
              hasPose={hasPose}
              mirrorCamera={mirrorCamera}
              prediction={prediction}
              wordPrediction={wordPrediction}
              holdProgress={holdProgress}
              autoSpaceProgress={autoSpaceProgress}
              confidenceThreshold={confidenceThreshold}
              justCommitted={justCommitted}
              lastCommittedLabel={lastCommittedLabel}
              demoLabel={demoLabel}
              onStartCamera={startCamera}
              onStopCamera={stopCamera}
              onStartDemo={startDemo}
              onStopDemo={stopDemo}
              onToggleMirror={() => setMirrorCamera((v) => !v)}
              onUploadPhoto={handleUploadPhoto}
              onPickCandidateSign={(sign) => appendGlossSign(sign, "sign")}
            />
          </section>

          <section className="lg:col-span-5">
            <TranscriptPanel
              mode={mode}
              prediction={prediction}
              wordPrediction={wordPrediction}
              handDetected={handDetected}
              holdProgress={holdProgress}
              justCommitted={justCommitted}
              confidenceThreshold={confidenceThreshold}
              currentWord={currentWord}
              suggestions={suggestions}
              glossTokens={glossTokens}
              liveSentence={liveTranslation.translation}
              history={history}
              autoSpeak={autoSpeak}
              onToggleAutoSpeak={() => setAutoSpeak((v) => !v)}
              onAcceptSuggestion={acceptSuggestion}
              onCommitWord={commitWord}
              onPickCandidateSign={(sign) => appendGlossSign(sign, "sign")}
              onRemoveGloss={handleRemoveGloss}
              onSwitchToSpell={() => handleModeChange("fingerspell")}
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
        categories={wordMetadata?.categories ?? {}}
        onClose={() => setShowGuide(false)}
        onSimulateSign={handleSimulateSign}
        onSimulateLetter={handleSimulateLetter}
      />
      <ModelMetricsModal
        open={showMetrics}
        metadata={metadata}
        wordMetadata={wordMetadata}
        onClose={() => setShowMetrics(false)}
      />
    </div>
  );
}
