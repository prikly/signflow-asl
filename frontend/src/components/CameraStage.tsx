import { type RefObject } from "react";
import { Camera, CameraOff, Hand, Play, Upload, Loader2, FlipHorizontal2 } from "lucide-react";
import type { PredictionResult } from "../ml/onnxPredictor";

interface CameraStageProps {
  videoRef: RefObject<HTMLVideoElement>;
  canvasRef: RefObject<HTMLCanvasElement>;
  fileInputRef: RefObject<HTMLInputElement>;
  cameraActive: boolean;
  demoActive: boolean;
  loadingModels: boolean;
  loadError: string | null;
  cameraError: string | null;
  handDetected: boolean;
  mirrorCamera: boolean;
  prediction: PredictionResult | null;
  holdProgress: number;
  autoSpaceProgress: number;
  confidenceThreshold: number;
  justCommitted: boolean;
  demoLabel: string | null;
  onStartCamera: () => void;
  onStopCamera: () => void;
  onStartDemo: () => void;
  onStopDemo: () => void;
  onToggleMirror: () => void;
  onUploadPhoto: (file: File) => void;
}

export function CameraStage({
  videoRef,
  canvasRef,
  fileInputRef,
  cameraActive,
  demoActive,
  loadingModels,
  loadError,
  cameraError,
  handDetected,
  mirrorCamera,
  prediction,
  holdProgress,
  autoSpaceProgress,
  confidenceThreshold,
  justCommitted,
  demoLabel,
  onStartCamera,
  onStopCamera,
  onStartDemo,
  onStopDemo,
  onToggleMirror,
  onUploadPhoto,
}: CameraStageProps) {
  const ringRadius = 26;
  const ringCirc = 2 * Math.PI * ringRadius;
  const ringOffset = ringCirc * (1 - Math.min(1, Math.max(0, holdProgress)));
  const isConfident = prediction !== null && prediction.confidence >= confidenceThreshold;

  return (
    <div className="flex flex-col gap-3">
      <div className="relative aspect-video w-full overflow-hidden rounded-2xl border border-slate-800 bg-slate-900 shadow-2xl shadow-black/50">
        {/* Live video feed */}
        <video
          ref={videoRef}
          playsInline
          muted
          className={`h-full w-full object-cover transition-opacity duration-300 ${
            cameraActive ? "opacity-100" : "opacity-0"
          } ${mirrorCamera ? "-scale-x-100" : ""}`}
        />

        {/* Hand skeleton overlay canvas */}
        <canvas
          ref={canvasRef}
          className={`pointer-events-none absolute inset-0 h-full w-full transition-opacity duration-200 ${
            cameraActive || demoActive ? "opacity-100" : "opacity-0"
          }`}
        />

        {/* Subtle gradient framing for HUD readability */}
        {(cameraActive || demoActive) && (
          <div className="pointer-events-none absolute inset-0 bg-gradient-to-t from-slate-950/75 via-transparent to-slate-950/40" />
        )}

        {/* Active Live HUD: Top Left Status */}
        {(cameraActive || demoActive) && (
          <div className="absolute top-3 left-3 flex items-center gap-2">
            <span
              className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-xs font-medium backdrop-blur-md ${
                handDetected
                  ? "border-emerald-500/40 bg-emerald-950/70 text-emerald-200"
                  : "border-slate-600/50 bg-slate-900/75 text-slate-300"
              }`}
            >
              <Hand className="h-3.5 w-3.5" />
              {demoActive
                ? demoLabel || "Demo Running"
                : handDetected
                  ? "Hand Detected"
                  : "Show hand in frame"}
            </span>
            {!handDetected && autoSpaceProgress > 0.02 && (
              <span className="inline-flex items-center gap-1.5 rounded-full border border-cyan-500/40 bg-cyan-950/70 px-2.5 py-1 text-xs font-medium text-cyan-200 backdrop-blur-md">
                Word pause {Math.round(autoSpaceProgress * 100)}%
              </span>
            )}
          </div>
        )}

        {/* Active Live HUD: Top Right Quick Controls */}
        {(cameraActive || demoActive) && (
          <div className="absolute top-3 right-3 flex items-center gap-2">
            {cameraActive && (
              <button
                type="button"
                onClick={onToggleMirror}
                title="Mirror camera"
                className="inline-flex h-8 w-8 items-center justify-center rounded-lg border border-slate-700/70 bg-slate-900/75 text-slate-200 backdrop-blur-md transition hover:bg-slate-800"
              >
                <FlipHorizontal2 className="h-4 w-4" />
              </button>
            )}
            <button
              type="button"
              onClick={demoActive ? onStopDemo : onStopCamera}
              className="inline-flex items-center gap-1.5 rounded-lg border border-rose-500/40 bg-rose-950/75 px-3 py-1.5 text-xs font-medium text-rose-200 backdrop-blur-md transition hover:bg-rose-900/80"
            >
              <CameraOff className="h-3.5 w-3.5" />
              Stop
            </button>
          </div>
        )}

        {/* Active Live HUD: Bottom Letter Ring + Top-3 */}
        {(cameraActive || demoActive) && prediction && handDetected && (
          <div className="absolute right-3 bottom-3 left-3 flex items-end justify-between gap-3">
            <div
              className={`flex items-center gap-3 rounded-2xl border border-slate-700/70 bg-slate-950/80 px-3.5 py-2.5 backdrop-blur-xl transition ${
                justCommitted ? "commit-flash border-cyan-400/70" : ""
              }`}
            >
              <div className="relative flex h-16 w-16 items-center justify-center">
                <svg className="h-16 w-16 -rotate-90" viewBox="0 0 64 64">
                  <circle
                    cx="32"
                    cy="32"
                    r={ringRadius}
                    fill="none"
                    stroke="rgba(148,163,184,0.2)"
                    strokeWidth="5"
                  />
                  <circle
                    cx="32"
                    cy="32"
                    r={ringRadius}
                    fill="none"
                    stroke={justCommitted ? "#22d3ee" : isConfident ? "#818cf8" : "#64748b"}
                    strokeWidth="5"
                    strokeLinecap="round"
                    strokeDasharray={ringCirc}
                    strokeDashoffset={ringOffset}
                    className="transition-[stroke-dashoffset] duration-75"
                  />
                </svg>
                <span className="absolute text-2xl font-extrabold text-white">
                  {prediction.letter}
                </span>
              </div>
              <div>
                <div className="text-[11px] font-medium tracking-wider text-slate-400 uppercase">
                  {justCommitted ? "Letter added!" : isConfident ? "Hold steady" : "Low confidence"}
                </div>
                <div className="text-lg font-bold text-white">
                  {(prediction.confidence * 100).toFixed(1)}%
                </div>
                <div className="font-mono-tech text-[10px] text-slate-500">
                  {prediction.latencyMs.toFixed(1)} ms
                </div>
              </div>
            </div>

            <div className="hidden items-center gap-1.5 rounded-xl border border-slate-700/70 bg-slate-950/80 p-2 backdrop-blur-xl sm:flex">
              {prediction.top3.map((item, idx) => (
                <div
                  key={item.letter}
                  className={`flex min-w-[52px] flex-col items-center rounded-lg px-2 py-1 ${
                    idx === 0 ? "bg-indigo-500/20 text-indigo-200" : "bg-slate-900/80 text-slate-400"
                  }`}
                >
                  <span className="text-sm font-bold">{item.letter}</span>
                  <span className="text-[10px]">{Math.round(item.confidence * 100)}%</span>
                </div>
              ))}
            </div>
          </div>
        )}

        {/* Empty / Start State */}
        {!cameraActive && !demoActive && (
          <div className="absolute inset-0 flex flex-col items-center justify-center bg-[radial-gradient(ellipse_at_top,rgba(99,102,241,0.18),transparent_65%)] p-6 text-center">
            <div className="mb-4 flex h-16 w-16 items-center justify-center rounded-2xl border border-indigo-500/30 bg-indigo-500/10 text-indigo-300 shadow-lg shadow-indigo-500/10">
              {loadingModels ? (
                <Loader2 className="h-8 w-8 animate-spin" />
              ) : (
                <Hand className="h-8 w-8" />
              )}
            </div>
            <h2 className="text-xl font-bold text-white sm:text-2xl">
              {loadingModels ? "Preparing AI Hand Tracker…" : "Show a Sign, See the Sentence"}
            </h2>
            <p className="mt-2 max-w-md text-sm text-slate-400">
              Everything runs privately in your browser using MediaPipe hand tracking and our trained
              ONNX neural network. Hold each ASL letter steady to type words and sentences.
            </p>

            {(loadError || cameraError) && (
              <div className="mt-4 max-w-md rounded-xl border border-rose-500/40 bg-rose-950/60 px-4 py-2.5 text-xs text-rose-200">
                <p>{(loadError || cameraError || "").replace(/^INSECURE_CONTEXT:\s*/, "")}</p>
                {cameraError?.startsWith("INSECURE_CONTEXT:") && (
                  <a
                    href={`http://localhost:${window.location.port || "8000"}${window.location.pathname}${window.location.search}`}
                    className="mt-2 inline-flex items-center rounded-lg bg-rose-500/25 px-3 py-1 font-semibold text-white transition hover:bg-rose-500/40"
                  >
                    Switch to http://localhost:{window.location.port || "8000"}
                  </a>
                )}
              </div>
            )}

            <div className="mt-6 flex flex-wrap items-center justify-center gap-3">
              <button
                type="button"
                disabled={loadingModels}
                onClick={onStartCamera}
                className="inline-flex items-center gap-2 rounded-xl bg-gradient-to-r from-indigo-500 to-violet-500 px-5 py-2.5 text-sm font-semibold text-white shadow-lg shadow-indigo-500/30 transition hover:from-indigo-400 hover:to-violet-400 disabled:cursor-not-allowed disabled:opacity-50"
              >
                <Camera className="h-4 w-4" />
                Start Camera
              </button>

              <button
                type="button"
                disabled={loadingModels}
                onClick={onStartDemo}
                className="inline-flex items-center gap-2 rounded-xl border border-cyan-500/40 bg-cyan-500/10 px-4 py-2.5 text-sm font-semibold text-cyan-200 transition hover:bg-cyan-500/20 disabled:opacity-50"
              >
                <Play className="h-4 w-4" />
                Try Demo (No Camera)
              </button>

              <button
                type="button"
                disabled={loadingModels}
                onClick={() => fileInputRef.current?.click()}
                className="inline-flex items-center gap-2 rounded-xl border border-slate-700 bg-slate-800/80 px-4 py-2.5 text-sm font-medium text-slate-200 transition hover:bg-slate-700 disabled:opacity-50"
              >
                <Upload className="h-4 w-4" />
                Upload Photo
              </button>
            </div>
          </div>
        )}

        <input
          ref={fileInputRef}
          type="file"
          accept="image/*"
          className="hidden"
          onChange={(e) => {
            const file = e.target.files?.[0];
            if (file) onUploadPhoto(file);
            e.target.value = "";
          }}
        />
      </div>

      {/* Quick shortcut hint strip */}
      <div className="flex flex-wrap items-center justify-between gap-2 px-1 text-[11px] text-slate-500">
        <div className="flex flex-wrap items-center gap-3">
          <span>
            <kbd className="rounded border border-slate-700 bg-slate-900 px-1.5 py-0.5 text-slate-300">Space</kbd> Add word
          </span>
          <span>
            <kbd className="rounded border border-slate-700 bg-slate-900 px-1.5 py-0.5 text-slate-300">Backspace</kbd> Undo
          </span>
          <span>
            <kbd className="rounded border border-slate-700 bg-slate-900 px-1.5 py-0.5 text-slate-300">Enter</kbd> Finish & speak
          </span>
          <span>
            <kbd className="rounded border border-slate-700 bg-slate-900 px-1.5 py-0.5 text-slate-300">Esc</kbd> Clear
          </span>
        </div>
        <span>Lower hand briefly for automatic word space</span>
      </div>
    </div>
  );
}
