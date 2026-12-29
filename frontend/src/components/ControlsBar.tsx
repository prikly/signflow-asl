import { Eye, FlipHorizontal2, Volume2, VolumeX } from "lucide-react";

interface ControlsBarProps {
  mode: "conversation" | "fingerspell";
  holdDurationMs: number;
  confidenceThreshold: number;
  autoSpaceMs: number;
  mirrorCamera: boolean;
  showSkeleton: boolean;
  soundEnabled: boolean;
  onChangeHold: (val: number) => void;
  onChangeConfidence: (val: number) => void;
  onChangeAutoSpace: (val: number) => void;
  onToggleMirror: () => void;
  onToggleSkeleton: () => void;
  onToggleSound: () => void;
}

export function ControlsBar({
  mode,
  holdDurationMs,
  confidenceThreshold,
  autoSpaceMs,
  mirrorCamera,
  showSkeleton,
  soundEnabled,
  onChangeHold,
  onChangeConfidence,
  onChangeAutoSpace,
  onToggleMirror,
  onToggleSkeleton,
  onToggleSound,
}: ControlsBarProps) {
  return (
    <div className="rounded-2xl border border-slate-800 bg-slate-900/90 p-4 shadow-xl shadow-black/30">
      <div className="grid gap-4 md:grid-cols-3">
        <label className="flex flex-col gap-1.5">
          <div className="flex items-center justify-between text-xs">
            <span className="font-medium text-slate-300">
              {mode === "conversation" ? "Sign Cooldown" : "Hold-to-Type Delay"}
            </span>
            <span className="font-mono-tech text-indigo-300">
              {(holdDurationMs / 1000).toFixed(2)}s
            </span>
          </div>
          <input
            type="range"
            min={450}
            max={1800}
            step={50}
            value={holdDurationMs}
            onChange={(e) => onChangeHold(Number(e.target.value))}
            className="h-1.5 w-full cursor-pointer appearance-none rounded-lg bg-slate-700 accent-indigo-500"
          />
          <span className="text-[10px] text-slate-500">
            {mode === "conversation"
              ? "Prevents accidental repeat of the same sign"
              : "Faster for fluent signers, slower for beginners"}
          </span>
        </label>

        <label className="flex flex-col gap-1.5">
          <div className="flex items-center justify-between text-xs">
            <span className="font-medium text-slate-300">Confidence Threshold</span>
            <span className="font-mono-tech text-cyan-300">
              {Math.round(confidenceThreshold * 100)}%
            </span>
          </div>
          <input
            type="range"
            min={0.35}
            max={0.9}
            step={0.05}
            value={confidenceThreshold}
            onChange={(e) => onChangeConfidence(Number(e.target.value))}
            className="h-1.5 w-full cursor-pointer appearance-none rounded-lg bg-slate-700 accent-cyan-500"
          />
          <span className="text-[10px] text-slate-500">
            Higher threshold reduces false detections
          </span>
        </label>

        <label className="flex flex-col gap-1.5">
          <div className="flex items-center justify-between text-xs">
            <span className="font-medium text-slate-300">
              {mode === "conversation" ? "Auto-Finish Pause" : "Auto-Space Pause"}
            </span>
            <span className="font-mono-tech text-violet-300">
              {(autoSpaceMs / 1000).toFixed(1)}s
            </span>
          </div>
          <input
            type="range"
            min={800}
            max={3500}
            step={100}
            value={autoSpaceMs}
            onChange={(e) => onChangeAutoSpace(Number(e.target.value))}
            className="h-1.5 w-full cursor-pointer appearance-none rounded-lg bg-slate-700 accent-violet-500"
          />
          <span className="text-[10px] text-slate-500">
            {mode === "conversation"
              ? "Lower hands briefly after finishing a sentence"
              : "Seconds with hand lowered to finish word"}
          </span>
        </label>
      </div>

      <div className="mt-4 flex flex-wrap items-center gap-2 border-t border-slate-800 pt-3">
        <button
          type="button"
          onClick={onToggleMirror}
          className={`inline-flex items-center gap-1.5 rounded-lg border px-3 py-1.5 text-xs font-medium transition ${
            mirrorCamera
              ? "border-indigo-500/50 bg-indigo-500/15 text-indigo-200"
              : "border-slate-700 bg-slate-800/60 text-slate-400"
          }`}
        >
          <FlipHorizontal2 className="h-3.5 w-3.5" />
          Mirror Camera
        </button>

        <button
          type="button"
          onClick={onToggleSkeleton}
          className={`inline-flex items-center gap-1.5 rounded-lg border px-3 py-1.5 text-xs font-medium transition ${
            showSkeleton
              ? "border-cyan-500/50 bg-cyan-500/15 text-cyan-200"
              : "border-slate-700 bg-slate-800/60 text-slate-400"
          }`}
        >
          <Eye className="h-3.5 w-3.5" />
          Skeleton Overlay
        </button>

        <button
          type="button"
          onClick={onToggleSound}
          className={`inline-flex items-center gap-1.5 rounded-lg border px-3 py-1.5 text-xs font-medium transition ${
            soundEnabled
              ? "border-emerald-500/50 bg-emerald-500/15 text-emerald-200"
              : "border-slate-700 bg-slate-800/60 text-slate-400"
          }`}
        >
          {soundEnabled ? <Volume2 className="h-3.5 w-3.5" /> : <VolumeX className="h-3.5 w-3.5" />}
          Commit Chime
        </button>
      </div>
    </div>
  );
}
