import { Activity, BookOpen, BarChart3, SlidersHorizontal, Sparkles } from "lucide-react";

interface HeaderProps {
  modelReady: boolean;
  wordAccuracyPct: number | null;
  alphaAccuracyPct: number | null;
  fps: number;
  cameraActive: boolean;
  demoActive: boolean;
  showSettings: boolean;
  onToggleSettings: () => void;
  onOpenGuide: () => void;
  onOpenMetrics: () => void;
}

export function Header({
  modelReady,
  wordAccuracyPct,
  alphaAccuracyPct,
  fps,
  cameraActive,
  demoActive,
  showSettings,
  onToggleSettings,
  onOpenGuide,
  onOpenMetrics,
}: HeaderProps) {
  const statusLabel = cameraActive
    ? `Live · ${fps} FPS`
    : demoActive
      ? "Conversational Demo"
      : modelReady
        ? "Ready"
        : "Loading AI…";

  const statusDot = cameraActive
    ? "bg-emerald-400 animate-pulse"
    : demoActive
      ? "bg-cyan-400 animate-pulse"
      : modelReady
        ? "bg-indigo-400"
        : "bg-amber-400 animate-pulse";

  return (
    <header className="sticky top-0 z-30 border-b border-slate-800/80 bg-slate-950/85 backdrop-blur-xl">
      <div className="mx-auto flex max-w-7xl items-center justify-between gap-4 px-4 py-3 sm:px-6">
        <div className="flex items-center gap-3">
          <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-gradient-to-br from-indigo-500 via-violet-500 to-cyan-500 shadow-lg shadow-indigo-500/25">
            <Sparkles className="h-5 w-5 text-white" />
          </div>
          <div>
            <div className="flex flex-wrap items-center gap-2">
              <h1 className="text-lg font-bold tracking-tight text-white">SignFlow</h1>
              {wordAccuracyPct !== null && (
                <span className="hidden rounded-full border border-cyan-500/30 bg-cyan-500/10 px-2 py-0.5 text-[11px] font-semibold text-cyan-300 sm:inline-flex">
                  75 Signs · {wordAccuracyPct.toFixed(1)}%
                </span>
              )}
              {alphaAccuracyPct !== null && (
                <span className="hidden rounded-full border border-emerald-500/30 bg-emerald-500/10 px-2 py-0.5 text-[11px] font-semibold text-emerald-300 lg:inline-flex">
                  A–Z · {alphaAccuracyPct.toFixed(1)}%
                </span>
              )}
            </div>
            <p className="text-xs text-slate-400">
              Real-Time Conversational ASL → Natural English
            </p>
          </div>
        </div>

        <div className="flex items-center gap-2">
          <div className="hidden items-center gap-2 rounded-full border border-slate-800 bg-slate-900/80 px-3 py-1.5 text-xs font-medium text-slate-300 md:flex">
            <span className={`h-2 w-2 rounded-full ${statusDot}`} />
            <Activity className="h-3.5 w-3.5 text-slate-500" />
            <span>{statusLabel}</span>
          </div>

          <button
            type="button"
            onClick={onOpenGuide}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-800 bg-slate-900/80 px-3 py-1.5 text-xs font-medium text-slate-200 transition hover:border-slate-700 hover:bg-slate-800"
          >
            <BookOpen className="h-3.5 w-3.5 text-indigo-400" />
            <span className="hidden sm:inline">Sign Guide</span>
          </button>

          <button
            type="button"
            onClick={onOpenMetrics}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-800 bg-slate-900/80 px-3 py-1.5 text-xs font-medium text-slate-200 transition hover:border-slate-700 hover:bg-slate-800"
          >
            <BarChart3 className="h-3.5 w-3.5 text-cyan-400" />
            <span className="hidden sm:inline">Model Stats</span>
          </button>

          <button
            type="button"
            onClick={onToggleSettings}
            className={`inline-flex items-center gap-1.5 rounded-lg border px-3 py-1.5 text-xs font-medium transition ${
              showSettings
                ? "border-indigo-500/60 bg-indigo-500/15 text-indigo-200"
                : "border-slate-800 bg-slate-900/80 text-slate-200 hover:border-slate-700 hover:bg-slate-800"
            }`}
          >
            <SlidersHorizontal className="h-3.5 w-3.5" />
            <span className="hidden sm:inline">Controls</span>
          </button>
        </div>
      </div>
    </header>
  );
}
