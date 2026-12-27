import { X, Cpu, Database, Zap, CheckCircle2 } from "lucide-react";

export interface ModelMetadata {
  model_name: string;
  architecture: string;
  num_classes: number;
  feature_dim: number;
  onnx_size_kb: number;
  test_samples: number;
  accuracy: number;
  top3_accuracy: number;
  macro_f1: number;
  mirrored_test_accuracy: number;
  inference_latency_ms: number;
  per_source?: Record<string, { count: number; accuracy: number; macro_f1: number }>;
  per_class?: Record<string, { precision: number; recall: number; f1: number; support: number }>;
  dataset?: {
    sources?: string[];
    retained_samples?: number;
    dropped_duplicates?: number;
    splits?: { train: number; val: number; test: number };
  };
}

interface ModelMetricsModalProps {
  open: boolean;
  metadata: ModelMetadata | null;
  onClose: () => void;
}

export function ModelMetricsModal({ open, metadata, onClose }: ModelMetricsModalProps) {
  if (!open) return null;

  const perClassEntries = metadata?.per_class ? Object.entries(metadata.per_class) : [];

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4 backdrop-blur-sm">
      <div className="flex max-h-[85vh] w-full max-w-3xl flex-col overflow-hidden rounded-2xl border border-slate-700 bg-slate-900 shadow-2xl">
        <div className="flex items-center justify-between border-b border-slate-800 px-5 py-4">
          <div>
            <h2 className="text-lg font-bold text-white">Model Performance & Architecture</h2>
            <p className="text-xs text-slate-400">
              {metadata?.model_name ?? "SignFlow ASLResNetMLP"} — verified on held-out test split
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg p-1.5 text-slate-400 transition hover:bg-slate-800 hover:text-white"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        <div className="space-y-5 overflow-y-auto p-5">
          {!metadata ? (
            <p className="py-6 text-center text-sm text-slate-400">Model metadata unavailable.</p>
          ) : (
            <>
              <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                <div className="rounded-xl border border-slate-800 bg-slate-950/80 p-3">
                  <div className="flex items-center gap-1.5 text-[11px] text-slate-400">
                    <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400" />
                    Test Accuracy
                  </div>
                  <div className="mt-1 text-2xl font-extrabold text-emerald-300">
                    {(metadata.accuracy * 100).toFixed(2)}%
                  </div>
                </div>

                <div className="rounded-xl border border-slate-800 bg-slate-950/80 p-3">
                  <div className="flex items-center gap-1.5 text-[11px] text-slate-400">
                    <Cpu className="h-3.5 w-3.5 text-indigo-400" />
                    Macro F1
                  </div>
                  <div className="mt-1 text-2xl font-extrabold text-indigo-300">
                    {(metadata.macro_f1 * 100).toFixed(2)}%
                  </div>
                </div>

                <div className="rounded-xl border border-slate-800 bg-slate-950/80 p-3">
                  <div className="flex items-center gap-1.5 text-[11px] text-slate-400">
                    <Database className="h-3.5 w-3.5 text-cyan-400" />
                    Mirror Accuracy
                  </div>
                  <div className="mt-1 text-2xl font-extrabold text-cyan-300">
                    {(metadata.mirrored_test_accuracy * 100).toFixed(2)}%
                  </div>
                </div>

                <div className="rounded-xl border border-slate-800 bg-slate-950/80 p-3">
                  <div className="flex items-center gap-1.5 text-[11px] text-slate-400">
                    <Zap className="h-3.5 w-3.5 text-amber-400" />
                    Latency
                  </div>
                  <div className="mt-1 text-2xl font-extrabold text-amber-300">
                    {metadata.inference_latency_ms.toFixed(2)} ms
                  </div>
                </div>
              </div>

              <div className="grid gap-3 rounded-xl border border-slate-800 bg-slate-950/60 p-4 text-xs sm:grid-cols-2">
                <div>
                  <div className="text-slate-500">Architecture</div>
                  <div className="font-medium text-slate-200">{metadata.architecture}</div>
                </div>
                <div>
                  <div className="text-slate-500">ONNX Bundle Size</div>
                  <div className="font-medium text-slate-200">{metadata.onnx_size_kb} KB (single-file)</div>
                </div>
                <div>
                  <div className="text-slate-500">Cleaned Samples</div>
                  <div className="font-medium text-slate-200">
                    {metadata.dataset?.retained_samples?.toLocaleString() ?? "—"} retained (
                    {metadata.dataset?.dropped_duplicates?.toLocaleString() ?? 0} duplicates removed)
                  </div>
                </div>
                <div>
                  <div className="text-slate-500">Top-3 Accuracy</div>
                  <div className="font-medium text-slate-200">
                    {(metadata.top3_accuracy * 100).toFixed(2)}%
                  </div>
                </div>
              </div>

              {perClassEntries.length > 0 && (
                <div>
                  <h3 className="mb-2.5 text-xs font-semibold tracking-wider text-slate-400 uppercase">
                    Per-Letter F1 Score (A–Z)
                  </h3>
                  <div className="grid grid-cols-2 gap-x-4 gap-y-1.5 sm:grid-cols-3">
                    {perClassEntries.map(([letter, m]) => (
                      <div key={letter} className="flex items-center gap-2 text-xs">
                        <span className="w-4 font-bold text-white">{letter}</span>
                        <div className="h-2 flex-1 overflow-hidden rounded-full bg-slate-800">
                          <div
                            className={`h-full rounded-full ${
                              m.f1 >= 0.9
                                ? "bg-emerald-400"
                                : m.f1 >= 0.8
                                  ? "bg-indigo-400"
                                  : "bg-amber-400"
                            }`}
                            style={{ width: `${Math.round(m.f1 * 100)}%` }}
                          />
                        </div>
                        <span className="w-9 text-right font-mono-tech text-[10px] text-slate-400">
                          {Math.round(m.f1 * 100)}%
                        </span>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </>
          )}
        </div>
      </div>
    </div>
  );
}
