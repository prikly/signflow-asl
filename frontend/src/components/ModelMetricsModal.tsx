import { useState } from "react";
import { Cpu, Database, Gauge, Layers, ShieldCheck, X } from "lucide-react";
import type { WordModelMetadata } from "../ml/wordOnnxPredictor";

export interface ModelMetadata {
  model_name: string;
  num_classes: number;
  feature_dim: number;
  train_samples: number;
  val_samples: number;
  test_samples: number;
  best_epoch: number;
  accuracy: number;
  top3_accuracy: number;
  macro_f1: number;
  mirrored_accuracy?: number;
  onnx_size_mb?: number;
  onnx_cpu_latency_ms?: number;
}

interface ModelMetricsModalProps {
  open: boolean;
  metadata: ModelMetadata | null;
  wordMetadata: WordModelMetadata | null;
  onClose: () => void;
}

export function ModelMetricsModal({
  open,
  metadata,
  wordMetadata,
  onClose,
}: ModelMetricsModalProps) {
  const [tab, setTab] = useState<"conversation" | "alphabet">("conversation");
  if (!open) return null;

  const isConv = tab === "conversation";
  const active = isConv ? wordMetadata : metadata;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4 backdrop-blur-sm"
      onClick={onClose}
    >
      <div
        className="w-full max-w-2xl overflow-hidden rounded-2xl border border-slate-700 bg-slate-900 shadow-2xl"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 px-5 py-4">
          <div>
            <h2 className="text-lg font-bold text-white">Dual-Model Performance & Architecture</h2>
            <p className="text-xs text-slate-400">
              Verified on held-out test splits — exported as single-file ONNX for browser WASM.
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

        <div className="border-b border-slate-800 bg-slate-950/50 px-5 py-2.5">
          <div className="inline-flex rounded-xl border border-slate-800 bg-slate-950 p-1">
            <button
              type="button"
              onClick={() => setTab("conversation")}
              className={`rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                isConv ? "bg-cyan-500/25 text-cyan-200" : "text-slate-400 hover:text-slate-200"
              }`}
            >
              Conversational (75 Signs)
            </button>
            <button
              type="button"
              onClick={() => setTab("alphabet")}
              className={`rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                !isConv ? "bg-indigo-500/25 text-indigo-200" : "text-slate-400 hover:text-slate-200"
              }`}
            >
              Fingerspelling (A–Z)
            </button>
          </div>
        </div>

        <div className="p-5">
          {!active ? (
            <p className="py-6 text-center text-sm text-slate-400">Model metadata unavailable.</p>
          ) : (
            <div className="space-y-4">
              <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                <div className="rounded-xl border border-emerald-500/30 bg-emerald-500/10 p-3">
                  <div className="text-[10px] font-semibold text-emerald-300 uppercase">
                    Test Top-1
                  </div>
                  <div className="mt-1 text-2xl font-extrabold text-white">
                    {(active.accuracy * 100).toFixed(1)}%
                  </div>
                </div>
                <div className="rounded-xl border border-cyan-500/30 bg-cyan-500/10 p-3">
                  <div className="text-[10px] font-semibold text-cyan-300 uppercase">
                    Test Top-3
                  </div>
                  <div className="mt-1 text-2xl font-extrabold text-white">
                    {(active.top3_accuracy * 100).toFixed(1)}%
                  </div>
                </div>
                <div className="rounded-xl border border-indigo-500/30 bg-indigo-500/10 p-3">
                  <div className="text-[10px] font-semibold text-indigo-300 uppercase">
                    Macro F1
                  </div>
                  <div className="mt-1 text-2xl font-extrabold text-white">
                    {(active.macro_f1 * 100).toFixed(1)}%
                  </div>
                </div>
                <div className="rounded-xl border border-violet-500/30 bg-violet-500/10 p-3">
                  <div className="text-[10px] font-semibold text-violet-300 uppercase">
                    Mirrored
                  </div>
                  <div className="mt-1 text-2xl font-extrabold text-white">
                    {active.mirrored_accuracy
                      ? `${(active.mirrored_accuracy * 100).toFixed(1)}%`
                      : "—"}
                  </div>
                </div>
              </div>

              <div className="grid gap-3 sm:grid-cols-2">
                <div className="rounded-xl border border-slate-800 bg-slate-950/70 p-3.5 text-xs">
                  <div className="flex items-center gap-1.5 font-semibold text-slate-200">
                    <Layers className="h-3.5 w-3.5 text-indigo-400" />
                    Architecture
                  </div>
                  <p className="mt-1 text-slate-400">{active.model_name}</p>
                  <p className="mt-1 font-mono-tech text-[11px] text-slate-500">
                    {isConv && wordMetadata
                      ? `Input: (${wordMetadata.seq_len}, ${wordMetadata.feature_dim}) → ${wordMetadata.num_classes} signs`
                      : `Input: (${active.feature_dim},) → ${active.num_classes} letters`}
                  </p>
                </div>

                <div className="rounded-xl border border-slate-800 bg-slate-950/70 p-3.5 text-xs">
                  <div className="flex items-center gap-1.5 font-semibold text-slate-200">
                    <Database className="h-3.5 w-3.5 text-cyan-400" />
                    Dataset Split
                  </div>
                  <p className="mt-1 text-slate-400">
                    {active.train_samples.toLocaleString()} train ·{" "}
                    {active.val_samples.toLocaleString()} val ·{" "}
                    {active.test_samples.toLocaleString()} test
                  </p>
                  <p className="mt-1 truncate text-[11px] text-slate-500">
                    {isConv && wordMetadata
                      ? wordMetadata.dataset
                      : "ASL Now + ASL Alphabets v0.3"}
                  </p>
                </div>

                <div className="rounded-xl border border-slate-800 bg-slate-950/70 p-3.5 text-xs">
                  <div className="flex items-center gap-1.5 font-semibold text-slate-200">
                    <Gauge className="h-3.5 w-3.5 text-emerald-400" />
                    ONNX Runtime Speed
                  </div>
                  <p className="mt-1 text-slate-400">
                    {active.onnx_cpu_latency_ms
                      ? `${active.onnx_cpu_latency_ms.toFixed(2)} ms / inference (CPU)`
                      : "Sub-millisecond / real-time WASM"}
                  </p>
                  {active.onnx_size_mb && (
                    <p className="mt-1 text-[11px] text-slate-500">
                      Single-file ONNX size: {active.onnx_size_mb} MB
                    </p>
                  )}
                </div>

                <div className="rounded-xl border border-slate-800 bg-slate-950/70 p-3.5 text-xs">
                  <div className="flex items-center gap-1.5 font-semibold text-slate-200">
                    <ShieldCheck className="h-3.5 w-3.5 text-violet-400" />
                    Zero Train/Serve Skew
                  </div>
                  <p className="mt-1 text-slate-400">
                    Baked normalization buffers & verified Python ↔ TypeScript feature parity.
                  </p>
                  <p className="mt-1 flex items-center gap-1 text-[11px] text-slate-500">
                    <Cpu className="h-3 w-3" /> Runs 100% locally in browser WASM
                  </p>
                </div>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
