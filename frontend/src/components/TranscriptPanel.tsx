import {
  Check,
  Copy,
  CornerDownLeft,
  Delete,
  Download,
  RotateCcw,
  Space,
  Sparkles,
  Trash2,
  Volume2,
  VolumeX,
} from "lucide-react";
import { useState } from "react";
import type { PredictionResult } from "../ml/onnxPredictor";

export interface SentenceRecord {
  id: string;
  text: string;
  timestamp: string;
}

interface TranscriptPanelProps {
  prediction: PredictionResult | null;
  handDetected: boolean;
  holdProgress: number;
  justCommitted: boolean;
  confidenceThreshold: number;
  currentWord: string;
  suggestions: string[];
  liveSentence: string;
  history: SentenceRecord[];
  autoSpeak: boolean;
  onToggleAutoSpeak: () => void;
  onAcceptSuggestion: (word: string) => void;
  onCommitWord: () => void;
  onBackspace: () => void;
  onFinishSentence: () => void;
  onClearAll: () => void;
  onSpeakText: (text: string) => void;
  onClearHistory: () => void;
}

export function TranscriptPanel({
  prediction,
  handDetected,
  holdProgress,
  justCommitted,
  confidenceThreshold,
  currentWord,
  suggestions,
  liveSentence,
  history,
  autoSpeak,
  onToggleAutoSpeak,
  onAcceptSuggestion,
  onCommitWord,
  onBackspace,
  onFinishSentence,
  onClearAll,
  onSpeakText,
  onClearHistory,
}: TranscriptPanelProps) {
  const [copiedId, setCopiedId] = useState<string | null>(null);

  const handleCopy = async (text: string, id: string) => {
    if (!text) return;
    await navigator.clipboard.writeText(text);
    setCopiedId(id);
    setTimeout(() => setCopiedId((prev) => (prev === id ? null : prev)), 1500);
  };

  const handleExport = () => {
    const lines = history.map((h) => `[${h.timestamp}] ${h.text}`);
    if (liveSentence) lines.unshift(`[Current] ${liveSentence}`);
    const blob = new Blob([lines.join("\n")], { type: "text/plain;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "signflow-transcript.txt";
    a.click();
    URL.revokeObjectURL(url);
  };

  const activeLetter = handDetected && prediction ? prediction.letter : "—";
  const activeConf = handDetected && prediction ? Math.round(prediction.confidence * 100) : 0;
  const isConfident =
    handDetected && prediction !== null && prediction.confidence >= confidenceThreshold;

  return (
    <div className="flex flex-col gap-4">
      {/* Zone 1: Live Letter */}
      <div
        className={`rounded-2xl border bg-slate-900/90 p-4 transition ${
          justCommitted
            ? "commit-flash border-cyan-400/60"
            : isConfident
              ? "border-indigo-500/40"
              : "border-slate-800"
        }`}
      >
        <div className="flex items-center justify-between gap-3">
          <div className="flex items-center gap-4">
            <div className="flex h-16 w-16 items-center justify-center rounded-2xl border border-slate-700/80 bg-slate-950 text-4xl font-extrabold text-white shadow-inner">
              {activeLetter}
            </div>
            <div>
              <div className="text-[11px] font-semibold tracking-widest text-indigo-400 uppercase">
                Letter
              </div>
              <div className="mt-0.5 text-sm font-medium text-slate-200">
                {!handDetected
                  ? "Waiting for hand sign…"
                  : justCommitted
                    ? `Added "${activeLetter}" to word`
                    : isConfident
                      ? `Hold steady (${Math.round(holdProgress * 100)}%)`
                      : "Adjust hand closer for clarity"}
              </div>
              <div className="mt-2 h-1.5 w-40 overflow-hidden rounded-full bg-slate-800">
                <div
                  className={`h-full rounded-full transition-all duration-100 ${
                    justCommitted
                      ? "bg-cyan-400"
                      : isConfident
                        ? "bg-gradient-to-r from-indigo-500 to-cyan-400"
                        : "bg-slate-600"
                  }`}
                  style={{ width: `${Math.max(activeConf, Math.round(holdProgress * 100))}%` }}
                />
              </div>
            </div>
          </div>
          <div className="text-right">
            <span className="font-mono-tech text-xl font-bold text-slate-100">
              {handDetected ? `${activeConf}%` : "--"}
            </span>
            <div className="text-[10px] text-slate-500">confidence</div>
          </div>
        </div>
      </div>

      {/* Zone 2: Current Word + Autocomplete */}
      <div className="rounded-2xl border border-slate-800 bg-slate-900/90 p-4">
        <div className="flex items-center justify-between gap-2">
          <span className="text-[11px] font-semibold tracking-widest text-cyan-400 uppercase">
            Word
          </span>
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              onClick={onBackspace}
              className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-800/80 px-2.5 py-1 text-xs font-medium text-slate-200 transition hover:bg-slate-700"
              title="Delete last letter or word"
            >
              <Delete className="h-3.5 w-3.5" />
              Undo
            </button>
            <button
              type="button"
              onClick={onCommitWord}
              disabled={!currentWord}
              className="inline-flex items-center gap-1 rounded-lg border border-cyan-500/40 bg-cyan-500/15 px-2.5 py-1 text-xs font-medium text-cyan-200 transition hover:bg-cyan-500/25 disabled:cursor-not-allowed disabled:opacity-40"
            >
              <Space className="h-3.5 w-3.5" />
              Add Word
            </button>
          </div>
        </div>

        <div className="mt-2 flex min-h-[44px] items-center rounded-xl border border-slate-800/90 bg-slate-950/90 px-4 py-2">
          {currentWord ? (
            <span className="font-mono-tech text-2xl font-bold tracking-wider text-white">
              {currentWord}
              <span className="ml-0.5 inline-block h-6 w-0.5 animate-pulse bg-cyan-400 align-middle" />
            </span>
          ) : (
            <span className="text-sm text-slate-500">Letters will assemble here…</span>
          )}
        </div>

        {suggestions.length > 0 && (
          <div className="mt-3 flex flex-wrap items-center gap-1.5">
            <span className="mr-1 inline-flex items-center gap-1 text-[10px] font-medium text-slate-500 uppercase">
              <Sparkles className="h-3 w-3 text-indigo-400" />
              Suggestions
            </span>
            {suggestions.map((word) => (
              <button
                key={word}
                type="button"
                onClick={() => onAcceptSuggestion(word)}
                className="rounded-lg border border-slate-700/80 bg-slate-800/70 px-2.5 py-1 text-xs font-semibold text-slate-200 transition hover:border-indigo-500/60 hover:bg-indigo-500/20 hover:text-indigo-200"
              >
                {word}
              </button>
            ))}
          </div>
        )}
      </div>

      {/* Zone 3: Full Sentence */}
      <div className="rounded-2xl border border-indigo-500/30 bg-gradient-to-br from-slate-900 via-slate-900 to-indigo-950/40 p-5 shadow-xl shadow-indigo-950/30">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <span className="text-[11px] font-semibold tracking-widest text-violet-300 uppercase">
            Sentence Output
          </span>
          <button
            type="button"
            onClick={onToggleAutoSpeak}
            className={`inline-flex items-center gap-1 rounded-full border px-2.5 py-0.5 text-[11px] font-medium transition ${
              autoSpeak
                ? "border-emerald-500/40 bg-emerald-500/15 text-emerald-200"
                : "border-slate-700 bg-slate-800/70 text-slate-400"
            }`}
          >
            {autoSpeak ? <Volume2 className="h-3 w-3" /> : <VolumeX className="h-3 w-3" />}
            Auto-Speak {autoSpeak ? "On" : "Off"}
          </button>
        </div>

        <div className="mt-3 min-h-[96px] rounded-xl border border-slate-800/80 bg-slate-950/80 p-4">
          {liveSentence ? (
            <p className="text-2xl leading-snug font-semibold tracking-tight text-white">
              {liveSentence}
            </p>
          ) : (
            <p className="text-base text-slate-500">
              Your signed sentence will appear here with automatic grammar polish & punctuation.
            </p>
          )}
        </div>

        <div className="mt-3 flex flex-wrap items-center gap-2">
          <button
            type="button"
            disabled={!liveSentence}
            onClick={() => onSpeakText(liveSentence)}
            className="inline-flex items-center gap-1.5 rounded-xl bg-indigo-500 px-3.5 py-2 text-xs font-semibold text-white shadow-md shadow-indigo-500/25 transition hover:bg-indigo-400 disabled:cursor-not-allowed disabled:opacity-40"
          >
            <Volume2 className="h-3.5 w-3.5" />
            Speak
          </button>

          <button
            type="button"
            disabled={!liveSentence}
            onClick={() => handleCopy(liveSentence, "live")}
            className="inline-flex items-center gap-1.5 rounded-xl border border-slate-700 bg-slate-800 px-3 py-2 text-xs font-medium text-slate-200 transition hover:bg-slate-700 disabled:cursor-not-allowed disabled:opacity-40"
          >
            {copiedId === "live" ? (
              <Check className="h-3.5 w-3.5 text-emerald-400" />
            ) : (
              <Copy className="h-3.5 w-3.5" />
            )}
            {copiedId === "live" ? "Copied" : "Copy"}
          </button>

          <button
            type="button"
            disabled={!liveSentence}
            onClick={onFinishSentence}
            className="inline-flex items-center gap-1.5 rounded-xl border border-emerald-500/40 bg-emerald-500/15 px-3 py-2 text-xs font-semibold text-emerald-200 transition hover:bg-emerald-500/25 disabled:cursor-not-allowed disabled:opacity-40"
          >
            <CornerDownLeft className="h-3.5 w-3.5" />
            Finish
          </button>

          <button
            type="button"
            disabled={!liveSentence}
            onClick={onClearAll}
            className="ml-auto inline-flex items-center gap-1.5 rounded-xl border border-slate-800 bg-slate-900 px-3 py-2 text-xs font-medium text-slate-400 transition hover:border-rose-500/40 hover:text-rose-300 disabled:cursor-not-allowed disabled:opacity-40"
          >
            <RotateCcw className="h-3.5 w-3.5" />
            Clear
          </button>
        </div>
      </div>

      {/* Recent Sentences History */}
      <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-4">
        <div className="flex items-center justify-between gap-2">
          <h3 className="text-xs font-semibold tracking-wider text-slate-400 uppercase">
            Transcript History ({history.length})
          </h3>
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              disabled={history.length === 0 && !liveSentence}
              onClick={handleExport}
              className="inline-flex items-center gap-1 rounded-lg border border-slate-800 px-2 py-1 text-[11px] font-medium text-slate-400 transition hover:border-slate-700 hover:text-slate-200 disabled:opacity-40"
            >
              <Download className="h-3 w-3" />
              Export .txt
            </button>
            {history.length > 0 && (
              <button
                type="button"
                onClick={onClearHistory}
                className="inline-flex items-center gap-1 rounded-lg border border-slate-800 px-2 py-1 text-[11px] font-medium text-slate-400 transition hover:border-rose-500/40 hover:text-rose-300"
              >
                <Trash2 className="h-3 w-3" />
              </button>
            )}
          </div>
        </div>

        <div className="mt-3 max-h-48 space-y-2 overflow-y-auto pr-1">
          {history.length === 0 ? (
            <p className="py-3 text-center text-xs text-slate-500">
              Completed sentences are saved here for replay and export.
            </p>
          ) : (
            history.map((item) => (
              <div
                key={item.id}
                className="flex items-center justify-between gap-3 rounded-xl border border-slate-800/80 bg-slate-950/70 px-3 py-2"
              >
                <div className="min-w-0">
                  <p className="truncate text-sm font-medium text-slate-200">{item.text}</p>
                  <span className="text-[10px] text-slate-500">{item.timestamp}</span>
                </div>
                <div className="flex shrink-0 items-center gap-1">
                  <button
                    type="button"
                    onClick={() => onSpeakText(item.text)}
                    className="rounded-lg p-1.5 text-slate-400 transition hover:bg-slate-800 hover:text-indigo-300"
                    title="Speak"
                  >
                    <Volume2 className="h-3.5 w-3.5" />
                  </button>
                  <button
                    type="button"
                    onClick={() => handleCopy(item.text, item.id)}
                    className="rounded-lg p-1.5 text-slate-400 transition hover:bg-slate-800 hover:text-emerald-300"
                    title="Copy"
                  >
                    {copiedId === item.id ? (
                      <Check className="h-3.5 w-3.5 text-emerald-400" />
                    ) : (
                      <Copy className="h-3.5 w-3.5" />
                    )}
                  </button>
                </div>
              </div>
            ))
          )}
        </div>
      </div>
    </div>
  );
}
