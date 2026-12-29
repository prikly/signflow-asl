import {
  Check,
  Copy,
  CornerDownLeft,
  Delete,
  Download,
  Keyboard,
  RotateCcw,
  Space,
  Sparkles,
  Trash2,
  Volume2,
  VolumeX,
  X,
} from "lucide-react";
import { useState } from "react";
import type { PredictionResult } from "../ml/onnxPredictor";
import type { WordPredictionResult } from "../ml/wordOnnxPredictor";

export interface SentenceRecord {
  id: string;
  text: string;
  gloss: string;
  timestamp: string;
}

export interface GlossToken {
  id: string;
  text: string;
  source: "sign" | "spelled";
}

interface TranscriptPanelProps {
  mode: "conversation" | "fingerspell";
  prediction: PredictionResult | null;
  wordPrediction: WordPredictionResult | null;
  handDetected: boolean;
  holdProgress: number;
  justCommitted: boolean;
  confidenceThreshold: number;
  currentWord: string;
  suggestions: string[];
  glossTokens: GlossToken[];
  liveSentence: string;
  history: SentenceRecord[];
  autoSpeak: boolean;
  onToggleAutoSpeak: () => void;
  onAcceptSuggestion: (word: string) => void;
  onCommitWord: () => void;
  onPickCandidateSign: (sign: string) => void;
  onRemoveGloss: (id: string) => void;
  onSwitchToSpell: () => void;
  onBackspace: () => void;
  onFinishSentence: () => void;
  onClearAll: () => void;
  onSpeakText: (text: string) => void;
  onClearHistory: () => void;
}

export function TranscriptPanel({
  mode,
  prediction,
  wordPrediction,
  handDetected,
  holdProgress,
  justCommitted,
  confidenceThreshold,
  currentWord,
  suggestions,
  glossTokens,
  liveSentence,
  history,
  autoSpeak,
  onToggleAutoSpeak,
  onAcceptSuggestion,
  onCommitWord,
  onPickCandidateSign,
  onRemoveGloss,
  onSwitchToSpell,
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
    const lines = history.map((h) => `[${h.timestamp}] ${h.text}  (${h.gloss})`);
    if (liveSentence) {
      lines.unshift(`[Current] ${liveSentence}  (${glossTokens.map((t) => t.text).join(" ")})`);
    }
    const blob = new Blob([lines.join("\n")], { type: "text/plain;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "signflow-conversation.txt";
    a.click();
    URL.revokeObjectURL(url);
  };

  const activeLetter = handDetected && prediction ? prediction.letter : "—";
  const activeLetterConf = handDetected && prediction ? Math.round(prediction.confidence * 100) : 0;
  const isLetterConf =
    handDetected && prediction !== null && prediction.confidence >= confidenceThreshold;

  const activeWord = wordPrediction ? wordPrediction.sign : "—";
  const activeWordConf = wordPrediction ? Math.round(wordPrediction.confidence * 100) : 0;
  const isWordConf = wordPrediction !== null && wordPrediction.confidence >= confidenceThreshold;

  return (
    <div className="flex flex-col gap-4">
      {/* Zone 1: Live Detection (Adapts to Mode) */}
      {mode === "conversation" ? (
        <div
          className={`rounded-2xl border bg-slate-900/90 p-4 transition ${
            justCommitted
              ? "commit-flash border-cyan-400/60"
              : isWordConf
                ? "border-cyan-500/40"
                : "border-slate-800"
          }`}
        >
          <div className="flex items-center justify-between gap-3">
            <div className="min-w-0 flex-1">
              <div className="text-[11px] font-semibold tracking-widest text-cyan-400 uppercase">
                Live Sign
              </div>
              <div className="mt-1 truncate text-2xl font-extrabold tracking-tight text-white">
                {wordPrediction ? activeWord : "Waiting…"}
              </div>
              <div className="mt-2 h-1.5 w-full max-w-[200px] overflow-hidden rounded-full bg-slate-800">
                <div
                  className={`h-full rounded-full transition-all duration-150 ${
                    justCommitted
                      ? "bg-emerald-400"
                      : isWordConf
                        ? "bg-gradient-to-r from-indigo-500 to-cyan-400"
                        : "bg-slate-600"
                  }`}
                  style={{ width: `${Math.max(activeWordConf, Math.round(holdProgress * 100))}%` }}
                />
              </div>
            </div>
            <div className="text-right">
              <span className="font-mono-tech text-xl font-bold text-slate-100">
                {wordPrediction ? `${activeWordConf}%` : "--"}
              </span>
              <div className="text-[10px] text-slate-500">confidence</div>
            </div>
          </div>

          {wordPrediction && (
            <div className="mt-3 flex flex-wrap items-center gap-1.5">
              <span className="mr-1 text-[10px] font-medium text-slate-500 uppercase">
                Quick pick:
              </span>
              {wordPrediction.top3.map((cand) => (
                <button
                  key={cand.sign}
                  type="button"
                  onClick={() => onPickCandidateSign(cand.sign)}
                  className="rounded-lg border border-slate-700/80 bg-slate-800/70 px-2 py-0.5 text-[11px] font-semibold text-slate-200 transition hover:border-cyan-500/50 hover:bg-cyan-500/20 hover:text-cyan-100"
                >
                  {cand.sign}{" "}
                  <span className="text-[10px] text-slate-400">
                    {Math.round(cand.confidence * 100)}%
                  </span>
                </button>
              ))}
            </div>
          )}
        </div>
      ) : (
        <div
          className={`rounded-2xl border bg-slate-900/90 p-4 transition ${
            justCommitted
              ? "commit-flash border-cyan-400/60"
              : isLetterConf
                ? "border-indigo-500/40"
                : "border-slate-800"
          }`}
        >
          <div className="flex items-center justify-between gap-3">
            <div className="flex items-center gap-3">
              <div className="flex h-14 w-14 items-center justify-center rounded-xl border border-slate-700/80 bg-slate-950 text-3xl font-extrabold text-white">
                {activeLetter}
              </div>
              <div>
                <div className="text-[11px] font-semibold tracking-widest text-indigo-400 uppercase">
                  Fingerspelling Word
                </div>
                <div className="mt-0.5 font-mono-tech text-lg font-bold tracking-wider text-white">
                  {currentWord || <span className="font-sans text-xs font-normal text-slate-500">Hold letters to spell…</span>}
                </div>
              </div>
            </div>
            <div className="text-right">
              <span className="font-mono-tech text-lg font-bold text-slate-100">
                {handDetected ? `${activeLetterConf}%` : "--"}
              </span>
              <div className="text-[10px] text-slate-500">letter</div>
            </div>
          </div>

          <div className="mt-3 flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap items-center gap-1.5">
              {suggestions.length > 0 && (
                <>
                  <Sparkles className="h-3 w-3 text-indigo-400" />
                  {suggestions.map((word) => (
                    <button
                      key={word}
                      type="button"
                      onClick={() => onAcceptSuggestion(word)}
                      className="rounded-lg border border-slate-700/80 bg-slate-800/70 px-2 py-0.5 text-xs font-semibold text-slate-200 transition hover:border-indigo-500/60 hover:bg-indigo-500/20"
                    >
                      {word}
                    </button>
                  ))}
                </>
              )}
            </div>
            <button
              type="button"
              onClick={onCommitWord}
              disabled={!currentWord}
              className="inline-flex items-center gap-1 rounded-lg border border-cyan-500/40 bg-cyan-500/15 px-2.5 py-1 text-xs font-medium text-cyan-200 transition hover:bg-cyan-500/25 disabled:opacity-40"
            >
              <Space className="h-3.5 w-3.5" />
              Insert Word
            </button>
          </div>
        </div>
      )}

      {/* Zone 2: Signed Gloss Stream */}
      <div className="rounded-2xl border border-slate-800 bg-slate-900/90 p-4">
        <div className="flex items-center justify-between gap-2">
          <span className="text-[11px] font-semibold tracking-widest text-indigo-300 uppercase">
            ASL Gloss Stream
          </span>
          <div className="flex items-center gap-1.5">
            {mode === "conversation" && (
              <button
                type="button"
                onClick={onSwitchToSpell}
                className="inline-flex items-center gap-1 rounded-lg border border-indigo-500/40 bg-indigo-500/10 px-2 py-1 text-[11px] font-medium text-indigo-200 transition hover:bg-indigo-500/20"
                title="Spell a custom name or word"
              >
                <Keyboard className="h-3 w-3" />+ Spell Name
              </button>
            )}
            <button
              type="button"
              onClick={onBackspace}
              className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-800/80 px-2 py-1 text-[11px] font-medium text-slate-200 transition hover:bg-slate-700"
              title="Undo last sign or letter"
            >
              <Delete className="h-3 w-3" />
              Undo
            </button>
          </div>
        </div>

        <div className="mt-2.5 flex min-h-[44px] flex-wrap items-center gap-1.5 rounded-xl border border-slate-800/90 bg-slate-950/90 px-3 py-2">
          {glossTokens.length === 0 ? (
            <span className="text-xs text-slate-500">
              Signed words appear here as editable chips before sentence translation…
            </span>
          ) : (
            glossTokens.map((tok) => (
              <span
                key={tok.id}
                className={`inline-flex items-center gap-1 rounded-lg border px-2 py-0.5 text-xs font-semibold ${
                  tok.source === "spelled"
                    ? "border-violet-500/40 bg-violet-500/15 text-violet-200"
                    : "border-cyan-500/40 bg-cyan-500/15 text-cyan-200"
                }`}
              >
                {tok.text}
                {tok.source === "spelled" && (
                  <span className="text-[9px] text-violet-300/80">A–Z</span>
                )}
                <button
                  type="button"
                  onClick={() => onRemoveGloss(tok.id)}
                  className="ml-0.5 rounded hover:bg-black/25"
                  title="Remove sign"
                >
                  <X className="h-3 w-3" />
                </button>
              </span>
            ))
          )}
        </div>
      </div>

      {/* Zone 3: Natural English Conversational Output */}
      <div className="rounded-2xl border border-indigo-500/35 bg-gradient-to-br from-slate-900 via-slate-900 to-indigo-950/45 p-5 shadow-xl shadow-indigo-950/30">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <span className="text-[11px] font-semibold tracking-widest text-violet-300 uppercase">
            Natural English Translation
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
            <p className="text-sm text-slate-500">
              Your natural conversational English translation will appear here automatically — with
              proper grammar, tense, and punctuation.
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
            disabled={!liveSentence && glossTokens.length === 0 && !currentWord}
            onClick={onClearAll}
            className="ml-auto inline-flex items-center gap-1.5 rounded-xl border border-slate-800 bg-slate-900 px-3 py-2 text-xs font-medium text-slate-400 transition hover:border-rose-500/40 hover:text-rose-300 disabled:cursor-not-allowed disabled:opacity-40"
          >
            <RotateCcw className="h-3.5 w-3.5" />
            Clear
          </button>
        </div>
      </div>

      {/* Conversation History */}
      <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-4">
        <div className="flex items-center justify-between gap-2">
          <h3 className="text-xs font-semibold tracking-wider text-slate-400 uppercase">
            Conversation History ({history.length})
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
              Completed translated sentences are saved here for replay and export.
            </p>
          ) : (
            history.map((item) => (
              <div
                key={item.id}
                className="flex items-center justify-between gap-3 rounded-xl border border-slate-800/80 bg-slate-950/70 px-3 py-2"
              >
                <div className="min-w-0">
                  <p className="truncate text-sm font-medium text-slate-200">{item.text}</p>
                  <span className="text-[10px] text-slate-500">
                    {item.timestamp} · {item.gloss}
                  </span>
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
