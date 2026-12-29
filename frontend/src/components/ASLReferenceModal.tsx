import { useMemo, useState } from "react";
import { Play, Search, X } from "lucide-react";

const ASL_HINTS: Record<string, string> = {
  A: "Closed fist, thumb rests beside index knuckle",
  B: "4 fingers straight up together, thumb tucked across palm",
  C: "Curved hand forming the shape of letter C",
  D: "Index straight up, thumb & other fingers touch in O",
  E: "All fingertips curled down onto thumb edge",
  F: "Index & thumb form circle, 3 fingers straight up",
  G: "Index & thumb pointing sideways horizontally",
  H: "Index & middle pointing sideways together",
  I: "Pinky straight up, other fingers curled in fist",
  J: "Make I handshape and trace a J hook downward",
  K: "Index & middle in V, thumb tucked between them",
  L: "Thumb & index form right-angle L shape",
  M: "Thumb tucked under 3 folded fingers (index, middle, ring)",
  N: "Thumb tucked under 2 folded fingers (index, middle)",
  O: "All fingertips curved to meet thumb tip in circle",
  P: "K handshape tilted pointing downward",
  Q: "G handshape tilted pointing downward",
  R: "Index & middle fingers crossed tightly",
  S: "Closed fist, thumb wrapped across front of fingers",
  T: "Fist with thumb tucked beneath index finger",
  U: "Index & middle straight up, pressed together",
  V: "Index & middle straight up, spread in V",
  W: "Index, middle & ring straight up, spread apart",
  X: "Index finger bent into a hook shape",
  Y: "Thumb & pinky extended out (hang loose)",
  Z: "Index finger draws a Z zig-zag in the air",
};

interface ASLReferenceModalProps {
  open: boolean;
  categories: Record<string, string[]>;
  onClose: () => void;
  onSimulateSign: (sign: string) => void;
  onSimulateLetter: (letter: string) => void;
}

export function ASLReferenceModal({
  open,
  categories,
  onClose,
  onSimulateSign,
  onSimulateLetter,
}: ASLReferenceModalProps) {
  const [tab, setTab] = useState<"signs" | "letters">("signs");
  const [query, setQuery] = useState("");
  const [activeCategory, setActiveCategory] = useState<string>("All");

  const categoryNames = useMemo(() => ["All", ...Object.keys(categories)], [categories]);

  const filteredSigns = useMemo(() => {
    const q = query.trim().toUpperCase();
    const out: Array<{ sign: string; category: string }> = [];
    for (const [cat, signs] of Object.entries(categories)) {
      if (activeCategory !== "All" && cat !== activeCategory) continue;
      for (const s of signs) {
        if (!q || s.includes(q) || cat.toUpperCase().includes(q)) {
          out.push({ sign: s, category: cat });
        }
      }
    }
    return out;
  }, [categories, activeCategory, query]);

  if (!open) return null;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4 backdrop-blur-sm"
      onClick={onClose}
    >
      <div
        className="flex max-h-[86vh] w-full max-w-4xl flex-col overflow-hidden rounded-2xl border border-slate-700 bg-slate-900 shadow-2xl"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 px-5 py-4">
          <div>
            <h2 className="text-lg font-bold text-white">ASL Sign Vocabulary & Guide</h2>
            <p className="text-xs text-slate-400">
              Click any sign or letter to play a real held-out test sample and see live translation.
            </p>
          </div>
          <div className="flex items-center gap-2">
            <div className="inline-flex rounded-xl border border-slate-700 bg-slate-950 p-1">
              <button
                type="button"
                onClick={() => setTab("signs")}
                className={`rounded-lg px-3 py-1 text-xs font-semibold transition ${
                  tab === "signs" ? "bg-indigo-500 text-white" : "text-slate-400 hover:text-slate-200"
                }`}
              >
                Conversational ({Object.values(categories).flat().length})
              </button>
              <button
                type="button"
                onClick={() => setTab("letters")}
                className={`rounded-lg px-3 py-1 text-xs font-semibold transition ${
                  tab === "letters" ? "bg-indigo-500 text-white" : "text-slate-400 hover:text-slate-200"
                }`}
              >
                A–Z Fingerspell
              </button>
            </div>
            <button
              type="button"
              onClick={onClose}
              className="rounded-lg p-1.5 text-slate-400 transition hover:bg-slate-800 hover:text-white"
            >
              <X className="h-5 w-5" />
            </button>
          </div>
        </div>

        {tab === "signs" ? (
          <>
            <div className="border-b border-slate-800 bg-slate-950/50 px-5 py-3">
              <div className="flex flex-wrap items-center gap-2">
                <div className="relative min-w-[200px] flex-1">
                  <Search className="pointer-events-none absolute top-1/2 left-3 h-3.5 w-3.5 -translate-y-1/2 text-slate-500" />
                  <input
                    type="text"
                    value={query}
                    onChange={(e) => setQuery(e.target.value)}
                    placeholder="Search signs (e.g. hello, hungry, bathroom)…"
                    className="w-full rounded-lg border border-slate-700 bg-slate-900 py-1.5 pr-3 pl-8 text-xs text-white placeholder-slate-500 focus:border-indigo-500 focus:outline-none"
                  />
                </div>
                <div className="flex flex-wrap gap-1.5">
                  {categoryNames.map((cat) => (
                    <button
                      key={cat}
                      type="button"
                      onClick={() => setActiveCategory(cat)}
                      className={`rounded-lg border px-2.5 py-1 text-[11px] font-medium transition ${
                        activeCategory === cat
                          ? "border-cyan-500/50 bg-cyan-500/15 text-cyan-200"
                          : "border-slate-800 bg-slate-900 text-slate-400 hover:text-slate-200"
                      }`}
                    >
                      {cat}
                    </button>
                  ))}
                </div>
              </div>
            </div>

            <div className="grid gap-2.5 overflow-y-auto p-5 sm:grid-cols-2 lg:grid-cols-3">
              {filteredSigns.map(({ sign, category }) => (
                <button
                  key={sign}
                  type="button"
                  onClick={() => {
                    onSimulateSign(sign);
                    onClose();
                  }}
                  className="group flex items-center justify-between gap-2 rounded-xl border border-slate-800 bg-slate-950/70 px-3.5 py-2.5 text-left transition hover:border-cyan-500/50 hover:bg-cyan-500/10"
                >
                  <div>
                    <div className="text-sm font-bold text-white group-hover:text-cyan-200">
                      {sign}
                    </div>
                    <div className="text-[10px] text-slate-500">{category}</div>
                  </div>
                  <span className="inline-flex h-7 w-7 shrink-0 items-center justify-center rounded-lg border border-slate-700 bg-slate-900 text-slate-400 transition group-hover:border-cyan-400/50 group-hover:text-cyan-300">
                    <Play className="h-3 w-3" />
                  </span>
                </button>
              ))}
              {filteredSigns.length === 0 && (
                <p className="col-span-full py-8 text-center text-sm text-slate-500">
                  No signs match "{query}".
                </p>
              )}
            </div>
          </>
        ) : (
          <div className="grid gap-2.5 overflow-y-auto p-5 sm:grid-cols-2 md:grid-cols-3">
            {Object.entries(ASL_HINTS).map(([letter, hint]) => {
              const isMotion = letter === "J" || letter === "Z";
              return (
                <button
                  key={letter}
                  type="button"
                  onClick={() => {
                    onSimulateLetter(letter);
                    onClose();
                  }}
                  className="group flex items-start gap-3 rounded-xl border border-slate-800 bg-slate-950/70 p-3 text-left transition hover:border-indigo-500/50 hover:bg-indigo-500/10"
                >
                  <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-slate-800 text-lg font-extrabold text-white transition group-hover:bg-indigo-500">
                    {letter}
                  </div>
                  <div className="min-w-0">
                    <div className="flex items-center gap-1.5">
                      <span className="text-xs font-semibold text-slate-200">Letter {letter}</span>
                      {isMotion && (
                        <span className="rounded bg-cyan-500/15 px-1.5 py-0.5 text-[9px] font-bold text-cyan-300 uppercase">
                          Motion
                        </span>
                      )}
                    </div>
                    <p className="mt-0.5 text-[11px] leading-snug text-slate-400">{hint}</p>
                  </div>
                </button>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
}
