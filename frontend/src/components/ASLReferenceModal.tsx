import { X, Play } from "lucide-react";

const ASL_TIPS: ReadonlyArray<{ letter: string; tip: string }> = [
  { letter: "A", tip: "Closed fist, thumb rests straight on side" },
  { letter: "B", tip: "Four fingers straight up, thumb tucked across palm" },
  { letter: "C", tip: "Curved hand forming an open C shape" },
  { letter: "D", tip: "Index up straight; thumb touches curled fingers" },
  { letter: "E", tip: "Fingers curled tight, thumb tucked below tips" },
  { letter: "F", tip: "Thumb & index form circle; 3 fingers straight up" },
  { letter: "G", tip: "Index & thumb point horizontally sideways" },
  { letter: "H", tip: "Index & middle extended together sideways" },
  { letter: "I", tip: "Closed fist with pinky straight up" },
  { letter: "J", tip: "Pinky up, trace a J curve downward" },
  { letter: "K", tip: "Index & middle up in V; thumb wedged between" },
  { letter: "L", tip: "Index up and thumb out forming an L" },
  { letter: "M", tip: "Thumb tucked under 3 folded fingers" },
  { letter: "N", tip: "Thumb tucked under 2 folded fingers" },
  { letter: "O", tip: "All fingertips touch thumb to form an O" },
  { letter: "P", tip: "K handshape tilted pointing downward" },
  { letter: "Q", tip: "G handshape tilted pointing downward" },
  { letter: "R", tip: "Index and middle fingers crossed upright" },
  { letter: "S", tip: "Closed fist with thumb crossed over front" },
  { letter: "T", tip: "Closed fist, thumb tucked under index finger" },
  { letter: "U", tip: "Index & middle pressed together straight up" },
  { letter: "V", tip: "Index & middle spread in a peace V" },
  { letter: "W", tip: "Index, middle, and ring raised in a W" },
  { letter: "X", tip: "Index bent like a hook; others curled" },
  { letter: "Y", tip: "Thumb and pinky extended out (shaka)" },
  { letter: "Z", tip: "Index finger traces a Z in the air" },
];

interface ASLReferenceModalProps {
  open: boolean;
  onClose: () => void;
  onSimulateLetter: (letter: string) => void;
}

export function ASLReferenceModal({ open, onClose, onSimulateLetter }: ASLReferenceModalProps) {
  if (!open) return null;

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4 backdrop-blur-sm">
      <div className="flex max-h-[85vh] w-full max-w-4xl flex-col overflow-hidden rounded-2xl border border-slate-700 bg-slate-900 shadow-2xl">
        <div className="flex items-center justify-between border-b border-slate-800 px-5 py-4">
          <div>
            <h2 className="text-lg font-bold text-white">ASL Alphabet Guide (A–Z)</h2>
            <p className="text-xs text-slate-400">
              Click any letter to test the model live using a real held-out hand landmark sample.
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

        <div className="grid grid-cols-2 gap-2.5 overflow-y-auto p-5 sm:grid-cols-3 md:grid-cols-4">
          {ASL_TIPS.map(({ letter, tip }) => (
            <button
              key={letter}
              type="button"
              onClick={() => {
                onSimulateLetter(letter);
                onClose();
              }}
              className="group flex flex-col items-start rounded-xl border border-slate-800 bg-slate-950/70 p-3 text-left transition hover:border-indigo-500/60 hover:bg-indigo-950/30"
            >
              <div className="flex w-full items-center justify-between">
                <span className="text-2xl font-extrabold text-white group-hover:text-indigo-300">
                  {letter}
                </span>
                <span className="inline-flex items-center gap-1 rounded-md bg-slate-800 px-1.5 py-0.5 text-[10px] font-medium text-slate-400 group-hover:bg-indigo-500/20 group-hover:text-indigo-200">
                  <Play className="h-2.5 w-2.5" />
                  Test
                </span>
              </div>
              <p className="mt-1.5 text-[11px] leading-snug text-slate-400">{tip}</p>
            </button>
          ))}
        </div>
      </div>
    </div>
  );
}
