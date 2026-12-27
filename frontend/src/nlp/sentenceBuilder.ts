import {
  CONTRACTIONS,
  PHRASE_EXPANSIONS,
  QUESTION_STARTERS,
  VOCAB_LIST,
  VOCAB_RANK,
} from "./dictionary";

const ASL_CONFUSABLE = new Set<string>([
  "MN", "AS", "ST", "AE", "MS", "NT", "UV", "UR", "KV", "GH", "PQ", "DF", "IJ", "CO", "ES",
]);

function isConfusable(a: string, b: string): boolean {
  return ASL_CONFUSABLE.has(a + b) || ASL_CONFUSABLE.has(b + a);
}

export function aslEditDistance(a: string, b: string): number {
  const sa = a.toUpperCase();
  const sb = b.toUpperCase();
  const la = sa.length;
  const lb = sb.length;
  if (la === 0) return lb;
  if (lb === 0) return la;

  let prev = Array.from({ length: lb + 1 }, (_, j) => j);
  for (let i = 1; i <= la; i++) {
    const curr = new Array<number>(lb + 1);
    curr[0] = i;
    const ca = sa[i - 1];
    for (let j = 1; j <= lb; j++) {
      const cb = sb[j - 1];
      const subCost = ca === cb ? 0 : isConfusable(ca, cb) ? 0.45 : 1.0;
      const insCost = j >= 2 && sb[j - 1] === sb[j - 2] ? 0.35 : 1.0;
      curr[j] = Math.min(prev[j] + 1, curr[j - 1] + insCost, prev[j - 1] + subCost);
    }
    prev = curr;
  }
  return prev[lb];
}

export function suggestWords(prefix: string, limit = 4): string[] {
  const clean = prefix.replace(/[^A-Za-z]/g, "").toUpperCase();
  if (!clean) {
    return ["HELLO", "THANK", "HELP", "PLEASE"].slice(0, limit);
  }

  const results: string[] = [];
  if (VOCAB_RANK.has(clean)) results.push(clean);

  const prefixMatches = VOCAB_LIST.filter((w) => w !== clean && w.startsWith(clean));
  prefixMatches.sort(
    (a, b) => a.length - clean.length - (b.length - clean.length) || (VOCAB_RANK.get(a)! - VOCAB_RANK.get(b)!)
  );
  results.push(...prefixMatches);

  if (results.length < limit) {
    const maxDist = clean.length <= 4 ? 1.6 : 2.2;
    const fuzzy: Array<{ d: number; r: number; w: string }> = [];
    for (const w of VOCAB_LIST) {
      if (results.includes(w) || Math.abs(w.length - clean.length) > 2) continue;
      const d = aslEditDistance(clean, w);
      if (d <= maxDist) fuzzy.push({ d, r: VOCAB_RANK.get(w)!, w });
    }
    fuzzy.sort((a, b) => a.d - b.d || a.r - b.r);
    for (const item of fuzzy) results.push(item.w);
  }

  return results.slice(0, limit);
}

export function correctWord(word: string): string {
  const clean = word.replace(/[^A-Za-z]/g, "").toUpperCase();
  if (!clean) return "";
  if (VOCAB_RANK.has(clean) || CONTRACTIONS[clean] || PHRASE_EXPANSIONS[clean]) {
    return clean;
  }
  if (clean.length <= 2) return clean;

  const maxDist = clean.length <= 4 ? 1.05 : 1.55;
  let best = clean;
  let bestDist = maxDist + 0.01;
  let bestRank = 10000;

  for (const cand of VOCAB_LIST) {
    if (Math.abs(cand.length - clean.length) > 1) continue;
    const d = aslEditDistance(clean, cand);
    const r = VOCAB_RANK.get(cand)!;
    if (d <= maxDist && (d < bestDist || (d === bestDist && r < bestRank))) {
      best = cand;
      bestDist = d;
      bestRank = r;
    }
  }
  return best;
}

export function polishSentence(
  words: string[],
  currentWord = "",
  finalize = false
): string {
  const tokens = words
    .map((w) => w.replace(/[^A-Za-z]/g, "").toUpperCase())
    .filter(Boolean);
  const partial = currentWord.replace(/[^A-Za-z]/g, "").toUpperCase();
  if (partial) tokens.push(partial);

  if (tokens.length === 0) return "";

  const formatted = tokens.map((tok, idx) => {
    let piece = PHRASE_EXPANSIONS[tok] ?? CONTRACTIONS[tok] ?? (tok === "I" || tok === "ASL" ? tok : tok.toLowerCase());
    if (idx === 0 && piece.length > 0) {
      piece = piece[0].toUpperCase() + piece.slice(1);
    }
    return piece;
  });

  let sentence = formatted.join(" ");
  if (finalize || (words.length >= 2 && !partial)) {
    const punct = QUESTION_STARTERS.has(tokens[0]) ? "?" : ".";
    if (!/[.!?]$/.test(sentence)) sentence += punct;
  }
  return sentence;
}
