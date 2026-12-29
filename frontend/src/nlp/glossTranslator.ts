/**
 * Deterministic ASL-gloss-to-natural-conversational-English translator.
 * Mirrors `backend/translator.py` for instant zero-latency browser translation.
 */

export interface TranslationResult {
  glosses: string[];
  translation: string;
  isQuestion: boolean;
}

const GREETINGS = new Set(["HELLO", "BYE", "THANK YOU", "WELCOME", "SORRY", "EXCUSE"]);
const SUBJECT_PRONOUNS = new Set(["ME", "I", "YOU", "WE"]);
const POSSESSIVE_NOUNS = new Set([
  "NAME", "FAMILY", "FRIEND", "HOME", "HOUSE", "MOTHER", "FATHER",
  "BROTHER", "SISTER", "BOOK", "PHONE", "DOCTOR", "TEACHER", "SCHOOL", "WORK",
]);
const ADJECTIVES_STATES = new Set([
  "GOOD", "BAD", "FINE", "HAPPY", "SAD", "TIRED", "SICK", "HUNGRY",
  "THIRSTY", "DEAF", "HERE", "THERE", "READY", "NICE",
]);
const OBJECT_VERBS = new Set(["HELP", "GIVE", "SEE", "LOVE", "LIKE", "TEACH", "MEET", "NEED", "WANT"]);
const DO_NEG_VERBS = new Set([
  "UNDERSTAND", "KNOW", "WANT", "NEED", "LIKE", "LOVE", "EAT", "DRINK",
  "SLEEP", "WORK", "GO", "COME", "SEE", "SIGN", "GIVE", "HELP",
]);
const YES_NO_VERBS = new Set([
  "WANT", "NEED", "LIKE", "KNOW", "UNDERSTAND", "GO", "EAT", "DRINK",
  "SLEEP", "WORK", "SIGN", "SEE", "HAVE",
]);
const TIME_MARKERS = new Set(["TODAY", "TOMORROW", "YESTERDAY", "NOW", "LATER"]);
const PAST_TENSE: Record<string, string> = {
  GO: "went",
  COME: "came",
  EAT: "ate",
  DRINK: "drank",
  SLEEP: "slept",
  SEE: "saw",
  GIVE: "gave",
  WORK: "worked",
  HELP: "helped",
  MEET: "met",
  FINISH: "finished",
  SIGN: "signed",
  KNOW: "knew",
  UNDERSTAND: "understood",
  WANT: "wanted",
  NEED: "needed",
  LIKE: "liked",
  LOVE: "loved",
  WAIT: "waited",
  STOP: "stopped",
};
const COUNTABLE_SINGULAR = new Set([
  "DOCTOR", "TEACHER", "FRIEND", "BOOK", "PHONE", "CAR", "STUDENT", "DOG", "CAT",
]);
const THE_PLACES = new Set(["BATHROOM", "HOSPITAL", "DOCTOR", "TEACHER", "RESTROOM"]);
const BARE_PLACES = new Set(["HOME", "SCHOOL", "WORK"]);

const KNOWN_VOCAB = new Set([
  ...GREETINGS,
  ...SUBJECT_PRONOUNS,
  ...POSSESSIVE_NOUNS,
  ...ADJECTIVES_STATES,
  ...OBJECT_VERBS,
  ...DO_NEG_VERBS,
  ...TIME_MARKERS,
  "MY", "YES", "NO", "NOT", "MAYBE", "PLEASE", "MORE", "AGAIN",
  "WHAT", "WHERE", "WHO", "WHEN", "WHY", "HOW",
  "WATER", "COFFEE", "TIME", "MORNING", "NIGHT", "BATHROOM", "HOSPITAL",
  "WAIT", "STOP", "FINISH", "FOOD", "SIGN",
]);

function normalizeTokens(glosses: string[]): string[] {
  const out: string[] = [];
  for (const raw of glosses) {
    const t = raw.trim().replace(/\s+/g, " ").toUpperCase();
    if (!t) continue;
    if (out.length > 0 && out[out.length - 1] === t) continue;
    out.push(t);
  }
  return out;
}

function capFirst(s: string): string {
  return s ? s[0].toUpperCase() + s.slice(1) : s;
}

function formatNameToken(tok: string): string {
  if (tok === tok.toUpperCase() && tok.length >= 2) {
    return tok[0].toUpperCase() + tok.slice(1).toLowerCase();
  }
  return tok;
}

function articleNoun(tok: string, mode: "a" | "the" = "a"): string {
  const low = tok.toLowerCase();
  if (BARE_PLACES.has(tok)) return low;
  if (mode === "the") return `the ${low}`;
  if (COUNTABLE_SINGULAR.has(tok)) {
    const an = "aeiou".includes(low[0]) ? "an" : "a";
    return `${an} ${low}`;
  }
  if (THE_PLACES.has(tok)) return `the ${low}`;
  return low;
}

function conjugateCopula(subj: string, tense: string): string {
  if (tense === "past") return ["you", "we", "they"].includes(subj) ? "were" : "was";
  if (tense === "future") return "will be";
  if (subj === "I") return "am";
  if (["you", "we", "they"].includes(subj)) return "are";
  return "is";
}

function conjugateVerb(verb: string, subj: string, tense: string): string {
  const low = verb.toLowerCase();
  if (tense === "past") return PAST_TENSE[verb] ?? low + (low.endsWith("e") ? "d" : "ed");
  if (tense === "future") return `will ${low}`;
  if (["I", "you", "we", "they"].includes(subj)) return low;
  if (verb === "GO") return "goes";
  if (verb === "FINISH") return "finishes";
  if (/(s|x|ch|sh)$/.test(low)) return `${low}es`;
  return `${low}s`;
}

function translateObjectPhrase(tokens: string[], verb = ""): string {
  if (tokens.length === 0) return "";
  if (
    ["WANT", "NEED", "LIKE"].includes(verb) &&
    ["EAT", "DRINK", "SLEEP", "WORK", "GO", "COME", "SIGN", "LEARN", "STUDY"].includes(
      tokens[0]
    )
  ) {
    const head = `to ${tokens[0].toLowerCase()}`;
    const tail = translateObjectPhrase(tokens.slice(1), tokens[0]);
    return `${head} ${tail}`.trim();
  }
  if (verb === "NEED" && tokens[0] === "HELP" && tokens.length > 1) {
    const head = "to help";
    const tail = translateObjectPhrase(tokens.slice(1), "HELP");
    return `${head} ${tail}`.trim();
  }
  if (verb === "FINISH" && ["EAT", "DRINK", "WORK", "SLEEP", "SIGN", "STUDY"].includes(tokens[0])) {
    let ing = tokens[0].toLowerCase();
    ing = ing.endsWith("e") && ing.length > 2 ? `${ing.slice(0, -1)}ing` : `${ing}ing`;
    const tail = translateObjectPhrase(tokens.slice(1), "");
    return `${ing} ${tail}`.trim();
  }

  const parts: string[] = [];
  for (let i = 0; i < tokens.length; i++) {
    const tok = tokens[i];
    if (tok === "ME") {
      parts.push("me");
    } else if (tok === "YOU" && i + 1 < tokens.length && POSSESSIVE_NOUNS.has(tokens[i + 1])) {
      parts.push("your");
    } else if (tok === "MY" && i + 1 < tokens.length && POSSESSIVE_NOUNS.has(tokens[i + 1])) {
      parts.push("my");
    } else if (BARE_PLACES.has(tok) && verb === "GO") {
      parts.push(tok === "HOME" ? "home" : `to ${tok.toLowerCase()}`);
    } else if (THE_PLACES.has(tok) && verb === "GO") {
      parts.push(`to the ${tok.toLowerCase()}`);
    } else if (
      ["MORE", "AGAIN", "NOW", "LATER", "TODAY", "TOMORROW", "YESTERDAY", "MUCH", "VERY"].includes(
        tok
      )
    ) {
      parts.push(tok.toLowerCase());
    } else if (
      COUNTABLE_SINGULAR.has(tok) &&
      !(parts.length > 0 && ["my", "your", "the", "a", "an", "more"].includes(parts[parts.length - 1]))
    ) {
      parts.push(articleNoun(tok, "a"));
    } else if (KNOWN_VOCAB.has(tok)) {
      parts.push(tok.toLowerCase());
    } else {
      parts.push(formatNameToken(tok));
    }
  }
  return parts.join(" ");
}

function translatePredicate(subj: string, tail: string[], tense: string, is3p: boolean): string {
  if (tail.length === 0) return "";
  if (tail[0] === "NOT") {
    const rest = tail.slice(1);
    if (rest.length === 0) return `${conjugateCopula(subj, tense)} not`;
    if (ADJECTIVES_STATES.has(rest[0])) {
      return `${conjugateCopula(subj, tense)} not ${translateObjectPhrase(rest)}`;
    }
    if (DO_NEG_VERBS.has(rest[0])) {
      const aux =
        tense === "future"
          ? "will not"
          : tense === "past"
            ? "didn't"
            : is3p
              ? "doesn't"
              : "don't";
      const obj = translateObjectPhrase(rest.slice(1), rest[0]);
      return obj ? `${aux} ${rest[0].toLowerCase()} ${obj}` : `${aux} ${rest[0].toLowerCase()}`;
    }
    return `not ${translateObjectPhrase(rest)}`;
  }

  if (ADJECTIVES_STATES.has(tail[0])) {
    return `${conjugateCopula(subj, tense)} ${tail.map((w) => w.toLowerCase()).join(" ")}`;
  }

  if (["DOCTOR", "TEACHER", "FRIEND", "STUDENT"].includes(tail[0])) {
    const extra = tail.length > 1 ? ` ${tail.slice(1).map((w) => w.toLowerCase()).join(" ")}` : "";
    return `${conjugateCopula(subj, tense)} ${articleNoun(tail[0], "a")}${extra}`;
  }

  const verb = tail[0];
  const vStr = conjugateVerb(verb, is3p ? "he" : subj, tense);
  const obj = translateObjectPhrase(tail.slice(1), verb);
  return obj ? `${vStr} ${obj}` : vStr;
}

function joinPrefix(prefixParts: string[], timeLead: string, body: string): string {
  const b = body.trim();
  let combined = "";
  if (timeLead) {
    combined = b.startsWith("I ") || b === "I" ? timeLead + b : timeLead + (b ? b[0].toLowerCase() + b.slice(1) : "");
  } else {
    combined = capFirst(b);
  }
  if (prefixParts.length > 0) {
    const lead = prefixParts.join(" ");
    if (lead.toLowerCase() === "please") {
      return combined ? `Please ${combined[0].toLowerCase() + combined.slice(1)}` : "Please";
    }
    return combined
      ? `${capFirst(lead)} ${combined[0].toLowerCase() + combined.slice(1)}`
      : capFirst(lead);
  }
  return combined;
}

const PHRASE_MAP: Record<string, [string, boolean, boolean]> = {
  HELLO: ["Hello", false, true],
  BYE: ["Goodbye", false, true],
  "THANK YOU": ["Thank you", false, true],
  "THANK YOU VERY MUCH": ["Thank you very much", false, true],
  WELCOME: ["You're welcome", false, true],
  PLEASE: ["Please", false, false],
  SORRY: ["I'm sorry", false, false],
  EXCUSE: ["Excuse me", false, false],
  YES: ["Yes", false, false],
  NO: ["No", false, false],
  MAYBE: ["Maybe", false, false],
  "GOOD MORNING": ["Good morning", false, true],
  "GOOD NIGHT": ["Good night", false, true],
  "GOOD MORNING FRIEND": ["Good morning, friend", false, true],
  "GOOD MORNING MOTHER": ["Good morning, mother", false, true],
  "GOOD MORNING FATHER": ["Good morning, father", false, true],
  "GOOD MORNING TEACHER": ["Good morning, teacher", false, true],
  "GOOD MORNING DOCTOR": ["Good morning, doctor", false, true],
  "GOOD MORNING FAMILY": ["Good morning, family", false, true],
  "GOOD NIGHT FRIEND": ["Good night, friend", false, true],
  "GOOD NIGHT MOTHER": ["Good night, mother", false, true],
  "GOOD NIGHT FATHER": ["Good night, father", false, true],
  "NICE MEET YOU": ["Nice to meet you", false, true],
  "HOW YOU": ["How are you", true, false],
  "WHAT YOU NAME": ["What is your name", true, false],
  "WHAT MY NAME": ["What is my name", true, false],
  "WHAT NAME": ["What is your name", true, false],
  "WHAT TIME": ["What time is it", true, false],
  "WHO YOU": ["Who are you", true, false],
  "WHERE YOU GO": ["Where are you going", true, false],
  "WHERE YOU WORK": ["Where do you work", true, false],
  "WHERE YOU": ["Where are you", true, false],
  "NOT UNDERSTAND": ["I don't understand", false, false],
  "NOT KNOW": ["I don't know", false, false],
  "ME NOT UNDERSTAND": ["I don't understand", false, false],
  "ME NOT KNOW": ["I don't know", false, false],
  UNDERSTAND: ["I understand", false, false],
  "ME FINE": ["I am fine", false, false],
  FINE: ["I'm fine", false, false],
  "HELP ME": ["Help me", false, true],
  "PLEASE HELP ME": ["Please help me", false, false],
  "PLEASE HELP": ["Please help me", false, false],
  "NEED HELP": ["I need help", false, false],
  "WANT WATER": ["I want some water", false, false],
  "WANT COFFEE": ["I want some coffee", false, false],
  "WANT EAT": ["I want to eat", false, false],
  "WANT SLEEP": ["I want to sleep", false, false],
  "SEE YOU LATER": ["See you later", false, true],
  "SEE YOU TOMORROW": ["See you tomorrow", false, true],
  "YES PLEASE": ["Yes, please", false, false],
  "NO THANK YOU": ["No, thank you", false, false],
};

function translateClause(rawTokens: string[]): [string, boolean, boolean] {
  if (rawTokens.length === 0) return ["", false, false];
  const joined = rawTokens.join(" ");
  if (PHRASE_MAP[joined]) return PHRASE_MAP[joined];

  const prefixParts: string[] = [];
  let tokens = rawTokens;
  if (tokens[0] === "PLEASE" && tokens.length > 1) {
    prefixParts.push("please");
    tokens = tokens.slice(1);
  } else if (["YES", "NO", "MAYBE", "SORRY"].includes(tokens[0]) && tokens.length > 1) {
    prefixParts.push(capFirst(tokens[0] === "SORRY" ? "I'm sorry," : `${tokens[0].toLowerCase()},`));
    tokens = tokens.slice(1);
  }
  if (tokens.length === 0) return [capFirst(prefixParts.join(" ")), false, false];

  if (["WHAT", "WHERE", "WHO", "WHEN", "WHY", "HOW"].includes(tokens[0])) {
    const wh = tokens[0];
    const rest = tokens.slice(1);
    if (rest.length === 0) return [capFirst(wh.toLowerCase()), true, false];
    if (wh === "WHERE") {
      if (rest.length === 2 && rest[0] === "MY") return [`Where is my ${rest[1].toLowerCase()}`, true, false];
      if (rest.length === 2 && rest[0] === "YOU") return [`Where is your ${rest[1].toLowerCase()}`, true, false];
      if (rest.length === 1) return [`Where is ${articleNoun(rest[0], "the")}`, true, false];
      if (["ME", "YOU", "WE"].includes(rest[0])) {
        const subj = rest[0] === "ME" ? "I" : rest[0].toLowerCase();
        return [`Where ${conjugateCopula(subj, "present")} ${subj} ${rest.slice(1).map((w) => w.toLowerCase()).join(" ")}`.trim(), true, false];
      }
      return [`Where is the ${rest.map((w) => w.toLowerCase()).join(" ")}`, true, false];
    }
    if (wh === "HOW") {
      if (rest.length === 1 && rest[0] === "YOU") return ["How are you", true, false];
      if (rest.join(" ") === "MY FRIEND") return ["How is my friend", true, false];
      if (rest.join(" ") === "YOU FAMILY") return ["How is your family", true, false];
      if (rest[0] === "YOU" && rest.length >= 2) {
        return [`How do you ${rest.slice(1).map((w) => w.toLowerCase()).join(" ")}`, true, false];
      }
      return [`How ${rest.map((w) => w.toLowerCase()).join(" ")}`, true, false];
    }
    if (wh === "WHY") {
      if (["YOU", "ME", "WE"].includes(rest[0])) {
        const subj = rest[0] === "ME" ? "I" : rest[0].toLowerCase();
        if (rest.length >= 2 && ADJECTIVES_STATES.has(rest[1])) {
          return [`Why ${conjugateCopula(subj, "present")} ${subj} ${rest.slice(1).map((w) => w.toLowerCase()).join(" ")}`, true, false];
        }
        if (rest.length >= 2 && rest[1] === "NOT") {
          return [`Why don't ${subj} ${rest.slice(2).map((w) => w.toLowerCase()).join(" ")}`, true, false];
        }
        if (rest.length >= 2) {
          return [`Why do ${subj} ${rest.slice(1).map((w) => w.toLowerCase()).join(" ")}`, true, false];
        }
      }
      return [`Why ${rest.map((w) => w.toLowerCase()).join(" ")}`, true, false];
    }
    if (wh === "WHEN") {
      if (["YOU", "ME", "WE"].includes(rest[0]) && rest.length >= 2) {
        const subj = rest[0] === "ME" ? "I" : rest[0].toLowerCase();
        return [`When do ${subj} ${rest.slice(1).map((w) => w.toLowerCase()).join(" ")}`, true, false];
      }
      if (rest.length === 1 && rest[0] === "WE") return ["When are we leaving", true, false];
      return [`When is the ${rest.map((w) => w.toLowerCase()).join(" ")}`, true, false];
    }
    if (wh === "WHO") {
      if (["YOU", "WE"].includes(rest[0])) return [`Who are ${rest.map((w) => w.toLowerCase()).join(" ")}`, true, false];
      return [`Who is ${rest.map((w) => w.toLowerCase()).join(" ")}`, true, false];
    }
    if (wh === "WHAT") {
      if (["YOU", "MY"].includes(rest[0]) && rest.length >= 2 && POSSESSIVE_NOUNS.has(rest[1])) {
        const poss = rest[0] === "YOU" ? "your" : "my";
        return [`What is ${poss} ${rest.slice(1).map((w) => w.toLowerCase()).join(" ")}`, true, false];
      }
      if (rest[0] === "YOU" && rest.length >= 2) {
        return [`What do you ${rest.slice(1).map((w) => w.toLowerCase()).join(" ")}`, true, false];
      }
      return [`What is ${rest.map((w) => w.toLowerCase()).join(" ")}`, true, false];
    }
  }

  let tense = "present";
  let timeLead = "";
  if (TIME_MARKERS.has(tokens[0]) && tokens.length > 1) {
    const tm = tokens[0];
    if (tm === "YESTERDAY") {
      tense = "past";
      timeLead = "Yesterday, ";
    } else if (tm === "TOMORROW") {
      tense = "future";
      timeLead = "Tomorrow, ";
    } else if (tm === "LATER") {
      tense = "future";
      timeLead = "Later, ";
    } else if (tm === "TODAY") {
      timeLead = "Today, ";
    } else if (tm === "NOW") {
      timeLead = "Right now, ";
    }
    tokens = tokens.slice(1);
  }

  if (tokens.length >= 2 && tokens[0] === "YOU" && YES_NO_VERBS.has(tokens[1])) {
    const verb = tokens[1].toLowerCase();
    const restStr = translateObjectPhrase(tokens.slice(2), tokens[1]);
    const prefix = tense === "future" ? "Will you" : tense === "past" ? "Did you" : "Do you";
    let body = `${prefix} ${verb}${restStr ? ` ${restStr}` : ""}`;
    if (prefixParts.length > 0) {
      body = `${prefixParts.join(" ")} ${body[0].toLowerCase()}${body.slice(1)}`;
    }
    return [body, true, false];
  }

  if (tokens.length >= 3 && tokens[0] === "MY" && tokens[1] === "NAME") {
    const nameTok = tokens.slice(2).map(formatNameToken).join(" ");
    return [`${timeLead}My name is ${nameTok}`, false, false];
  }

  if (tokens.length >= 3 && ["MY", "YOU"].includes(tokens[0]) && POSSESSIVE_NOUNS.has(tokens[1])) {
    const poss = tokens[0] === "MY" ? "my" : "your";
    const subj = `${poss} ${tokens[1].toLowerCase()}`;
    const body = translatePredicate(subj, tokens.slice(2), tense, true);
    return [joinPrefix(prefixParts, timeLead, `${subj} ${body}`), false, false];
  }

  if (SUBJECT_PRONOUNS.has(tokens[0])) {
    const subj = tokens[0] === "ME" ? "I" : tokens[0].toLowerCase();
    const tail = tokens.slice(1);
    if (tail.length === 0) return [joinPrefix(prefixParts, timeLead, subj), false, false];
    if (
      tail.length >= 2 &&
      ADJECTIVES_STATES.has(tail[0]) &&
      (DO_NEG_VERBS.has(tail[1]) || tail[1] === "WANT" || tail[1] === "NEED")
    ) {
      const statePart = `${conjugateCopula(subj, tense)} ${tail[0].toLowerCase()}`;
      const verbPart = translatePredicate(subj, tail.slice(1), tense, false);
      return [joinPrefix(prefixParts, timeLead, `${subj} ${statePart} and ${verbPart}`), false, false];
    }
    const pred = translatePredicate(subj, tail, tense, false);
    return [joinPrefix(prefixParts, timeLead, `${subj} ${pred}`), false, false];
  }

  if (ADJECTIVES_STATES.has(tokens[0]) || ["WANT", "NEED", "LIKE", "LOVE", "FINISH"].includes(tokens[0])) {
    const pred = translatePredicate("I", tokens, tense, false);
    return [joinPrefix(prefixParts, timeLead, `I ${pred}`), false, false];
  }

  const words = tokens.map((t, idx) => {
    if (t === "ME") return idx === 0 ? "I" : "me";
    if (KNOWN_VOCAB.has(t)) return t.toLowerCase();
    return formatNameToken(t);
  });
  return [joinPrefix(prefixParts, timeLead, words.join(" ")), false, false];
}

function splitClauses(tokens: string[]): string[][] {
  const clauses: string[][] = [];
  let cur: string[] = [];

  for (let i = 0; i < tokens.length; i++) {
    const t = tokens[i];
    if (t === "GOOD" && i + 1 < tokens.length && (tokens[i + 1] === "MORNING" || tokens[i + 1] === "NIGHT")) {
      if (cur.length > 0) {
        clauses.push(cur);
        cur = [];
      }
      if (
        i + 2 < tokens.length &&
        ["FRIEND", "MOTHER", "FATHER", "TEACHER", "DOCTOR", "FAMILY"].includes(tokens[i + 2])
      ) {
        clauses.push([t, tokens[i + 1], tokens[i + 2]]);
        i += 2;
      } else {
        clauses.push([t, tokens[i + 1]]);
        i += 1;
      }
      continue;
    }
    if (["HELLO", "BYE", "THANK YOU", "WELCOME"].includes(t)) {
      if (cur.length > 0) {
        clauses.push(cur);
        cur = [];
      }
      if (t === "THANK YOU" && clauses.length > 0 && clauses[clauses.length - 1].join(" ") === "NO") {
        clauses[clauses.length - 1] = ["NO", "THANK YOU"];
      } else {
        clauses.push([t]);
      }
      continue;
    }
    if (["WHAT", "WHERE", "WHO", "WHEN", "WHY", "HOW"].includes(t) && cur.length > 0) {
      clauses.push(cur);
      cur = [t];
      continue;
    }
    if (t === "PLEASE" && cur.length >= 2) {
      clauses.push(cur);
      cur = [t];
      continue;
    }
    if (t === "NICE" && i + 2 < tokens.length && tokens[i + 1] === "MEET" && cur.length > 0) {
      clauses.push(cur);
      cur = [t];
      continue;
    }
    if (t === "MY" && i + 1 < tokens.length && tokens[i + 1] === "NAME" && cur.length > 0) {
      clauses.push(cur);
      cur = [t];
      continue;
    }
    cur.push(t);
  }
  if (cur.length > 0) clauses.push(cur);
  return clauses;
}

export function translateGlossToEnglish(glosses: string[], finalize = false): TranslationResult {
  const tokens = normalizeTokens(glosses);
  if (tokens.length === 0) {
    return { glosses: [], translation: "", isQuestion: false };
  }

  const clauses = splitClauses(tokens);
  const rendered: string[] = [];
  let anyQuestion = false;

  clauses.forEach((cl, idx) => {
    let [text, isQ, isEx] = translateClause(cl);
    if (!text) return;
    if (isQ) anyQuestion = true;
    text = capFirst(text.trim());
    const isLast = idx === clauses.length - 1;
    if (!/[.?!]$/.test(text)) {
      if (isQ) text += "?";
      else if (isEx) text += "!";
      else if (!isLast || finalize) text += ".";
    }
    rendered.push(text);
  });

  return {
    glosses: tokens,
    translation: rendered.join(" "),
    isQuestion: anyQuestion,
  };
}
