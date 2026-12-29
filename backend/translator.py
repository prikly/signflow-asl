"""Deterministic ASL-gloss-to-natural-conversational-English translator.

Mirrored 1:1 in TypeScript (`frontend/src/nlp/glossTranslator.ts`).
Handles greetings, copula insertion, pronoun case, negation, tense markers
(YESTERDAY / TOMORROW / LATER / FINISH), WH & yes/no questions, prepositions,
articles, compound clauses, and seamlessly blended fingerspelled names/words.
"""

from __future__ import annotations

import re

GREETINGS = {"HELLO", "BYE", "THANK YOU", "WELCOME", "SORRY", "EXCUSE"}
SUBJECT_PRONOUNS = {"ME", "I", "YOU", "WE"}
POSSESSIVE_NOUNS = {
    "NAME", "FAMILY", "FRIEND", "HOME", "HOUSE", "MOTHER", "FATHER",
    "BROTHER", "SISTER", "BOOK", "PHONE", "DOCTOR", "TEACHER", "SCHOOL", "WORK",
}
ADJECTIVES_STATES = {
    "GOOD", "BAD", "FINE", "HAPPY", "SAD", "TIRED", "SICK", "HUNGRY",
    "THIRSTY", "DEAF", "HERE", "THERE", "READY", "NICE",
}
OBJECT_VERBS = {"HELP", "GIVE", "SEE", "LOVE", "LIKE", "TEACH", "MEET", "NEED", "WANT"}
DO_NEG_VERBS = {
    "UNDERSTAND", "KNOW", "WANT", "NEED", "LIKE", "LOVE", "EAT", "DRINK",
    "SLEEP", "WORK", "GO", "COME", "SEE", "SIGN", "GIVE", "HELP",
}
YES_NO_VERBS = {
    "WANT", "NEED", "LIKE", "KNOW", "UNDERSTAND", "GO", "EAT", "DRINK",
    "SLEEP", "WORK", "SIGN", "SEE", "HAVE",
}
TIME_MARKERS = {"TODAY", "TOMORROW", "YESTERDAY", "NOW", "LATER"}

PAST_TENSE: dict[str, str] = {
    "GO": "went",
    "COME": "came",
    "EAT": "ate",
    "DRINK": "drank",
    "SLEEP": "slept",
    "SEE": "saw",
    "GIVE": "gave",
    "WORK": "worked",
    "HELP": "helped",
    "MEET": "met",
    "FINISH": "finished",
    "SIGN": "signed",
    "KNOW": "knew",
    "UNDERSTAND": "understood",
    "WANT": "wanted",
    "NEED": "needed",
    "LIKE": "liked",
    "LOVE": "loved",
    "WAIT": "waited",
    "STOP": "stopped",
}

COUNTABLE_SINGULAR = {
    "DOCTOR", "TEACHER", "FRIEND", "BOOK", "PHONE", "CAR", "STUDENT", "DOG", "CAT",
}
THE_PLACES = {"BATHROOM", "HOSPITAL", "DOCTOR", "TEACHER", "RESTROOM"}
BARE_PLACES = {"HOME", "SCHOOL", "WORK"}
CLAUSE_END_PUNCT_EXCL = {"HELLO", "BYE", "THANK YOU", "WELCOME", "GOOD MORNING", "GOOD NIGHT", "NICE TO MEET YOU"}

KNOWN_VOCAB = (
    GREETINGS
    | SUBJECT_PRONOUNS
    | POSSESSIVE_NOUNS
    | ADJECTIVES_STATES
    | OBJECT_VERBS
    | DO_NEG_VERBS
    | TIME_MARKERS
    | {
        "MY", "YES", "NO", "NOT", "MAYBE", "PLEASE", "MORE", "AGAIN",
        "WHAT", "WHERE", "WHO", "WHEN", "WHY", "HOW",
        "WATER", "COFFEE", "TIME", "MORNING", "NIGHT", "BATHROOM", "HOSPITAL",
        "WAIT", "STOP", "FINISH", "FOOD", "SIGN",
    }
)


def _normalize_tokens(glosses: list[str]) -> list[str]:
    out: list[str] = []
    for raw in glosses:
        t = re.sub(r"\s+", " ", raw.strip().upper())
        if not t:
            continue
        # Collapse consecutive identical signs (common live-signing echo)
        if out and out[-1] == t:
            continue
        out.append(t)
    return out


def _cap_first(s: str) -> str:
    if not s:
        return s
    return s[0].upper() + s[1:]


def _format_name_token(tok: str) -> str:
    if tok.isupper() and len(tok) >= 2:
        return tok.capitalize()
    return tok


def _article_noun(tok: str, mode: str = "a") -> str:
    low = tok.lower()
    if tok in BARE_PLACES:
        return low
    if mode == "the":
        return f"the {low}"
    if tok in COUNTABLE_SINGULAR:
        an = "an" if low[0] in "aeiou" else "a"
        return f"{an} {low}"
    if tok in THE_PLACES:
        return f"the {low}"
    return low


def _conjugate_copula(subj: str, tense: str) -> str:
    if tense == "past":
        return "were" if subj in {"you", "we", "they"} else "was"
    if tense == "future":
        return "will be"
    if subj == "I":
        return "am"
    if subj in {"you", "we", "they"}:
        return "are"
    return "is"


def _conjugate_verb(verb: str, subj: str, tense: str) -> str:
    low = verb.lower()
    if tense == "past":
        return PAST_TENSE.get(verb, low + ("d" if low.endswith("e") else "ed"))
    if tense == "future":
        return f"will {low}"
    if subj in {"I", "you", "we", "they"}:
        return low
    # 3rd person singular present
    if verb == "GO":
        return "goes"
    if verb == "FINISH":
        return "finishes"
    if low.endswith(("s", "x", "ch", "sh")):
        return low + "es"
    return low + "s"


def _translate_clause(tokens: list[str], finalize: bool) -> tuple[str, bool, bool]:
    """Return (english_text, is_question, is_exclam)."""
    if not tokens:
        return "", False, False

    # Exact high-frequency conversational phrases
    joined = " ".join(tokens)
    phrase_map = {
        "HELLO": ("Hello", False, True),
        "BYE": ("Goodbye", False, True),
        "THANK YOU": ("Thank you", False, True),
        "THANK YOU VERY MUCH": ("Thank you very much", False, True),
        "WELCOME": ("You're welcome", False, True),
        "PLEASE": ("Please", False, False),
        "SORRY": ("I'm sorry", False, False),
        "EXCUSE": ("Excuse me", False, False),
        "YES": ("Yes", False, False),
        "NO": ("No", False, False),
        "MAYBE": ("Maybe", False, False),
        "GOOD MORNING": ("Good morning", False, True),
        "GOOD NIGHT": ("Good night", False, True),
        "GOOD MORNING FRIEND": ("Good morning, friend", False, True),
        "GOOD MORNING MOTHER": ("Good morning, mother", False, True),
        "GOOD MORNING FATHER": ("Good morning, father", False, True),
        "GOOD MORNING TEACHER": ("Good morning, teacher", False, True),
        "GOOD MORNING DOCTOR": ("Good morning, doctor", False, True),
        "GOOD MORNING FAMILY": ("Good morning, family", False, True),
        "GOOD NIGHT FRIEND": ("Good night, friend", False, True),
        "GOOD NIGHT MOTHER": ("Good night, mother", False, True),
        "GOOD NIGHT FATHER": ("Good night, father", False, True),
        "NICE MEET YOU": ("Nice to meet you", False, True),
        "HOW YOU": ("How are you", True, False),
        "WHAT YOU NAME": ("What is your name", True, False),
        "WHAT MY NAME": ("What is my name", True, False),
        "WHAT NAME": ("What is your name", True, False),
        "WHAT TIME": ("What time is it", True, False),
        "WHO YOU": ("Who are you", True, False),
        "WHERE YOU GO": ("Where are you going", True, False),
        "WHERE YOU WORK": ("Where do you work", True, False),
        "WHERE YOU": ("Where are you", True, False),
        "NOT UNDERSTAND": ("I don't understand", False, False),
        "NOT KNOW": ("I don't know", False, False),
        "ME NOT UNDERSTAND": ("I don't understand", False, False),
        "ME NOT KNOW": ("I don't know", False, False),
        "UNDERSTAND": ("I understand", False, False),
        "ME FINE": ("I am fine", False, False),
        "FINE": ("I'm fine", False, False),
        "HELP ME": ("Help me", False, True),
        "PLEASE HELP ME": ("Please help me", False, False),
        "PLEASE HELP": ("Please help me", False, False),
        "NEED HELP": ("I need help", False, False),
        "WANT WATER": ("I want some water", False, False),
        "WANT COFFEE": ("I want some coffee", False, False),
        "WANT EAT": ("I want to eat", False, False),
        "WANT SLEEP": ("I want to sleep", False, False),
        "SEE YOU LATER": ("See you later", False, True),
        "SEE YOU TOMORROW": ("See you tomorrow", False, True),
        "YES PLEASE": ("Yes, please", False, False),
        "NO THANK YOU": ("No, thank you", False, False),
    }
    if joined in phrase_map:
        return phrase_map[joined]

    # Leading polite / discourse markers
    prefix_parts: list[str] = []
    i = 0
    if tokens[0] == "PLEASE" and len(tokens) > 1:
        prefix_parts.append("please")
        i = 1
    elif tokens[0] in {"YES", "NO", "MAYBE", "SORRY"} and len(tokens) > 1:
        prefix_parts.append(_cap_first("I'm sorry," if tokens[0] == "SORRY" else f"{tokens[0].lower()},"))
        i = 1
    tokens = tokens[i:]
    if not tokens:
        return _cap_first(" ".join(prefix_parts)), False, False

    # WH-Questions
    if tokens[0] in {"WHAT", "WHERE", "WHO", "WHEN", "WHY", "HOW"}:
        wh = tokens[0]
        rest = tokens[1:]
        if not rest:
            return _cap_first(wh.lower()), True, False
        if wh == "WHERE":
            if len(rest) == 2 and rest[0] == "MY":
                return f"Where is my {rest[1].lower()}", True, False
            if len(rest) == 2 and rest[0] == "YOU":
                return f"Where is your {rest[1].lower()}", True, False
            if len(rest) == 1:
                return f"Where is {_article_noun(rest[0], 'the')}", True, False
            if rest[0] in {"ME", "YOU", "WE"}:
                subj = "I" if rest[0] == "ME" else rest[0].lower()
                tail = " ".join(w.lower() for w in rest[1:])
                return f"Where {_conjugate_copula(subj, 'present')} {subj} {tail}".strip(), True, False
            return f"Where is the {' '.join(w.lower() for w in rest)}", True, False
        if wh == "HOW":
            if rest == ["YOU"]:
                return "How are you", True, False
            if rest == ["MY", "FRIEND"]:
                return "How is my friend", True, False
            if rest == ["YOU", "FAMILY"]:
                return "How is your family", True, False
            if rest[0] == "YOU" and len(rest) >= 2:
                return f"How do you {' '.join(w.lower() for w in rest[1:])}", True, False
            return f"How {' '.join(w.lower() for w in rest)}", True, False
        if wh == "WHY":
            if rest[0] in {"YOU", "ME", "WE"}:
                subj = "I" if rest[0] == "ME" else rest[0].lower()
                if len(rest) >= 2 and rest[1] in ADJECTIVES_STATES:
                    return f"Why {_conjugate_copula(subj, 'present')} {subj} {' '.join(w.lower() for w in rest[1:])}", True, False
                if len(rest) >= 2 and rest[1] == "NOT":
                    return f"Why don't {subj} {' '.join(w.lower() for w in rest[2:])}", True, False
                if len(rest) >= 2:
                    return f"Why do {subj} {' '.join(w.lower() for w in rest[1:])}", True, False
            return f"Why {' '.join(w.lower() for w in rest)}", True, False
        if wh == "WHEN":
            if rest[0] in {"YOU", "ME", "WE"} and len(rest) >= 2:
                subj = "I" if rest[0] == "ME" else rest[0].lower()
                return f"When do {subj} {' '.join(w.lower() for w in rest[1:])}", True, False
            if rest[0] == "WE" and len(rest) == 1:
                return "When are we leaving", True, False
            return f"When is the {' '.join(w.lower() for w in rest)}", True, False
        if wh == "WHO":
            if rest[0] in {"YOU", "WE"}:
                return f"Who are {' '.join(w.lower() for w in rest)}", True, False
            return f"Who is {' '.join(w.lower() for w in rest)}", True, False
        if wh == "WHAT":
            if rest[0] in {"YOU", "MY"} and len(rest) >= 2 and rest[1] in POSSESSIVE_NOUNS:
                poss = "your" if rest[0] == "YOU" else "my"
                return f"What is {poss} {' '.join(w.lower() for w in rest[1:])}", True, False
            if rest[0] == "YOU" and len(rest) >= 2:
                return f"What do you {' '.join(w.lower() for w in rest[1:])}", True, False
            return f"What is {' '.join(w.lower() for w in rest)}", True, False

    # Time marker extraction
    tense = "present"
    time_lead = ""
    if tokens[0] in TIME_MARKERS and len(tokens) > 1:
        tm = tokens[0]
        if tm == "YESTERDAY":
            tense = "past"
            time_lead = "Yesterday, "
        elif tm == "TOMORROW":
            tense = "future"
            time_lead = "Tomorrow, "
        elif tm == "LATER":
            tense = "future"
            time_lead = "Later, "
        elif tm == "TODAY":
            time_lead = "Today, "
        elif tm == "NOW":
            time_lead = "Right now, "
        tokens = tokens[1:]

    # Yes/No Question: YOU + verb/adj
    if len(tokens) >= 2 and tokens[0] == "YOU" and tokens[1] in YES_NO_VERBS:
        verb = tokens[1].lower()
        rest_str = _translate_object_phrase(tokens[2:], verb=tokens[1])
        prefix = "Will you" if tense == "future" else "Did you" if tense == "past" else "Do you"
        body = f"{prefix} {verb}" + (f" {rest_str}" if rest_str else "")
        if prefix_parts:
            body = " ".join(prefix_parts) + " " + body[0].lower() + body[1:]
        return body, True, False

    # MY NAME [IS] X (supports blended fingerspelled names!)
    if len(tokens) >= 3 and tokens[0] == "MY" and tokens[1] == "NAME":
        name_tok = " ".join(_format_name_token(t) for t in tokens[2:])
        return f"{time_lead}My name is {name_tok}", False, False

    # Possessive subject: MY FRIEND SICK / MY MOTHER DOCTOR
    if len(tokens) >= 3 and tokens[0] in {"MY", "YOU"} and tokens[1] in POSSESSIVE_NOUNS:
        poss = "my" if tokens[0] == "MY" else "your"
        subj = f"{poss} {tokens[1].lower()}"
        tail_toks = tokens[2:]
        body = _translate_predicate(subj, tail_toks, tense, is_3p=True)
        return _join_prefix(prefix_parts, time_lead, f"{subj} {body}"), False, False

    # Subject pronoun + predicate (including compound: ME HUNGRY WANT EAT)
    if tokens[0] in SUBJECT_PRONOUNS:
        subj = "I" if tokens[0] == "ME" else tokens[0].lower()
        tail_toks = tokens[1:]
        if not tail_toks:
            return _join_prefix(prefix_parts, time_lead, subj), False, False
        # Compound state + verb: I HUNGRY WANT EAT -> I am hungry and want to eat
        if (
            len(tail_toks) >= 2
            and tail_toks[0] in ADJECTIVES_STATES
            and tail_toks[1] in (DO_NEG_VERBS | {"WANT", "NEED"})
        ):
            state_part = f"{_conjugate_copula(subj, tense)} {tail_toks[0].lower()}"
            verb_part = _translate_predicate(subj, tail_toks[1:], tense, is_3p=False)
            return _join_prefix(prefix_parts, time_lead, f"{subj} {state_part} and {verb_part}"), False, False

        pred = _translate_predicate(subj, tail_toks, tense, is_3p=False)
        return _join_prefix(prefix_parts, time_lead, f"{subj} {pred}"), False, False

    # Implicit "I" for bare verbs / states (e.g. WANT COFFEE, HUNGRY, NEED DOCTOR)
    if tokens[0] in (ADJECTIVES_STATES | {"WANT", "NEED", "LIKE", "LOVE", "FINISH"}):
        subj = "I"
        pred = _translate_predicate(subj, tokens, tense, is_3p=False)
        return _join_prefix(prefix_parts, time_lead, f"{subj} {pred}"), False, False

    # Fallback: graceful readable English join with proper casing
    words = []
    for idx, t in enumerate(tokens):
        if t == "ME":
            words.append("I" if idx == 0 else "me")
        elif t in KNOWN_VOCAB:
            words.append(t.lower())
        else:
            words.append(_format_name_token(t))
    return _join_prefix(prefix_parts, time_lead, " ".join(words)), False, False


def _translate_object_phrase(tokens: list[str], verb: str = "") -> str:
    if not tokens:
        return ""
    if verb in {"WANT", "NEED", "LIKE"} and tokens[0] in {"EAT", "DRINK", "SLEEP", "WORK", "GO", "COME", "SIGN", "LEARN", "STUDY"}:
        head = f"to {tokens[0].lower()}"
        tail = _translate_object_phrase(tokens[1:], verb=tokens[0])
        return f"{head} {tail}".strip()
    if verb == "NEED" and tokens[0] == "HELP" and len(tokens) > 1:
        head = "to help"
        tail = _translate_object_phrase(tokens[1:], verb="HELP")
        return f"{head} {tail}".strip()
    if verb == "FINISH" and tokens[0] in {"EAT", "DRINK", "WORK", "SLEEP", "SIGN", "STUDY"}:
        ing = tokens[0].lower()
        if ing.endswith("e") and len(ing) > 2:
            ing = ing[:-1] + "ing"
        else:
            ing += "ing"
        tail = _translate_object_phrase(tokens[1:], verb="")
        return f"{ing} {tail}".strip()

    parts: list[str] = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok == "ME":
            parts.append("me")
        elif tok == "YOU" and i + 1 < len(tokens) and tokens[i + 1] in POSSESSIVE_NOUNS:
            parts.append("your")
        elif tok == "MY" and i + 1 < len(tokens) and tokens[i + 1] in POSSESSIVE_NOUNS:
            parts.append("my")
        elif tok in BARE_PLACES and verb == "GO":
            parts.append(tok.lower() if tok == "HOME" else f"to {tok.lower()}")
        elif tok in THE_PLACES and verb == "GO":
            parts.append(f"to the {tok.lower()}")
        elif tok in {"MORE", "AGAIN", "NOW", "LATER", "TODAY", "TOMORROW", "YESTERDAY", "MUCH", "VERY"}:
            parts.append(tok.lower())
        elif tok in COUNTABLE_SINGULAR and not (parts and parts[-1] in {"my", "your", "the", "a", "an", "more"}):
            parts.append(_article_noun(tok, "a"))
        elif tok in KNOWN_VOCAB:
            parts.append(tok.lower())
        else:
            parts.append(_format_name_token(tok))
        i += 1
    return " ".join(parts)


def _translate_predicate(subj: str, tail: list[str], tense: str, is_3p: bool) -> str:
    if not tail:
        return ""
    # Negation: NOT + verb / adj
    if tail[0] == "NOT":
        rest = tail[1:]
        if not rest:
            return f"{_conjugate_copula(subj, tense)} not"
        if rest[0] in ADJECTIVES_STATES:
            return f"{_conjugate_copula(subj, tense)} not {_translate_object_phrase(rest)}"
        if rest[0] in DO_NEG_VERBS:
            aux = "will not" if tense == "future" else "didn't" if tense == "past" else ("doesn't" if is_3p else "don't")
            obj = _translate_object_phrase(rest[1:], verb=rest[0])
            return f"{aux} {rest[0].lower()}" + (f" {obj}" if obj else "")
        return f"not {_translate_object_phrase(rest)}"

    # Copula for adjectives/states
    if tail[0] in ADJECTIVES_STATES:
        return f"{_conjugate_copula(subj, tense)} {' '.join(w.lower() for w in tail)}"

    # Copula for predicate noun (e.g. MY FRIEND DOCTOR)
    if tail[0] in {"DOCTOR", "TEACHER", "FRIEND", "STUDENT"}:
        return f"{_conjugate_copula(subj, tense)} {_article_noun(tail[0], 'a')}" + (
            f" {' '.join(w.lower() for w in tail[1:])}" if len(tail) > 1 else ""
        )

    # Verb conjugation
    verb = tail[0]
    v_str = _conjugate_verb(verb, "he" if is_3p else subj, tense)
    obj = _translate_object_phrase(tail[1:], verb=verb)
    return f"{v_str} {obj}".strip()


def _join_prefix(prefix_parts: list[str], time_lead: str, body: str) -> str:
    body = body.strip()
    if time_lead:
        if body.startswith("I ") or body == "I":
            combined = time_lead + body
        else:
            combined = time_lead + (body[0].lower() + body[1:] if body else "")
    else:
        combined = _cap_first(body)
    if prefix_parts:
        lead = " ".join(prefix_parts)
        if lead.lower() == "please":
            return f"Please {combined[0].lower() + combined[1:]}" if combined else "Please"
        return f"{_cap_first(lead)} {combined[0].lower() + combined[1:]}" if combined else _cap_first(lead)
    return combined


def _split_clauses(tokens: list[str]) -> list[list[str]]:
    """Split a continuous gloss stream into natural conversational sentences."""
    if not tokens:
        return []
    clauses: list[list[str]] = []
    cur: list[str] = []

    i = 0
    while i < len(tokens):
        t = tokens[i]
        # Keep GOOD MORNING / GOOD NIGHT (+ optional vocative like FRIEND) together
        if t == "GOOD" and i + 1 < len(tokens) and tokens[i + 1] in {"MORNING", "NIGHT"}:
            if cur:
                clauses.append(cur)
                cur = []
            if i + 2 < len(tokens) and tokens[i + 2] in {"FRIEND", "MOTHER", "FATHER", "TEACHER", "DOCTOR", "FAMILY"}:
                clauses.append([t, tokens[i + 1], tokens[i + 2]])
                i += 3
            else:
                clauses.append([t, tokens[i + 1]])
                i += 2
            continue

        # Greeting standalone split
        if t in {"HELLO", "BYE", "THANK YOU", "WELCOME"}:
            if cur:
                clauses.append(cur)
                cur = []
            # Keep "NO THANK YOU" together
            if t == "THANK YOU" and clauses and clauses[-1] == ["NO"]:
                clauses[-1] = ["NO", "THANK YOU"]
            else:
                clauses.append([t])
            i += 1
            continue

        # Start new clause at WH-word when previous clause already has >= 2 tokens
        if t in {"WHAT", "WHERE", "WHO", "WHEN", "WHY", "HOW"} and cur:
            clauses.append(cur)
            cur = [t]
            i += 1
            continue

        # Start new clause at PLEASE if previous clause is complete-looking
        if t == "PLEASE" and len(cur) >= 2:
            clauses.append(cur)
            cur = [t]
            i += 1
            continue

        # Start new clause when NICE MEET YOU starts after another clause
        if t == "NICE" and i + 2 < len(tokens) and tokens[i + 1] == "MEET" and cur:
            clauses.append(cur)
            cur = [t]
            i += 1
            continue

        # Start new clause at MY NAME if previous clause exists
        if t == "MY" and i + 1 < len(tokens) and tokens[i + 1] == "NAME" and cur:
            clauses.append(cur)
            cur = [t]
            i += 1
            continue

        cur.append(t)
        i += 1

    if cur:
        clauses.append(cur)
    return clauses


def translate_gloss_to_english(glosses: list[str], finalize: bool = False) -> dict:
    """Translate an ASL gloss token list into natural conversational English."""
    tokens = _normalize_tokens(glosses)
    if not tokens:
        return {"glosses": [], "translation": "", "is_question": False}

    clauses = _split_clauses(tokens)
    rendered: list[str] = []
    any_question = False

    for idx, cl in enumerate(clauses):
        text, is_q, is_ex = _translate_clause(cl, finalize=finalize)
        if not text:
            continue
        if is_q:
            any_question = True
        text = _cap_first(text.strip())
        # Add punctuation for non-final clauses always, and final clause if finalize or greeting/question
        is_last = idx == len(clauses) - 1
        if not text.endswith((".", "?", "!")):
            if is_q:
                text += "?"
            elif is_ex:
                text += "!"
            elif not is_last or finalize:
                text += "."
        rendered.append(text)

    return {
        "glosses": tokens,
        "translation": " ".join(rendered),
        "is_question": any_question,
    }
