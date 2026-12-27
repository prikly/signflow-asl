"""ASL-confusion-aware autocomplete, spell correction, and sentence polishing engine."""

from __future__ import annotations

import re

# Curated high-frequency conversational English vocabulary ordered roughly by usage priority.
CORE_WORDS: list[str] = [
    # Pronouns, determiners & core verbs
    "I", "YOU", "HE", "SHE", "IT", "WE", "THEY", "ME", "HIM", "HER", "US", "THEM",
    "MY", "YOUR", "HIS", "OUR", "THEIR", "THIS", "THAT", "THESE", "THOSE",
    "THE", "A", "AN", "AND", "OR", "BUT", "SO", "BECAUSE", "IF", "WHEN", "WHILE",
    "IS", "AM", "ARE", "WAS", "WERE", "BE", "BEEN", "BEING",
    "HAVE", "HAS", "HAD", "DO", "DOES", "DID", "CAN", "COULD", "WILL", "WOULD",
    "SHALL", "SHOULD", "MAY", "MIGHT", "MUST", "NEED", "WANT", "LIKE", "LOVE",
    "KNOW", "THINK", "FEEL", "SEE", "HEAR", "SAY", "TELL", "ASK", "SPEAK", "TALK",
    "READ", "WRITE", "LEARN", "TEACH", "HELP", "WORK", "PLAY", "MAKE", "TAKE",
    "GIVE", "GET", "GO", "COME", "STOP", "START", "OPEN", "CLOSE", "WAIT", "HOLD",
    "SHOW", "FIND", "LOOK", "WATCH", "LISTEN", "CALL", "SEND", "BUY", "PAY",
    "EAT", "DRINK", "SLEEP", "REST", "WALK", "RUN", "DRIVE", "SIT", "STAND",
    "LIVE", "STAY", "LEAVE", "MOVE", "TRY", "USE", "KEEP", "PUT", "SET", "BRING",
    "CHECK", "FIX", "BUILD", "CREATE", "FINISH", "BEGIN", "UNDERSTAND", "REMEMBER",
    "FORGET", "MEET", "SIGN", "SPELL", "TRANSLATE", "REPEAT", "EXPLAIN", "FOLLOW",
    "CHANGE", "TURN", "SAVE", "SHARE", "PLAY", "ENJOY", "MISS", "CARE", "HOPE",
    "BELIEVE", "AGREE", "SORRY", "EXCUSE", "PLEASE", "THANK", "THANKS", "WELCOME",
    # Greetings & conversation
    "HELLO", "HI", "HEY", "GOOD", "MORNING", "AFTERNOON", "EVENING", "NIGHT",
    "BYE", "GOODBYE", "YES", "NO", "MAYBE", "OKAY", "OK", "SURE", "GREAT", "FINE",
    "WELL", "NICE", "HAPPY", "SAD", "TIRED", "SICK", "HUNGRY", "THIRSTY", "ANGRY",
    "SCARED", "PROUD", "EXCITED", "READY", "BUSY", "FREE", "ALONE", "TOGETHER",
    "SAFE", "HURT", "PAIN", "BETTER", "WORSE", "BEST", "RIGHT", "WRONG", "TRUE",
    "FALSE", "EASY", "HARD", "FAST", "SLOW", "BIG", "SMALL", "LONG", "SHORT",
    "HOT", "COLD", "WARM", "COOL", "NEW", "OLD", "YOUNG", "FIRST", "LAST", "NEXT",
    "SAME", "DIFFERENT", "IMPORTANT", "SPECIAL", "BEAUTIFUL", "AWESOME", "COOL",
    "REAL", "QUIET", "LOUD", "CLEAN", "DARK", "LIGHT", "HIGH", "LOW", "FAR", "NEAR",
    "FULL", "EMPTY", "OPEN", "LATE", "EARLY", "ALWAYS", "NEVER", "SOMETIMES", "OFTEN",
    "NOW", "HERE", "THERE", "TODAY", "TOMORROW", "YESTERDAY", "TONIGHT", "SOON",
    "LATER", "ALREADY", "STILL", "AGAIN", "VERY", "MUCH", "MANY", "MORE", "MOST",
    "SOME", "ANY", "ALL", "EVERY", "EACH", "FEW", "LITTLE", "LOT", "ONLY", "JUST",
    "REALLY", "TOO", "ALSO", "NOT", "ONLY", "ENOUGH", "ABOUT", "WITH", "WITHOUT",
    "FOR", "FROM", "INTO", "OVER", "UNDER", "AFTER", "BEFORE", "BETWEEN", "AROUND",
    "THROUGH", "DURING", "UNTIL", "AT", "IN", "ON", "TO", "OF", "BY", "UP", "DOWN",
    # Question words
    "WHO", "WHAT", "WHERE", "WHEN", "WHY", "HOW", "WHICH", "WHOSE",
    # People, family & places
    "NAME", "FRIEND", "FRIENDS", "FAMILY", "MOM", "MOTHER", "DAD", "FATHER",
    "BROTHER", "SISTER", "SON", "DAUGHTER", "BABY", "CHILD", "PEOPLE", "PERSON",
    "MAN", "WOMAN", "TEACHER", "STUDENT", "DOCTOR", "NURSE", "BOSS", "TEAM",
    "HOME", "HOUSE", "ROOM", "SCHOOL", "CLASS", "OFFICE", "WORK", "STORE", "SHOP",
    "HOSPITAL", "BANK", "PARK", "CITY", "STREET", "CAR", "BUS", "TRAIN", "AIRPORT",
    "HOTEL", "RESTAURANT", "KITCHEN", "BATHROOM", "BED", "DOOR", "WINDOW", "TABLE",
    # Daily nouns & tech
    "WATER", "FOOD", "COFFEE", "TEA", "MILK", "BREAD", "RICE", "APPLE", "FRUIT",
    "LUNCH", "DINNER", "BREAKFAST", "MONEY", "PRICE", "TIME", "HOUR", "MINUTE",
    "DAY", "WEEK", "MONTH", "YEAR", "DATE", "PHONE", "NUMBER", "EMAIL", "ADDRESS",
    "BOOK", "PAPER", "PEN", "COMPUTER", "LAPTOP", "CAMERA", "SCREEN", "VIDEO",
    "VOICE", "WORD", "WORDS", "LETTER", "LETTERS", "SENTENCE", "MESSAGE", "TEXT",
    "LANGUAGE", "ENGLISH", "ASL", "DEAF", "SIGNFLOW", "PROJECT", "APP", "SYSTEM",
    "MODEL", "DATA", "TEST", "WORKS", "PROBLEM", "QUESTION", "ANSWER", "IDEA",
    "PLAN", "JOB", "LIFE", "WORLD", "WAY", "THING", "PLACE", "PART", "CASE",
    "STORY", "GAME", "MUSIC", "MOVIE", "PHOTO", "WEATHER", "RAIN", "SUN", "SNOW",
    "DOG", "CAT", "HAND", "HANDS", "FACE", "HEAD", "HEART", "EYES", "MEDICINE",
    "EMERGENCY", "POLICE", "FIRE", "GLASSES", "KEYS", "WALLET", "BAG", "TICKET",
    # Common inflections & contractions (unpunctuated fingerspelling forms)
    "IM", "IVE", "YOURE", "HES", "SHES", "ITS", "WERE", "THEYRE", "THATS", "WHATS",
    "DONT", "DOESNT", "DIDNT", "CANT", "WONT", "ISNT", "ARENT", "WASNT", "WERENT",
    "HAVENT", "HASNT", "COULDNT", "SHOULDNT", "WOULDNT", "LETS", "ID", "YOULL",
    "GOING", "DOING", "COMING", "WORKING", "LEARNING", "SIGNING", "TALKING",
    "LOOKING", "WAITING", "NEEDING", "WANTING", "FEELING", "LIVING", "MAKING",
    "TAKING", "GIVING", "GETTING", "RUNNING", "PLAYING", "READING", "WRITING",
    "CALLED", "ASKED", "WANTED", "NEEDED", "HELPED", "WORKED", "LIKED", "LOVED",
    "LOOKED", "WATCHED", "STARTED", "STOPPED", "FINISHED", "LEARNED", "TRYING",
    "SEEMS", "LOOKS", "FEELS", "MAKES", "TAKES", "GIVES", "GETS", "KNOWS", "THINKS",
    "WANTS", "NEEDS", "LIKES", "LOVES", "HELPS", "COMES", "GOES", "SAYS", "TELLS",
    "YEARS", "DAYS", "HOURS", "MINUTES", "THINGS", "WORDS", "TIMES", "PEOPLE",
    "ONE", "TWO", "THREE", "FOUR", "FIVE", "SIX", "SEVEN", "EIGHT", "NINE", "TEN",
    "HUNDRED", "ZERO", "ONCE", "TWICE", "BOTH", "EITHER", "NEITHER", "OTHER",
    "ANOTHER", "ANYONE", "SOMEONE", "EVERYONE", "NOBODY", "NOTHING", "SOMETHING",
    "EVERYTHING", "ANYTHING", "AGAIN", "STILL", "MAYBE", "ACTUALLY", "PROBABLY",
    "DEFINITELY", "ABSOLUTELY", "ESPECIALLY", "QUICKLY", "SLOWLY", "CAREFULLY",
    "CLEARLY", "EXACTLY", "HIMSELF", "HERSELF", "MYSELF", "YOURSELF", "OURSELVES",
    "BECAUSE", "ALTHOUGH", "HOWEVER", "WHETHER", "TOGETHER", "FOREVER", "ALMOST",
    "PRETTY", "NICE", "WONDERFUL", "AMAZING", "PERFECT", "FUNNY", "KIND", "SMART",
    "STRONG", "BRAVE", "CALM", "GENTLE", "HONEST", "PROUD", "TIRED", "SLEEPY",
    "COMFORTABLE", "INTERESTING", "DIFFICULT", "POSSIBLE", "IMPOSSIBLE", "AVAILABLE",
    "DOCTOR", "APPOINTMENT", "MORNING", "EVENING", "WEEKEND", "VACATION", "PARTY",
    "BIRTHDAY", "CONGRATULATIONS", "UNDERSTOOD", "SIGN", "THANKS", "WELCOME",
    "SEAT", "CHECK", "ORDER", "MENU", "BILL", "CARD", "CASH", "FREE", "BUSY",
    "CALL", "TEXT", "LATER", "MOMENT", "SECOND", "WAIT", "SLOW", "FAST", "CLEAR",
    "THANKYOU", "EXCUSEME", "HOWAREYOU", "NICETOMEETYOU", "GOODMORNING",
]

# Deduplicate while keeping frequency rank (lower index = higher priority)
VOCAB_RANK: dict[str, int] = {}
for _rank, _w in enumerate(CORE_WORDS):
    VOCAB_RANK.setdefault(_w.upper(), _rank)
VOCAB_LIST: list[str] = list(VOCAB_RANK.keys())

CONTRACTIONS: dict[str, str] = {
    "IM": "I'm",
    "IVE": "I've",
    "ID": "I'd",
    "YOURE": "you're",
    "YOULL": "you'll",
    "HES": "he's",
    "SHES": "she's",
    "ITS": "it's",
    "THEYRE": "they're",
    "THATS": "that's",
    "WHATS": "what's",
    "DONT": "don't",
    "DOESNT": "doesn't",
    "DIDNT": "didn't",
    "CANT": "can't",
    "WONT": "won't",
    "ISNT": "isn't",
    "ARENT": "aren't",
    "WASNT": "wasn't",
    "WERENT": "weren't",
    "HAVENT": "haven't",
    "HASNT": "hasn't",
    "COULDNT": "couldn't",
    "SHOULDNT": "shouldn't",
    "WOULDNT": "wouldn't",
    "LETS": "let's",
}

PHRASE_EXPANSIONS: dict[str, str] = {
    "THANKYOU": "thank you",
    "EXCUSEME": "excuse me",
    "HOWAREYOU": "how are you",
    "NICETOMEETYOU": "nice to meet you",
    "GOODMORNING": "good morning",
}

QUESTION_STARTERS: set[str] = {
    "WHO", "WHAT", "WHERE", "WHEN", "WHY", "HOW", "WHICH", "WHOSE",
    "IS", "ARE", "AM", "WAS", "WERE", "DO", "DOES", "DID",
    "CAN", "COULD", "WILL", "WOULD", "SHOULD", "HAVE", "HAS", "MAY",
}

# Known visually confusable ASL handshape letter pairs get lower substitution cost.
ASL_CONFUSABLE_PAIRS: set[frozenset[str]] = {
    frozenset(p) for p in [
        ("M", "N"), ("A", "S"), ("S", "T"), ("A", "E"), ("M", "S"),
        ("N", "T"), ("U", "V"), ("U", "R"), ("K", "V"), ("G", "H"),
        ("P", "Q"), ("D", "F"), ("I", "J"), ("C", "O"), ("E", "S"),
    ]
}


def asl_edit_distance(a: str, b: str) -> float:
    """Levenshtein distance weighted by ASL visual confusion pairs."""
    a, b = a.upper(), b.upper()
    la, lb = len(a), len(b)
    if la == 0:
        return float(lb)
    if lb == 0:
        return float(la)

    prev = [float(j) for j in range(lb + 1)]
    for i in range(1, la + 1):
        curr = [float(i)] + [0.0] * lb
        ca = a[i - 1]
        for j in range(1, lb + 1):
            cb = b[j - 1]
            if ca == cb:
                sub_cost = 0.0
            elif frozenset((ca, cb)) in ASL_CONFUSABLE_PAIRS:
                sub_cost = 0.45
            else:
                sub_cost = 1.0
            # ASL fingerspelling frequently drops a repeated letter (e.g. HELO -> HELLO)
            ins_cost = 0.35 if (j >= 2 and b[j - 1] == b[j - 2]) else 1.0
            curr[j] = min(
                prev[j] + 1.0,       # deletion
                curr[j - 1] + ins_cost,  # insertion (cheaper for double letters)
                prev[j - 1] + sub_cost,
            )
        prev = curr
    return prev[lb]


def suggest_words(prefix: str, limit: int = 4) -> list[str]:
    """Return top prefix completions & ASL-aware typo suggestions for a partial word."""
    clean = re.sub(r"[^A-Za-z]", "", prefix).upper()
    if not clean:
        return ["HELLO", "THANK", "HELP", "PLEASE"][:limit]

    exact: list[str] = [clean] if clean in VOCAB_RANK else []
    prefix_matches = [
        w for w in VOCAB_LIST
        if w != clean and w.startswith(clean)
    ]
    prefix_matches.sort(key=lambda w: (len(w) - len(clean), VOCAB_RANK[w]))

    results: list[str] = exact + prefix_matches
    if len(results) < limit:
        max_dist = 1.6 if len(clean) <= 4 else 2.2
        fuzzy: list[tuple[float, int, str]] = []
        for w in VOCAB_LIST:
            if w in results or abs(len(w) - len(clean)) > 2:
                continue
            d = asl_edit_distance(clean, w)
            if d <= max_dist:
                fuzzy.append((d, VOCAB_RANK[w], w))
        fuzzy.sort(key=lambda t: (t[0], t[1]))
        results.extend(w for _, _, w in fuzzy)

    return results[:limit]


def correct_word(word: str) -> str:
    """Correct likely fingerspelling typos while leaving valid words & short acronyms intact."""
    clean = re.sub(r"[^A-Za-z]", "", word).upper()
    if not clean:
        return ""
    if clean in VOCAB_RANK or clean in CONTRACTIONS or clean in PHRASE_EXPANSIONS:
        return clean
    if len(clean) <= 2:
        return clean

    max_dist = 1.05 if len(clean) <= 4 else 1.55
    best_word = clean
    best_score = (max_dist + 0.01, 10_000)

    for candidate in VOCAB_LIST:
        if abs(len(candidate) - len(clean)) > 1:
            continue
        d = asl_edit_distance(clean, candidate)
        if d <= max_dist:
            score = (d, VOCAB_RANK[candidate])
            if score < best_score:
                best_score = score
                best_word = candidate
    return best_word


def polish_sentence(
    words: list[str],
    current_word: str = "",
    finalize: bool = False,
) -> dict:
    """Format raw fingerspelled words into a natural, punctuated English sentence."""
    corrected_words = [correct_word(w) for w in words if re.sub(r"[^A-Za-z]", "", w)]
    raw_tokens = list(corrected_words)
    if current_word.strip():
        raw_tokens.append(re.sub(r"[^A-Za-z]", "", current_word).upper())

    if not raw_tokens:
        return {
            "polished_sentence": "",
            "corrected_words": [],
            "suggestions": suggest_words(current_word),
        }

    formatted: list[str] = []
    for idx, tok in enumerate(raw_tokens):
        if tok in PHRASE_EXPANSIONS:
            piece = PHRASE_EXPANSIONS[tok]
        elif tok in CONTRACTIONS:
            piece = CONTRACTIONS[tok]
        elif tok == "I" or tok == "ASL":
            piece = tok
        else:
            piece = tok.lower()

        if idx == 0 and piece:
            piece = piece[0].upper() + piece[1:]
        formatted.append(piece)

    sentence = " ".join(formatted)
    if finalize or (len(corrected_words) >= 2 and not current_word.strip()):
        first_upper = raw_tokens[0]
        punct = "?" if first_upper in QUESTION_STARTERS else "."
        if sentence[-1] not in ".!?":
            sentence += punct

    return {
        "polished_sentence": sentence,
        "corrected_words": corrected_words,
        "suggestions": suggest_words(current_word),
    }
