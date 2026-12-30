"""
SIGNOVA — Grammatical ASL-Gloss -> English -> Ilocano Sentence Translator
-------------------------------------------------------------------------
Converts a continuous sequence of recognized ASL signs (glosses) into:
  1. A natural, grammatically correct English sentence (handling ASL topic-comment
     order, tense markers, copula insertion, prepositions, WH-questions, negation,
     adjective+verb coordination, possessives, and polite requests).
  2. A natural, grammatically correct Ilocano sentence (true VSO Ilocano grammar,
     `ti`/`iti`/`ni` markers, verb affixes, and enclitic pronouns — NOT word-by-word!)
     using:
       Tier 1: Curated Verified Ilocano Grammar shortcuts & single-word corpus (< 1 ms)
       Tier 2: Direct Google Neural Translate API (`en -> ilo`, client=gtx) with LRU cache
       Tier 2b: MyMemory `en -> ilo` backup if Google endpoint is unreachable
       Tier 3: Offline VSO Ilocano Grammar engine (Verb + ni/ti Subject + iti Object)
"""

from __future__ import annotations

import json
import re
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

import requests

ROOT_DIR = Path(__file__).resolve().parent.parent
VERIFIED_CORPUS_PATH = ROOT_DIR / "public" / "datasets" / "ilocano_verified_corpus.json"
KAIKKI_LEXICON_PATH = ROOT_DIR / "public" / "datasets" / "kaikki_ilocano_lexicon.json"

# ==============================================================================
# ASL GLOSS LEXICAL TABLES (311-CLASS WLASL100 + GISLR250 VOCABULARY)
# ==============================================================================
GLOSS_NORMALIZE: dict[str, str] = {
    "callonphone": "call on the phone",
    "excuse": "excuse me",
    "frenchfries": "french fries",
    "glasswindow": "glass window",
    "haveto": "have to",
    "hesheit": "he",
    "icecream": "ice cream",
    "iloveyou": "i love you",
    "i_love_you": "i love you",
    "i-love-you": "i love you",
    "minemy": "i",
    "thankyou": "thank you",
    "thank_you": "thank you",
    "oh_i_see": "oh i see",
    "weus": "we",
    "owie": "hurt",
    "shhh": "be quiet",
    "tv": "TV",
    "mom": "mother",
    "mommy": "mother",
    "dad": "father",
    "daddy": "father",
}

TIME_WORDS: dict[str, str] = {
    "yesterday": "past",
    "before": "past",
    "last": "past",
    "tomorrow": "future",
    "later": "future",
    "now": "present",
    "today": "present",
    "morning": "present",
    "night": "present",
    "after": "future",
    "thursday": "present",
}

WH_WORDS = {"where", "who", "why", "what", "how", "when"}
SUBJECT_PRONOUNS = {"i", "we", "you", "he", "she", "they", "it", "yourself"}

VERBS: dict[str, dict[str, str]] = {
    "go": {"base": "go", "3s": "goes", "ing": "going", "past": "went"},
    "come": {"base": "come", "3s": "comes", "ing": "coming", "past": "came"},
    "eat": {"base": "eat", "3s": "eats", "ing": "eating", "past": "ate"},
    "drink": {"base": "drink", "3s": "drinks", "ing": "drinking", "past": "drank"},
    "sleep": {"base": "sleep", "3s": "sleeps", "ing": "sleeping", "past": "slept"},
    "nap": {"base": "take a nap", "3s": "takes a nap", "ing": "taking a nap", "past": "took a nap"},
    "wake": {"base": "wake up", "3s": "wakes up", "ing": "waking up", "past": "woke up"},
    "see": {"base": "see", "3s": "sees", "ing": "seeing", "past": "saw"},
    "look": {"base": "look at", "3s": "looks at", "ing": "looking at", "past": "looked at"},
    "hear": {"base": "hear", "3s": "hears", "ing": "hearing", "past": "heard"},
    "listen": {"base": "listen", "3s": "listens", "ing": "listening", "past": "listened"},
    "like": {"base": "like", "3s": "likes", "ing": "liking", "past": "liked", "stative": "1"},
    "love": {"base": "love", "3s": "loves", "ing": "loving", "past": "loved", "stative": "1"},
    "hate": {"base": "hate", "3s": "hates", "ing": "hating", "past": "hated", "stative": "1"},
    "have": {"base": "have", "3s": "has", "ing": "having", "past": "had", "stative": "1"},
    "have to": {"base": "have to", "3s": "has to", "ing": "having to", "past": "had to", "stative": "1"},
    "want": {"base": "want", "3s": "wants", "ing": "wanting", "past": "wanted", "stative": "1"},
    "need": {"base": "need", "3s": "needs", "ing": "needing", "past": "needed", "stative": "1"},
    "think": {"base": "think", "3s": "thinks", "ing": "thinking", "past": "thought", "stative": "1"},
    "know": {"base": "know", "3s": "knows", "ing": "knowing", "past": "knew", "stative": "1"},
    "give": {"base": "give", "3s": "gives", "ing": "giving", "past": "gave"},
    "make": {"base": "make", "3s": "makes", "ing": "making", "past": "made"},
    "find": {"base": "find", "3s": "finds", "ing": "finding", "past": "found"},
    "read": {"base": "read", "3s": "reads", "ing": "reading", "past": "read"},
    "write": {"base": "write", "3s": "writes", "ing": "writing", "past": "wrote"},
    "say": {"base": "say", "3s": "says", "ing": "saying", "past": "said"},
    "talk": {"base": "talk", "3s": "talks", "ing": "talking", "past": "talked"},
    "tell": {"base": "tell", "3s": "tells", "ing": "telling", "past": "told"},
    "ask": {"base": "ask", "3s": "asks", "ing": "asking", "past": "asked"},
    "wait": {"base": "wait", "3s": "waits", "ing": "waiting", "past": "waited"},
    "stay": {"base": "stay", "3s": "stays", "ing": "staying", "past": "stayed"},
    "cry": {"base": "cry", "3s": "cries", "ing": "crying", "past": "cried"},
    "smile": {"base": "smile", "3s": "smiles", "ing": "smiling", "past": "smiled"},
    "laugh": {"base": "laugh", "3s": "laughs", "ing": "laughing", "past": "laughed"},
    "dance": {"base": "dance", "3s": "dances", "ing": "dancing", "past": "danced"},
    "jump": {"base": "jump", "3s": "jumps", "ing": "jumping", "past": "jumped"},
    "play": {"base": "play", "3s": "plays", "ing": "playing", "past": "played"},
    "walk": {"base": "walk", "3s": "walks", "ing": "walking", "past": "walked"},
    "run": {"base": "run", "3s": "runs", "ing": "running", "past": "ran"},
    "sit": {"base": "sit", "3s": "sits", "ing": "sitting", "past": "sat"},
    "stand": {"base": "stand", "3s": "stands", "ing": "standing", "past": "stood"},
    "buy": {"base": "buy", "3s": "buys", "ing": "buying", "past": "bought"},
    "sell": {"base": "sell", "3s": "sells", "ing": "selling", "past": "sold"},
    "cook": {"base": "cook", "3s": "cooks", "ing": "cooking", "past": "cooked"},
    "wash": {"base": "wash", "3s": "washes", "ing": "washing", "past": "washed"},
    "work": {"base": "work", "3s": "works", "ing": "working", "past": "worked"},
    "study": {"base": "study", "3s": "studies", "ing": "studying", "past": "studied"},
    "learn": {"base": "learn", "3s": "learns", "ing": "learning", "past": "learned"},
    "teach": {"base": "teach", "3s": "teaches", "ing": "teaching", "past": "taught"},
    "hide": {"base": "hide", "3s": "hides", "ing": "hiding", "past": "hid"},
    "fall": {"base": "fall", "3s": "falls", "ing": "falling", "past": "fell"},
    "drop": {"base": "drop", "3s": "drops", "ing": "dropping", "past": "dropped"},
    "cut": {"base": "cut", "3s": "cuts", "ing": "cutting", "past": "cut"},
    "blow": {"base": "blow", "3s": "blows", "ing": "blowing", "past": "blew"},
    "open": {"base": "open", "3s": "opens", "ing": "opening", "past": "opened"},
    "close": {"base": "close", "3s": "closes", "ing": "closing", "past": "closed"},
    "clean": {"base": "clean", "3s": "cleans", "ing": "cleaning", "past": "cleaned"},
    "dry": {"base": "dry", "3s": "dries", "ing": "drying", "past": "dried"},
    "finish": {"base": "finish", "3s": "finishes", "ing": "finishing", "past": "finished"},
    "kiss": {"base": "kiss", "3s": "kisses", "ing": "kissing", "past": "kissed"},
    "ride": {"base": "ride", "3s": "rides", "ing": "riding", "past": "rode"},
    "touch": {"base": "touch", "3s": "touches", "ing": "touching", "past": "touched"},
    "taste": {"base": "taste", "3s": "tastes", "ing": "tasting", "past": "tasted"},
    "pretend": {"base": "pretend", "3s": "pretends", "ing": "pretending", "past": "pretended"},
    "call on the phone": {
        "base": "call on the phone",
        "3s": "calls on the phone",
        "ing": "calling on the phone",
        "past": "called on the phone",
    },
    "bath": {"base": "take a bath", "3s": "takes a bath", "ing": "taking a bath", "past": "took a bath"},
    "shower": {"base": "take a shower", "3s": "takes a shower", "ing": "taking a shower", "past": "took a shower"},
    "help": {"base": "help", "3s": "helps", "ing": "helping", "past": "helped"},
    "understand": {"base": "understand", "3s": "understands", "ing": "understanding", "past": "understood", "stative": "1"},
    "stop": {"base": "stop", "3s": "stops", "ing": "stopping", "past": "stopped"},
    "change": {"base": "change", "3s": "changes", "ing": "changing", "past": "changed"},
    "cheat": {"base": "cheat", "3s": "cheats", "ing": "cheating", "past": "cheated"},
    "decide": {"base": "decide", "3s": "decides", "ing": "deciding", "past": "decided"},
    "enjoy": {"base": "enjoy", "3s": "enjoys", "ing": "enjoying", "past": "enjoyed"},
    "graduate": {"base": "graduate", "3s": "graduates", "ing": "graduating", "past": "graduated"},
    "paint": {"base": "paint", "3s": "paints", "ing": "painting", "past": "painted"},
}

ADJECTIVES = {
    "awake", "bad", "better", "black", "blue", "brown", "clean", "cool", "cute", "dark", "dirty",
    "dry", "empty", "fast", "fine", "good", "green", "happy", "high", "hot",
    "hungry", "hurt", "last", "loud", "mad", "noisy", "old", "orange", "pink", "pretty", "purple", "quiet",
    "red", "sad", "same", "sick", "sleepy", "sorry", "sticky", "stuck", "tall", "thin", "thirsty", "tired", "wet",
    "white", "yellow", "yucky", "be quiet",
}

PEOPLE_NOUNS = {
    "mother", "father", "brother", "sister", "grandma", "grandpa", "aunt", "uncle", "cousin",
    "son", "boy", "girl", "child", "man", "woman", "person", "friend", "teacher", "doctor", "police", "fireman",
    "clown", "cowboy", "secretary", "family",
}

KINSHIP_NAMES = {"mother", "father", "grandma", "grandpa", "aunt", "uncle"}

PLACES_NO_THE = {"home", "outside", "bed", "school", "work"}
PLACES_WITH_THE = {"store", "farm", "pool", "backyard", "bedroom", "room", "closet", "potty", "bathroom", "hospital"}
ON_SURFACES = {"bed", "chair", "table", "stairs", "grass"}
IN_SPACES = {"bedroom", "room", "backyard", "pool", "closet", "car", "boat", "airplane", "store", "farm"}

UNCOUNTABLE_OR_PLURAL = {
    "water", "milk", "food", "chocolate", "ice cream", "french fries", "cereal",
    "pizza", "gum", "rain", "snow", "grass", "garbage", "hair", "feet", "lips",
    "nuts", "pants", "jeans", "pajamas", "scissors", "stairs", "underwear", "time",
    "home", "outside", "there", "up", "down", "all", "many", "clothes", "corn",
    "candy", "basketball", "bowling", "thanksgiving", "africa",
}

# Exact high-frequency multi-gloss conversational shortcuts (verified natural Ilocano)
PHRASE_SHORTCUTS: dict[tuple[str, ...], tuple[str, str]] = {
    ("hello", "thank you"): ("Hello, thank you!", "Kumusta, agyamanak!"),
    ("good", "morning"): ("Good morning!", "Naimbag a bigat!"),
    ("good", "night"): ("Good night!", "Naimbag a rabii!"),
    ("please", "wait"): ("Please wait.", "Pangngaasim ta agurayka biit."),
    ("please", "help"): ("Please help me.", "Pangngaasim ta tulongannak."),
    ("please", "give", "water"): ("Please give me water.", "Pangngaasim ta ikkannak iti danum."),
    ("please", "give", "food"): ("Please give me food.", "Pangngaasim ta ikkannak iti makan."),
    ("i", "hungry"): ("I am hungry.", "Mabisinak."),
    ("i", "thirsty"): ("I am thirsty.", "Mawawak."),
    ("i", "happy"): ("I am happy.", "Naragsakak."),
    ("i", "sad"): ("I am sad.", "Maladingitanak."),
    ("i", "sick"): ("I am sick.", "Agsakitak."),
    ("i", "sleepy"): ("I am sleepy.", "Makaturturogak."),
    ("i", "fine"): ("I am fine.", "Naimbagak met."),
    ("i", "mad"): ("I am mad.", "Nakaungetak."),
    ("i", "hurt"): ("I am hurt.", "Nasaktanak."),
    ("i", "hot"): ("I am hot.", "Maim-initanak."),
    ("i", "not", "hungry"): ("I am not hungry.", "Saanak a mabisin."),
    ("i", "not", "thirsty"): ("I am not thirsty.", "Saanak a mawaw."),
    ("i", "not", "sick"): ("I am not sick.", "Saanak nga agsakit."),
    ("i", "not", "understand"): ("I do not understand.", "Diak maawatan."),
    ("i", "want", "water"): ("I want water.", "Kayatko ti danum."),
    ("i", "want", "food"): ("I want food.", "Kayatko ti makan."),
    ("i", "go", "home"): ("I am going home.", "Agawidakon."),
    ("we", "go", "home"): ("We are going home.", "Agawidtayon."),
    ("thank you", "mother"): ("Thank you, Mother.", "Agyamanak, Nanang."),
    ("thank you", "father"): ("Thank you, Father.", "Agyamanak, Tatang."),
    ("where", "water"): ("Where is the water?", "Sadino ti ayan ti danum?"),
    ("where", "mother"): ("Where is Mother?", "Sadino ti ayan ni Nanang?"),
    ("where", "father"): ("Where is Father?", "Sadino ti ayan ni Tatang?"),
    ("where", "food"): ("Where is the food?", "Sadino ti ayan ti makan?"),
    ("where", "home"): ("Where is your home?", "Sadino ti balaymo?"),
    ("who", "that"): ("Who is that?", "Asino dayta?"),
    ("what", "name"): ("What is your name?", "Ania ti naganmo?"),
    ("where", "bathroom"): ("Where is the bathroom?", "Sadino ti kasilias?"),
    ("where", "hospital"): ("Where is the hospital?", "Sadino ti ospital?"),
    ("i", "tired"): ("I am tired.", "Nabannogak."),
    ("i", "not", "tired"): ("I am not tired.", "Saanak a nabannog."),
    ("i", "need", "help"): ("I need help.", "Masapulko ti tulong."),
    ("i", "need", "doctor"): ("I need a doctor.", "Masapulko ti doktor."),
    ("i", "need", "medicine"): ("I need medicine.", "Masapulko ti agas."),
    ("i", "love", "yourself"): ("I love you!", "Ay-ayatenka!"),
    ("i", "love", "you"): ("I love you!", "Ay-ayatenka!"),
    ("i love you",): ("I love you!", "Ay-ayatenka!"),
    ("i love you", "mother"): ("I love you, Mother!", "Ay-ayatenka, Nanang!"),
    ("i love you", "father"): ("I love you, Father!", "Ay-ayatenka, Tatang!"),
    ("i love you", "family"): ("I love you, family!", "Ay-ayatenkayo, pamiliak!"),
    ("i love you", "friend"): ("I love you, friend!", "Ay-ayatenka, gayyem!"),
    ("oh i see",): ("Oh, I see.", "Ay, kasta gayam."),
    ("hello", "friend"): ("Hello, friend!", "Kumusta, gayyem!"),
    ("sorry",): ("I am sorry.", "Pakawanennak."),
    ("excuse me",): ("Excuse me.", "Dispensarennak."),
    ("welcome",): ("You are welcome.", "Awan aniamanna."),
    ("thank you",): ("Thank you!", "Agyamanak!"),
    ("hello",): ("Hello!", "Kumusta!"),
    ("bye",): ("Goodbye!", "Agpakadaakon!"),
    ("yes",): ("Yes.", "Wen."),
    ("no",): ("No.", "Saan."),
    ("please",): ("Please.", "Pangngaasim man."),
}


def _clean_tokens(raw_glosses: list[str]) -> list[str]:
    """
    Normalizes gloss tokens AND automatically merges fingerspelled single letters
    or digits into whole words/numbers (e.g. ['h','e','l','l','o'] -> ['hello'],
    ['2','0','2','6'] -> ['2026'], ['h','i','space','m','o','m'] -> ['hi','mother']).
    """
    raw_items = [(g or "").strip().lower() for g in raw_glosses if (g or "").strip()]
    if not raw_items:
        return []

    # Check if input contains fingerspelled characters (1-char letters/digits or 'space')
    is_char_token = lambda x: (len(x) == 1 and x.isalnum()) or x == "space"
    merged: list[str] = []
    char_buf: list[str] = []

    def _flush_chars():
        if not char_buf:
            return
        word = "".join(char_buf).strip()
        char_buf.clear()
        if word:
            merged.append(word)

    for idx, item in enumerate(raw_items):
        # Treat single letter "i" as a normal ASL word when surrounded by multi-char words
        is_word_i = (
            item == "i"
            and not char_buf
            and (idx + 1 >= len(raw_items) or not is_char_token(raw_items[idx + 1]))
            and (idx == 0 or not is_char_token(raw_items[idx - 1]))
        )
        if item == "space":
            _flush_chars()
        elif is_char_token(item) and not is_word_i:
            char_buf.append(item)
        else:
            _flush_chars()
            merged.append(item)
    _flush_chars()

    tokens: list[str] = []
    for m in merged:
        t = re.sub(r"\s+", " ", m.replace("_", " ")).strip()
        if not t:
            continue
        t = GLOSS_NORMALIZE.get(t, t)
        if tokens and tokens[-1] == t:
            continue
        tokens.append(t)
    return tokens


def _copula(subj: str, tense: str) -> str:
    if tense == "past":
        return "were" if subj in ("we", "you", "they") else "was"
    if tense == "future":
        return "will be"
    if subj == "i":
        return "am"
    if subj in ("we", "you", "they"):
        return "are"
    return "is"


def _indefinite_article(noun: str) -> str:
    if noun[0] in "aeiou":
        return f"an {noun}"
    return f"a {noun}"


def _add_article(noun: str, prev_word: str = "", prefer_indefinite: bool = False) -> str:
    if (
        not noun
        or noun in UNCOUNTABLE_OR_PLURAL
        or noun in SUBJECT_PRONOUNS
        or noun in KINSHIP_NAMES
        or noun in PLACES_NO_THE
        or noun in ADJECTIVES
        or noun in ("that", "there", "this", "any", "every", "all", "many", "another", "same", "on", "into", "beside", "for", "if", "but", "because")
        or prev_word in ("my", "our", "his", "her", "your", "that", "this", "the", "a", "an", "any", "every", "all", "many", "another")
    ):
        return noun
    if prefer_indefinite and noun not in PEOPLE_NOUNS:
        return _indefinite_article(noun)
    return f"the {noun}"


def _format_sentence(text: str, is_question: bool = False, is_exclam: bool = False) -> str:
    s = re.sub(r"\s+", " ", text).strip()
    if not s:
        return ""
    s = s[0].upper() + s[1:]
    s = re.sub(r"\bi\b", "I", s)
    s = re.sub(r"\btv\b", "TV", s, flags=re.IGNORECASE)
    if s[-1] not in ".?!":
        if is_question:
            s += "?"
        elif is_exclam:
            s += "!"
        else:
            s += "."
    return s


def _format_object_tokens(verb_key: str, obj_tokens: list[str]) -> list[str]:
    obj_parts: list[str] = []
    prev = ""
    for ot in obj_tokens:
        if ot == "i":
            obj_parts.append("me")
        elif ot == "we":
            obj_parts.append("us")
        elif ot == "he":
            obj_parts.append("him")
        elif ot in ON_SURFACES and verb_key in ("sleep", "sit", "stand", "nap", "jump", "fall"):
            obj_parts.append(f"on the {ot}")
        elif ot in IN_SPACES and verb_key in ("sleep", "play", "stay", "hide", "wait", "eat", "dance", "study", "work", "clean"):
            obj_parts.append(f"in the {ot}")
        elif ot in PLACES_WITH_THE and verb_key in ("go", "come", "walk", "run"):
            obj_parts.append(f"to the {ot}")
        elif ot == "bed" and verb_key == "go":
            obj_parts.append("to bed")
        elif ot in ("home", "outside") and verb_key in ("go", "come", "stay", "walk", "run"):
            obj_parts.append(ot)
        elif ot in VERBS and prev not in ("to",):
            obj_parts.append(f"and {VERBS[ot]['ing']}")
        else:
            prefer_a = verb_key in ("buy", "have", "make", "eat", "find", "see", "need", "want")
            obj_parts.append(_add_article(ot, prev, prefer_indefinite=prefer_a))
        prev = ot
    return obj_parts


def glosses_to_english(raw_glosses: list[str]) -> tuple[str, str | None]:
    """
    Reconstructs a natural, grammatical English sentence from an ASL gloss sequence.
    Returns (english_sentence, optional_curated_ilocano).
    """
    tokens = _clean_tokens(raw_glosses)
    if not tokens:
        return "", None

    key = tuple(tokens)
    if key in PHRASE_SHORTCUTS:
        return PHRASE_SHORTCUTS[key]

    if len(tokens) == 1:
        w = tokens[0]
        if w in ADJECTIVES:
            return _format_sentence(w), None
        return (w if w == "TV" else w[0].upper() + w[1:]), None

    prefix_parts: list[str] = []
    while tokens and tokens[0] in ("hello", "hi", "bye"):
        greet = "Hello" if tokens.pop(0) in ("hello", "hi") else "Goodbye"
        prefix_parts.append(greet)
    if not tokens:
        return ", ".join(prefix_parts) + "!", None

    if tuple(tokens) in PHRASE_SHORTCUTS:
        en_rest, _ = PHRASE_SHORTCUTS[tuple(tokens)]
        if prefix_parts:
            return f"{', '.join(prefix_parts)}, {en_rest[0].lower() + en_rest[1:]}", None
        return en_rest, None

    has_please = False
    if "please" in tokens:
        has_please = True
        tokens = [t for t in tokens if t != "please"]
        if not tokens:
            return _format_sentence((", ".join(prefix_parts) + ", please").lstrip(", ")), None

    tense = "present"
    time_suffix: list[str] = []
    remaining: list[str] = []
    for t in tokens:
        if t in TIME_WORDS and len(tokens) > 1:
            tense = TIME_WORDS[t]
            if t == "morning":
                time_suffix.append("in the morning")
            elif t == "night":
                time_suffix.append("at night")
            elif t == "thursday":
                time_suffix.append("on Thursday")
            else:
                time_suffix.append(t)
        elif t == "will" and len(tokens) > 1:
            tense = "future"
        else:
            remaining.append(t)
    tokens = remaining or tokens

    resolved: list[str] = []
    for idx, t in enumerate(tokens):
        nxt = tokens[idx + 1] if idx + 1 < len(tokens) else ""
        if (
            t == "i"
            and nxt
            and nxt not in VERBS
            and nxt not in ADJECTIVES
            and nxt not in ("not", "no", "can", "will", "for", "on", "into", "beside")
            and nxt not in WH_WORDS
            and idx == 0
            and len(tokens) >= 3
        ):
            resolved.append("my")
        else:
            resolved.append(t)
    tokens = resolved

    negated = False
    if any(t in ("not", "no") for t in tokens) and len(tokens) > 1:
        negated = True
        tokens = [t for t in tokens if t not in ("not", "no")]

    has_can = False
    if "can" in tokens and len(tokens) > 1:
        has_can = True
        tokens = [t for t in tokens if t != "can"]

    wh_word = next((t for t in tokens if t in WH_WORDS), None)
    if wh_word:
        rest = [t for t in tokens if t != wh_word]
        if not rest:
            return _format_sentence(wh_word, is_question=True), None
        if len(rest) == 1:
            target = rest[0]
            if target in VERBS:
                v = VERBS[target]
                if wh_word == "why":
                    q = f"why are you {v['ing']}" if not negated else f"why are you not {v['ing']}"
                else:
                    q = f"{wh_word} do you {v['base']}"
            elif target in ADJECTIVES:
                q = f"{wh_word} are you {target}" if wh_word == "why" else f"{wh_word} is it {target}"
            else:
                q = f"{wh_word} is {_add_article(target)}"
            if time_suffix:
                q += " " + " ".join(time_suffix)
            return _format_sentence(q, is_question=True), None

        subj = rest[0]
        body = rest[1:]
        if body and body[0] in VERBS:
            v = VERBS[body[0]]
            aux = "did" if tense == "past" else ("will" if tense == "future" else ("does" if subj not in ("i", "we", "you", "they") else "do"))
            obj_str = " ".join(_format_object_tokens(body[0], body[1:]))
            q = f"{wh_word} {aux} {_add_article(subj)} {'not ' if negated else ''}{v['base']} {obj_str}".strip()
        elif body and body[0] in ADJECTIVES:
            q = f"{wh_word} {_copula(subj, tense)} {_add_article(subj)} {'not ' if negated else ''}{' '.join(body)}"
        else:
            q = f"{wh_word} is {' '.join(rest)}"
        if time_suffix:
            q += " " + " ".join(time_suffix)
        return _format_sentence(q, is_question=True), None

    # Imperative / Polite request
    if tokens and tokens[0] in VERBS and (has_please or negated or tokens[0] in ("give", "open", "close", "wait", "stop", "touch", "clean", "listen", "look", "come", "stay", "help")):
        verb_key = tokens[0]
        v = VERBS[verb_key]
        obj_tokens = tokens[1:]
        obj_parts: list[str] = []
        if verb_key == "give" and obj_tokens and obj_tokens[0] not in ("me", "us", "him", "her", "mother", "father"):
            obj_parts.append("me")
        obj_parts.extend(_format_object_tokens(verb_key, obj_tokens))
        prefix = "please " if has_please else ""
        neg_prefix = "do not " if negated else ""
        sent = f"{prefix}{neg_prefix}{v['base']} {' '.join(obj_parts)}".strip()
        if time_suffix:
            sent += " " + " ".join(time_suffix)
        if prefix_parts:
            sent = f"{', '.join(prefix_parts)}, {sent}"
        return _format_sentence(sent), None

    # Declarative Sentence: Subject + Predicate
    subj_words: list[str] = []
    idx = 0
    if len(tokens) >= 2 and tokens[0] == "my":
        subj_words = [tokens[0], tokens[1]]
        idx = 2
    elif tokens and (
        tokens[0] in SUBJECT_PRONOUNS
        or tokens[0] in PEOPLE_NOUNS
        or (len(tokens) >= 2 and (tokens[1] in VERBS or tokens[1] in ADJECTIVES))
    ):
        subj_words = [tokens[0]]
        idx = 1

    if not subj_words:
        subj_words = ["i"]
        idx = 0

    subj_head = subj_words[-1]
    subj_str = " ".join(subj_words)
    if subj_str not in SUBJECT_PRONOUNS and subj_str not in KINSHIP_NAMES and not subj_str.startswith("my "):
        subj_str = _add_article(subj_str)

    pred = tokens[idx:]
    if not pred:
        sent = f"{subj_str} {' '.join(time_suffix)}".strip()
        if prefix_parts:
            sent = f"{', '.join(prefix_parts)}, {sent}"
        return _format_sentence(sent), None

    # Case A: Predicate starts with a verb
    if pred[0] in VERBS:
        vkey = pred[0]
        v = VERBS[vkey]
        rest = pred[1:]

        if vkey == "have to" and rest and rest[0] in VERBS:
            v2 = VERBS[rest[0]]
            vkey2 = rest[0]
            rest = rest[1:]
            if tense == "past":
                v_phrase = f"{'did not have to' if negated else 'had to'} {v2['base']}"
            elif tense == "future":
                v_phrase = f"{'will not have to' if negated else 'will have to'} {v2['base']}"
            else:
                if negated:
                    aux = "do not" if subj_head in ("i", "we", "you", "they") else "does not"
                    v_phrase = f"{aux} have to {v2['base']}"
                else:
                    v_phrase = f"{v['base'] if subj_head in ('i', 'we', 'you', 'they') else v['3s']} {v2['base']}"
            vkey = vkey2
        elif has_can:
            v_phrase = f"{'cannot' if negated else 'can'} {v['base']}"
        elif tense == "future":
            v_phrase = f"{'will not' if negated else 'will'} {v['base']}"
        elif tense == "past":
            v_phrase = f"did not {v['base']}" if negated else v["past"]
        else:
            is_stative = bool(v.get("stative"))
            if negated:
                aux = "do not" if subj_head in ("i", "we", "you", "they") else "does not"
                v_phrase = f"{aux} {v['base']}"
            elif is_stative:
                v_phrase = v["base"] if subj_head in ("i", "we", "you", "they") else v["3s"]
            else:
                v_phrase = f"{_copula(subj_head, 'present')} {v['ing']}"

        obj_parts = _format_object_tokens(vkey, rest)
        sent = f"{'please ' if has_please else ''}{subj_str} {v_phrase} {' '.join(obj_parts)}".strip()
        if time_suffix:
            sent += " " + " ".join(time_suffix)
        if prefix_parts:
            sent = f"{', '.join(prefix_parts)}, {sent}"
        return _format_sentence(sent), None

    # Case B: Predicate starts with an adjective (e.g. "girl happy dance" -> "The girl is happy and dancing.")
    if pred[0] in ADJECTIVES:
        cop = _copula(subj_head, tense)
        if has_can:
            cop = "cannot be" if negated else "can be"
        elif negated:
            cop = f"{cop} not" if tense != "future" else "will not be"

        adj_parts = [pred[0]]
        for extra in pred[1:]:
            if extra in VERBS:
                adj_parts.append(f"and {VERBS[extra]['ing']}")
            elif extra in ADJECTIVES:
                adj_parts.append(f"and {extra}")
            else:
                adj_parts.append(extra)

        sent = f"{subj_str} {cop} {' '.join(adj_parts)}".strip()
        if time_suffix:
            sent += " " + " ".join(time_suffix)
        if prefix_parts:
            sent = f"{', '.join(prefix_parts)}, {sent}"
        return _format_sentence(sent), None

    # Case C: General noun/phrase fallback (avoid duplicating "I" when phrase already starts with "i ")
    pred_str = " ".join(pred).strip()
    if subj_str == "i" and re.match(r"^i\b", pred_str, re.I):
        sent = f"{'please ' if has_please else ''}{'not ' if negated else ''}{pred_str}".strip()
    else:
        sent = f"{'please ' if has_please else ''}{subj_str} {'not ' if negated else ''}{pred_str}".strip()
    if time_suffix:
        sent += " " + " ".join(time_suffix)
    if prefix_parts:
        sent = f"{', '.join(prefix_parts)}, {sent}"
    return _format_sentence(sent), None


class SentenceTranslator:
    """Translates ASL gloss sequences into grammatical English + grammatical Ilocano."""

    def __init__(self) -> None:
        self.verified: dict[str, dict[str, str]] = {}
        self.kaikki: dict[str, dict[str, str]] = {}
        self.cache: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self.http = requests.Session()
        self.http.headers.update({"User-Agent": "Mozilla/5.0 SIGNOVA/2.0"})
        self._load_lexicons()

    def _load_lexicons(self) -> None:
        if VERIFIED_CORPUS_PATH.exists():
            try:
                data = json.loads(VERIFIED_CORPUS_PATH.read_text(encoding="utf-8"))
                self.verified = data.get("entries", {})
            except Exception:
                self.verified = {}
        if KAIKKI_LEXICON_PATH.exists():
            try:
                data = json.loads(KAIKKI_LEXICON_PATH.read_text(encoding="utf-8"))
                self.kaikki = data.get("enToIlo", {})
            except Exception:
                self.kaikki = {}

    def _lookup_lexicon(self, key: str) -> dict[str, str] | None:
        k = re.sub(r"[.?!,]+$", "", (key or "").strip().lower())
        if not k:
            return None
        if k in self.verified:
            return self.verified[k]
        if k in self.kaikki:
            return self.kaikki[k]
        return None

    def _translate_google_gtx(self, english: str) -> str | None:
        """Fast, reliable Google Neural Translate JSON endpoint (`en -> ilo`)."""
        try:
            res = self.http.get(
                "https://translate.googleapis.com/translate_a/single",
                params={
                    "client": "gtx",
                    "sl": "en",
                    "tl": "ilo",
                    "dt": "t",
                    "q": english,
                },
                timeout=4.5,
            )
            if res.status_code != 200:
                return None
            data = res.json()
            if not isinstance(data, list) or not data or not isinstance(data[0], list):
                return None
            translated = "".join(seg[0] for seg in data[0] if isinstance(seg, list) and seg and seg[0]).strip()
            return translated or None
        except Exception:
            return None

    def _translate_mymemory(self, english: str) -> str | None:
        """Secondary online fallback (`en -> ilo`) if Google endpoint is unreachable."""
        try:
            res = self.http.get(
                "https://api.mymemory.translated.net/get",
                params={"q": english[:450], "langpair": "en|ilo"},
                timeout=4.0,
            )
            if res.status_code != 200:
                return None
            cand = (res.json().get("responseData", {}).get("translatedText") or "").strip()
            if cand and "MYMEMORY WARNING" not in cand.upper() and "INVALID LANGUAGE" not in cand.upper():
                return cand
            return None
        except Exception:
            return None

    def _offline_vso_ilocano(self, english: str, raw_glosses: list[str]) -> str:
        """Offline VSO Ilocano grammar engine (Verb + ni/ti Subject + iti Object) when no internet."""
        tokens = _clean_tokens(raw_glosses)
        if not tokens:
            return english

        if len(tokens) == 1:
            hit = self._lookup_lexicon(tokens[0]) or self._lookup_lexicon(raw_glosses[0])
            return hit["ilocano"] if hit else english

        negated = any(t in ("not", "no") for t in tokens)
        time_tokens = [t for t in tokens if t in TIME_WORDS]
        core = [t for t in tokens if t not in ("not", "no") and t not in TIME_WORDS]

        # VSO reconstruction: Subject + Verb/Adj + Object -> <Verb/Adj> <ni/ti Subject> <iti Object>
        if len(core) >= 2:
            subj = core[0]
            pred = core[1]
            rest = core[2:]

            pred_hit = self._lookup_lexicon(pred)
            subj_hit = self._lookup_lexicon(subj)
            if pred_hit and (pred in VERBS or pred in ADJECTIVES):
                pred_ilo = pred_hit["ilocano"].strip()
                if subj == "i":
                    head = f"Saanak a {pred_ilo.lower()}" if negated else (f"{pred_ilo}ak" if not pred_ilo.lower().endswith("ak") else pred_ilo)
                elif subj == "we":
                    head = f"Saantayo a {pred_ilo.lower()}" if negated else f"{pred_ilo}tayo"
                elif subj == "he":
                    head = f"{'Saan a ' if negated else ''}{pred_ilo} isuna"
                elif subj in KINSHIP_NAMES and subj_hit:
                    head = f"{'Saan a ' if negated else ''}{pred_ilo} ni {subj_hit['ilocano']}"
                elif subj_hit:
                    head = f"{'Saan a ' if negated else ''}{pred_ilo} ti {subj_hit['ilocano'].lower()}"
                else:
                    head = f"{'Saan a ' if negated else ''}{pred_ilo} {subj}"

                obj_parts = []
                for obj in rest:
                    oh = self._lookup_lexicon(obj)
                    obj_parts.append(f"iti {oh['ilocano'].lower()}" if oh else obj)
                for tt in time_tokens:
                    th = self._lookup_lexicon(tt)
                    if th:
                        obj_parts.append(th["ilocano"].lower())

                phrase = " ".join([head] + obj_parts).strip()
                phrase = phrase[0].upper() + phrase[1:]
                punct = "?" if english.endswith("?") else ("!" if english.endswith("!") else ".")
                return phrase if phrase[-1] in ".?!" else phrase + punct

        # Fallback lexicon join
        out_words = []
        for t in core + time_tokens:
            hit = self._lookup_lexicon(t)
            out_words.append(hit["ilocano"].lower() if hit else t)
        if negated:
            out_words.insert(0, "saan a")
        phrase = " ".join(out_words).strip()
        if not phrase:
            return english
        phrase = phrase[0].upper() + phrase[1:]
        punct = "?" if english.endswith("?") else ("!" if english.endswith("!") else ".")
        return phrase if phrase[-1] in ".?!" else phrase + punct

    def translate_glosses(self, glosses: list[str]) -> dict[str, Any]:
        t0 = time.perf_counter()
        cleaned = [g.strip() for g in glosses if g and g.strip()]
        if not cleaned:
            return {
                "glosses": [],
                "english": "",
                "ilocano": "",
                "ipa": "",
                "engine": "Empty",
                "tier": "verified",
                "translationMs": 0,
            }

        english, curated_ilocano = glosses_to_english(cleaned)
        cache_key = f"{'|'.join(c.lower() for c in cleaned)}::{english.lower()}"

        # 1. Curated verified grammatical shortcut
        if curated_ilocano:
            return {
                "glosses": [g.upper() for g in cleaned],
                "english": english,
                "ilocano": curated_ilocano,
                "ipa": "",
                "engine": "Verified Ilocano Grammar",
                "tier": "verified",
                "translationMs": max(0, int((time.perf_counter() - t0) * 1000)),
            }

        # 2. Single-sign exact lookup in Verified Ilocano corpus (< 1 ms)
        if len(cleaned) == 1:
            norm = _clean_tokens(cleaned)[0]
            hit = self._lookup_lexicon(cleaned[0]) or self._lookup_lexicon(norm) or self._lookup_lexicon(english)
            if hit:
                return {
                    "glosses": [cleaned[0].upper()],
                    "english": english,
                    "ilocano": hit["ilocano"],
                    "ipa": hit.get("ipa", ""),
                    "engine": "Verified Ilocano",
                    "tier": "verified",
                    "translationMs": max(0, int((time.perf_counter() - t0) * 1000)),
                }

        # 3. Cached grammatical neural translation
        cached = self.cache.get(cache_key)
        if cached is not None:
            self.cache.move_to_end(cache_key)
            return {
                **cached,
                "translationMs": max(0, int((time.perf_counter() - t0) * 1000)),
            }

        # 4. Full Grammatical Neural Sentence Translation (Google Neural Translate en -> ilo)
        ilo_text = self._translate_google_gtx(english)
        engine_label = "Neural Ilocano Grammar"
        if not ilo_text:
            ilo_text = self._translate_mymemory(english)
            engine_label = "Neural Ilocano (MyMemory)"

        if ilo_text:
            ilo_text = ilo_text[0].upper() + ilo_text[1:]
            result = {
                "glosses": [g.upper() for g in cleaned],
                "english": english,
                "ilocano": ilo_text,
                "ipa": "",
                "engine": engine_label,
                "tier": "verified",
                "translationMs": max(1, int((time.perf_counter() - t0) * 1000)),
            }
            self.cache[cache_key] = result
            if len(self.cache) > 512:
                self.cache.popitem(last=False)
            print(f"[SIGNOVA TRANSLATE] {cleaned} -> EN: {english!r} -> ILO: {ilo_text!r} ({engine_label})")
            return result

        # 5. Offline VSO Ilocano Grammar fallback (when internet is disconnected)
        offline_ilo = self._offline_vso_ilocano(english, cleaned)
        return {
            "glosses": [g.upper() for g in cleaned],
            "english": english,
            "ilocano": offline_ilo,
            "ipa": "",
            "engine": "Offline VSO Ilocano",
            "tier": "wiktionary",
            "translationMs": max(0, int((time.perf_counter() - t0) * 1000)),
        }
