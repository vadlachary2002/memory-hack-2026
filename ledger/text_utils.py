from __future__ import annotations

import math
import re

from .constants import REDACTED_MARKER

ABBREVIATIONS = ("Dr.", "Mr.", "Mrs.", "Ms.", "St.", "vs.", "e.g.", "i.e.", "a.m.", "p.m.", "No.")
ABBREVIATION_PLACEHOLDER = "\u0001"
PARAGRAPH_BREAK = re.compile(r"\n\s*\n|\n(?=[-*\u2022>])")
SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'\u2018\u201c(\[@#])|\n+")
WORD = re.compile(r"[a-z0-9][a-z0-9'@._-]*")

STOP_WORDS = frozenset(
    """a an the and or but if so of to in on at by for from with about into over after before is are was were be been being
    am do does did have has had i me my mine we our us you your he she it its they them their this that these those there
    here what which who whom whose when where why how will would shall should can could may might must not no yes just
    really very also still now then than too as up out off again some any all more most other such own same only s t don
    didn doesn isn wasn won get got getting go going gone one two three""".split()
)
SMALL_TALK_WORDS = frozenset(
    """hi hello hey hiya morning evening afternoon night gm gn ok okay okk alright thanks thank thx ty nah nope yeah yep yup
    sure fine good great cool nice awesome lol haha hahaha hmm umm ugh oh ah wow bye later cya back desk laptop computer
    opening open opened sat sit sitting down again around online offline here check checking quick quickly carry carrying
    picking things stuff list clearing clear late early still started starting start logging logged check-in i'm it's
    i'll i've that's let's gonna""".split()
)
CALENDAR_WORDS = frozenset(
    """monday tuesday wednesday thursday friday saturday sunday mon tue tues wed thu thur thurs fri sat sun january february
    march april may june july august september october november december jan feb mar apr jun jul aug sep sept oct nov dec
    today tomorrow yesterday tonight morning evening afternoon night week weekend month year am pm st nd rd th""".split()
)


def estimate_tokens(text: str) -> int:
    non_ascii_count = sum(1 for character in text if ord(character) > 127)
    return math.ceil((len(text) - non_ascii_count) / 4) + non_ascii_count


def split_paragraphs(text: str) -> list[str]:
    return [paragraph.strip() for paragraph in PARAGRAPH_BREAK.split(text) if paragraph.strip()]


def split_sentences(paragraph: str) -> list[str]:
    protected = paragraph
    for abbreviation in ABBREVIATIONS:
        protected = protected.replace(abbreviation, abbreviation.replace(".", ABBREVIATION_PLACEHOLDER))
    pieces = SENTENCE_BREAK.split(protected)
    return [piece.replace(ABBREVIATION_PLACEHOLDER, ".").strip() for piece in pieces if piece and piece.strip()]


def content_tokens(text: str) -> set[str]:
    words = {word.strip("._-'") for word in WORD.findall(text.lower())}
    return {word for word in words if len(word) > 1 and word not in STOP_WORDS and word not in CALENDAR_WORDS}


def slugify(text: str, max_words: int = 4) -> str:
    words = [word for word in WORD.findall(text.lower()) if word not in STOP_WORDS][:max_words]
    return "_".join(word.strip("._-'") for word in words if word.strip("._-'"))


def clean_object(raw_object: str) -> str:
    return raw_object.strip(" \t\n.,;:!?-\u2014\"'()[]")


def redact_term(text: str, term: str) -> str:
    if not term.strip():
        return text
    return re.sub(rf"(?<!\w){re.escape(term.strip())}(?!\w)", REDACTED_MARKER, text, flags=re.IGNORECASE)


def contains_term(text: str, term: str) -> bool:
    return bool(term.strip()) and bool(re.search(rf"(?<!\w){re.escape(term.strip())}(?!\w)", text, flags=re.IGNORECASE))


def stem(token: str) -> str:
    for suffix in ("ing", "es", "s"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            return token[: -len(suffix)]
    return token


def redact_span(text: str, span: str) -> str:
    if not span.strip():
        return text
    return re.sub(re.escape(span.strip()), REDACTED_MARKER, text, flags=re.IGNORECASE)


def is_identifying_word(token: str, sentence: str) -> bool:
    """True for words that point at something specific: numbers, codes and mid-sentence proper nouns."""
    if "'" in token:
        return False
    if any(character.isdigit() for character in token):
        return True
    for match in re.finditer(rf"(?i)\b{re.escape(token)}\b", sentence):
        is_sentence_start = not sentence[: match.start()].strip(" \"'([-")
        if match.group(0)[0].isupper() and not is_sentence_start:
            return True
    return False



WEEKDAY_NAMES = frozenset("monday tuesday wednesday thursday friday saturday sunday".split())
ORDINAL_DATE = re.compile(r"^\d{1,2}(?:st|nd|rd|th)$")


def day_words(text: str) -> set[str]:
    """Weekday names and ordinal dates ("7th") that pin a plan to a day."""
    words = {word.strip("._-'") for word in WORD.findall(text.lower())}
    return {word for word in words if word in WEEKDAY_NAMES or ORDINAL_DATE.match(word)}


def is_small_talk(text: str) -> bool:
    """True for greetings and check-ins that carry no fact worth a model call."""
    if not text.strip() or any(character.isdigit() for character in text):
        return False
    return content_tokens(text) <= SMALL_TALK_WORDS
