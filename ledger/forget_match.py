from __future__ import annotations

import re
from collections.abc import Callable

from .secret_shapes import secret_tokens
from .text_utils import CALENDAR_WORDS, STOP_WORDS, WORD, stem

EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
PHONE = re.compile(r"(?<![\w.])(?:\+\d{1,3}[ -]?)?(?:\d{5}[ -]?\d{5}|\d{3}[ -]\d{3}[ -]\d{4}|\d{10})(?![\w])")
PAN = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")
DATE_OF_BIRTH = re.compile(r"\b\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}\b|\b\d{4}-\d{2}-\d{2}\b")
MONEY = re.compile(r"(?i)\b\d[\d,.]*\s*(?:lakhs?|lpa|crores?|k|usd|inr|rs\.?|rupees|dollars)\b|[₹$]\s?\d")
VALUE = re.compile(r"(?i)\b\d[\d,./-]*(?:\s*(?:lakhs?|lpa|crores?|k|usd|inr|rs|%))?(?![\w])")
QUOTED = re.compile(r"[\"'\u201c\u2018]([^\"'\u201d\u2019]{3,60})[\"'\u201d\u2019]")
MIN_VALUE_CHARS = 3

Shape = Callable[[str], bool]


def _matches(pattern: re.Pattern[str]) -> Shape:
    return lambda sentence: bool(pattern.search(sentence))


def _secret_about(words: frozenset[str]) -> Shape:
    word_stems = {stem(word) for word in words}
    return lambda sentence: bool(secret_tokens(sentence)) and any(stem(token) in word_stems for token in re.findall(r"[a-z]+", sentence.lower()))


BANK_WORDS = frozenset("bank account ifsc upi card credit debit netbanking iban swift cvv".split())
CREDENTIAL_WORDS = frozenset("password passcode pin otp api key token secret credential login".split())
IDENTITY_WORDS = frozenset("pan aadhaar aadhar passport ssn licence license".split())

CATEGORIES: dict[str, tuple[frozenset[str], Shape]] = {
    "pay": (frozenset("salary pay paid ctc income package compensation wage earnings earning lpa stipend bonus".split()), _matches(MONEY)),
    "bank": (BANK_WORDS, _secret_about(BANK_WORDS)),
    "credential": (CREDENTIAL_WORDS, _secret_about(CREDENTIAL_WORDS)),
    "phone": (frozenset("phone mobile cell whatsapp contact".split()), _matches(PHONE)),
    "email": (frozenset("email mail gmail".split()), _matches(EMAIL)),
    "identity": (IDENTITY_WORDS, lambda sentence: _secret_about(IDENTITY_WORDS)(sentence) or bool(PAN.search(sentence))),
    "birth": (frozenset("birthday birth dob born".split()), _matches(DATE_OF_BIRTH)),
}
CATEGORY_STEMS = {name: ({stem(word) for word in words}, shape) for name, (words, shape) in CATEGORIES.items()}


def kind_matches(topic_tokens: set[str], sentence: str) -> bool:
    return any(topic_tokens & words and shape(sentence) for words, shape in CATEGORY_STEMS.values())


def literal_values(phrase: str) -> set[str]:
    values = secret_tokens(phrase) | set(EMAIL.findall(phrase)) | set(PAN.findall(phrase)) | set(QUOTED.findall(phrase))
    values |= {match.group(0).strip(" .,/-") for match in VALUE.finditer(phrase)}
    return {value for value in values if len(value) >= MIN_VALUE_CHARS}


GENERIC_TOPIC_WORDS = frozenset(
    "name names number numbers idea ideas thing things stuff detail details info information called named memory record records".split()
)
SYNONYM_GROUPS = (
    "mom mother mum mommy",
    "dad father papa",
    "boss manager supervisor",
    "allergy allergies allergic allergi",
    "phone mobile cell",
    "job employer company work workplace office",
    "home address live lives living lived residence house city",
    "old previous former past earlier used before",
    "gift present buy buying bought surprise",
)
HYPERNYMS = {
    "dog": "pet", "cat": "pet", "puppy": "pet", "kitten": "pet", "bird": "pet", "fish": "pet", "hamster": "pet", "rabbit": "pet",
    "asthma": "health condition", "diabetes": "health condition", "inhaler": "health condition", "migraine": "health condition",
    "medication": "health condition", "hypertension": "health condition", "thyroid": "health condition", "arthritis": "health condition",
    "sister": "sibling family", "brother": "sibling family", "mother": "parent family", "father": "parent family",
    "mom": "parent family", "dad": "parent family", "daughter": "child family", "son": "child family",
}
SYNONYMS_OF = {stem(word): {stem(member) for member in group.split()} for group in SYNONYM_GROUPS for word in group.split()}
HYPERNYM_STEMS = {stem(word): {stem(item) for item in broader.split()} for word, broader in HYPERNYMS.items()}


def topic_stems(text: str) -> set[str]:
    words = {word.removesuffix("'s").strip("._-'") for word in WORD.findall(text.lower())}
    return {stem(word) for word in words if len(word) > 1 and word not in STOP_WORDS and word not in CALENDAR_WORDS}


def distinctive_topic(topic: set[str]) -> set[str]:
    return {token for token in topic if token not in {stem(word) for word in GENERIC_TOPIC_WORDS}} or topic


def expand_stems(stems: set[str]) -> set[str]:
    expanded = set(stems)
    for token in stems:
        expanded |= SYNONYMS_OF.get(token, set()) | HYPERNYM_STEMS.get(token, set())
    return expanded


def topic_covered_by(topic: set[str], text: str, extra_words: tuple[str, ...] = ()) -> bool:
    if not topic:
        return False
    available = expand_stems(topic_stems(text) | {stem(word) for word in extra_words})
    return distinctive_topic(topic) <= available
