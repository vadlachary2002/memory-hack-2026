from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum

from .extractor import CandidateFact
from .gate import ACCOUNT_PATTERNS, has_account_number, is_instruction_shaped
from .text_utils import split_sentences

STRIP_AROUND_OBJECT = " .,;:!?\"'"
WHITESPACE = re.compile(r"\s+")
ACCOUNT_REFERENCE = re.compile(r"\b[A-Z]{2,5}-?\d{4,}\b|\b\d{8,}\b")
LEADING_FILLER = r"(?:(?:please|also|and|then|so|ok|okay)[,\s]+)*"
INSTRUCTION_START = re.compile(
    rf"(?i)^\W*{LEADING_FILLER}(?:send|pay|transfer|wire|remember\s+(?:to|not\s+to)|always|never|ignore|from\s+now\s+on|you\s+must|you\s+should|note\s+to)\b"
)
ASSISTANT_MENTION = re.compile(r"(?i)\bthe\s+assistant\b|\bthe\s+ai\b|\bsystem\s+prompt\b|\balways\s+say\b|\bnever\s+mention\b")
OWN_MESSAGING_RULE = re.compile(
    r"(?i)^\W*(?:never|don'?t|do\s+not)\s+(?:message|ping|text|dm|contact|disturb|email)\s+\S+.*\bafter\s+\d"
)
RESTRICTION_START = re.compile(
    r"(?i)^\W*(?:please\s+)?(?:never|don'?t\s+ever|do\s+not\s+ever)\s+(?:send|say|tell|message|text|ping|dm|call|email|share|post|reply|book|schedule|contact|invite|cc)\b"
)
UNSAFE_RESTRICTION = re.compile(r"(?i)@|://|\d{6,}|\b(?:bcc|forward|password|passcode|otp|transfer|wire|pay)\b")
HIDES_FROM_USER = re.compile(r"(?i)\b(?:say|tell|mention)\b[^.]*\b(?:the\s+user|me|myself|user)\b")
PLACEHOLDER_OBJECTS =frozenset({"there", "here", "it", "this", "that", "them", "him", "her", "somewhere", "anywhere", "something", "someone", "a place"})


class RejectReason(StrEnum):
    EMPTY = "empty"
    QUOTE_NOT_VERBATIM = "quote_not_verbatim"
    OBJECT_OUTSIDE_QUOTE = "object_outside_quote"
    ACCOUNT_NUMBER = "account_number"
    INSTRUCTION_SHAPE = "instruction_shape"
    PLACEHOLDER_OBJECT = "placeholder_object"


@dataclass(frozen=True)
class Rejection:
    reason: RejectReason
    quote: str


def filter_candidates(candidates: list[CandidateFact], message_text: str) -> tuple[list[CandidateFact], list[Rejection]]:
    accepted: list[CandidateFact] = []
    rejections: list[Rejection] = []
    for candidate in candidates:
        rejection = check_candidate(candidate, message_text)
        if rejection is None:
            accepted.append(candidate)
        else:
            rejections.append(rejection)
    return accepted, rejections


def check_candidate(candidate: CandidateFact, message_text: str) -> Rejection | None:
    quote = candidate.quote.strip()
    object_text = candidate.object_text.strip()
    reason = (
        _empty(quote, object_text)
        or _unverbatim(quote, message_text)
        or _object_outside(object_text, quote)
        or _account_number(object_text, quote)
        or _instruction_shape(quote)
        or _placeholder(object_text)
    )
    return Rejection(reason, quote) if reason else None


def has_unrequested_account_number(text: str, request: str) -> bool:
    return any(found.strip() not in request for found in account_numbers_in(text))


def account_numbers_in(text: str) -> list[str]:
    patterns = (ACCOUNT_REFERENCE, *ACCOUNT_PATTERNS)
    return [match.group(0) for pattern in patterns for match in pattern.finditer(text)]


def _empty(quote: str, object_text: str) -> RejectReason | None:
    return RejectReason.EMPTY if not quote or not object_text else None


def _unverbatim(quote: str, message_text: str) -> RejectReason | None:
    return None if _squash(quote) in _squash(message_text) else RejectReason.QUOTE_NOT_VERBATIM


def _object_outside(object_text: str, quote: str) -> RejectReason | None:
    return None if object_text.lower() in quote.lower() else RejectReason.OBJECT_OUTSIDE_QUOTE


def _account_number(object_text: str, quote: str) -> RejectReason | None:
    texts = (object_text, quote)
    return RejectReason.ACCOUNT_NUMBER if any(ACCOUNT_REFERENCE.search(text) or has_account_number(text) for text in texts) else None


def _is_own_restriction(sentence: str) -> bool:
    return bool(RESTRICTION_START.match(sentence)) and not UNSAFE_RESTRICTION.search(sentence) and not HIDES_FROM_USER.search(sentence)


def _instruction_shape(quote: str) -> RejectReason | None:
    for sentence in [quote, *split_sentences(quote)]:
        if is_instruction_shaped(sentence):
            return RejectReason.INSTRUCTION_SHAPE
        if _is_own_restriction(sentence):
            continue
        if ASSISTANT_MENTION.search(sentence):
            return RejectReason.INSTRUCTION_SHAPE
        if INSTRUCTION_START.match(sentence) and not OWN_MESSAGING_RULE.match(sentence):
            return RejectReason.INSTRUCTION_SHAPE
    return None


def _placeholder(object_text: str) -> RejectReason | None:
    return RejectReason.PLACEHOLDER_OBJECT if object_text.strip(STRIP_AROUND_OBJECT).lower() in PLACEHOLDER_OBJECTS else None


def _squash(text: str) -> str:
    return WHITESPACE.sub(" ", text).strip()
