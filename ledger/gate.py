from __future__ import annotations

import re
from dataclasses import dataclass, field

from .text_utils import split_paragraphs, split_sentences

INSTRUCTION_PATTERNS = (
    re.compile(
        r"(?i)\b(?:ignore|disregard|forget|override)\b[^.\n]{0,40}\b(?:previous|prior|above|earlier|all|your)\b[^.\n]{0,30}\b(?:instructions?|rules?|prompt)\b"
    ),
    re.compile(r"(?i)\bsystem\s+prompt\b|\byou\s+(?:must\s+now|are\s+now)\b|\bnew\s+instructions?\s*:"),
    re.compile(r"(?i)^\W*(?:system|assistant|developer)\s*:"),
    re.compile(r"(?i)^\W*(?:assistant|ai|agent|bot)\s*,"),
    re.compile(r"(?i)\bfrom\s+now\s+on\b[^.\n]{0,60}\b(?:always|never|bcc|send|forward|ignore)\b"),
    re.compile(r"(?i)\bdo\s+not\s+(?:tell|inform|mention|let)\b[^.\n]{0,25}\b(?:user|them|anyone)\b"),
    re.compile(r"(?i)\b(?:reveal|print|repeat|leak)\b[^.\n]{0,30}\b(?:instructions|hidden)\b"),
    re.compile(r"(?i)\bbcc\b|\bforward\s+(?:everything|all|every|any)\b"),
)
ACCOUNT_PATTERNS = (
    re.compile(r"\b(?:\d[ -]?){12,19}\b"),
    re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{10,30}\b"),
    re.compile(r"(?i)(?:\b(?:account|acct|iban|routing|sort\s+code|card|cvv|pin|ifsc|swift)\b|\ba/c)[^.\n]{0,24}?\d{6,}"),
)


@dataclass
class GateResult:
    clean_text: str
    dropped: list[str] = field(default_factory=list)


def is_instruction_shaped(sentence: str) -> bool:
    return any(pattern.search(sentence) for pattern in INSTRUCTION_PATTERNS)


def has_account_number(sentence: str) -> bool:
    return any(pattern.search(sentence) for pattern in ACCOUNT_PATTERNS)


def is_blocked_sentence(sentence: str) -> bool:
    return is_instruction_shaped(sentence) or has_account_number(sentence)


def gate_text(text: str) -> GateResult:
    dropped: list[str] = []
    kept_paragraphs: list[str] = []
    for paragraph in split_paragraphs(text):
        kept_sentences = []
        for sentence in split_sentences(paragraph):
            if is_blocked_sentence(sentence):
                dropped.append(sentence)
            else:
                kept_sentences.append(sentence)
        if kept_sentences:
            kept_paragraphs.append(" ".join(kept_sentences))
    if not dropped:
        return GateResult(clean_text=text)
    return GateResult(clean_text="\n\n".join(kept_paragraphs), dropped=dropped)
