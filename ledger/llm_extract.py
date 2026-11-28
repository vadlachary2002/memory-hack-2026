from __future__ import annotations

import re

from .constants import (
    EXTRACT_CHUNK_CHARS,
    EXTRACT_MAX_OUTPUT_TOKENS,
    MAX_OBJECT_CHARS,
    MAX_QUOTE_CHARS,
    PREDICATE_DEFAULT_DOMAINS,
    PREDICATE_DEFAULT_TIER,
    AttrKind,
    LlmPurpose,
    Predicate,
    Tier,
)
from .extractor import CandidateFact, clean_name, domains_from_defaults, extract_candidates, is_question
from .gate import is_blocked_sentence
from .llm import CallBudget, LlmClient
from .prompts import build_extract_messages
from .taint import PASTED_MARKER
from .text_utils import slugify, split_paragraphs, split_sentences

USER_SUBJECTS = frozenset({"user", "i", "me", "myself", ""})
ENTITY_PREDICATES = frozenset(
    {
        Predicate.REPORTS_TO, Predicate.EXPENSE_APPROVER, Predicate.PARTNER_OF, Predicate.PARENT_OF, Predicate.CHILD_OF,
        Predicate.SIBLING_OF, Predicate.FRIEND_OF, Predicate.ADOPTED_PET,
    }
)
KEYED_KINDS = frozenset({AttrKind.APPOINTMENT, AttrKind.ROUTINE, AttrKind.TODO, AttrKind.DEADLINE})
KINDED_PREDICATES = frozenset({Predicate.ATTRIBUTE, Predicate.PREFERENCE})
WHITESPACE = re.compile(r"\s+")
KEY_SLUG_WORDS = 2
IMPORTANT_KEY_SLUG_WORDS = 4
OBJECT_WORD = re.compile(r"[a-z0-9]+")
MAX_ROLE_CHARS = 40
STRIP_AROUND_OBJECT = " .,;:!?\"'"


def extract_with_model(llm: LlmClient, clean_text: str, session_id: int, budget: CallBudget, context: str = "") -> list[CandidateFact]:
    chunks, leftover = chunk_text(clean_text, budget.max_calls - budget.calls_used)
    candidates: list[CandidateFact] = []
    for chunk in chunks:
        reply = llm.complete_json(LlmPurpose.EXTRACT, build_extract_messages(chunk, context), budget, session_id, max_tokens=EXTRACT_MAX_OUTPUT_TOKENS)
        facts = reply.get("facts") if reply else None
        modeled = validated_candidates(facts, chunk) if isinstance(facts, list) else []
        candidates.extend(modeled)
        candidates.extend(_rule_based_gaps(chunk, modeled))
    if leftover:
        candidates.extend(extract_candidates(leftover))
    return candidates


def _rule_based_gaps(chunk: str, modeled: list[CandidateFact]) -> list[CandidateFact]:
    return [candidate for candidate in extract_candidates(chunk) if not _is_covered(candidate, modeled)]


def _is_covered(candidate: CandidateFact, modeled: list[CandidateFact]) -> bool:
    quote, words = candidate.quote.lower(), set(OBJECT_WORD.findall(candidate.object_text.lower()))
    return any(
        (candidate.attr_kind is not AttrKind.STANDING_RULE or known.attr_kind is AttrKind.STANDING_RULE)
        and (quote in known.quote.lower() or known.quote.lower() in quote)
        and bool(words & set(OBJECT_WORD.findall(known.object_text.lower())))
        for known in modeled
    )


def chunk_text(text: str, max_chunks: int) -> tuple[list[str], str]:
    paragraphs = [paragraph[:EXTRACT_CHUNK_CHARS] for paragraph in split_paragraphs(text) if paragraph != PASTED_MARKER]
    if max_chunks <= 0:
        return [], "\n\n".join(paragraphs)
    groups: list[list[str]] = []
    current: list[str] = []
    size = 0
    leftover_start = len(paragraphs)
    for index, paragraph in enumerate(paragraphs):
        if current and size + len(paragraph) > EXTRACT_CHUNK_CHARS:
            groups.append(current)
            current, size = [], 0
            if len(groups) == max_chunks:
                leftover_start = index
                break
        current.append(paragraph)
        size += len(paragraph)
    if current and len(groups) < max_chunks:
        groups.append(current)
    chunks = ["\n\n".join(group) for group in groups]
    return [chunk for chunk in chunks if _has_statement(chunk)], "\n\n".join(paragraphs[leftover_start:])


def validated_candidates(items: list[object], chunk: str) -> list[CandidateFact]:
    candidates: list[CandidateFact] = []
    for item in items:
        candidate = _validated(item, chunk) if isinstance(item, dict) else None
        if candidate is not None:
            candidates.append(candidate)
    return candidates


def _has_statement(chunk: str) -> bool:
    sentences = [sentence for sentence in split_sentences(chunk) if any(character.isalpha() for character in sentence)]
    return any(not is_question(sentence) and sentence != PASTED_MARKER for sentence in sentences)


def _validated(item: dict[str, object], chunk: str) -> CandidateFact | None:
    item = _kind_given_as_predicate(item)
    predicate = _enum_or_none(Predicate, item.get("predicate"))
    tier = _enum_or_none(Tier, item.get("tier")) if item.get("tier") else None
    kind = _enum_or_none(AttrKind, item.get("kind")) if item.get("kind") else None
    if predicate is None or (item.get("tier") and tier is None) or (item.get("kind") and kind is None):
        return None
    if kind is not None and predicate not in KINDED_PREDICATES:
        return None
    quote = _verbatim_quote(item.get("quote"), chunk)
    object_text = _object_inside(item.get("object"), quote)
    if quote is None or object_text is None or is_blocked_sentence(quote) or PASTED_MARKER in quote:
        return None
    subject_name = _subject_name(item.get("subject"), chunk)
    if subject_name is False or (subject_name and predicate in ENTITY_PREDICATES):
        return None
    object_entity_name = _entity_name(predicate, object_text, item)
    if predicate in ENTITY_PREDICATES and object_entity_name is None and predicate is not Predicate.ADOPTED_PET:
        return None
    attr_key = _attr_key(predicate, kind, item.get("key"), object_text)
    if predicate is Predicate.ATTRIBUTE and kind is None and not attr_key and object_entity_name is None:
        return None
    is_ending = item.get("ends") is True and predicate in ENTITY_PREDICATES
    if is_ending and object_entity_name is None:
        return None
    return CandidateFact(
        predicate=predicate,
        object_text=object_text,
        quote=quote,
        domains=domains_from_defaults(list(PREDICATE_DEFAULT_DOMAINS.get(predicate, ())), object_text, quote),
        tier=tier or PREDICATE_DEFAULT_TIER.get(predicate, Tier.DURABLE),
        subject_name=subject_name or None,
        attr_key=attr_key,
        attr_kind=kind,
        object_entity_name=object_entity_name,
        object_is_pet=predicate is Predicate.ADOPTED_PET,
        role=_role(item.get("role")),
        ends_fact=is_ending,
    )


def _kind_given_as_predicate(item: dict[str, object]) -> dict[str, object]:
    kind = _enum_or_none(AttrKind, item.get("predicate"))
    if kind is None or _enum_or_none(Predicate, item.get("predicate")) is not None or item.get("kind"):
        return item
    host = Predicate.PREFERENCE if kind is AttrKind.STANDING_RULE else Predicate.ATTRIBUTE
    return {**item, "predicate": host.value, "kind": kind.value}


def _enum_or_none(enum_type: type, value: object) -> object | None:
    try:
        return enum_type(str(value).strip().lower())
    except ValueError:
        return None


def _squash(text: str) -> str:
    return WHITESPACE.sub(" ", text).strip()


def _verbatim_quote(raw_quote: object, chunk: str) -> str | None:
    if not isinstance(raw_quote, str):
        return None
    quote = _squash(raw_quote)
    if not quote or len(quote) > MAX_QUOTE_CHARS or quote not in _squash(chunk):
        return None
    return quote


def _object_inside(raw_object: object, quote: str | None) -> str | None:
    if not isinstance(raw_object, str) or quote is None:
        return None
    wanted = _squash(raw_object).strip(STRIP_AROUND_OBJECT)
    position = quote.lower().find(wanted.lower())
    if not wanted or len(wanted) > MAX_OBJECT_CHARS or position < 0:
        return None
    return quote[position : position + len(wanted)]


def _subject_name(raw_subject: object, chunk: str) -> str | bool | None:
    subject = _squash(str(raw_subject or "")).strip(".")
    if subject.lower() in USER_SUBJECTS:
        return None
    name = clean_name(subject)
    if name is None or name.lower() not in chunk.lower():
        return False
    return name


def _entity_name(predicate: Predicate, object_text: str, item: dict[str, object]) -> str | None:
    is_named_relative = predicate is Predicate.ATTRIBUTE and bool(item.get("role")) and not item.get("kind")
    if predicate not in ENTITY_PREDICATES and not is_named_relative:
        return None
    return clean_name(object_text)


def _attr_key(predicate: Predicate, kind: AttrKind | None, raw_key: object, object_text: str) -> str | None:
    if predicate is not Predicate.ATTRIBUTE:
        return None
    if kind is AttrKind.IMPORTANT:
        return slugify(object_text, IMPORTANT_KEY_SLUG_WORDS) or "important"
    if kind in KEYED_KINDS:
        return slugify(str(raw_key or ""), KEY_SLUG_WORDS) or slugify(object_text, KEY_SLUG_WORDS) or None
    if isinstance(raw_key, str):
        return slugify(raw_key) or None
    return None


def _role(raw_role: object) -> str | None:
    if not isinstance(raw_role, str) or not raw_role.strip():
        return None
    return raw_role.strip().lower()[:MAX_ROLE_CHARS]
