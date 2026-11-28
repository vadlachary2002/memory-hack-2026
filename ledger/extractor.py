from __future__ import annotations

import re
from dataclasses import dataclass

from .constants import (
    DOMAIN_KEYWORDS,
    MAX_QUOTE_CHARS,
    PREDICATE_DEFAULT_DOMAINS,
    PREDICATE_DEFAULT_TIER,
    AttrKind,
    Domain,
    Predicate,
    Tier,
)
from .patterns import (
    ATTRIBUTE_FALLBACK_PATTERNS,
    DEADLINE_PATTERN,
    IMPORTANCE_MARKER,
    PREDICATE_PATTERN_GROUPS,
    TEMPORAL_PATTERN,
    PatternSpec,
)
from .taint import PASTED_MARKER
from .text_utils import clean_object, content_tokens, slugify, split_paragraphs, split_sentences

LEADING_FILLERS = frozenset(
    "also btw and but so oh yeah actually ugh okay ok haha hey well anyway then yes no maybe still just now plus honestly".split()
)
NOT_A_NAME = frozenset(
    "i we it he she they this that there here the a an my our your his her their today tomorrow tonight morning evening monday"
    " tuesday wednesday thursday friday saturday sunday january february march april may june july august september october"
    " november december mom dad".split()
)
CONTINUATION_START = re.compile(r"(?i)^(?:it|that|this|they|he|she|deadline|target|due|the\s+\w+)\b")
STARTS_WITH_NUMBER_OR_DATE = re.compile(r"\d")
KEY_VALUE_CUT = re.compile(r",\s+(?=(?:i|we|it|so|but|and|kind|not)\b)", re.IGNORECASE)
TITLE_WORDS = re.compile(r"\b[A-Z][a-zA-Z0-9]+(?:\s[A-Z][a-zA-Z0-9]+)*")
LEADING_NON_FACT_STARTS = ("what", "when", "where", "who", "why", "how", "can you", "could you", "do you", "did you", "is it")


@dataclass
class CandidateFact:
    predicate: Predicate
    object_text: str
    quote: str
    domains: list[Domain]
    tier: Tier
    subject_name: str | None = None
    attr_key: str | None = None
    attr_kind: AttrKind | None = None
    object_entity_name: str | None = None
    object_is_pet: bool = False
    role: str | None = None
    ends_fact: bool = False
    subject_alias: str | None = None
    closes_attr_key: str | None = None


IMPORTANT_KEY_SLUG_WORDS = 4
OPINION_PREDICATES = frozenset({Predicate.DISLIKES, Predicate.PREFERENCE})
REASON_CONTINUATION = re.compile(r"(?i)\b(?:it|them|that|this|too|because|since|gave)\b")


def extract_candidates(clean_text: str) -> list[CandidateFact]:
    candidates: list[CandidateFact] = []
    for paragraph in split_paragraphs(clean_text):
        previous_sentence = ""
        for sentence in split_sentences(paragraph):
            candidates.extend(_candidates_for_sentence(sentence, previous_sentence, candidates))
            previous_sentence = sentence
    return [candidate for candidate in candidates if _is_grounded(candidate)]


def _candidates_for_sentence(sentence: str, previous_sentence: str, earlier: list[CandidateFact]) -> list[CandidateFact]:
    if is_question(sentence) or PASTED_MARKER == sentence.strip():
        return []
    if IMPORTANCE_MARKER.search(sentence):
        return [_importance_candidate(sentence, previous_sentence)]
    specific = [candidate for group in PREDICATE_PATTERN_GROUPS for candidate in _matches(group, sentence, sentence, first_only=True)]
    fallback = [candidate for candidate in _matches(ATTRIBUTE_FALLBACK_PATTERNS, sentence, sentence, first_only=False)]
    found = specific + _drop_overlapping(_drop_redundant_messages(fallback), specific)
    found = [candidate for candidate in found if not _is_thin_todo(candidate)]
    if found:
        return _link_deadline_to_project(found, sentence, earlier)
    if _append_reason_to_opinion(sentence, previous_sentence, earlier):
        return []
    return _temporal_or_continuation(sentence, earlier)


def _matches(specs: tuple[PatternSpec, ...], sentence: str, quote: str, first_only: bool) -> list[CandidateFact]:
    matched: list[CandidateFact] = []
    seen_signatures: set[tuple[str, str]] = set()
    for pattern_spec in specs:
        match = pattern_spec.regex.search(sentence)
        if match is None:
            continue
        candidate = _build_candidate(pattern_spec, match, quote)
        if candidate is None:
            continue
        signature = (candidate.predicate.value, candidate.object_text.lower())
        if signature in seen_signatures:
            continue
        seen_signatures.add(signature)
        matched.append(candidate)
        if first_only:
            break
    return matched


def _drop_redundant_messages(fallback: list[CandidateFact]) -> list[CandidateFact]:
    has_schedule_fact = any(candidate.attr_kind in (AttrKind.APPOINTMENT, AttrKind.CANCELLATION) for candidate in fallback)
    return [candidate for candidate in fallback if not (has_schedule_fact and candidate.attr_kind is AttrKind.MESSAGE)]


def _is_thin_todo(candidate: CandidateFact) -> bool:
    return candidate.attr_kind is AttrKind.TODO and len(content_tokens(candidate.object_text)) < 2


def _drop_overlapping(fallback: list[CandidateFact], specific: list[CandidateFact]) -> list[CandidateFact]:
    if not specific:
        return fallback
    specific_attribute_kinds = {candidate.attr_kind for candidate in specific}
    return [candidate for candidate in fallback if candidate.attr_kind not in specific_attribute_kinds]


def _build_candidate(pattern_spec: PatternSpec, match: re.Match[str], quote: str) -> CandidateFact | None:
    groups = match.groupdict()
    object_text = clean_object(groups.get("obj") or "")
    if pattern_spec.attr_kind is None and pattern_spec.predicate is Predicate.ATTRIBUTE and groups.get("key"):
        object_text = _trim_key_value_object(object_text)
    object_entity_name = clean_name(object_text) if pattern_spec.object_is_entity else None
    if pattern_spec.object_is_entity and pattern_spec.object_is_pet and not object_entity_name:
        object_entity_name = None
    if not object_text and not (pattern_spec.object_is_pet and groups.get("role")):
        return None
    if PASTED_MARKER in object_text:
        return None
    if pattern_spec.object_is_entity and not pattern_spec.object_is_pet and not object_entity_name:
        return None
    subject_name = clean_name(groups.get(pattern_spec.subject_group or "", "") or "") if pattern_spec.subject_group else None
    if pattern_spec.subject_group and not subject_name:
        return None
    if pattern_spec.object_is_pet:
        object_text = object_entity_name or groups.get("role") or object_text
    role = groups.get("role") or pattern_spec.role
    attr_kind = pattern_spec.attr_kind
    candidate = CandidateFact(
        predicate=pattern_spec.predicate,
        object_text=object_text,
        quote=_trim_quote(quote),
        domains=domains_for(pattern_spec, object_text, quote),
        tier=pattern_spec.tier or PREDICATE_DEFAULT_TIER.get(pattern_spec.predicate, Tier.DURABLE),
        subject_name=subject_name,
        attr_key=_attr_key_for(pattern_spec, groups, object_text),
        attr_kind=attr_kind,
        object_entity_name=object_entity_name,
        object_is_pet=pattern_spec.object_is_pet,
        role=role.lower() if role else None,
        ends_fact=pattern_spec.ends_fact,
    )
    return candidate


def _trim_key_value_object(object_text: str) -> str:
    parts = KEY_VALUE_CUT.split(object_text, maxsplit=1)
    return clean_object(parts[0]) if parts and parts[0].strip() else object_text


def clean_name(raw_name: str) -> str | None:
    words = clean_object(raw_name).split()
    while words and words[0].lower() in LEADING_FILLERS:
        words = words[1:]
    if not words or words[0].lower() in NOT_A_NAME:
        return None
    name = " ".join(words)
    return name if name[:1].isupper() else None


def _attr_key_for(pattern_spec: PatternSpec, groups: dict[str, str | None], object_text: str) -> str | None:
    if pattern_spec.predicate is not Predicate.ATTRIBUTE:
        return None
    if pattern_spec.fixed_attr_key:
        return pattern_spec.fixed_attr_key
    if groups.get("key"):
        return slugify(groups["key"] or "") or None
    if groups.get("role"):
        return slugify(groups["role"] or "") or None
    if pattern_spec.attr_kind in (AttrKind.APPOINTMENT, AttrKind.ROUTINE, AttrKind.TODO, AttrKind.DEADLINE):
        return slugify(object_text, 2) or None
    return None


def domains_for(pattern_spec: PatternSpec, object_text: str, quote: str) -> list[Domain]:
    defaults = list(pattern_spec.domains or PREDICATE_DEFAULT_DOMAINS.get(pattern_spec.predicate, ()))
    return domains_from_defaults(defaults, object_text, quote)


def domains_from_defaults(defaults: list[Domain], object_text: str, quote: str) -> list[Domain]:
    tokens = content_tokens(f"{object_text} {quote}") | set(re.findall(r"[a-z]+", f"{object_text} {quote}".lower()))
    keyword_hits = [domain for domain, words in DOMAIN_KEYWORDS.items() if tokens.intersection(words)]
    combined = defaults + [domain for domain in keyword_hits if domain not in defaults]
    specific_domains = [domain for domain in combined if domain is not Domain.GENERAL]
    return specific_domains[:3] or [Domain.GENERAL]


def _trim_quote(quote: str) -> str:
    return quote if len(quote) <= MAX_QUOTE_CHARS else quote[:MAX_QUOTE_CHARS].rsplit(" ", 1)[0]


def is_question(sentence: str) -> bool:
    stripped = sentence.strip().lower()
    return stripped.endswith("?") or stripped.startswith(LEADING_NON_FACT_STARTS)


def _importance_candidate(sentence: str, previous_sentence: str) -> CandidateFact:
    subject_sentence = previous_sentence or sentence
    quote = _trim_quote(f"{previous_sentence} {sentence}".strip())
    return CandidateFact(
        predicate=Predicate.ATTRIBUTE,
        object_text=clean_object(subject_sentence),
        quote=quote,
        domains=domains_for(TEMPORAL_PATTERN, subject_sentence, quote),
        tier=Tier.DURABLE,
        attr_key=slugify(clean_object(subject_sentence), IMPORTANT_KEY_SLUG_WORDS) or "important",
        attr_kind=AttrKind.IMPORTANT,
    )


def _link_deadline_to_project(found: list[CandidateFact], sentence: str, earlier: list[CandidateFact]) -> list[CandidateFact]:
    project = next((candidate for candidate in reversed(earlier) if candidate.predicate is Predicate.STARTED_PROJECT), None)
    linked: list[CandidateFact] = []
    for candidate in found:
        if candidate.attr_kind is AttrKind.DEADLINE and project and earlier and earlier[-1] is project:
            quote = _trim_quote(f"{project.quote} {sentence}")
            candidate = _replace(candidate, object_text=quote, quote=quote, domains=_merge_domains(candidate.domains, project.domains))
        linked.append(candidate)
    return linked


def _append_reason_to_opinion(sentence: str, previous_sentence: str, earlier: list[CandidateFact]) -> bool:
    if not earlier or earlier[-1].predicate not in OPINION_PREDICATES or earlier[-1].quote != previous_sentence:
        return False
    if not REASON_CONTINUATION.search(sentence):
        return False
    earlier[-1].quote = _trim_quote(f"{earlier[-1].quote} {sentence}")
    return True


def _temporal_or_continuation(sentence: str, earlier: list[CandidateFact]) -> list[CandidateFact]:
    match = TEMPORAL_PATTERN.regex.search(sentence)
    if match is None:
        return []
    if earlier and earlier[-1].attr_kind in (AttrKind.APPOINTMENT, AttrKind.DEADLINE, AttrKind.TODO) and earlier[-1].predicate is Predicate.ATTRIBUTE:
        previous = earlier[-1]
        merged_quote = _trim_quote(f"{previous.quote} {sentence}")
        previous.quote = merged_quote
        previous.object_text = merged_quote
        previous.domains = _merge_domains(previous.domains, domains_for(TEMPORAL_PATTERN, sentence, sentence))
        return []
    candidate = _build_candidate(TEMPORAL_PATTERN, match, sentence)
    return [candidate] if candidate else []


def _merge_domains(first: list[Domain], second: list[Domain]) -> list[Domain]:
    return (first + [domain for domain in second if domain not in first])[:3]


def _replace(candidate: CandidateFact, **changes: object) -> CandidateFact:
    values = {**candidate.__dict__, **changes}
    return CandidateFact(**values)  # type: ignore[arg-type]


def _is_grounded(candidate: CandidateFact) -> bool:
    if not candidate.object_text.strip():
        return False
    if candidate.object_is_pet and candidate.object_text.lower() in {"dog", "cat", "puppy", "kitten", "pet"}:
        return candidate.object_text.lower() in candidate.quote.lower()
    return candidate.object_text.lower() in candidate.quote.lower()
