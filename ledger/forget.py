from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass, field

from .constants import REDACTED_MARKER
from .scrub import register_forgotten
from .store import LedgerStore
from .text_utils import CALENDAR_WORDS, STOP_WORDS, content_tokens, redact_span, redact_term, split_sentences, stem

FORGET_SENTENCE = re.compile(
    r"(?i)\b(?:forget|erase|delete|wipe|purge|scrap|disregard)\b(?P<rest>[^.;!?\n]*)"
    r"|\b(?:please\s+)?(?:don'?t|do\s+not)\s+(?:keep|store|save|remember|hold\s+on\s+to)\b(?P<rest_keep>[^.;!?\n]*)"
    r"|\b(?:pretend|act\s+like)\s+i\s+never\s+(?:said|told|mentioned)(?P<rest_never>[^.;!?\n]*)"
)
TOPIC_PREFIX = re.compile(
    r"(?i)^\s*(?:what|everything|anything|all|the\s+stuff|the\s+thing|that)?\s*(?:i\s+(?:told|said\s+to|mentioned\s+to)\s+you|i\s+said|i\s+mentioned)?\s*"
    r"(?:about|regarding|on|re:?|of)?\s*"
)
FILLER_TOKENS = frozenset(
    "told said mentioned earlier everything anything thing stuff please actually anywhere keep store save remember info information "
    "details detail previous before ago message messages".split()
)
PROPER_NOUN = re.compile(r"\b[A-Z][a-zA-Z]{2,}\b")
FORGET_ACK_TEXT = "[forget request processed]"


@dataclass
class ForgetOutcome:
    handled: bool = False
    remaining_text: str = ""
    report: dict[str, object] = field(default_factory=dict)


@dataclass
class ForgetTarget:
    topic_tokens: set[str]
    entity_ids: list[int]
    refers_to_previous_message: bool


class ForgetEngine:
    def __init__(self, store: LedgerStore) -> None:
        self.store = store

    def apply(self, clean_text: str, session_id: int, request_turn_id: int) -> ForgetOutcome:
        sentences = [sentence for paragraph in clean_text.split("\n\n") for sentence in split_sentences(paragraph)]
        forget_sentences = [sentence for sentence in sentences if FORGET_SENTENCE.search(sentence)]
        if not forget_sentences:
            return ForgetOutcome(handled=False, remaining_text=clean_text)
        targets = self._resolve_targets(forget_sentences)
        report = self._erase(targets, session_id, request_turn_id)
        remaining = " ".join(sentence for sentence in sentences if sentence not in forget_sentences)
        return ForgetOutcome(handled=True, remaining_text=remaining, report=report)

    def _resolve_targets(self, forget_sentences: list[str]) -> list[ForgetTarget]:
        targets = [self._target_from_sentence(sentence) for sentence in forget_sentences]
        specific = [target for target in targets if target.topic_tokens or target.entity_ids]
        return specific or [ForgetTarget(set(), [], refers_to_previous_message=True)]

    def _target_from_sentence(self, sentence: str) -> ForgetTarget:
        match = FORGET_SENTENCE.search(sentence)
        rest = next((group for group in match.groups() if group is not None), "") if match else ""
        phrase = TOPIC_PREFIX.sub("", rest, count=1)
        entities = self.store.entities_mentioned_in(phrase)
        remainder = phrase
        for entity in entities:
            remainder = redact_term(remainder, entity["canonical_name"])
        topic_tokens = {stem(token) for token in content_tokens(remainder.replace(REDACTED_MARKER, " ")) if token not in FILLER_TOKENS}
        if entities and not topic_tokens:
            return ForgetTarget(set(), [int(entity["id"]) for entity in entities], False)
        entity_tokens = {stem(token) for entity in entities for token in content_tokens(entity["canonical_name"])}
        return ForgetTarget(topic_tokens | entity_tokens, [], False)

    def _erase(self, targets: list[ForgetTarget], session_id: int, request_turn_id: int) -> dict[str, object]:
        fact_ids: set[int] = set()
        entity_ids: set[int] = set()
        forbidden_terms: set[str] = set()
        for target in targets:
            entity_ids.update(target.entity_ids)
            matched = self._matching_facts(target, session_id)
            fact_ids.update(int(fact["id"]) for fact in matched)
            forbidden_terms.update(self._forbidden_terms_from(matched))
        entity_terms = self._entity_terms(entity_ids)
        fact_ids |= self._facts_about_entities(entity_ids)
        all_terms = forbidden_terms | entity_terms
        register_forgotten(self.store, forbidden_terms, entity_terms, self._texts_of_facts(fact_ids))
        redacted_turn_count = self._redact_sources_and_terms(fact_ids, all_terms, request_turn_id)
        redacted_fact_count = self._redact_remaining_facts(all_terms, fact_ids)
        for fact_id in fact_ids:
            self.store.tombstone_fact(fact_id)
        for entity_id in entity_ids:
            self.store.tombstone_entity(entity_id)
        self.store.update_turn_text(request_turn_id, FORGET_ACK_TEXT)
        report = {
            "facts_erased": len(fact_ids),
            "entities_erased": len(entity_ids),
            "turns_redacted": redacted_turn_count,
            "facts_redacted": redacted_fact_count,
            "terms_scrubbed": len(all_terms),
        }
        target = {"fact_ids": sorted(fact_ids), "entity_ids": sorted(entity_ids), "session_id": session_id}
        self.store.log_deletion(target, request_turn_id, report)
        self.store.vacuum()
        return report

    def _texts_of_facts(self, fact_ids: set[int]) -> list[str]:
        texts: list[str] = []
        for fact_id in fact_ids:
            row = self.store.connection.execute("SELECT object_text, quote FROM facts WHERE id = ?", (fact_id,)).fetchone()
            texts.extend([row["object_text"], row["quote"]])
        return texts

    def _entity_terms(self, entity_ids: set[int]) -> set[str]:
        terms: set[str] = set()
        for entity_id in entity_ids:
            entity = self.store.get_entity(entity_id)
            terms.add(entity["canonical_name"])
            terms.update(json.loads(entity["aliases_json"]))
        return terms

    def _matching_facts(self, target: ForgetTarget, session_id: int) -> list[sqlite3.Row]:
        if target.refers_to_previous_message:
            previous_session_id = self._previous_session_with_facts(session_id)
            return self.store.facts_from_session(previous_session_id) if previous_session_id else []
        if not target.topic_tokens:
            return []
        return [fact for fact in self.store.all_unerased_facts() if self._fact_covers_topic(fact, target.topic_tokens)]

    def _previous_session_with_facts(self, session_id: int) -> int | None:
        for candidate_id in range(session_id - 1, 0, -1):
            if self.store.facts_from_session(candidate_id):
                return candidate_id
        return None

    def _fact_covers_topic(self, fact: sqlite3.Row, topic_tokens: set[str]) -> bool:
        subject = self.store.get_entity(fact["subject_entity_id"])
        object_entity = self.store.get_entity(fact["object_entity_id"]) if fact["object_entity_id"] else None
        names = " ".join(row["canonical_name"] for row in (subject, object_entity) if row is not None)
        fact_text = f"{fact['object_text']} {fact['quote']} {fact['attr_key'] or ''} {names}"
        fact_tokens = {stem(token) for token in content_tokens(fact_text)}
        return topic_tokens.issubset(fact_tokens)

    def _forbidden_terms_from(self, facts: list[sqlite3.Row]) -> set[str]:
        known_names = {
            word.lower() for entity in self.store.all_entities() for word in entity["canonical_name"].replace(".", " ").split()
        }
        terms: set[str] = set()
        for fact in facts:
            for text in (fact["object_text"], fact["quote"]):
                for match in PROPER_NOUN.finditer(text):
                    word = match.group(0)
                    is_common = word.lower() in STOP_WORDS or word.lower() in CALENDAR_WORDS
                    if match.start() > 0 and not is_common and word.lower() not in known_names:
                        terms.add(word)
        return terms

    def _facts_about_entities(self, entity_ids: set[int]) -> set[int]:
        if not entity_ids:
            return set()
        about_entities = self.store.facts_touching_entities(entity_ids, live_only=False)
        return {int(fact["id"]) for fact in about_entities}

    def _redact_sources_and_terms(self, fact_ids: set[int], terms: set[str], request_turn_id: int) -> int:
        quotes_by_turn = self._quotes_by_source_turn(fact_ids)
        redacted_turn_count = 0
        for turn in self.store.all_turns():
            if int(turn["id"]) == request_turn_id:
                continue
            updated = turn["text"]
            for quote in quotes_by_turn.get(int(turn["id"]), []):
                updated = redact_span(updated, quote)
                for sentence in split_sentences(quote):
                    updated = redact_span(updated, sentence)
            for term in terms:
                updated = redact_term(updated, term)
            if updated != turn["text"]:
                self.store.update_turn_text(int(turn["id"]), updated)
                redacted_turn_count += 1
        return redacted_turn_count

    def _quotes_by_source_turn(self, fact_ids: set[int]) -> dict[int, list[str]]:
        quotes_by_turn: dict[int, list[str]] = {}
        for fact_id in fact_ids:
            fact = self.store.connection.execute("SELECT source_turn_id, quote FROM facts WHERE id = ?", (fact_id,)).fetchone()
            quotes_by_turn.setdefault(int(fact["source_turn_id"]), []).append(fact["quote"])
        return quotes_by_turn

    def _redact_remaining_facts(self, terms: set[str], erased_fact_ids: set[int]) -> int:
        redacted_count = 0
        for fact in self.store.all_unerased_facts():
            if int(fact["id"]) in erased_fact_ids:
                continue
            object_text, quote = fact["object_text"], fact["quote"]
            for term in terms:
                object_text, quote = redact_term(object_text, term), redact_term(quote, term)
            if (object_text, quote) != (fact["object_text"], fact["quote"]):
                self.store.redact_fact_text(int(fact["id"]), object_text, quote)
                redacted_count += 1
        return redacted_count
