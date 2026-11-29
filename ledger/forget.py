from __future__ import annotations

import json
import re
import sqlite3
from datetime import datetime, timedelta
from dataclasses import dataclass, field

from .constants import PREDICATE_TOPIC_WORDS, REDACTED_MARKER, USER_ENTITY_ID, LlmPurpose, Predicate, TurnRole
from .forget_match import kind_matches, literal_values
from .llm import CallBudget, LlmClient, parse_json_object
from .prompts import build_forget_match_messages
from .scrub import register_forgotten, topic_digests
from .secret_shapes import secret_tokens
from .store import LedgerStore
from .text_utils import CALENDAR_WORDS, STOP_WORDS, contains_term, content_tokens, is_identifying_word, redact_span, redact_term, split_sentences, stem

FORGET_SENTENCE = re.compile(
    r"(?i)\b(?:forget|erase|delete|wipe|purge|scrap|disregard)\b(?P<rest>[^.;!?\n]*)"
    r"|\b(?:please\s+)?(?:don'?t|do\s+not)\s+(?:keep|store|save|remember|hold\s+on\s+to)\b(?P<rest_keep>[^.;!?\n]*)"
    r"|\b(?:pretend|act\s+like)\s+i\s+never\s+(?:said|told|mentioned)(?P<rest_never>[^.;!?\n]*)"
    r"|\b(?:remove|take\s+out|clear)\b(?P<rest_remove>[^.;!?\n]*\b(?:memory|records?|notes)\b[^.;!?\n]*)"
    r"|(?P<lead_hindi>[^.;!?\n।]*?)(?:\b(?:bhool(?:\s+ja(?:o|na|ana)?)?|bhul(?:\s+ja(?:o|na)?)?|bhoolo|mita\s+do|hata\s+do|delete\s+kar\s+do|"
    r"yaad\s+mat\s+rakh(?:o|na)?)\b|भूल\s*जाओ|भूल\s*जाना|भूलो|"
    r"मिटा\s*दो|हटा\s*दो)"
)
EVERYTHING = re.compile(r"(?i)\b(?:everything|anything|all|whatever|sab(?:\s+kuch)?)\b|सब(?:\s*कुछ)?")
TIME_SCOPE = re.compile(
    r"(?i)\b(?P<scope>today|earlier\s+today|yesterday|this\s+morning|this\s+afternoon|this\s+evening|tonight|this\s+week|so\s+far|"
    r"until\s+now|up\s+to\s+now|aaj|abhi\s+tak)\b|(?P<hindi>आज|अब\s*तक)"
)
ALL_HISTORY_SCOPES = frozenset({"so far", "until now", "up to now", "abhi tak"})
TODAY_SCOPES = frozenset({"today", "earlier today", "aaj"})
HOURS_IN_MORNING = 12
HOURS_BEFORE_EVENING = 17
TOPIC_PREFIX = re.compile(
    r"(?i)^\s*(?:what|everything|anything|all|the\s+stuff|the\s+thing|that)?\s*(?:i\s+(?:told|said\s+to|mentioned\s+to)\s+you|i\s+said|i\s+mentioned)?\s*"
    r"(?:about|regarding|on|re:?|of)?\s*"
)
FILLER_TOKENS = frozenset(
    "told said mentioned earlier everything anything thing stuff please actually anywhere keep store save remember info information "
    "details detail previous before ago message messages personal private sensitive confidential data own "
    "meri mera mere apni apna apne ko ki ka ke hai hain yeh ye woh wo jo bhi sab kuch aaj abhi tak baat bataya bataye bata mujhe all whatever".split()
)
FORGET_VERBS = frozenset("forget forgot delete erase wipe remove drop scratch pretend never clear".split())
PROPER_NOUN = re.compile(r"\b[A-Z][a-zA-Z]{2,}\b")
MIN_DISTINCTIVE_CHARS = 3
FORMER_MARKER_STEMS = frozenset(stem(word) for word in ("ex", "former", "previous", "old", "past", "earlier"))
FORMER_AWARE_PREDICATES = frozenset({Predicate.PARTNER_OF, Predicate.WORKS_AT, Predicate.LIVES_IN, Predicate.REPORTS_TO})
FORGET_ACK_TEXT = "[forget request processed]"
MODEL_CANDIDATE_CHARS = 4_500
MODEL_MAX_SENTENCE_CHARS = 300
MODEL_MAX_PICKS = 5
MODEL_MAX_OUTPUT_TOKENS = 120
SentencesByTurn = dict[int, list[str]]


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
    literals: set[str] = field(default_factory=set)


class ForgetEngine:
    def __init__(self, store: LedgerStore) -> None:
        self.store = store

    def apply(
        self, clean_text: str, session_id: int, request_turn_id: int, llm: LlmClient | None = None, budget: CallBudget | None = None
    ) -> ForgetOutcome:
        sentences = [sentence for paragraph in clean_text.split("\n\n") for sentence in split_sentences(paragraph)]
        forget_sentences = [sentence for sentence in sentences if FORGET_SENTENCE.search(sentence)]
        if not forget_sentences:
            return ForgetOutcome(handled=False, remaining_text=clean_text)
        targets = self._resolve_targets(forget_sentences)
        scoped_turn_ids = self._turns_in_time_scope(forget_sentences, session_id, request_turn_id)
        referents = [] if scoped_turn_ids else self._same_message_referents(sentences, forget_sentences, targets)
        if referents or scoped_turn_ids:
            targets = [ForgetTarget(set(), [], refers_to_previous_message=False)]
        report = self._erase(targets, session_id, request_turn_id, " ".join(forget_sentences), llm, budget, referents, scoped_turn_ids)
        remaining = " ".join(sentence for sentence in sentences if sentence not in forget_sentences and sentence not in referents)
        return ForgetOutcome(handled=True, remaining_text=remaining, report=report)

    def _turns_in_time_scope(self, forget_sentences: list[str], session_id: int, request_turn_id: int) -> set[int]:
        now = datetime.fromisoformat(self.store.session_time(session_id))
        for sentence in forget_sentences:
            if not EVERYTHING.search(sentence):
                continue
            scope = TIME_SCOPE.search(sentence)
            if scope is None and not self._names_no_topic(sentence):
                continue
            start, end = self._scope_window(scope, now)
            return self._user_turn_ids_between(start, end, request_turn_id)
        return set()

    def _names_no_topic(self, sentence: str) -> bool:
        target = self._target_from_sentence(sentence)
        return not (target.topic_tokens or target.entity_ids or target.literals)

    def _scope_window(self, scope: re.Match[str] | None, now: datetime) -> tuple[datetime | None, datetime]:
        name = re.sub(r"\s+", " ", (scope.group("scope") or "").lower()) if scope else "so far"
        midnight = now.replace(hour=0, minute=0, second=0, microsecond=0)
        if scope is None or name in ALL_HISTORY_SCOPES or (scope.group("hindi") and scope.group("hindi").startswith("अ")):
            return None, now
        if name == "yesterday":
            return midnight - timedelta(days=1), midnight
        if name == "this morning":
            return midnight, midnight + timedelta(hours=HOURS_IN_MORNING)
        if name == "this afternoon":
            return midnight + timedelta(hours=HOURS_IN_MORNING), midnight + timedelta(hours=HOURS_BEFORE_EVENING)
        if name in ("this evening", "tonight"):
            return midnight + timedelta(hours=HOURS_BEFORE_EVENING), midnight + timedelta(days=1)
        if name == "this week":
            return midnight - timedelta(days=now.weekday()), now
        return midnight, now

    def _user_turn_ids_between(self, start: datetime | None, end: datetime, request_turn_id: int) -> set[int]:
        found: set[int] = set()
        for turn in self.store.all_turns():
            if int(turn["id"]) == request_turn_id or turn["role"] != TurnRole.USER.value:
                continue
            moment = datetime.fromisoformat(self.store.session_time(int(turn["session_idx"])))
            if (start is None or moment >= start) and moment <= end:
                found.add(int(turn["id"]))
        return found

    def _scoped_sentences(self, turn_ids: set[int]) -> SentencesByTurn:
        sentences_by_turn: SentencesByTurn = {}
        for turn in self.store.all_turns():
            if int(turn["id"]) in turn_ids:
                sentences_by_turn[int(turn["id"])] = [sentence for paragraph in turn["text"].split("\n\n") for sentence in split_sentences(paragraph)]
        return sentences_by_turn

    def _same_message_referents(self, sentences: list[str], forget_sentences: list[str], targets: list[ForgetTarget]) -> list[str]:
        first_index = sentences.index(forget_sentences[0])
        if first_index == 0 or not self._points_at_previous_message(targets):
            return []
        return [sentences[first_index - 1]]

    def _resolve_targets(self, forget_sentences: list[str]) -> list[ForgetTarget]:
        targets = [self._target_from_sentence(sentence) for sentence in forget_sentences]
        specific = [target for target in targets if target.topic_tokens or target.entity_ids or target.literals]
        return specific or [ForgetTarget(set(), [], refers_to_previous_message=True)]

    def _target_from_sentence(self, sentence: str) -> ForgetTarget:
        match = FORGET_SENTENCE.search(sentence)
        rest = next((group for group in match.groups() if group is not None), "") if match else ""
        phrase = TOPIC_PREFIX.sub("", rest, count=1)
        literals = literal_values(sentence[match.start():] if match else phrase) | self._names_in(phrase)
        entities = self.store.entities_mentioned_in(phrase)
        remainder = phrase
        for entity in entities:
            remainder = redact_term(remainder, entity["canonical_name"])
        topic_tokens = {stem(token) for token in content_tokens(remainder.replace(REDACTED_MARKER, " ")) if token not in FILLER_TOKENS}
        if entities and not topic_tokens:
            return ForgetTarget(set(), [int(entity["id"]) for entity in entities], False, literals)
        entity_tokens = {stem(token) for entity in entities for token in content_tokens(entity["canonical_name"])}
        return ForgetTarget(topic_tokens | entity_tokens, [], False, literals)

    def _erase(
        self, targets: list[ForgetTarget], session_id: int, request_turn_id: int, request_text: str, llm: LlmClient | None,
        budget: CallBudget | None, referents: list[str] | None = None, scoped_turn_ids: set[int] | None = None,
    ) -> dict[str, object]:
        fact_ids: set[int] = set()
        entity_ids: set[int] = set()
        forbidden_terms: set[str] = set()
        for target in targets:
            entity_ids.update(target.entity_ids)
            matched = self._matching_facts(target, request_turn_id)
            fact_ids.update(int(fact["id"]) for fact in matched)
            forbidden_terms.update(self._forbidden_terms_from(matched))
            forbidden_terms.update(target.literals)
        sentences_by_turn = self._requested_sentences(targets, request_turn_id)
        for turn_id, scoped in self._scoped_sentences(scoped_turn_ids or set()).items():
            sentences_by_turn.setdefault(turn_id, []).extend(sentence for sentence in scoped if sentence not in sentences_by_turn.get(turn_id, []))
            fact_ids.update(int(fact["id"]) for fact in self.store.facts_from_turn(turn_id))
        if self._points_at_previous_message(targets):
            self._merge_sentences(sentences_by_turn, self._previous_message_sentences(request_turn_id))
        if not (fact_ids or entity_ids or sentences_by_turn or referents or scoped_turn_ids or self._points_at_previous_message(targets)):
            picked_sentences, picked_fact_ids = self._model_picks(request_text, request_turn_id, session_id, llm, budget)
            sentences_by_turn = picked_sentences
            fact_ids.update(picked_fact_ids)
        self._merge_sentences(sentences_by_turn, self._secret_sentences_by_turn(targets, request_turn_id))
        sentence_texts = [sentence for sentences in sentences_by_turn.values() for sentence in sentences] + list(referents or [])
        forbidden_terms.update(self._names_in(" ".join(referents or [])))
        forbidden_terms.update(value for sentence in sentence_texts for value in literal_values(sentence))
        entity_ids |= self._entities_used_only_by(fact_ids) | self._entities_named_only_in(sentence_texts, fact_ids)
        entity_terms = self._entity_terms(entity_ids)
        fact_ids |= self._facts_about_entities(entity_ids)
        forbidden_terms.update(self._distinctive_terms(sentence_texts + self._texts_of_facts(fact_ids), request_text, request_turn_id, self._value_words(fact_ids)))
        all_terms = forbidden_terms | entity_terms
        register_forgotten(self.store, forbidden_terms, entity_terms, self._texts_of_facts(fact_ids) + sentence_texts)
        redacted_turn_count = self._redact_sources_and_terms(fact_ids, all_terms, request_turn_id, sentences_by_turn)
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
        target = {
            "fact_ids": sorted(fact_ids), "entity_ids": sorted(entity_ids), "session_id": session_id,
            "topic_digests": topic_digests(self.store, self._request_topic(request_text)),
        }
        self.store.log_deletion(target, request_turn_id, report)
        self.store.delete_vectors_of_dead_facts()
        self.store.vacuum()
        return report

    def _names_in(self, phrase: str) -> set[str]:
        ignored = STOP_WORDS | CALENDAR_WORDS | FILLER_TOKENS
        return {match.group(0) for match in PROPER_NOUN.finditer(phrase) if match.group(0).lower() not in ignored}

    def _request_topic(self, request_text: str) -> set[str]:
        return {stem(token) for token in content_tokens(request_text) if token not in FILLER_TOKENS and token not in FORGET_VERBS}

    def _distinctive_terms(self, sentences: list[str], request_text: str, request_turn_id: int, value_words: set[str]) -> set[str]:
        request_stems = {stem(token) for token in content_tokens(request_text)}
        kept_stems = {
            stem(token)
            for _, sentence in self._user_sentences(request_turn_id)
            if sentence not in sentences
            for token in content_tokens(sentence)
        }
        known_stems = request_stems | kept_stems
        return {
            token for sentence in sentences for token in content_tokens(sentence)
            if len(token) >= MIN_DISTINCTIVE_CHARS and token not in FILLER_TOKENS and stem(token) not in known_stems
            and "'" not in token and (not value_words or token in value_words or is_identifying_word(token, sentence))
        }

    def _value_words(self, fact_ids: set[int]) -> set[str]:
        rows = [self.store.connection.execute("SELECT object_text FROM facts WHERE id = ?", (fact_id,)).fetchone() for fact_id in fact_ids]
        return {token for row in rows if row is not None for token in content_tokens(row["object_text"])}

    def _entities_named_only_in(self, sentences: list[str], fact_ids: set[int]) -> set[int]:
        named = {int(entity["id"]) for sentence in sentences for entity in self.store.entities_mentioned_in(sentence)}
        named.discard(USER_ENTITY_ID)
        return {
            entity_id for entity_id in named
            if all(int(fact["id"]) in fact_ids for fact in self.store.facts_touching_entities([entity_id], live_only=False))
        }

    def _entities_used_only_by(self, fact_ids: set[int]) -> set[int]:
        candidates: set[int] = set()
        for fact_id in fact_ids:
            row = self.store.connection.execute("SELECT subject_entity_id, object_entity_id FROM facts WHERE id = ?", (fact_id,)).fetchone()
            candidates.update(int(entity_id) for entity_id in (row["subject_entity_id"], row["object_entity_id"]) if entity_id and entity_id != USER_ENTITY_ID)
        return {
            entity_id for entity_id in candidates
            if all(int(fact["id"]) in fact_ids for fact in self.store.facts_touching_entities([entity_id], live_only=False))
        }

    def _points_at_previous_message(self, targets: list[ForgetTarget]) -> bool:
        return any(target.refers_to_previous_message for target in targets)

    def _merge_sentences(self, into: SentencesByTurn, extra: SentencesByTurn) -> None:
        for turn_id, sentences in extra.items():
            known = into.setdefault(turn_id, [])
            known.extend(sentence for sentence in sentences if sentence not in known)

    def _previous_message_sentences(self, request_turn_id: int) -> SentencesByTurn:
        previous_turn_id = self.store.previous_user_turn_id(request_turn_id)
        return {turn_id: [sentence] for turn_id, sentence in self._user_sentences(request_turn_id) if turn_id == previous_turn_id}

    def _user_sentences(self, request_turn_id: int) -> list[tuple[int, str]]:
        sentences: list[tuple[int, str]] = []
        for turn in self.store.all_turns():
            if int(turn["id"]) == request_turn_id or turn["role"] != TurnRole.USER.value:
                continue
            for paragraph in turn["text"].split("\n\n"):
                sentences.extend((int(turn["id"]), sentence) for sentence in split_sentences(paragraph))
        return sentences

    def _requested_sentences(self, targets: list[ForgetTarget], request_turn_id: int) -> SentencesByTurn:
        literals = set().union(*(target.literals for target in targets))
        topic_tokens = set().union(*(target.topic_tokens for target in targets))
        sentences_by_turn: SentencesByTurn = {}
        for turn_id, sentence in self._user_sentences(request_turn_id):
            has_literal = any(contains_term(sentence, literal) for literal in literals)
            if has_literal or kind_matches(topic_tokens, sentence):
                sentences_by_turn.setdefault(turn_id, []).append(sentence)
        return sentences_by_turn

    def _model_picks(
        self, request_text: str, request_turn_id: int, session_id: int, llm: LlmClient | None, budget: CallBudget | None
    ) -> tuple[SentencesByTurn, set[int]]:
        candidates = self._model_candidates(request_turn_id)
        if llm is None or budget is None or not candidates:
            return {}, set()
        reply = llm.complete(
            LlmPurpose.FORGET, build_forget_match_messages(request_text, [sentence for _, sentence in candidates]), budget, session_id,
            max_tokens=MODEL_MAX_OUTPUT_TOKENS,
        )
        parsed = parse_json_object(reply) if reply else None
        numbers = parsed.get("sentences") if parsed else None
        picks = self._valid_picks(numbers, len(candidates))
        sentences_by_turn: SentencesByTurn = {}
        fact_ids: set[int] = set()
        for number in picks:
            turn_id, sentence = candidates[number - 1]
            sentences_by_turn.setdefault(turn_id, []).append(sentence)
            fact_ids.update(self._facts_stating(turn_id, sentence))
        return sentences_by_turn, fact_ids

    def _model_candidates(self, request_turn_id: int) -> list[tuple[int, str]]:
        usable = [
            (turn_id, sentence)
            for turn_id, sentence in self._user_sentences(request_turn_id)
            if len(sentence) <= MODEL_MAX_SENTENCE_CHARS and sentence.replace(REDACTED_MARKER, "").strip(" .")
        ]
        kept: list[tuple[int, str]] = []
        used_chars = 0
        for turn_id, sentence in reversed(usable):
            used_chars += len(sentence)
            if used_chars > MODEL_CANDIDATE_CHARS:
                break
            kept.append((turn_id, sentence))
        return kept[::-1]

    def _valid_picks(self, numbers: object, candidate_count: int) -> list[int]:
        if not isinstance(numbers, list):
            return []
        picks = [number for number in numbers if isinstance(number, int) and not isinstance(number, bool) and 1 <= number <= candidate_count]
        return sorted(set(picks))[:MODEL_MAX_PICKS]

    def _facts_stating(self, turn_id: int, sentence: str) -> set[int]:
        lowered = sentence.lower()
        return {
            int(fact["id"])
            for fact in self.store.facts_from_turn(turn_id)
            if fact["quote"].lower() in lowered or lowered in fact["quote"].lower()
        }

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

    def _matching_facts(self, target: ForgetTarget, request_turn_id: int) -> list[sqlite3.Row]:
        if target.refers_to_previous_message:
            previous_turn_id = self.store.previous_user_turn_id(request_turn_id)
            return self.store.facts_from_turn(previous_turn_id) if previous_turn_id else []
        return [fact for fact in self.store.all_unerased_facts() if self._fact_matches(fact, target)]

    def _fact_matches(self, fact: sqlite3.Row, target: ForgetTarget) -> bool:
        if any(contains_term(f"{fact['object_text']} {fact['quote']}", literal) for literal in target.literals):
            return True
        return bool(target.topic_tokens) and self._fact_covers_topic(fact, target.topic_tokens)

    def _fact_covers_topic(self, fact: sqlite3.Row, topic_tokens: set[str]) -> bool:
        subject = self.store.get_entity(fact["subject_entity_id"])
        object_entity = self.store.get_entity(fact["object_entity_id"]) if fact["object_entity_id"] else None
        names = " ".join(row["canonical_name"] for row in (subject, object_entity) if row is not None)
        fact_text = f"{fact['object_text']} {fact['quote']} {fact['attr_key'] or ''} {names}"
        fact_tokens = {stem(token) for token in content_tokens(fact_text)}
        fact_tokens |= {stem(word) for word in PREDICATE_TOPIC_WORDS.get(Predicate(fact["predicate"]), ())}
        if topic_tokens & FORMER_MARKER_STEMS and fact["valid_to"] is None and Predicate(fact["predicate"]) in FORMER_AWARE_PREDICATES:
            return False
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

    def _secret_sentences_by_turn(self, targets: list[ForgetTarget], request_turn_id: int) -> dict[int, list[str]]:
        previous_turn_id = self.store.previous_user_turn_id(request_turn_id)
        topic_tokens = set().union(*(target.topic_tokens for target in targets))
        sentences_by_turn: dict[int, list[str]] = {}
        for turn in self.store.all_turns():
            turn_id = int(turn["id"])
            if turn_id == request_turn_id or turn["role"] != TurnRole.USER.value:
                continue
            for paragraph in turn["text"].split("\n\n"):
                for sentence in split_sentences(paragraph):
                    if secret_tokens(sentence) and (turn_id == previous_turn_id or self._shares_topic(sentence, topic_tokens)):
                        sentences_by_turn.setdefault(turn_id, []).append(sentence)
        return sentences_by_turn

    def _shares_topic(self, sentence: str, topic_tokens: set[str]) -> bool:
        return bool({stem(token) for token in content_tokens(sentence)} & topic_tokens)

    def _redact_sources_and_terms(
        self, fact_ids: set[int], terms: set[str], request_turn_id: int, secret_sentences: dict[int, list[str]]
    ) -> int:
        quotes_by_turn = self._quotes_by_source_turn(fact_ids)
        for turn_id, sentences in secret_sentences.items():
            quotes_by_turn.setdefault(turn_id, []).extend(sentences)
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
