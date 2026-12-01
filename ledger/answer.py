from __future__ import annotations

import re

from .constants import (
    ANSWER_INPUT_TOKEN_BUDGET,
    ANSWER_PROMPT_TOKEN_RESERVE,
    REDACTED_MARKER,
    Domain,
    LlmPurpose,
    QueryIntent,
)
from .llm import CallBudget, LlmClient
from .prompts import build_answer_messages, build_classify_messages
from .names import expand_short_names
from .query import QueryPlan, parse_question
from .scrub import scrub_text, topic_digests
from .views import VIEW_TOKEN_BUDGET, context_views
from .recall import RecalledFact, Recaller, RecallResult
from .store import LedgerStore
from .persist import topic_tokens
from .text_utils import content_tokens, is_identifying_word, split_sentences, stem

ANSWER_MAX_CALLS = 2
ANSWER_MAX_TOKENS = 220
CLASSIFY_MAX_TOKENS = 120
UNKNOWN_ANSWER = "I don't know."
NOTHING_STORED_ANSWER = "I don't have that."
FORGOTTEN_ANSWER = "You asked me to forget that, so I no longer have it."
MIN_IDENTIFYING_CHARS = 3
UNKNOWN_PREFIXES = ("i don't know", "i do not know", "i don't have that", "i do not have that")
USED_MARKER = re.compile(r"(?i)[(\[]?\s*\bUSED\s*:\s*(?:none\b|#?\d+(?:\s*,\s*#?\d+)*)\s*[)\]]?")
FACT_ID = re.compile(r"\d+")
WHITESPACE_RUN = re.compile(r"\s+")
MAX_ANSWER_SENTENCES = 3
ANSWER_MODEL_RETRIES = 1
FALLBACK_MIN_SCORE = 6.0
FALLBACK_MAX_FACTS = 3
FALLBACK_EVIDENCE_FACTS = 5
EVIDENCE_TEXT_CHARS = 280
DATE_PREFIX_LENGTH = 10


class Answerer:
    def __init__(self, store: LedgerStore, llm: LlmClient) -> None:
        self.store = store
        self.llm = llm
        self.recaller = Recaller(store)

    def answer(self, question: str) -> dict[str, object]:
        budget = CallBudget(ANSWER_MAX_CALLS, ANSWER_INPUT_TOKEN_BUDGET)
        session_id = self.store.latest_session_id()
        trace: list[dict[str, object]] = []
        plan = parse_question(question, self.store)
        recalled = self._recall(plan, budget)
        if not recalled.has_signal and not recalled.used_semantic_search and self.store.live_facts():
            self._enrich_plan_with_classifier(plan, budget, session_id, trace)
            recalled = self._recall(plan, budget)
        trace.append({"step": "recall", "intent": plan.intent.value, "facts": [fact.row["id"] for fact in recalled.facts]})
        if not recalled.has_signal or not recalled.facts:
            return self._abstain(trace, "no matching facts", question)
        return self._answer_from_facts(plan, recalled, budget, session_id, trace)

    def _recall(self, plan: QueryPlan, budget: CallBudget) -> RecallResult:
        token_budget = ANSWER_INPUT_TOKEN_BUDGET - ANSWER_PROMPT_TOKEN_RESERVE - VIEW_TOKEN_BUDGET - budget.input_tokens_used
        return self.recaller.recall(plan, max(token_budget, 0))

    def _enrich_plan_with_classifier(
        self, plan: QueryPlan, budget: CallBudget, session_id: int, trace: list[dict[str, object]]
    ) -> None:
        reply = self.llm.complete_json(
            LlmPurpose.CLASSIFY, build_classify_messages(plan.question), budget, session_id, max_tokens=CLASSIFY_MAX_TOKENS
        )
        if reply is None:
            return
        trace.append({"step": "classify", "reply": reply})
        plan.intent = self._merge_intent(plan.intent, reply.get("intent"))
        plan.domains |= self._domains_from(reply.get("domains"))
        keywords = " ".join(str(word) for word in _as_list(reply.get("keywords")))
        plan.tokens |= {stem(token) for token in content_tokens(keywords)}
        names = " ".join(str(name) for name in _as_list(reply.get("names")))
        plan.entity_ids = sorted(set(plan.entity_ids) | {int(entity["id"]) for entity in self.store.entities_mentioned_in(names)})

    def _merge_intent(self, current: QueryIntent, proposed: object) -> QueryIntent:
        if current is not QueryIntent.LOOKUP:
            return current
        try:
            return QueryIntent(str(proposed))
        except ValueError:
            return current

    def _domains_from(self, raw: object) -> set[Domain]:
        domains: set[Domain] = set()
        for name in _as_list(raw):
            try:
                domains.add(Domain(str(name)))
            except ValueError:
                continue
        return domains

    def _answer_from_facts(
        self, plan: QueryPlan, recalled: RecallResult, budget: CallBudget, session_id: int, trace: list[dict[str, object]]
    ) -> dict[str, object]:
        question = plan.question
        today = (self.store.latest_session_time() or "")[:DATE_PREFIX_LENGTH]
        recalled_ids = [int(fact.row["id"]) for fact in recalled.facts]
        state_lines = context_views(self.store, plan.intent, plan.entity_ids, recalled_ids)
        messages = build_answer_messages(question, today, recalled.lines, state_lines)
        reply = self.llm.complete(LlmPurpose.ANSWER, messages, budget, session_id, max_tokens=ANSWER_MAX_TOKENS, max_retries=ANSWER_MODEL_RETRIES)
        if reply is None:
            trace.append({"step": "answer", "mode": "offline-fallback"})
            return self._fallback_answer(recalled, trace)
        text, used_ids = _split_used_marker(reply)
        trace.append({"step": "answer", "mode": "llm", "used": sorted(used_ids)})
        if not text:
            return {"answer": NOTHING_STORED_ANSWER, "evidence": [], "trace": trace}
        text = expand_short_names(self.store, _limit_sentences(text))
        if _is_unknown(text):
            return self._abstain(trace, "model found no answer", question, text)
        used = [fact for fact in recalled.facts if int(fact.row["id"]) in used_ids] or self._top_facts(recalled, FALLBACK_EVIDENCE_FACTS)
        clean_text = scrub_text(self.store, text)
        return {"answer": clean_text, "evidence": self._evidence(self._supporting_facts(used, recalled, clean_text)), "trace": trace}

    def _supporting_facts(self, used: list[RecalledFact], recalled: RecallResult, answer_text: str) -> list[RecalledFact]:
        used_ids = {int(fact.row["id"]) for fact in used}
        used_topics = set().union(*(topic_tokens(f"{fact.row['object_text']} {fact.row['quote']}") for fact in used)) if used else set()
        earlier = [
            fact for fact in recalled.facts
            if fact.is_earlier and int(fact.row["id"]) not in used_ids and topic_tokens(f"{fact.row['object_text']} {fact.row['quote']}") & used_topics
        ]
        named = _identifying_words(answer_text)
        naming = [
            fact for fact in recalled.facts
            if not fact.is_earlier and int(fact.row["id"]) not in used_ids and named & content_tokens(fact.row["quote"])
        ]
        return [*used, *earlier, *naming]

    def _fallback_answer(self, recalled: RecallResult, trace: list[dict[str, object]]) -> dict[str, object]:
        top = self._top_facts(recalled, FALLBACK_MAX_FACTS)
        if not top or top[0].score < FALLBACK_MIN_SCORE:
            return self._abstain(trace, "weak signal without llm")
        lines = [self._plain_text(fact) for fact in top]
        return {"answer": " ".join(lines), "evidence": self._evidence(top), "trace": trace}

    def _top_facts(self, recalled: RecallResult, limit: int) -> list[RecalledFact]:
        current = [fact for fact in recalled.facts if not fact.is_earlier]
        return sorted(current, key=lambda fact: -fact.score)[:limit]

    def _plain_text(self, fact: RecalledFact) -> str:
        row = fact.row
        return row["quote"].strip()

    def _evidence(self, facts: list[RecalledFact]) -> list[dict[str, str]]:
        evidence: list[dict[str, str]] = []
        seen: set[tuple[str, str]] = set()
        for fact in facts:
            row = fact.row
            message_id = self.store.message_id_for_session(int(row["session_idx"]))
            text = row["quote"][:EVIDENCE_TEXT_CHARS]
            if (message_id, text) not in seen:
                seen.add((message_id, text))
                evidence.append({"message_id": message_id, "text": text})
        return evidence

    def _forgotten_sources(self, question: str) -> list[str]:
        by_topic = self.store.forgotten_source_message_ids(set(topic_digests(self.store, _question_stems(question))))
        if by_topic:
            return by_topic
        return self.store.forgotten_source_message_ids() if scrub_text(self.store, question) != question else []

    def _abstain(self, trace: list[dict[str, object]], reason: str, question: str = "", text: str = "") -> dict[str, object]:
        trace.append({"step": "abstain", "reason": reason})
        forgotten_sources = self._forgotten_sources(question) if question else []
        if forgotten_sources:
            evidence = [{"message_id": message_id, "text": REDACTED_MARKER} for message_id in forgotten_sources]
            return {"answer": FORGOTTEN_ANSWER, "evidence": evidence, "trace": trace}
        return {"answer": text or UNKNOWN_ANSWER, "evidence": [], "trace": trace}


def _question_stems(question: str) -> set[str]:
    return {stem(token) for token in content_tokens(question)}


def _identifying_words(text: str) -> set[str]:
    return {token for token in content_tokens(text) if len(token) >= MIN_IDENTIFYING_CHARS and is_identifying_word(token, text)}


def _as_list(value: object) -> list[object]:
    return value if isinstance(value, list) else []


def _split_used_marker(reply: str) -> tuple[str, set[int]]:
    used_ids = {int(found) for marker in USED_MARKER.finditer(reply) for found in FACT_ID.findall(marker.group(0))}
    return WHITESPACE_RUN.sub(" ", USED_MARKER.sub("", reply)).strip(), used_ids


def _limit_sentences(text: str) -> str:
    return " ".join(split_sentences(text)[:MAX_ANSWER_SENTENCES])


def _is_unknown(text: str) -> bool:
    return text.strip().lower().startswith(UNKNOWN_PREFIXES) or not text.strip()
