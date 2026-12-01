from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field

from .bm25 import bm25_scores
from .confidential import is_hidden_from
from .constants import MAX_RECALLED_FACTS, USER_ENTITY_ID, AttrKind, Predicate, QueryIntent, Tier
from .names import expand_short_names
from .persist import decode_attr_key, topic_tokens
from .query import QueryPlan
from .store import LedgerStore
from .text_utils import content_tokens, estimate_tokens, stem
from .state import PlanStatus, state_note
from .vectors import SHARED_EMBEDDER, FactVectorIndex, TextEmbedder

TOKEN_MATCH_WEIGHT = 3.0
ENTITY_MATCH_WEIGHT = 4.0
PREDICATE_MATCH_WEIGHT = 3.0
DOMAIN_MATCH_WEIGHT = 0.75
TIER_WEIGHT = {Tier.DURABLE.value: 0.5, Tier.PASSING.value: 0.0, Tier.SCRATCH.value: -1.0}
RECENCY_WEIGHT = 0.5
MAX_EARLIER_VERSIONS_PER_FACT = 2
TOP_FACTS_WITH_HISTORY = 6
INTENT_KIND_BOOSTS: dict[QueryIntent, dict[str, float]] = {
    QueryIntent.IMPORTANCE: {
        AttrKind.IMPORTANT.value: 6.0, AttrKind.DEADLINE.value: 3.0, AttrKind.APPOINTMENT.value: 2.0,
        AttrKind.STANDING_RULE.value: 5.0, AttrKind.TODO.value: 1.0,
    },
    QueryIntent.PENDING: {AttrKind.TODO.value: 5.0, AttrKind.APPOINTMENT.value: 1.5, AttrKind.DEADLINE.value: 1.5},
}
RECENT_USER_FACT_BONUS = 4.0
RECENT_EXCLUDED_KINDS = (AttrKind.STANDING_RULE.value, AttrKind.MESSAGE.value, AttrKind.EMAIL.value)
MESSAGE_KIND_BOOST = 2.5
MESSAGE_KINDS = (AttrKind.MESSAGE.value, AttrKind.EMAIL.value)
DATE_PREFIX_LENGTH = 10
BM25_WEIGHT = 2.0
SEMANTIC_WEIGHT = 3.0
SEMANTIC_WINDOW = 0.08
SEMANTIC_ADMIT_FLOOR = 0.55
SEMANTIC_SIGNAL_FLOOR = 0.6
SEMANTIC_TOP_K = 6
TIME_MATCH_WEIGHT = 3.0
DATE_PREFIX = 10


@dataclass(frozen=True)
class RetrievalSignals:
    bm25: dict[int, float] = field(default_factory=dict)
    semantic: dict[int, float] = field(default_factory=dict)
    semantic_admits: frozenset[int] = frozenset()
    semantic_signals: frozenset[int] = frozenset()
    used_semantic_search: bool = False


@dataclass
class RecalledFact:
    row: sqlite3.Row
    score: float
    is_earlier: bool = False
    line: str = ""


@dataclass
class RecallResult:
    facts: list[RecalledFact] = field(default_factory=list)
    has_signal: bool = False
    used_semantic_search: bool = False

    @property
    def lines(self) -> list[str]:
        return [fact.line for fact in self.facts]


class Recaller:
    def __init__(self, store: LedgerStore, embedder: TextEmbedder = SHARED_EMBEDDER) -> None:
        self.store = store
        self.vector_index = FactVectorIndex(store, embedder)

    def recall(self, plan: QueryPlan, token_budget: int, audience: frozenset[str] | None = None) -> RecallResult:
        scored, has_signal, used_semantic_search = self._score_live_facts(plan, audience)
        signal_facts = [fact for fact in scored if fact.score > 0]
        if not signal_facts or not has_signal:
            return RecallResult(used_semantic_search=used_semantic_search)
        ranked = sorted(signal_facts, key=lambda fact: (-fact.score, -int(fact.row["id"])))[:MAX_RECALLED_FACTS]
        with_history = [fact for fact in self._add_earlier_versions(ranked) if self._is_visible(fact.row, audience)]
        return RecallResult(facts=self._fit_to_budget(with_history, token_budget), has_signal=True, used_semantic_search=used_semantic_search)

    def _is_visible(self, fact: sqlite3.Row, audience: frozenset[str] | None) -> bool:
        return audience is None or not is_hidden_from(fact, audience)

    def _score_live_facts(self, plan: QueryPlan, audience: frozenset[str] | None) -> tuple[list[RecalledFact], bool, bool]:
        live_facts = [fact for fact in self.store.live_facts() if self._is_visible(fact, audience)]
        newest_id = max((int(fact["id"]) for fact in live_facts), default=1)
        fact_texts = {int(fact["id"]): self._searchable_text(fact) for fact in live_facts}
        signals = self._retrieval_signals(plan, fact_texts)
        in_window = self._plans_in_window(plan)
        scored: list[RecalledFact] = []
        has_rule_signal = bool(in_window)
        for fact in live_facts:
            fact_id = int(fact["id"])
            rule_score = self._signal_score(fact, plan, fact_texts[fact_id])
            has_rule_signal = has_rule_signal or rule_score > 0
            time_bonus = TIME_MATCH_WEIGHT if fact_id in in_window else 0.0
            if rule_score <= 0 and fact_id not in signals.semantic_admits and not time_bonus:
                continue
            hybrid_score = rule_score + time_bonus + BM25_WEIGHT * signals.bm25.get(fact_id, 0.0) + SEMANTIC_WEIGHT * signals.semantic.get(fact_id, 0.0)
            tier_bonus = TIER_WEIGHT.get(fact["tier"], 0.0)
            recency_bonus = RECENCY_WEIGHT * fact_id / newest_id
            scored.append(RecalledFact(row=fact, score=hybrid_score + tier_bonus + recency_bonus))
        return scored, has_rule_signal or bool(signals.semantic_signals), signals.used_semantic_search

    def _plans_in_window(self, plan: QueryPlan) -> set[int]:
        if plan.days is None:
            return set()
        first, last = (day.isoformat() for day in plan.days)
        return {
            int(row["fact_id"]) for row in self.store.plans()
            if row["status"] == PlanStatus.PLANNED.value and row["starts_at"] and first <= row["starts_at"][:DATE_PREFIX] <= last
        }

    def _searchable_text(self, fact: sqlite3.Row) -> str:
        _, key = decode_attr_key(fact["attr_key"])
        return f"{fact['object_text']} {fact['quote']} {key.replace('_', ' ')} {self._entity_names(fact)}"

    def _retrieval_signals(self, plan: QueryPlan, fact_texts: dict[int, str]) -> RetrievalSignals:
        documents = {fact_id: sorted({stem(token) for token in content_tokens(text)}) for fact_id, text in fact_texts.items()}
        bm25 = _normalised(bm25_scores(plan.tokens, documents))
        cosine = self.vector_index.similarities(fact_texts, plan.question)
        if not cosine:
            return RetrievalSignals(bm25=bm25)
        best = max(cosine.values())
        floor = max(SEMANTIC_ADMIT_FLOOR, best - SEMANTIC_WINDOW)
        nearest = sorted(cosine, key=lambda fact_id: -cosine[fact_id])[:SEMANTIC_TOP_K]
        admits = frozenset(fact_id for fact_id in nearest if cosine[fact_id] >= floor)
        semantic = {fact_id: (cosine[fact_id] - floor) / (best - floor or 1.0) for fact_id in admits}
        strong = frozenset(fact_id for fact_id in admits if cosine[fact_id] >= SEMANTIC_SIGNAL_FLOOR)
        return RetrievalSignals(bm25=bm25, semantic=semantic, semantic_admits=admits, semantic_signals=strong, used_semantic_search=True)

    def _signal_score(self, fact: sqlite3.Row, plan: QueryPlan, searchable_text: str) -> float:
        kind, _ = decode_attr_key(fact["attr_key"])
        fact_tokens = {stem(token) for token in content_tokens(searchable_text)}
        score = TOKEN_MATCH_WEIGHT * len(plan.tokens & fact_tokens)
        touched_entities = {fact["subject_entity_id"], fact["object_entity_id"]}
        if touched_entities & set(plan.entity_ids):
            score += ENTITY_MATCH_WEIGHT
        if fact["predicate"] in {predicate.value for predicate in plan.predicates}:
            score += PREDICATE_MATCH_WEIGHT
        score += DOMAIN_MATCH_WEIGHT * len({domain.value for domain in plan.domains} & set(json.loads(fact["domain_json"])))
        if score <= 0 and plan.domains:
            score = 0
        score += INTENT_KIND_BOOSTS.get(plan.intent, {}).get(kind, 0.0) if score > 0 or plan.intent in INTENT_KIND_BOOSTS else 0.0
        if plan.asks_about_messages and kind in MESSAGE_KINDS:
            score += MESSAGE_KIND_BOOST
        if plan.intent is QueryIntent.RECENT and fact["subject_entity_id"] == USER_ENTITY_ID and kind not in RECENT_EXCLUDED_KINDS:
            score += RECENT_USER_FACT_BONUS
        return score if self._has_real_match(score, kind, plan) else 0.0

    def _has_real_match(self, score: float, kind: str, plan: QueryPlan) -> bool:
        has_intent_boost = kind in INTENT_KIND_BOOSTS.get(plan.intent, {})
        has_message_ask = plan.asks_about_messages and kind in MESSAGE_KINDS
        is_recent_ask = plan.intent is QueryIntent.RECENT and score >= RECENT_USER_FACT_BONUS
        return score > 0 and (score >= TOKEN_MATCH_WEIGHT or has_intent_boost or has_message_ask or is_recent_ask or score >= ENTITY_MATCH_WEIGHT)

    def _entity_names(self, fact: sqlite3.Row) -> str:
        names = []
        for entity_id in (fact["subject_entity_id"], fact["object_entity_id"]):
            if entity_id and entity_id != USER_ENTITY_ID:
                entity = self.store.get_entity(entity_id)
                if entity is not None:
                    names.append(entity["canonical_name"])
        return " ".join(names)

    def _add_earlier_versions(self, ranked: list[RecalledFact]) -> list[RecalledFact]:
        combined = list(ranked)
        seen_ids = {int(fact.row["id"]) for fact in ranked}
        for recalled in ranked[:TOP_FACTS_WITH_HISTORY]:
            for earlier in self._predecessors(recalled.row, MAX_EARLIER_VERSIONS_PER_FACT):
                if int(earlier["id"]) not in seen_ids:
                    seen_ids.add(int(earlier["id"]))
                    combined.append(RecalledFact(row=earlier, score=recalled.score - 1, is_earlier=True))
        return combined

    def _predecessors(self, fact: sqlite3.Row, depth: int) -> list[sqlite3.Row]:
        if depth == 0:
            return []
        closed_here = self.store.connection.execute(
            "SELECT * FROM facts WHERE valid_to = ? AND erased_at IS NULL AND predicate = ?", (fact["valid_from"], fact["predicate"])
        ).fetchall()
        related = [candidate for candidate in closed_here if self._is_same_thread(candidate, fact)]
        chain = list(related)
        for older in related:
            chain.extend(self._predecessors(older, depth - 1))
        return chain

    def _is_same_thread(self, older: sqlite3.Row, newer: sqlite3.Row) -> bool:
        if newer["predicate"] != Predicate.ATTRIBUTE.value:
            return older["subject_entity_id"] == newer["subject_entity_id"]
        _, older_key = decode_attr_key(older["attr_key"])
        _, newer_key = decode_attr_key(newer["attr_key"])
        older_topic = topic_tokens(f"{older['object_text']} {older_key}")
        return bool(older_topic & topic_tokens(f"{newer['object_text']} {newer_key}"))

    def _fit_to_budget(self, facts: list[RecalledFact], token_budget: int) -> list[RecalledFact]:
        kept: list[RecalledFact] = []
        remaining = token_budget
        for fact in facts:
            fact.line = self._format_line(fact)
            cost = estimate_tokens(fact.line) + 1
            if cost > remaining:
                continue
            remaining -= cost
            kept.append(fact)
        return sorted(kept, key=lambda fact: int(fact.row["id"]))

    def line_for(self, row: sqlite3.Row) -> str:
        return self._format_line(RecalledFact(row=row, score=0.0))

    def _format_line(self, fact: RecalledFact) -> str:
        row = fact.row
        kind, key = decode_attr_key(row["attr_key"])
        subject = self.store.get_entity(row["subject_entity_id"])
        who = "you" if row["subject_entity_id"] == USER_ENTITY_ID else subject["canonical_name"]
        date = self.store.session_time(row["session_idx"])[:DATE_PREFIX_LENGTH]
        label = kind if kind and kind != "attr" else row["predicate"]
        text = row["quote"] if row["predicate"] == Predicate.ATTRIBUTE.value else f'{row["object_text"]} (quote: {row["quote"]})'
        earlier = " [EARLIER VERSION, since replaced]" if fact.is_earlier else ""
        return expand_short_names(self.store, f"#{row['id']} {date} {who} | {label}: {text}{earlier}{state_note(self.store, int(row['id']))}")


def _normalised(scores: dict[int, float]) -> dict[int, float]:
    top = max(scores.values(), default=0.0)
    return {fact_id: score / top for fact_id, score in scores.items()} if top > 0 else {}
