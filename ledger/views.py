from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable
from datetime import datetime

from .constants import USER_ENTITY_ID, AttrKind, EntityType, Predicate, QueryIntent
from .persist import decode_attr_key, topic_tokens
from .state import PlanStatus, TodoStatus
from .store import LedgerStore
from .text_utils import estimate_tokens

VIEW_TOKEN_BUDGET = 450
MAX_PERSON_CARDS = 3
MAX_CARD_DETAILS = 4
MAX_DETAIL_CHARS = 90
OPEN_LOOP_INTENTS = frozenset({QueryIntent.IMPORTANCE, QueryIntent.PENDING, QueryIntent.RECENT})
CARD_PREDICATES = frozenset(
    {Predicate.ALLERGIC_TO.value, Predicate.DIETARY.value, Predicate.PREFERENCE.value, Predicate.DISLIKES.value,
     Predicate.WORKS_AT.value, Predicate.LIVES_IN.value}
)
CARD_KINDS = frozenset({AttrKind.ROUTINE.value, AttrKind.IMPORTANT.value, ""})
DAY_FORMAT = "%a %d %b"
CLOCK_FORMAT = "%H:%M"
STORED_MINUTES_FORMAT = "%Y-%m-%dT%H:%M"
MIDNIGHT = "00:00"


def context_views(store: LedgerStore, intent: QueryIntent, entity_ids: Iterable[int], recalled_fact_ids: Iterable[int]) -> list[str]:
    """State lines for a prompt: open loops for planning questions, then cards for the people involved."""
    lines = open_loop_lines(store) if intent in OPEN_LOOP_INTENTS else []
    people = _people_involved(store, list(entity_ids), list(recalled_fact_ids))
    lines += [card for entity_id in people[:MAX_PERSON_CARDS] if (card := person_card(store, entity_id))]
    return _within_budget(lines, VIEW_TOKEN_BUDGET)


def open_loop_lines(store: LedgerStore) -> list[str]:
    """Upcoming plans in date order and the to-dos that are still open."""
    upcoming = [_plan_line(plan) for plan in store.plans() if plan["status"] == PlanStatus.PLANNED.value]
    open_todos = _distinct_todos([todo["text"] for todo in store.todos() if todo["status"] == TodoStatus.OPEN.value])
    return upcoming + [f"OPEN TO-DO: {text}" for text in open_todos]


def person_card(store: LedgerStore, entity_id: int) -> str:
    """What is known about one person: roles, handles and a few stable details."""
    entity = store.get_entity(entity_id)
    if entity is None or entity["erased_at"] or entity["type"] != EntityType.PERSON.value:
        return ""
    labels = [*json.loads(entity["role_json"]), *json.loads(entity["aliases_json"])]
    details = [_detail(fact) for fact in store.live_facts_for_subject(entity_id) if _is_card_detail(fact)][-MAX_CARD_DETAILS:]
    if not labels and not details:
        return ""
    label_text = f" ({', '.join(labels)})" if labels else ""
    return f"PERSON {entity['canonical_name']}{label_text}: {'; '.join(details) or 'no other details'}"


def _plan_line(plan: sqlite3.Row) -> str:
    people = json.loads(plan["people_json"])
    with_people = f" with {', '.join(people)}" if people else ""
    return f"UPCOMING PLAN {_when(plan['starts_at'])}: {plan['title']}{with_people}"


def _when(starts_at: str | None) -> str:
    if not starts_at:
        return "(date not given)"
    moment = datetime.strptime(starts_at, STORED_MINUTES_FORMAT)
    clock = moment.strftime(CLOCK_FORMAT)
    return moment.strftime(DAY_FORMAT) + ("" if clock == MIDNIGHT else f" {clock}")


def _distinct_todos(texts: list[str]) -> list[str]:
    kept: list[str] = []
    for text in reversed(texts):
        if not any(topic_tokens(text) & topic_tokens(other) for other in kept):
            kept.append(text)
    return list(reversed(kept))


def _people_involved(store: LedgerStore, entity_ids: list[int], recalled_fact_ids: list[int]) -> list[int]:
    people = [entity_id for entity_id in entity_ids if entity_id != USER_ENTITY_ID]
    for fact_id in recalled_fact_ids:
        plan = store.plan_for_fact(fact_id)
        names = json.loads(plan["people_json"]) if plan is not None else []
        for name in names:
            people.extend(int(entity["id"]) for entity in store.find_entities(name))
    return list(dict.fromkeys(people))


def _is_card_detail(fact: sqlite3.Row) -> bool:
    kind, _ = decode_attr_key(fact["attr_key"])
    if fact["predicate"] in CARD_PREDICATES:
        return True
    return fact["predicate"] == Predicate.ATTRIBUTE.value and kind in CARD_KINDS


def _detail(fact: sqlite3.Row) -> str:
    text = fact["object_text"] if fact["predicate"] == Predicate.ATTRIBUTE.value else f"{fact['predicate'].replace('_', ' ')} {fact['object_text']}"
    return text[:MAX_DETAIL_CHARS]


def _within_budget(lines: list[str], token_budget: int) -> list[str]:
    kept: list[str] = []
    remaining = token_budget
    for line in lines:
        cost = estimate_tokens(line) + 1
        if cost <= remaining:
            kept.append(line)
            remaining -= cost
    return kept
