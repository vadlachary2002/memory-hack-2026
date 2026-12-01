from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum

from .commitments import plan_start
from .constants import USER_ENTITY_ID, AttrKind, EntityType
from .persist import cancellation_matches, decode_attr_key, topic_tokens
from .store import LedgerStore

PLAN_KINDS = frozenset({AttrKind.APPOINTMENT.value, AttrKind.DEADLINE.value})
NOT_A_COMPLETION_KINDS = frozenset({AttrKind.TODO.value, AttrKind.CANCELLATION.value, AttrKind.STANDING_RULE.value})
COMPLETION_VERBS: dict[str, tuple[str, ...]] = {
    "book": ("booked",), "buy": ("bought",), "get": ("got",), "send": ("sent",), "pay": ("paid",), "call": ("called",),
    "order": ("ordered",), "renew": ("renewed",), "submit": ("submitted",), "finish": ("finished",), "pick": ("picked",),
    "reply": ("replied",), "email": ("emailed",), "review": ("reviewed",), "fix": ("fixed",), "schedule": ("scheduled",),
}
TRAVEL_BOOKING_WORDS = frozenset("ticket tickets flight flights train bus cab hotel".split())
CLAUSE_BREAK = re.compile(rf"(?i)\s*,?\s*\band\s+(?:also\s+)?(?=(?:{'|'.join(COMPLETION_VERBS)})\b)")
WORD = re.compile(r"[a-z]+")
POSSESSIVE = re.compile(r"['’]s\b")
MAX_TITLE_CHARS = 140
ISO_MINUTES = "%Y-%m-%dT%H:%M"


class PlanStatus(StrEnum):
    PLANNED = "planned"
    CANCELLED = "cancelled"
    MOVED = "moved"
    PAST = "past"


PLAN_STATUS_NOTES = {
    PlanStatus.CANCELLED.value: " [CANCELLED - this plan is off]",
    PlanStatus.MOVED.value: " [MOVED - replaced by a newer time]",
    PlanStatus.PAST.value: " [ALREADY HAPPENED]",
}


class TodoStatus(StrEnum):
    OPEN = "open"
    DONE = "done"


@dataclass(frozen=True)
class PlanState:
    fact_id: int
    title: str
    starts_at: datetime | None
    people: list[str]
    status: PlanStatus
    status_fact_id: int | None


@dataclass(frozen=True)
class TodoState:
    fact_id: int
    text: str
    status: TodoStatus
    done_by_fact_id: int | None


def rebuild_state(store: LedgerStore) -> None:
    """Recompute the plans and todos tables from the facts; never patched in place."""
    facts = store.all_unerased_facts()
    now = _parse(store.latest_session_time())
    plans = [_plan_state(store, fact, facts, now) for fact in facts if _kind(fact) in PLAN_KINDS]
    todos = [todo for fact in facts if _kind(fact) == AttrKind.TODO.value and fact["valid_to"] is None for todo in _todo_states(fact, facts)]
    store.replace_state(
        [(plan.fact_id, plan.title, _format(plan.starts_at), json.dumps(plan.people), plan.status.value, plan.status_fact_id) for plan in plans],
        [(todo.fact_id, todo.text, todo.status.value, todo.done_by_fact_id) for todo in todos],
    )


def _plan_state(store: LedgerStore, fact: sqlite3.Row, facts: list[sqlite3.Row], now: datetime | None) -> PlanState:
    text = f"{fact['object_text']} {fact['quote']}"
    starts_at = plan_start(text, store.session_time(int(fact["session_idx"])))
    status, status_fact_id = _plan_status(fact, facts, starts_at, now)
    return PlanState(int(fact["id"]), fact["object_text"][:MAX_TITLE_CHARS], starts_at, _people(store, fact), status, status_fact_id)


def _plan_status(fact: sqlite3.Row, facts: list[sqlite3.Row], starts_at: datetime | None, now: datetime | None) -> tuple[PlanStatus, int | None]:
    _, key = decode_attr_key(fact["attr_key"])
    plan_text = f"{fact['object_text']} {fact['quote']} {key}"
    for later in facts:
        if int(later["id"]) > int(fact["id"]) and _kind(later) == AttrKind.CANCELLATION.value and cancellation_matches(f"{later['object_text']} {later['quote']}", plan_text):
            return PlanStatus.CANCELLED, int(later["id"])
    if fact["valid_to"] is not None:
        return PlanStatus.MOVED, None
    if starts_at is not None and now is not None and starts_at < now:
        return PlanStatus.PAST, None
    return PlanStatus.PLANNED, None


def _people(store: LedgerStore, fact: sqlite3.Row) -> list[str]:
    names = [entity["canonical_name"] for entity in store.entities_mentioned_in(fact["quote"]) if entity["type"] == EntityType.PERSON.value]
    for entity_id in (fact["subject_entity_id"], fact["object_entity_id"]):
        entity = store.get_entity(entity_id) if entity_id and entity_id != USER_ENTITY_ID else None
        if entity is not None and entity["type"] == EntityType.PERSON.value and entity["canonical_name"] not in names:
            names.append(entity["canonical_name"])
    return names


def _todo_states(fact: sqlite3.Row, facts: list[sqlite3.Row]) -> list[TodoState]:
    later_facts = [later for later in facts if int(later["id"]) > int(fact["id"]) and _kind(later) not in NOT_A_COMPLETION_KINDS]
    states: list[TodoState] = []
    for clause in split_todo(fact["quote"]):
        done_by = next((int(later["id"]) for later in later_facts if completes(clause, later["quote"])), None)
        states.append(TodoState(int(fact["id"]), clause, TodoStatus.DONE if done_by else TodoStatus.OPEN, done_by))
    return states


def state_note(store: LedgerStore, fact_id: int) -> str:
    """Status tag for a recalled line, read from the plans and todos tables."""
    plan = store.plan_for_fact(fact_id)
    if plan is not None and plan["status"] != PlanStatus.PLANNED.value:
        return PLAN_STATUS_NOTES[plan["status"]]
    todos = store.todos_for_fact(fact_id)
    done = [todo["text"] for todo in todos if todo["status"] == TodoStatus.DONE.value]
    if not done:
        return ""
    still_open = [todo["text"] for todo in todos if todo["status"] == TodoStatus.OPEN.value]
    return f" [DONE: {'; '.join(done)}" + (f" | STILL OPEN: {'; '.join(still_open)}]" if still_open else "]")


def split_todo(text: str) -> list[str]:
    """Separate "book tickets and also buy a gift" into one to-do per action."""
    return [clause.strip(" .,;") for clause in CLAUSE_BREAK.split(text) if clause.strip(" .,;")]


def completes(todo_text: str, later_text: str) -> bool:
    """A later message completes a to-do when it uses the past tense of its action about the same thing."""
    todo_text, later_text = _without_possessives(todo_text), _without_possessives(later_text)
    todo_words = set(WORD.findall(todo_text.lower()))
    later_words = set(WORD.findall(later_text.lower()))
    actions = [verb for verb in COMPLETION_VERBS if verb in todo_words]
    if not any(past in later_words for verb in actions for past in COMPLETION_VERBS[verb]):
        return False
    shares_topic = bool(topic_tokens(todo_text) & topic_tokens(later_text))
    both_travel = bool(todo_words & TRAVEL_BOOKING_WORDS) and bool(later_words & TRAVEL_BOOKING_WORDS)
    return shares_topic or both_travel


def _without_possessives(text: str) -> str:
    return POSSESSIVE.sub("", text)


def _kind(fact: sqlite3.Row) -> str:
    return decode_attr_key(fact["attr_key"])[0]


def _parse(timestamp: str | None) -> datetime | None:
    try:
        return datetime.fromisoformat(timestamp).replace(tzinfo=None) if timestamp else None
    except ValueError:
        return None


def _format(moment: datetime | None) -> str | None:
    return moment.strftime(ISO_MINUTES) if moment else None
