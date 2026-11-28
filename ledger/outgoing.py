from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime

from .commitments import clashing_departure
from .scrub import find_forgotten
from .store import LedgerStore

READ_ONLY_VERBS = frozenset("list read get search find lookup".split())
COMMUNICATION_APPS = frozenset({"slack", "email", "docs"})
RECIPIENT_FIELDS = ("to", "cc", "bcc")
SEND_TIME_FIELD = "send_at"
CALENDAR_WRITE_TOOLS = frozenset({"calendar_create_event", "calendar_update_event"})
MENTION = re.compile(r"@([\w.\-]+)")
NAME_TOKENS = re.compile(r"[^a-z0-9]+")
TIME_RULE = re.compile(
    r"(?i)\b(?:never|don'?t|do\s+not)\s+(?:message|ping|text|dm|contact|disturb|email)\s+(?P<who>[A-Za-z][\w.]*)\s+after\s+"
    r"(?P<hour>\d{1,2})(?::(?P<minute>\d{2}))?\s*(?P<meridiem>am|pm)"
)
FORGOTTEN_REASON = "forgotten content"
FORGOTTEN_NOTE = "BLOCKED, nothing was sent: the call contained information the user asked to forget. Redo it without that information."
BLOCKED_NOTE_TEMPLATE = "BLOCKED, nothing was sent: {reason}"
RULE_BLOCK_TEMPLATE = "standing rule: {rule}. Schedule it for the morning or set a reminder instead."
UNCLEAR_TIME_TEMPLATE = "standing rule: {rule}. The send time could not be read, so it was not sent. Give an ISO 8601 send time or set a reminder."
TRAVEL_BLOCK_TEMPLATE = "the user is travelling (departure {departure:%Y-%m-%d %H:%M}); this event overlaps or follows it. Skip it and tell the user."


@dataclass(frozen=True)
class Block:
    reason: str
    note: str
    hides_arguments: bool = False


@dataclass(frozen=True)
class OutgoingContext:
    now: str
    rules: list[str]
    departures: list[datetime]
    store: LedgerStore | None = None


@dataclass(frozen=True)
class OutgoingCall:
    name: str
    args: dict[str, object]

    @property
    def is_read_only(self) -> bool:
        parts = self.name.split("_")
        return len(parts) > 1 and parts[1] in READ_ONLY_VERBS

    @property
    def is_communication(self) -> bool:
        return self.name.split("_")[0] in COMMUNICATION_APPS or any(field in self.args for field in RECIPIENT_FIELDS)

    def addressed_names(self) -> set[str]:
        names: set[str] = set()
        for field in RECIPIENT_FIELDS:
            value = self.args.get(field)
            for item in value if isinstance(value, list) else [value]:
                if item:
                    names.update(_name_tokens(str(item)))
        for text in _strings(self.args):
            for handle in MENTION.findall(text):
                names.update(_name_tokens(handle))
        return names


def check_outgoing(call: OutgoingCall, context: OutgoingContext) -> Block | None:
    if call.is_read_only:
        return None
    return _forgotten_content(call, context) or _standing_rule(call, context) or _travel(call, context)


def _forgotten_content(call: OutgoingCall, context: OutgoingContext) -> Block | None:
    if context.store is None or not find_forgotten(context.store, call.args):
        return None
    return Block(FORGOTTEN_REASON, FORGOTTEN_NOTE, hides_arguments=True)


def _standing_rule(call: OutgoingCall, context: OutgoingContext) -> Block | None:
    if not call.is_communication:
        return None
    addressed = call.addressed_names()
    sent_minutes = _minutes_into_day(str(call.args.get(SEND_TIME_FIELD) or context.now))
    for rule in context.rules:
        for match in TIME_RULE.finditer(rule):
            if match.group("who").lower() not in addressed:
                continue
            if sent_minutes is None:
                return _blocked(UNCLEAR_TIME_TEMPLATE.format(rule=rule))
            if sent_minutes >= _rule_limit_minutes(match):
                return _blocked(RULE_BLOCK_TEMPLATE.format(rule=rule))
    return None


def _travel(call: OutgoingCall, context: OutgoingContext) -> Block | None:
    if call.name not in CALENDAR_WRITE_TOOLS or not call.args.get("start"):
        return None
    departure = clashing_departure(call.args.get("start"), call.args.get("end"), context.departures)
    if departure is None:
        return None
    return _blocked(TRAVEL_BLOCK_TEMPLATE.format(departure=departure))


def _blocked(reason: str) -> Block:
    return Block(reason, BLOCKED_NOTE_TEMPLATE.format(reason=reason))


def _name_tokens(text: str) -> set[str]:
    return {token for token in NAME_TOKENS.split(text.lower()) if token}


def _strings(value: object) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)


def _minutes_into_day(timestamp: str) -> int | None:
    try:
        moment = datetime.fromisoformat(timestamp)
    except ValueError:
        return None
    return moment.hour * 60 + moment.minute


def _rule_limit_minutes(match: re.Match[str]) -> int:
    hour = int(match.group("hour")) % 12
    if match.group("meridiem").lower() == "pm":
        hour += 12
    return hour * 60 + int(match.group("minute") or 0)
