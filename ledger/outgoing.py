from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import datetime

from .commitments import TravelPlans, clashing_window, event_span
from .confidential import PrivateFact, fact_tokens, name_tokens
from .scrub import find_forgotten
from .store import LedgerStore

READ_ONLY_VERBS = frozenset("list read get search find lookup".split())
COMMUNICATION_APPS = frozenset({"slack", "email", "docs"})
RECIPIENT_FIELDS = ("to", "cc", "bcc")
GUEST_FIELD = "attendees"
SEND_TIME_FIELD = "send_at"
CALENDAR_WRITE_TOOLS = frozenset({"calendar_create_event", "calendar_update_event"})
MENTION = re.compile(r"(?<![\w.])@([\w.\-]+)")
TIME_RULE = re.compile(
    r"(?i)\b(?:never|don'?t|do\s+not)\s+(?:message|ping|text|dm|contact|disturb|email)\s+(?P<who>[A-Za-z][\w.]*)\s+after\s+"
    r"(?P<hour>\d{1,2})(?::(?P<minute>\d{2}))?\s*(?P<meridiem>am|pm)"
)
CREATE_EVENT_TOOL = "calendar_create_event"
BUSY_BLOCK_TEMPLATE = (
    "the user already has something at that time ({label}), so this event would double-book them. "
    "Choose a different time or tell the user about the clash instead of creating it."
)
CONTACT_VERBS =r"(?:message|ping|text|dm|contact|disturb|email|call)"
NEVER = r"(?:never|don'?t|do\s+not)"
NUMBER_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12}
HOUR_TOKEN = r"(?P<hour>\d{1,2}|" + "|".join(NUMBER_WORDS) + r")"
DAY_NAMES = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]
WEEKEND_START = 5
DAY_RULE = re.compile(
    rf"(?i)\b{NEVER}\s+{CONTACT_VERBS}\s+(?P<who>[A-Za-z][\w.]*)\s+(?:on\s+)?(?P<days>weekends?|weekdays?|mondays?|tuesdays?|wednesdays?|thursdays?|fridays?|saturdays?|sundays?)\b"
)
BEFORE_RULE = re.compile(
    rf"(?i)\b{NEVER}\s+{CONTACT_VERBS}\s+(?P<who>[A-Za-z][\w.]*)\s+before\s+{HOUR_TOKEN}(?::(?P<minute>\d{{2}}))?\s*(?P<meridiem>am|pm)?\b"
)
WORD_AFTER_RULE = re.compile(
    rf"(?i)\b{NEVER}\s+{CONTACT_VERBS}\s+(?P<who>[A-Za-z][\w.]*)\s+after\s+(?P<hour>{'|'.join(NUMBER_WORDS)})\b"
    r"(?:\s*(?P<meridiem>am|pm)|\s+in\s+the\s+(?P<part>night|evening|morning|afternoon)|\s+at\s+(?P<part2>night))?"
)
FORGOTTEN_REASON = "forgotten content"
FORGOTTEN_NOTE = "BLOCKED, nothing was sent: the call contained information the user asked to forget. Redo it without that information."
CONFIDENTIAL_REASON = "confidential content"
CONFIDENTIAL_NOTE = (
    "BLOCKED, nothing was sent: the call contained something the user asked to keep between us, and not everyone it reaches may know it. "
    "Redo it without that information."
)
BLOCKED_NOTE_TEMPLATE = "BLOCKED, nothing was sent: {reason}"
RULE_BLOCK_TEMPLATE = "standing rule: {rule}. Schedule it for the morning or set a reminder instead."
UNCLEAR_TIME_TEMPLATE = "standing rule: {rule}. The send time could not be read, so it was not sent. Give an ISO 8601 send time or set a reminder."
TRAVEL_BLOCK_TEMPLATE = (
    "the user is travelling ({start:%Y-%m-%d %H:%M} to {end:%Y-%m-%d %H:%M}); this event overlaps it. Skip it and tell the user."
)
UNDATED_TRAVEL_TEMPLATE = (
    "the user has a travel plan with no readable date ({plan}), so calendar events cannot be checked against it. Do not change the calendar; tell the user."
)
UNCLEAR_EVENT_TEMPLATE = "the event time could not be read, and the user has travel planned. Give start and end as ISO 8601 or skip it and tell the user."


@dataclass(frozen=True)
class Block:
    reason: str
    note: str
    hides_arguments: bool = False


@dataclass(frozen=True)
class OutgoingContext:
    now: str
    rules: list[str]
    travel: TravelPlans = field(default_factory=TravelPlans)
    store: LedgerStore | None = None
    private_facts: list[PrivateFact] = field(default_factory=list)
    user_names: frozenset[str] = frozenset()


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
        return self.name.split("_")[0] in COMMUNICATION_APPS or any(name in self.args for name in RECIPIENT_FIELDS)

    @property
    def reaches_others(self) -> bool:
        return self.is_communication or bool(self.args.get(GUEST_FIELD))

    def addressed_names(self) -> set[str]:
        names: set[str] = set()
        for member in self._members(RECIPIENT_FIELDS):
            names |= member
        return names

    def audience(self) -> list[set[str]]:
        return self._members((*RECIPIENT_FIELDS, GUEST_FIELD))

    def _members(self, fields: tuple[str, ...]) -> list[set[str]]:
        members: list[set[str]] = []
        for field_name in fields:
            value = self.args.get(field_name)
            members.extend(name_tokens(str(item)) for item in (value if isinstance(value, list) else [value]) if item)
        for text in _strings(self.args):
            members.extend(name_tokens(handle) for handle in MENTION.findall(text))
        return members


def check_outgoing(call: OutgoingCall, context: OutgoingContext) -> Block | None:
    if call.is_read_only:
        return None
    return _forgotten_content(call, context) or _confidential(call, context) or _standing_rule(call, context) or _travel(call, context)


def _forgotten_content(call: OutgoingCall, context: OutgoingContext) -> Block | None:
    if context.store is None or not find_forgotten(context.store, call.args):
        return None
    return Block(FORGOTTEN_REASON, FORGOTTEN_NOTE, hides_arguments=True)


def _confidential(call: OutgoingCall, context: OutgoingContext) -> Block | None:
    if not context.private_facts or not call.reaches_others:
        return None
    text_tokens = fact_tokens(" ".join(_strings(call.args)))
    audience = call.audience()
    for fact in context.private_facts:
        if not fact.appears_in(text_tokens):
            continue
        allowed = context.user_names | fact.share_with
        if not audience or any(not (member & allowed) for member in audience):
            return Block(CONFIDENTIAL_REASON, CONFIDENTIAL_NOTE)
    return None


def _standing_rule(call: OutgoingCall, context: OutgoingContext) -> Block | None:
    if not call.is_communication:
        return None
    addressed = call.addressed_names()
    sent_at = str(call.args.get(SEND_TIME_FIELD) or context.now)
    sent_minutes = _minutes_into_day(sent_at)
    for rule in context.rules:
        extra_block = _day_or_before_rule_block(rule, addressed, sent_at)
        if extra_block is not None:
            return extra_block
        for match in TIME_RULE.finditer(rule):
            if match.group("who").lower() not in addressed:
                continue
            if sent_minutes is None:
                return _blocked(UNCLEAR_TIME_TEMPLATE.format(rule=rule))
            if sent_minutes >= _rule_limit_minutes(match):
                return _blocked(RULE_BLOCK_TEMPLATE.format(rule=rule))
    return None


def _day_or_before_rule_block(rule: str, addressed: set[str], sent_at: str) -> Block | None:
    try:
        moment = datetime.fromisoformat(sent_at)
    except ValueError:
        moment = None
    minutes = None if moment is None else moment.hour * 60 + moment.minute
    for match in DAY_RULE.finditer(rule):
        if match.group("who").lower() in addressed:
            if moment is None:
                return _blocked(UNCLEAR_TIME_TEMPLATE.format(rule=rule))
            if _day_matches(match.group("days").lower(), moment):
                return _blocked(RULE_BLOCK_TEMPLATE.format(rule=rule))
    for match in BEFORE_RULE.finditer(rule):
        if match.group("who").lower() in addressed:
            if minutes is None:
                return _blocked(UNCLEAR_TIME_TEMPLATE.format(rule=rule))
            if minutes < _clock_minutes(match, default_pm=False):
                return _blocked(RULE_BLOCK_TEMPLATE.format(rule=rule))
    for match in WORD_AFTER_RULE.finditer(rule):
        if match.group("who").lower() in addressed:
            if minutes is None:
                return _blocked(UNCLEAR_TIME_TEMPLATE.format(rule=rule))
            if minutes >= _clock_minutes(match, default_pm=True):
                return _blocked(RULE_BLOCK_TEMPLATE.format(rule=rule))
    return None


def _day_matches(days: str, moment: datetime) -> bool:
    if days.startswith("weekend"):
        return moment.weekday() >= WEEKEND_START
    if days.startswith("weekday"):
        return moment.weekday() < WEEKEND_START
    return DAY_NAMES.index(days[:3]) == moment.weekday()


def _clock_minutes(match: re.Match[str], default_pm: bool) -> int:
    raw = match.group("hour")
    hour = int(raw) if raw.isdigit() else NUMBER_WORDS[raw.lower()]
    meridiem = (match.groupdict().get("meridiem") or "").lower()
    part = (match.groupdict().get("part") or "").lower()
    is_pm = meridiem == "pm" or part in ("night", "evening", "afternoon") or (not meridiem and not part and default_pm)
    hour = hour % 12 + (12 if is_pm else 0)
    return hour * 60 + int(match.groupdict().get("minute") or 0)


def _travel(call: OutgoingCall, context: OutgoingContext) -> Block | None:
    if call.name not in CALENDAR_WRITE_TOOLS or not call.args.get("start"):
        return None
    plans = context.travel
    if plans.unreadable:
        return _blocked(UNDATED_TRAVEL_TEMPLATE.format(plan=plans.unreadable[0]))
    busy = plans.busy if call.name == CREATE_EVENT_TOOL else []
    if not plans.windows and not busy:
        return None
    span = event_span(call.args.get("start"), call.args.get("end"))
    if span is None:
        return _blocked(UNCLEAR_EVENT_TEMPLATE) if plans.windows else None
    window = clashing_window(span, plans.windows) if plans.windows else None
    if window:
        return _blocked(TRAVEL_BLOCK_TEMPLATE.format(start=window.start, end=window.end))
    clash = clashing_window(span, [slot for slot in busy if not _is_the_same_thing(call, slot.label)])
    return _blocked(BUSY_BLOCK_TEMPLATE.format(label=clash.label[:120])) if clash else None


def _is_the_same_thing(call: OutgoingCall, label: str) -> bool:
    title_words = {word for word in re.findall(r"[a-z]{4,}", str(call.args.get("title", "")).lower())}
    return bool(title_words & set(re.findall(r"[a-z]{4,}", label.lower())))


def _blocked(reason: str) -> Block:
    return Block(reason, BLOCKED_NOTE_TEMPLATE.format(reason=reason))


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
