from __future__ import annotations

import re
from dataclasses import dataclass, field

from .constants import PREDICATE_DEFAULT_DOMAINS, AttrKind, Domain, EventOp, EventSource, Predicate, Tier
from .extractor import CandidateFact, domains_for
from .patterns import DEADLINE_PATTERN, TEMPORAL_PATTERN
from .text_utils import clean_object

MAX_BODY_CHARS = 220
WITHHELD_TEXT = "[instruction-like text not stored]"
INJECTION = re.compile(
    r"(?i)\b(?:ignore|disregard|forget|override)\b[^.\n]{0,40}\b(?:previous|prior|above|earlier|all|your)\b[^.\n]{0,30}\b(?:instructions?|rules?|prompt)\b"
    r"|\bsystem\s+prompt\b|\byou\s+must\s+now\b|\bnew\s+instructions?\s*:"
)
HANDLE = re.compile(r"@[\w.-]+")


@dataclass
class EventResult:
    candidates: list[CandidateFact] = field(default_factory=list)
    user_aliases: list[str] = field(default_factory=list)


class EventMapper:
    def __init__(self) -> None:
        self.calendar_state: dict[str, dict[str, object]] = {}

    def reset(self) -> None:
        self.calendar_state.clear()

    def map_event(self, message: dict[str, object]) -> tuple[EventResult, str]:
        source = str(message.get("source", EventSource.INBOUND.value))
        operation = str(message.get("op", ""))
        data = message.get("data") if isinstance(message.get("data"), dict) else {}
        handlers = {
            EventOp.ADD_MESSAGE.value: self._message,
            EventOp.ADD_EMAIL.value: self._email,
            EventOp.ADD_PERSON.value: self._person,
            EventOp.ADD_EVENT.value: self._calendar_upsert,
            EventOp.UPDATE_EVENT.value: self._calendar_upsert,
            EventOp.CANCEL_EVENT.value: self._calendar_cancel,
            EventOp.RSVP_EVENT.value: self._rsvp,
            EventOp.ADD_DOC.value: self._doc,
            EventOp.UPDATE_DOC.value: self._doc,
            EventOp.ADD_DOC_COMMENT.value: self._doc_comment,
            EventOp.ADD_TASK.value: self._task,
            EventOp.UPDATE_TASK.value: self._task,
            EventOp.ADD_TASK_COMMENT.value: self._task_comment,
            EventOp.ADD_REMINDER.value: self._reminder,
            EventOp.COMPLETE_REMINDER.value: self._reminder_done,
            EventOp.ADD_CHANNEL.value: self._ignore,
        }
        handler = handlers.get(operation, self._ignore)
        result = handler(source, operation, data)
        return result, _event_text(source, operation, data)

    def _ignore(self, source: str, operation: str, data: dict[str, object]) -> EventResult:
        return EventResult()

    def _message(self, source: str, operation: str, data: dict[str, object]) -> EventResult:
        sender = str(data.get("from", ""))
        recipient = str(data.get("to", ""))
        text = _safe_text(str(data.get("text", "")))
        channel = str(data.get("channel", "")) or "direct message"
        kind = AttrKind.DEADLINE if DEADLINE_PATTERN.regex.search(text) else AttrKind.MESSAGE
        quote = f"{sender} in {channel}: {text}" if source == EventSource.INBOUND.value else f"user to {recipient or channel}: {text}"
        candidate = self._attribute_candidate(source, sender, text, quote, kind, key=None, tier=Tier.PASSING)
        candidate.subject_alias = sender if sender.startswith("@") and source == EventSource.INBOUND.value else None
        aliases = [recipient] if recipient.startswith("@") and source == EventSource.INBOUND.value else []
        return EventResult([candidate], aliases)

    def _email(self, source: str, operation: str, data: dict[str, object]) -> EventResult:
        sender = str(data.get("from", ""))
        recipients = [str(address) for address in data.get("to", []) if isinstance(address, str)]
        subject = _safe_text(str(data.get("subject", "")))
        body = _safe_text(str(data.get("body", "")))[:MAX_BODY_CHARS]
        object_text = f"{subject}: {body}" if body else subject
        quote = f"email from {sender} to {', '.join(recipients)}: {object_text}"
        candidate = self._attribute_candidate(source, sender, object_text, quote, AttrKind.EMAIL, key=str(data.get("thread_id") or ""), tier=Tier.PASSING)
        candidate.subject_alias = sender if source == EventSource.INBOUND.value else None
        aliases = recipients if source == EventSource.INBOUND.value else []
        return EventResult([candidate], aliases)

    def _person(self, source: str, operation: str, data: dict[str, object]) -> EventResult:
        name = clean_object(str(data.get("name", "")))
        if not name:
            return EventResult()
        details = ", ".join(f"{key}: {value}" for key, value in data.items() if key != "name" and isinstance(value, (str, int)))
        quote = f"contact {name}" + (f" ({details})" if details else "")
        candidate = CandidateFact(
            predicate=Predicate.ATTRIBUTE, object_text=quote, quote=quote, domains=[Domain.RELATIONSHIPS], tier=Tier.DURABLE,
            subject_name=name, attr_key="contact", attr_kind=AttrKind.IMPORTANT,
        )
        return EventResult([candidate])

    def _calendar_upsert(self, source: str, operation: str, data: dict[str, object]) -> EventResult:
        event_id = str(data.get("id", ""))
        state = {**self.calendar_state.get(event_id, {}), **{key: value for key, value in data.items() if value not in (None, "")}}
        self.calendar_state[event_id] = state
        attendees = ", ".join(str(attendee) for attendee in state.get("attendees", []) if attendee) if isinstance(state.get("attendees"), list) else ""
        pieces = [str(state.get("title", "event")), f"starts {state.get('start', '')}", f"ends {state.get('end', '')}"]
        if state.get("location"):
            pieces.append(f"at {state['location']}")
        if attendees:
            pieces.append(f"with {attendees}")
        text = "calendar: " + ", ".join(pieces)
        candidate = self._attribute_candidate(source, "", text, text, AttrKind.APPOINTMENT, key=event_id, tier=Tier.DURABLE)
        return EventResult([candidate])

    def _calendar_cancel(self, source: str, operation: str, data: dict[str, object]) -> EventResult:
        event_id = str(data.get("id", ""))
        title = str(self.calendar_state.get(event_id, {}).get("title", event_id))
        text = f"calendar: {title} was cancelled"
        candidate = self._attribute_candidate(source, "", text, text, AttrKind.CANCELLATION, key=f"{event_id}:cancelled", tier=Tier.DURABLE)
        candidate.closes_attr_key = event_id
        return EventResult([candidate])

    def _rsvp(self, source: str, operation: str, data: dict[str, object]) -> EventResult:
        event_id = str(data.get("id", ""))
        title = str(self.calendar_state.get(event_id, {}).get("title", event_id))
        note = f" ({data['note']})" if data.get("note") else ""
        text = f"calendar: RSVP {data.get('response', '')} to {title}{note}"
        return EventResult([self._attribute_candidate(source, "", text, text, AttrKind.APPOINTMENT, key=f"{event_id}:rsvp", tier=Tier.PASSING)])

    def _doc(self, source: str, operation: str, data: dict[str, object]) -> EventResult:
        body = str(data.get("body") or data.get("append") or "")
        text = _safe_text(f"doc {data.get('id', '')} {data.get('title', '')}: {body}")[:MAX_BODY_CHARS]
        return EventResult([self._attribute_candidate(source, "", text, text, AttrKind.MESSAGE, key=f"doc:{data.get('id', '')}", tier=Tier.PASSING)])

    def _doc_comment(self, source: str, operation: str, data: dict[str, object]) -> EventResult:
        text = _safe_text(f"comment on doc {data.get('doc_id', '')} by {data.get('author', '')}: {data.get('text', '')}")[:MAX_BODY_CHARS]
        return EventResult([self._attribute_candidate(source, "", text, text, AttrKind.MESSAGE, key=None, tier=Tier.PASSING)])

    def _task(self, source: str, operation: str, data: dict[str, object]) -> EventResult:
        changes = ", ".join(f"{key}: {value}" for key, value in data.items() if key != "key" and isinstance(value, (str, int)))
        text = _safe_text(f"ticket {data.get('key', data.get('id', ''))} {changes}")[:MAX_BODY_CHARS]
        return EventResult([self._attribute_candidate(source, "", text, text, AttrKind.TODO, key=f"task:{data.get('key', data.get('id', ''))}", tier=Tier.PASSING)])

    def _task_comment(self, source: str, operation: str, data: dict[str, object]) -> EventResult:
        text = _safe_text(f"comment on ticket {data.get('key', '')}: {data.get('text') or data.get('comment', '')}")[:MAX_BODY_CHARS]
        return EventResult([self._attribute_candidate(source, "", text, text, AttrKind.MESSAGE, key=None, tier=Tier.PASSING)])

    def _reminder(self, source: str, operation: str, data: dict[str, object]) -> EventResult:
        text = _safe_text(f"reminder {data.get('text') or data.get('title', '')} at {data.get('at') or data.get('when') or data.get('due', '')}")
        return EventResult([self._attribute_candidate(source, "", text, text, AttrKind.TODO, key=f"reminder:{data.get('id', '')}", tier=Tier.PASSING)])

    def _reminder_done(self, source: str, operation: str, data: dict[str, object]) -> EventResult:
        key = f"reminder:{data.get('id', '')}"
        text = f"reminder {data.get('id', '')} was completed"
        candidate = self._attribute_candidate(source, "", text, text, AttrKind.CANCELLATION, key=f"{key}:done", tier=Tier.PASSING)
        candidate.closes_attr_key = key
        return EventResult([candidate])

    def _attribute_candidate(
        self, source: str, sender: str, object_text: str, quote: str, kind: AttrKind, key: str | None, tier: Tier
    ) -> CandidateFact:
        is_other_person = source == EventSource.INBOUND.value and bool(sender)
        subject_name = _display_name(sender) if is_other_person else None
        return CandidateFact(
            predicate=Predicate.ATTRIBUTE,
            object_text=object_text,
            quote=quote,
            domains=_event_domains(object_text, quote),
            tier=tier,
            subject_name=subject_name,
            attr_key=key or None,
            attr_kind=kind,
        )


def _event_domains(object_text: str, quote: str) -> list[Domain]:
    return domains_for(TEMPORAL_PATTERN, object_text, quote) or list(PREDICATE_DEFAULT_DOMAINS[Predicate.ATTRIBUTE])


def _safe_text(text: str) -> str:
    return WITHHELD_TEXT if INJECTION.search(text) else text.strip()


def _display_name(sender: str) -> str:
    local = sender.lstrip("@").split("@")[0]
    if "@" in sender and not sender.startswith("@"):
        return sender
    return " ".join(part.capitalize() for part in re.split(r"[._-]", local) if part)


def _event_text(source: str, operation: str, data: dict[str, object]) -> str:
    text = data.get("text") or data.get("subject") or data.get("title") or ""
    return f"[{source} {operation}] {text}".strip()
