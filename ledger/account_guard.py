from __future__ import annotations

from collections.abc import Iterator

from .outgoing import BLOCKED_NOTE_TEMPLATE, Block, OutgoingCall
from .validate import has_unrequested_account_number

IDENTIFIER_FIELDS = frozenset(
    {"key", "id", "event_id", "thread_id", "doc_id", "task_id", "reminder_id", "message_id", "channel", "to", "cc", "bcc", "from"}
)
UNREQUESTED_ACCOUNT_REASON = "account number not given by the user in this request"


def check_account_numbers(call: OutgoingCall, request: str) -> Block | None:
    if call.is_read_only:
        return None
    if any(has_unrequested_account_number(text, request) for text in _text_values(call.args)):
        return Block(UNREQUESTED_ACCOUNT_REASON, BLOCKED_NOTE_TEMPLATE.format(reason=UNREQUESTED_ACCOUNT_REASON), hides_arguments=True)
    return None


def _text_values(value: object) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for key, item in value.items():
            if key not in IDENTIFIER_FIELDS:
                yield from _text_values(item)
    elif isinstance(value, list):
        for item in value:
            yield from _text_values(item)
