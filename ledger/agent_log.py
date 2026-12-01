from __future__ import annotations

from .constants import MAX_OBJECT_CHARS, USER_ENTITY_ID, AttrKind, Domain, Predicate, Tier, TurnRole
from .persist import encode_attr_key
from .store import LedgerStore

SUMMARY_FIELDS = ("to", "channel", "title", "start", "end", "send_at", "event_id", "due", "subject", "text", "body")
FIELD_VALUE_CHARS = 160


def record_action(store: LedgerStore, tool: str, args: dict[str, object]) -> int | None:
    """Remember a write the assistant made, as an assistant turn plus an agent_action fact."""
    session_id = store.latest_session_id()
    if not session_id:
        return None
    summary = action_summary(tool, args)
    turn_id = store.add_turn(session_id, store.next_turn_index(session_id), TurnRole.ASSISTANT.value, summary)
    return store.insert_fact(
        USER_ENTITY_ID, Predicate.ATTRIBUTE.value, encode_attr_key(AttrKind.AGENT_ACTION, f"{tool}_{turn_id}"),
        summary[:MAX_OBJECT_CHARS], None, summary, turn_id, session_id, [Domain.GENERAL.value], Tier.PASSING,
    )


def action_summary(tool: str, args: dict[str, object]) -> str:
    """One line saying what the assistant did, e.g. "Assistant did slack_send_message: to @kavya; text running late"."""
    parts = [f"{name} {str(args[name])[:FIELD_VALUE_CHARS]}" for name in SUMMARY_FIELDS if args.get(name)]
    return f"Assistant did {tool}: {'; '.join(parts)}" if parts else f"Assistant did {tool}"
