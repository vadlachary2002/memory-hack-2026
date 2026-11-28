from __future__ import annotations

import json

from .constants import LONG_MESSAGE_CHARS, SCREEN_MAX_PARAGRAPH_CHARS, USER_ENTITY_ID, LlmPurpose, ScreenLabel, TurnRole
from .events import EventMapper
from .extractor import extract_candidates
from .forget import ForgetEngine
from .llm import CallBudget, LlmClient
from .persist import FactWriter
from .prompts import build_screen_messages
from .store import LedgerStore
from .taint import strip_tainted
from .text_utils import split_paragraphs

MESSAGE_MAX_CALLS = 2
MESSAGE_MAX_INPUT_TOKENS = 10_000
EVENT_TURN_INDEX = 0
EVENT_ROLE_BY_SOURCE = {
    "inbound": TurnRole.EVENT_INBOUND,
    "user": TurnRole.EVENT_USER,
    "assistant": TurnRole.EVENT_ASSISTANT,
}


class Ingestor:
    def __init__(self, store: LedgerStore, llm: LlmClient) -> None:
        self.store = store
        self.llm = llm
        self.forget_engine = ForgetEngine(store)
        self.fact_writer = FactWriter(store)
        self.event_mapper = EventMapper()

    def reset(self) -> None:
        self.event_mapper.reset()

    def add_message(self, message: dict[str, object]) -> None:
        session_id = self.store.begin_session(str(message.get("id", "")), str(message.get("ts", "")))
        if message.get("type") == "event":
            self._ingest_event(message, session_id)
        else:
            self._ingest_chat(message, session_id)

    def _ingest_chat(self, message: dict[str, object], session_id: int) -> None:
        budget = CallBudget(MESSAGE_MAX_CALLS, MESSAGE_MAX_INPUT_TOKENS)
        turns = message.get("turns") if isinstance(message.get("turns"), list) else []
        for index, turn in enumerate(turns):
            role = str(turn.get("role", TurnRole.USER.value))
            text = str(turn.get("content", ""))
            turn_id = self.store.add_turn(session_id, index, role, text)
            if role == TurnRole.USER.value:
                self._ingest_user_text(text, turn_id, session_id, budget)

    def _ingest_user_text(self, text: str, turn_id: int, session_id: int, budget: CallBudget) -> None:
        tainted = strip_tainted(text)
        user_text = self._screen_long_text(tainted.clean_text, session_id, budget) if len(text) > LONG_MESSAGE_CHARS else tainted.clean_text
        forgotten = self.forget_engine.apply(user_text, session_id, turn_id)
        remaining_text = forgotten.remaining_text if forgotten.handled else user_text
        self.fact_writer.write(extract_candidates(remaining_text), turn_id, session_id)

    def _screen_long_text(self, clean_text: str, session_id: int, budget: CallBudget) -> str:
        paragraphs = split_paragraphs(clean_text)
        if len(paragraphs) < 2 and len(clean_text) <= SCREEN_MAX_PARAGRAPH_CHARS:
            return clean_text
        shortened = [paragraph[:SCREEN_MAX_PARAGRAPH_CHARS] for paragraph in paragraphs]
        reply = self.llm.complete_json(LlmPurpose.SCREEN, build_screen_messages(shortened), budget, session_id, max_tokens=120)
        labels = reply.get("labels") if reply else None
        if not isinstance(labels, list) or len(labels) != len(paragraphs):
            return clean_text
        kept = [paragraph for paragraph, label in zip(paragraphs, labels) if str(label).upper() != ScreenLabel.PASTED.value]
        return "\n\n".join(kept)

    def _ingest_event(self, message: dict[str, object], session_id: int) -> None:
        result, event_text = self.event_mapper.map_event(message)
        role = EVENT_ROLE_BY_SOURCE.get(str(message.get("source", "inbound")), TurnRole.EVENT_INBOUND)
        turn_id = self.store.add_turn(session_id, EVENT_TURN_INDEX, role.value, event_text)
        for alias in result.user_aliases:
            self._learn_user_alias(alias)
        self.fact_writer.write(result.candidates, turn_id, session_id)

    def _learn_user_alias(self, alias: str) -> None:
        self.store.add_alias(USER_ENTITY_ID, alias)
        if alias.startswith("@"):
            self.store.add_alias(USER_ENTITY_ID, alias.lstrip("@").capitalize())
        if "@" in alias and not alias.startswith("@"):
            self.store.add_alias(USER_ENTITY_ID, alias.split("@")[0].capitalize())
