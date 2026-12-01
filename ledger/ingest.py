from __future__ import annotations

import json

from .confidential import ConfidentialityEngine
from .constants import USER_ENTITY_ID, TurnRole
from .corrections import apply_corrections
from .events import EventMapper
from .forget import ForgetEngine
from .gate import gate_text
from .llm import CallBudget, LlmClient
from .persist import FactWriter
from .llm_extract import extract_with_model
from .screen import SCREEN_MIN_CHARS, screen_pasted_text
from .state import rebuild_state
from .store import LedgerStore
from .taint import strip_tainted
from .validate import Rejection, filter_candidates
from .text_utils import is_small_talk

PREVIOUS_CONTEXT_CHARS = 300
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
        self.confidentiality = ConfidentialityEngine(store)
        self.event_mapper = EventMapper()
        self.rejections: list[Rejection] = []

    def reset(self) -> None:
        self.event_mapper.reset()
        self.rejections.clear()

    def add_message(self, message: dict[str, object]) -> None:
        session_id = self.store.begin_session(str(message.get("id", "")), str(message.get("ts", "")))
        if message.get("type") == "event":
            self._ingest_event(message, session_id)
        else:
            self._ingest_chat(message, session_id)
        rebuild_state(self.store)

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
        user_text = tainted.clean_text
        forgotten = self.forget_engine.apply(user_text, session_id, turn_id, self.llm, budget)
        remaining_text = forgotten.remaining_text if forgotten.handled else user_text
        remaining_text = apply_corrections(remaining_text)
        if not tainted.is_tainted and len(remaining_text) > SCREEN_MIN_CHARS:
            remaining_text = screen_pasted_text(self.llm, remaining_text, session_id, budget)
        scanned = self.confidentiality.scan(remaining_text)
        gated_text = gate_text(scanned.clean_text).clean_text
        if not is_small_talk(gated_text):
            self._extract_and_write(gated_text, turn_id, session_id, budget)
        self.confidentiality.apply(scanned, turn_id)

    def _extract_and_write(self, gated_text: str, turn_id: int, session_id: int, budget: CallBudget) -> None:
        candidates = extract_with_model(self.llm, gated_text, session_id, budget, self._previous_message_context(turn_id))
        accepted, rejections = filter_candidates(candidates, gated_text)
        self.rejections.extend(rejections)
        self.fact_writer.write(accepted, turn_id, session_id)

    def _previous_message_context(self, turn_id: int) -> str:
        previous_id = self.store.previous_user_turn_id(turn_id)
        previous = self.store.get_turn(previous_id) if previous_id else None
        if previous is None:
            return ""
        return gate_text(strip_tainted(previous["text"]).clean_text).clean_text[:PREVIOUS_CONTEXT_CHARS]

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
