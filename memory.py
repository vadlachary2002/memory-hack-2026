"""The memory system the server loads: ingest messages, answer questions, act through tools.

Every model call goes through `llm` below: Gemini through its OpenAI-compatible chat endpoint,
configured from GEMINI_BASE_URL / GEMINI_API_KEY / GEMINI_MODEL. The client adapts to
parameters a model does not accept. Every call still has
to fit the 8,000-token input cap and the per-message / per-question / per-job budgets.
"""
from __future__ import annotations

import os
import threading

from ledger.act import Actor
from ledger.answer import Answerer
from ledger.chat_transport import ChatTransport
from ledger.ingest import Ingestor
from ledger.llm import LlmClient
from ledger.store import LedgerStore
from ledger.vectors import SHARED_EMBEDDER

BASE_URL = os.environ.get("GEMINI_BASE_URL", "").rstrip("/")
API_KEY = os.environ.get("GEMINI_API_KEY", "")
MODEL = os.environ.get("GEMINI_MODEL", "")

REASONING_EFFORT = os.environ.get("REASONING_EFFORT", "none")
FALLBACK_MODELS = [model.strip() for model in os.environ.get("GEMINI_FALLBACK_MODELS", "").split(",") if model.strip()]

llm = ChatTransport(BASE_URL, API_KEY, MODEL, REASONING_EFFORT, FALLBACK_MODELS)


LEDGER_DB_PATH = os.environ.get("LEDGER_DB_PATH", "/tmp/ledger.sqlite3")


class MemorySystem:
    def __init__(self) -> None:
        self.store = LedgerStore(LEDGER_DB_PATH)
        self.llm_client = LlmClient(self.store, llm, MODEL)
        self.ingestor = Ingestor(self.store, self.llm_client)
        self.answerer = Answerer(self.store, self.llm_client)
        self.actor = Actor(self.store, self.llm_client)
        threading.Thread(target=SHARED_EMBEDDER.warm_up, daemon=True).start()

    def reset(self) -> None:
        """Wipe everything. Called once before a run starts."""
        self.store.reset()
        self.ingestor.reset()

    def add_message(self, message: dict) -> None:
        """Ingest one chat or event message into the ledger."""
        self.ingestor.add_message(message)

    def answer(self, question: str) -> dict:
        """Answer from recalled facts only; abstain when there is no source."""
        return self.answerer.answer(question)

    def act(self, request: str, world: dict) -> dict:
        """Run the request through a small tool loop guarded by remembered facts and standing rules."""
        return self.actor.act(request, world)
