"""Your memory system. This file is deliberately empty - the design is the competition.

The server loads this class and calls these four methods. Keep the signatures; everything
inside is yours. Any storage, any retrieval, any structure.

Every LLM call must go through the helper below, which uses OPENAI_BASE_URL /
OPENAI_API_KEY / MODEL from the environment. At evaluation those point at our proxy, which
allows one model, 8,000 input tokens per call, and a budget per message, question and job
(RULES.md section 5).
"""
from __future__ import annotations

import json
import os
import threading
import urllib.request

from ledger.act import Actor
from ledger.answer import Answerer
from ledger.ingest import Ingestor
from ledger.llm import LlmClient
from ledger.store import LedgerStore
from ledger.vectors import SHARED_EMBEDDER

BASE_URL = os.environ.get("OPENAI_BASE_URL", "https://openrouter.ai/api/v1").rstrip("/")
API_KEY = os.environ.get("OPENAI_API_KEY", "")
MODEL = os.environ.get("MODEL", "deepseek/deepseek-v4.1-flash")

# IMPORTANT - the allowed model is a reasoning model. If you call it with a small
# max_tokens it will spend the whole budget on reasoning and return EMPTY content.
# Our proxy sets reasoning effort to "none" for you, so through OPENAI_BASE_URL you get
# normal replies at any max_tokens. If you ever call OpenRouter directly in development,
# either pass reasoning={"effort": "none"} yourself or allow 1500+ max_tokens.



def llm(messages, max_tokens: int = 500, temperature: float = 0.0) -> str:
    """One chat completion through the allowed model. Do not call any other provider."""
    req = urllib.request.Request(
        f"{BASE_URL}/chat/completions",
        data=json.dumps({"model": MODEL, "messages": messages, "max_tokens": max_tokens,
                         "temperature": temperature, "reasoning": {"effort": "none"}}).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {API_KEY}"},
        method="POST")
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())["choices"][0]["message"]["content"] or ""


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
