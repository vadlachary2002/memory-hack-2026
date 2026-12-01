from __future__ import annotations

import json
import re
import time
import urllib.error
from collections.abc import Callable
from dataclasses import dataclass

from .chat_transport import ModelsUnavailable
from .constants import LlmPurpose
from .store import LedgerStore
from .text_utils import estimate_tokens

JSON_OBJECT = re.compile(r"\{.*\}", re.DOTALL)
MODEL_ENV_DEFAULT = "deepseek/deepseek-v4.1-flash"
RETRY_BACKOFF_SECONDS = 0.5
NO_RETRY_STATUSES = frozenset({413, 429})
EMPTY_COMPLETION_FAILURE = "empty completion"

ChatFunction = Callable[..., str]


@dataclass
class CallBudget:
    max_calls: int
    max_input_tokens: int
    calls_used: int = 0
    input_tokens_used: int = 0

    def allows(self, input_tokens: int) -> bool:
        return self.calls_used < self.max_calls and self.input_tokens_used + input_tokens <= self.max_input_tokens

    def spend(self, input_tokens: int) -> None:
        self.calls_used += 1
        self.input_tokens_used += input_tokens


class LlmClient:
    def __init__(self, store: LedgerStore, chat: ChatFunction, model: str = MODEL_ENV_DEFAULT) -> None:
        self.store = store
        self.chat = chat
        self.model = model
        self.last_failure: str | None = None

    def complete(
        self, purpose: LlmPurpose, messages: list[dict[str, str]], budget: CallBudget, session_id: int | None, max_tokens: int = 300,
        max_retries: int = 0,
    ) -> str | None:
        input_tokens = sum(estimate_tokens(message["content"]) for message in messages)
        self.last_failure = None
        for attempt in range(max_retries + 1):
            if not budget.allows(input_tokens):
                return None
            if attempt:
                time.sleep(RETRY_BACKOFF_SECONDS * attempt)
            budget.spend(input_tokens)
            text, is_final_failure = self._call_once(messages, max_tokens)
            self.store.log_llm_call(purpose, self.model, input_tokens, estimate_tokens(text or ""), session_id)
            if text or is_final_failure:
                return text
        return None

    def _call_once(self, messages: list[dict[str, str]], max_tokens: int) -> tuple[str | None, bool]:
        try:
            text = self.chat(messages, max_tokens=max_tokens, temperature=0.0)
        except urllib.error.HTTPError as error:
            self.last_failure = f"http {error.code}"
            return None, error.code in NO_RETRY_STATUSES
        except (urllib.error.URLError, TimeoutError, OSError, KeyError, ValueError, ModelsUnavailable) as error:
            self.last_failure = type(error).__name__
            return None, False
        if not text:
            self.last_failure = EMPTY_COMPLETION_FAILURE
        return text or None, False

    def complete_json(
        self, purpose: LlmPurpose, messages: list[dict[str, str]], budget: CallBudget, session_id: int | None, max_tokens: int = 300
    ) -> dict[str, object] | None:
        text = self.complete(purpose, messages, budget, session_id, max_tokens)
        return parse_json_object(text) if text else None


def parse_json_object(text: str) -> dict[str, object] | None:
    match = JSON_OBJECT.search(text)
    if match is None:
        return None
    try:
        parsed = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None
