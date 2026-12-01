from __future__ import annotations

import json
import socket
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass, field

REQUEST_TIMEOUT_SECONDS = 25
MAX_PARAMETER_ADAPTATIONS = 6
REASONING_EFFORT_FALLBACKS = ("none", "minimal", "low")
DEFAULT_REASONING_EFFORT = "none"
OVERLOAD_STATUSES = frozenset({429, 500, 503})
OVERLOAD_BACKOFF_SECONDS = 1.0
INVALID_ARGUMENT_MARKERS = ("invalid argument", "invalid_argument")
THINKING_HEADROOM_TOKENS = 1024
LENGTH_FINISH = "length"
NORMAL_FINISHES = frozenset({"stop", ""})


@dataclass
class _Adaptations:
    uses_completion_token_limit: bool = False
    drops_temperature: bool = False
    effort_index: int = 0
    drops_reasoning: bool = False


class ModelsUnavailable(RuntimeError):
    """Every configured model was overloaded, rate-limited or timed out."""


class FilteredReply(RuntimeError):
    """The model stopped for a non-normal reason and wrote nothing."""


@dataclass
class ChatTransport:
    """Gemini chat completions over its OpenAI-compatible endpoint, adapting to what each model accepts."""

    base_url: str
    api_key: str
    model: str
    reasoning_effort: str = DEFAULT_REASONING_EFFORT
    fallback_models: Sequence[str] = ()
    _adaptations: dict[str, _Adaptations] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def __call__(self, messages: list[dict[str, str]], max_tokens: int = 500, temperature: float = 0.0) -> str:
        last_error: Exception | None = None
        for model in self._models():
            for attempt in range(2):
                if attempt:
                    time.sleep(OVERLOAD_BACKOFF_SECONDS)
                try:
                    return self._call_model(model, messages, max_tokens, temperature)
                except urllib.error.HTTPError as error:
                    if error.code not in OVERLOAD_STATUSES:
                        raise
                    last_error = error
                except (TimeoutError, socket.timeout, urllib.error.URLError, FilteredReply) as error:
                    last_error = error
                    break
        raise ModelsUnavailable(f"no model answered: {last_error}")

    def _models(self) -> list[str]:
        return list(dict.fromkeys([self.model, *[model for model in self.fallback_models if model]]))

    def _call_model(self, model: str, messages: list[dict[str, str]], max_tokens: int, temperature: float) -> str:
        content, finish_reason = self._accepted_call(model, messages, max_tokens, temperature)
        if not content and finish_reason == LENGTH_FINISH:
            content, _ = self._accepted_call(model, messages, max_tokens + THINKING_HEADROOM_TOKENS, temperature)
        elif not content and finish_reason not in NORMAL_FINISHES and self._stop_sending_effort(model):
            content, finish_reason = self._accepted_call(model, messages, max_tokens, temperature)
        if not content and finish_reason not in NORMAL_FINISHES:
            raise FilteredReply(f"{model} stopped with {finish_reason}")
        return content

    def _stop_sending_effort(self, model: str) -> bool:
        adaptations = self._adaptations_for(model)
        with self._lock:
            if adaptations.drops_reasoning or self._current_effort(adaptations) is None:
                return False
            adaptations.drops_reasoning = True
            return True

    def _accepted_call(self, model: str, messages: list[dict[str, str]], max_tokens: int, temperature: float) -> tuple[str, str]:
        for _ in range(MAX_PARAMETER_ADAPTATIONS + 1):
            payload = self._payload(model, messages, max_tokens, temperature)
            try:
                return self._post(payload)
            except urllib.error.HTTPError as error:
                if error.code != 400 or not self._adapt_to(model, _error_text(error), payload):
                    raise
        raise ValueError(f"{model} kept rejecting request parameters")

    def _payload(self, model: str, messages: list[dict[str, str]], max_tokens: int, temperature: float) -> dict[str, object]:
        adaptations = self._adaptations_for(model)
        payload: dict[str, object] = {"model": model, "messages": messages}
        payload["max_completion_tokens" if adaptations.uses_completion_token_limit else "max_tokens"] = max_tokens
        if not adaptations.drops_temperature:
            payload["temperature"] = temperature
        effort = self._current_effort(adaptations)
        if effort is not None:
            payload["reasoning_effort"] = effort
        return payload

    def _adaptations_for(self, model: str) -> _Adaptations:
        with self._lock:
            return self._adaptations.setdefault(model, _Adaptations())

    def _current_effort(self, adaptations: _Adaptations) -> str | None:
        if adaptations.drops_reasoning or not self.reasoning_effort or self.reasoning_effort == "default":
            return None
        efforts = _efforts_from(self.reasoning_effort)
        return efforts[adaptations.effort_index] if adaptations.effort_index < len(efforts) else None

    def _post(self, payload: dict[str, object]) -> tuple[str, str]:
        request = urllib.request.Request(
            f"{self.base_url.rstrip('/')}/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
            choices = json.loads(response.read()).get("choices") or [{}]
        message = choices[0].get("message") or {}
        return str(message.get("content") or ""), str(choices[0].get("finish_reason") or "")

    def _adapt_to(self, model: str, error_text: str, payload: dict[str, object]) -> bool:
        lowered = error_text.lower()
        adaptations = self._adaptations_for(model)
        with self._lock:
            if "max_tokens" in lowered and "max_completion_tokens" in lowered and not adaptations.uses_completion_token_limit:
                adaptations.uses_completion_token_limit = True
                return True
            if "temperature" in lowered and not adaptations.drops_temperature:
                adaptations.drops_temperature = True
                return True
            mentions_reasoning = "reasoning" in lowered or "thinking" in lowered
            is_vague_rejection = any(marker in lowered for marker in INVALID_ARGUMENT_MARKERS)
            if "reasoning_effort" in payload and (mentions_reasoning or is_vague_rejection):
                adaptations.effort_index += 1
                adaptations.drops_reasoning = self._current_effort(adaptations) is None
                return True
        return False


def _efforts_from(requested: str) -> tuple[str, ...]:
    if requested in REASONING_EFFORT_FALLBACKS:
        return REASONING_EFFORT_FALLBACKS[REASONING_EFFORT_FALLBACKS.index(requested):]
    return (requested,)


def _error_text(error: urllib.error.HTTPError) -> str:
    try:
        return error.read().decode(errors="replace")[:600]
    except OSError:
        return ""
