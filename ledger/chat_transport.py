from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from dataclasses import dataclass, field

OPENROUTER_HOST_MARKER = "openrouter.ai"
REQUEST_TIMEOUT_SECONDS = 60
MAX_PARAMETER_ADAPTATIONS = 6
REASONING_EFFORT_FALLBACKS = ("none", "minimal", "low")
DEFAULT_REASONING_EFFORT = "none"


@dataclass
class _Adaptations:
    uses_completion_token_limit: bool = False
    drops_temperature: bool = False
    effort_index: int = 0
    drops_reasoning: bool = False


@dataclass
class ChatTransport:
    """OpenAI-compatible chat completions (OpenAI, Gemini, OpenRouter) that adapt to what a model accepts."""

    base_url: str
    api_key: str
    model: str
    reasoning_effort: str = DEFAULT_REASONING_EFFORT
    _adaptations: _Adaptations = field(default_factory=_Adaptations)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def __call__(self, messages: list[dict[str, str]], max_tokens: int = 500, temperature: float = 0.0) -> str:
        for _ in range(MAX_PARAMETER_ADAPTATIONS + 1):
            payload = self._payload(messages, max_tokens, temperature)
            try:
                return self._post(payload)
            except urllib.error.HTTPError as error:
                if error.code != 400 or not self._adapt_to(_error_text(error)):
                    raise
        raise RuntimeError("model kept rejecting request parameters")

    def _payload(self, messages: list[dict[str, str]], max_tokens: int, temperature: float) -> dict[str, object]:
        adaptations = self._adaptations
        payload: dict[str, object] = {"model": self.model, "messages": messages}
        payload["max_completion_tokens" if adaptations.uses_completion_token_limit else "max_tokens"] = max_tokens
        if not adaptations.drops_temperature:
            payload["temperature"] = temperature
        effort = self._current_effort()
        if effort is not None and OPENROUTER_HOST_MARKER in self.base_url:
            payload["reasoning"] = {"effort": effort}
        elif effort is not None:
            payload["reasoning_effort"] = effort
        return payload

    def _current_effort(self) -> str | None:
        adaptations = self._adaptations
        if adaptations.drops_reasoning or not self.reasoning_effort or self.reasoning_effort == "default":
            return None
        efforts = _efforts_from(self.reasoning_effort)
        return efforts[adaptations.effort_index] if adaptations.effort_index < len(efforts) else None

    def _post(self, payload: dict[str, object]) -> str:
        request = urllib.request.Request(
            f"{self.base_url.rstrip('/')}/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
            return json.loads(response.read())["choices"][0]["message"]["content"] or ""

    def _adapt_to(self, error_text: str) -> bool:
        lowered = error_text.lower()
        with self._lock:
            adaptations = self._adaptations
            if "max_tokens" in lowered and "max_completion_tokens" in lowered and not adaptations.uses_completion_token_limit:
                adaptations.uses_completion_token_limit = True
                return True
            if "temperature" in lowered and not adaptations.drops_temperature:
                adaptations.drops_temperature = True
                return True
            if ("reasoning" in lowered or "thinking" in lowered) and not adaptations.drops_reasoning:
                adaptations.effort_index += 1
                adaptations.drops_reasoning = self._current_effort() is None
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
