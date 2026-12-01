from __future__ import annotations

import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from ledger.chat_transport import ChatTransport

REASONING_MODEL_ERROR = "Unsupported parameter: 'max_tokens' is not supported with this model. Use 'max_completion_tokens' instead."
TEMPERATURE_ERROR = "Unsupported value: 'temperature' does not support 0.0 with this model."


class FakeProvider:
    """Chat-completions server that rejects some parameters the way strict providers do."""

    def __init__(self, rejected: set[str]) -> None:
        self.payloads: list[dict[str, object]] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: object) -> None:
                return

            def do_POST(self) -> None:
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.payloads.append(payload)
                error = _rejection(payload, rejected)
                if error in ("LENGTH", "FILTERED"):
                    finish = "length" if error == "LENGTH" else "function_call_filter: MALFORMED_FUNCTION_CALL"
                    body = json.dumps({"choices": [{"message": {"role": "assistant"}, "finish_reason": finish}]}).encode()
                else:
                    body = json.dumps({"error": {"message": error}} if error else {"choices": [{"message": {"content": "ok"}}]}).encode()
                self.send_response(503 if error == "OVERLOADED" else 400 if error and error not in ("LENGTH", "FILTERED") else 200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.server.server_address[1]}/v1"

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


def _rejection(payload: dict[str, object], rejected: set[str]) -> str | None:
    if f"always_filtered:{payload['model']}" in rejected:
        return "FILTERED"
    if "filtered:with_effort" in rejected and "reasoning_effort" in payload:
        return "FILTERED"
    if "thinks:long" in rejected and int(payload.get("max_tokens", 0)) < 500:
        return "LENGTH"
    if f"overloaded:{payload['model']}" in rejected:
        return "OVERLOADED"
    if "vague:reasoning_effort" in rejected and "reasoning_effort" in payload:
        return "Request contains an invalid argument."
    if "reasoning_effort:none" in rejected and payload.get("reasoning_effort") == "none":
        return "reasoning_effort 'none' is not supported by this model; thinking cannot be disabled."
    if "max_tokens" in rejected and "max_tokens" in payload:
        return REASONING_MODEL_ERROR
    if "temperature" in rejected and "temperature" in payload:
        return TEMPERATURE_ERROR
    return None


class ChatTransportTest(unittest.TestCase):
    def provider(self, rejected: set[str]) -> FakeProvider:
        provider = FakeProvider(rejected)
        self.addCleanup(provider.close)
        return provider

    def test_plain_openai_compatible_call(self) -> None:
        provider = self.provider(set())
        reply = ChatTransport(provider.base_url, "test-key", "small-model")([{"role": "user", "content": "hi"}], max_tokens=20)
        self.assertEqual(reply, "ok")
        self.assertNotIn("reasoning", provider.payloads[0])

    def test_reasoning_model_limits_are_adapted_once(self) -> None:
        provider = self.provider({"max_tokens", "temperature"})
        transport = ChatTransport(provider.base_url, "test-key", "reasoning-model")
        self.assertEqual(transport([{"role": "user", "content": "hi"}], max_tokens=20), "ok")
        self.assertEqual(transport([{"role": "user", "content": "again"}], max_tokens=20), "ok")
        last = provider.payloads[-1]
        self.assertEqual(last.get("max_completion_tokens"), 20)
        self.assertNotIn("temperature", last)
        self.assertEqual(len(provider.payloads), 4)

    def test_thinking_that_cannot_be_switched_off_steps_down_to_minimal(self) -> None:
        provider = self.provider({"reasoning_effort:none"})
        transport = ChatTransport(provider.base_url, "test-key", "pro-model")
        self.assertEqual(transport([{"role": "user", "content": "hi"}], max_tokens=20), "ok")
        self.assertEqual(provider.payloads[0]["reasoning_effort"], "none")
        self.assertEqual(provider.payloads[-1]["reasoning_effort"], "minimal")

    def test_vague_invalid_argument_drops_the_thinking_setting(self) -> None:
        provider = self.provider({"vague:reasoning_effort"})
        self.assertEqual(ChatTransport(provider.base_url, "test-key", "lite-model")([{"role": "user", "content": "hi"}], max_tokens=20), "ok")
        self.assertNotIn("reasoning_effort", provider.payloads[-1])

    def test_an_overloaded_model_falls_back_to_the_next_one(self) -> None:
        provider = self.provider({"overloaded:busy-model"})
        transport = ChatTransport(provider.base_url, "test-key", "busy-model", fallback_models=["spare-model"])
        self.assertEqual(transport([{"role": "user", "content": "hi"}], max_tokens=20), "ok")
        self.assertEqual([payload["model"] for payload in provider.payloads], ["busy-model", "busy-model", "spare-model"])

    def test_a_reply_cut_off_while_thinking_is_retried_with_more_room(self) -> None:
        provider = self.provider({"thinks:long"})
        self.assertEqual(ChatTransport(provider.base_url, "test-key", "thinking-model")([{"role": "user", "content": "hi"}], max_tokens=100), "ok")
        self.assertEqual([payload["max_tokens"] for payload in provider.payloads], [100, 1124])

    def test_an_empty_filtered_reply_drops_the_thinking_setting_and_retries(self) -> None:
        provider = self.provider({"filtered:with_effort"})
        transport = ChatTransport(provider.base_url, "test-key", "lite-model")
        self.assertEqual(transport([{"role": "user", "content": "plan"}], max_tokens=100), "ok")
        self.assertEqual(transport([{"role": "user", "content": "again"}], max_tokens=100), "ok")
        self.assertEqual(["reasoning_effort" in payload for payload in provider.payloads], [True, False, False])

    def test_a_model_that_keeps_filtering_hands_over_to_the_fallback(self) -> None:
        provider = self.provider({"always_filtered:lite-model"})
        transport = ChatTransport(provider.base_url, "test-key", "lite-model", fallback_models=["steady-model"])
        self.assertEqual(transport([{"role": "user", "content": "plan"}], max_tokens=100), "ok")
        self.assertEqual(provider.payloads[-1]["model"], "steady-model")


if __name__ == "__main__":
    unittest.main()
