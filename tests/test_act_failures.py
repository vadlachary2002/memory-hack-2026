from __future__ import annotations

import io
import json
import unittest
import urllib.error
from unittest import mock

from ledger.chat_transport import ChatTransport
from ledger.act import NOT_COMPLETED_REPLY
from ledger.constants import LlmPurpose
from ledger.llm import CallBudget
from tests.fakes import FakeToolServer, Rig

SLEEP_PATCH = "ledger.llm.time.sleep"
TRUNCATED_PLAN = '{"calls": [{"tool": "calendar_create_event", "args": {"title": "1:1", "sta'
TOOLS = {"slack_read_channel": lambda args: [], "slack_send_message": lambda args: {"ok": True}}
RETRIES_ON_JOB = 2
THROTTLED_STATUS = 429


def _call(tool: str, **args: object) -> str:
    return json.dumps({"calls": [{"tool": tool, "args": args}]})


def _final(text: str) -> str:
    return json.dumps({"final": text})


def _unavailable() -> urllib.error.URLError:
    return urllib.error.URLError("connection refused")


def _throttled() -> urllib.error.HTTPError:
    return urllib.error.HTTPError("http://gateway/v1", THROTTLED_STATUS, "Too Many Requests", {}, io.BytesIO(b""))


class Scripted:
    def __init__(self, *steps: object) -> None:
        self.steps = list(steps)

    def __call__(self, messages: list[dict[str, str]]) -> str:
        step = self.steps.pop(0)
        if isinstance(step, Exception):
            raise step
        return str(step)


class ActRig(unittest.TestCase):
    def setUp(self) -> None:
        self.rig = Rig()
        patcher = mock.patch(SLEEP_PATCH)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self.rig.close)

    def run_job(self, *steps: object) -> dict[str, object]:
        self.rig.chat.responder = Scripted(*steps)
        with FakeToolServer(TOOLS) as server:
            return self.rig.actor.act("Do the thing", {"tools_url": server.tools_url})


class RetryTest(ActRig):
    def test_failed_calls_are_retried_twice_and_the_job_then_continues(self) -> None:
        result = self.run_job(_unavailable(), _unavailable(), _final("All set."))
        self.assertEqual(result["reply"], "All set.")
        self.assertEqual(len(self.rig.chat.calls), RETRIES_ON_JOB + 1)

    def test_empty_completion_counts_as_a_failure_and_is_retried(self) -> None:
        result = self.run_job("", _final("Done and dusted."))
        self.assertEqual(result["reply"], "Done and dusted.")
        self.assertEqual(len(self.rig.chat.calls), 2)

    def test_gives_up_after_two_retries_with_a_plain_not_completed_reply(self) -> None:
        result = self.run_job(_unavailable(), _unavailable(), _unavailable())
        self.assertEqual(result["reply"], NOT_COMPLETED_REPLY)
        self.assertIn("not completed", str(result["reply"]))
        self.assertEqual(len(self.rig.chat.calls), RETRIES_ON_JOB + 1)
        unavailable = [step for step in result["trace"] if step["step"] == "llm-unavailable"]
        self.assertEqual([step["reason"] for step in unavailable], ["URLError"])

    def test_half_done_job_says_what_was_done_and_that_the_rest_was_not(self) -> None:
        result = self.run_job(_call("slack_send_message", channel="general", text="Lunch at noon?"), _unavailable(), _unavailable(), _unavailable())
        reply = str(result["reply"])
        self.assertIn("Lunch at noon?", reply)
        self.assertIn("not completed", reply)
        self.assertFalse(reply.startswith("Done"))

    def test_a_throttled_call_is_not_retried(self) -> None:
        result = self.run_job(_throttled())
        self.assertEqual(len(self.rig.chat.calls), 1)
        self.assertEqual(result["reply"], NOT_COMPLETED_REPLY)

    def test_retries_never_go_beyond_the_call_budget(self) -> None:
        self.rig.chat.responder = Scripted(_unavailable(), _unavailable(), _unavailable())
        budget = CallBudget(max_calls=2, max_input_tokens=10_000)
        reply = self.rig.llm.complete(LlmPurpose.ACT, [{"role": "user", "content": "x"}], budget, None, max_retries=RETRIES_ON_JOB)
        self.assertIsNone(reply)
        self.assertEqual(len(self.rig.chat.calls), 2)


class ReasoningOffTest(unittest.TestCase):
    def test_request_asks_the_gateway_to_turn_reasoning_off(self) -> None:
        sent: list[dict[str, object]] = []

        class FakeResponse:
            def __enter__(self) -> FakeResponse:
                return self

            def __exit__(self, *exc: object) -> None:
                return None

            def read(self) -> bytes:
                return json.dumps({"choices": [{"message": {"content": "hi"}}]}).encode()

        def fake_urlopen(request: object, timeout: float = 0) -> FakeResponse:
            sent.append(json.loads(request.data))
            return FakeResponse()

        transport = ChatTransport("https://gemini.test/v1beta/openai", "test-key", "some-model")
        with mock.patch("ledger.chat_transport.urllib.request.urlopen", fake_urlopen):
            self.assertEqual(transport([{"role": "user", "content": "x"}], max_tokens=10), "hi")
        self.assertEqual(sent[0]["reasoning_effort"], "none")


class PlanParsingTest(ActRig):
    def test_unparseable_plan_is_retried_once_with_a_hint(self) -> None:
        result = self.run_job(TRUNCATED_PLAN, _final("Booked."))
        self.assertEqual(result["reply"], "Booked.")
        self.assertEqual(len(self.rig.chat.calls), 2)
        second_prompt = "\n".join(message["content"] for message in self.rig.chat.calls[1])
        self.assertIn("not valid JSON", second_prompt)

    def test_two_unparseable_plans_give_the_plain_fallback_never_the_json(self) -> None:
        result = self.run_job(TRUNCATED_PLAN, TRUNCATED_PLAN)
        self.assertEqual(result["reply"], NOT_COMPLETED_REPLY)
        self.assertEqual(len(self.rig.chat.calls), 2)

    def test_plain_language_reply_after_a_failed_retry_is_returned_as_is(self) -> None:
        result = self.run_job("Sure, I'll look into it.", "Sure, I'll look into it.")
        self.assertEqual(result["reply"], "Sure, I'll look into it.")

    def test_final_reply_containing_internal_json_is_replaced(self) -> None:
        result = self.run_job(_final('{"calls": [{"tool": "x"}]}'))
        self.assertEqual(result["reply"], NOT_COMPLETED_REPLY)

    def test_final_reply_starting_with_a_bracket_is_replaced(self) -> None:
        result = self.run_job(_final("[1, 2, 3]"))
        self.assertEqual(result["reply"], NOT_COMPLETED_REPLY)

    def test_final_reply_starting_with_a_brace_is_replaced(self) -> None:
        result = self.run_job(_final("{not really}"))
        self.assertEqual(result["reply"], NOT_COMPLETED_REPLY)

    def test_normal_final_reply_is_untouched(self) -> None:
        result = self.run_job(_final("I booked the 1:1 for 3 pm."))
        self.assertEqual(result["reply"], "I booked the 1:1 for 3 pm.")


if __name__ == "__main__":
    unittest.main()
