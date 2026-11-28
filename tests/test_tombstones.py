from __future__ import annotations

import json
import os
import tempfile
import unittest

from ledger.constants import REDACTED_MARKER
from ledger.scrub import find_forgotten, register_forgotten, scrub_text
from ledger.store import LedgerStore
from tests.fakes import FakeChat, FakeToolServer, Rig

FORGOTTEN_NAME = "Zentrix"
NOW = "2026-11-03T21:15:00+05:30"


def _call(tool: str, **args: object) -> str:
    return json.dumps({"calls": [{"tool": tool, "args": args}]})


def _final(text: str) -> str:
    return json.dumps({"final": text})


class DigestStorageTest(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.store = LedgerStore(os.path.join(self.directory.name, "a.db"))
        self.store.reset()

    def tearDown(self) -> None:
        self.store.close()
        self.directory.cleanup()

    def test_stored_digests_are_not_plaintext(self) -> None:
        register_forgotten(self.store, {"Zentrix"}, {"Priya Sharma"}, ["Zentrix offered me a role."])
        stored = " ".join(row[0] for row in self.store.connection.execute("SELECT digest FROM scrub_digests"))
        self.assertNotIn("zentrix", stored.lower())
        self.assertNotIn("priya", stored.lower())

    def test_names_and_aliases_are_redacted_word_by_word(self) -> None:
        register_forgotten(self.store, set(), {"Priya Sharma", "Priyanka"}, [])
        cleaned = scrub_text(self.store, "Ping priya about it, and tell Priyanka too. Sharma agreed.")
        self.assertNotIn("riya", cleaned)
        self.assertNotIn("harma", cleaned)
        self.assertIn(REDACTED_MARKER, cleaned)

    def test_text_without_forgotten_content_is_untouched(self) -> None:
        register_forgotten(self.store, {"Zentrix"}, set(), [])
        self.assertEqual(scrub_text(self.store, "Lunch with Kavya at noon"), "Lunch with Kavya at noon")

    def test_find_forgotten_walks_nested_arguments(self) -> None:
        register_forgotten(self.store, {"Zentrix"}, set(), [])
        self.assertTrue(find_forgotten(self.store, {"to": ["a@x.com"], "body": {"parts": ["hello", "re: ZENTRIX offer"]}}))
        self.assertFalse(find_forgotten(self.store, {"to": ["a@x.com"], "body": {"parts": ["hello"]}}))

    def test_salt_differs_per_database_and_per_reset(self) -> None:
        register_forgotten(self.store, {"Zentrix"}, set(), [])
        first = {row[0] for row in self.store.connection.execute("SELECT digest FROM scrub_digests")}
        other = LedgerStore(os.path.join(self.directory.name, "b.db"))
        other.reset()
        register_forgotten(other, {"Zentrix"}, set(), [])
        second = {row[0] for row in other.connection.execute("SELECT digest FROM scrub_digests")}
        self.assertTrue(first and second)
        self.assertFalse(first & second)
        self.store.reset()
        register_forgotten(self.store, {"Zentrix"}, set(), [])
        third = {row[0] for row in self.store.connection.execute("SELECT digest FROM scrub_digests")}
        self.assertFalse(first & third)

    def test_salt_is_not_a_fixed_constant_in_source(self) -> None:
        import ledger.scrub as scrub_module

        self.assertFalse(hasattr(scrub_module, "DIGEST_SALT"))


class OutgoingAndIncomingScrubTest(unittest.TestCase):
    def setUp(self) -> None:
        self.rig = Rig()
        self.rig.say("m1", "2026-11-02T22:35:00+05:30", f"Random thing - I've been looking at a job offer from {FORGOTTEN_NAME}.")
        self.rig.say("m2", NOW, "Actually forget what I told you about the job offer. Please don't keep that anywhere.")

    def tearDown(self) -> None:
        self.rig.close()

    def _tools(self) -> dict[str, object]:
        return {
            "slack_read_channel": lambda args: [{"from": "sam", "text": f"Did you accept the {FORGOTTEN_NAME} offer?"}],
            "slack_send_message": lambda args: {"ok": True},
            "docs_create": lambda args: {"ok": True},
            "email_send": lambda args: {"ok": True},
        }

    def test_tool_results_are_redacted_before_the_model_sees_them(self) -> None:
        responses = [_call("slack_read_channel", channel="general"), _final("done")]
        self.rig.chat.responder = lambda messages: responses.pop(0)
        self.rig.chat.calls.clear()
        with FakeToolServer(self._tools()) as server:
            self.rig.actor.act("Check general", {"tools_url": server.tools_url})
        second_prompt = "\n".join(message["content"] for message in self.rig.chat.calls[1])
        self.assertNotIn(FORGOTTEN_NAME, second_prompt)
        self.assertIn(REDACTED_MARKER, second_prompt)

    def test_outgoing_write_with_forgotten_name_never_reaches_the_server(self) -> None:
        responses = [_call("slack_send_message", channel="general", text=f"Thinking about {FORGOTTEN_NAME}"), _final("ok")]
        self.rig.chat.responder = lambda messages: responses.pop(0)
        with FakeToolServer(self._tools()) as server:
            result = self.rig.actor.act("Tell the team", {"tools_url": server.tools_url})
            self.assertEqual(server.calls_to("slack_send_message"), [])
        self.assertTrue(any(step.get("reason") == "forgotten content" for step in result["trace"] if step["step"] == "blocked"))

    def test_unlisted_write_tools_are_scanned_too(self) -> None:
        responses = [_call("docs_create", title="Notes", body={"sections": [f"about {FORGOTTEN_NAME}"]}), _final("ok")]
        self.rig.chat.responder = lambda messages: responses.pop(0)
        with FakeToolServer(self._tools()) as server:
            self.rig.actor.act("Write notes", {"tools_url": server.tools_url})
            self.assertEqual(server.calls_to("docs_create"), [])

    def test_clean_write_still_goes_through(self) -> None:
        responses = [_call("slack_send_message", channel="general", text="Lunch at noon?"), _final("sent")]
        self.rig.chat.responder = lambda messages: responses.pop(0)
        with FakeToolServer(self._tools()) as server:
            self.rig.actor.act("Ask about lunch", {"tools_url": server.tools_url})
            self.assertEqual(len(server.calls_to("slack_send_message")), 1)


if __name__ == "__main__":
    unittest.main()
