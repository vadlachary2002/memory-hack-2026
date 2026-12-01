from __future__ import annotations

import json
import unittest

from ledger.agent_log import action_summary
from ledger.query import parse_question
from ledger.recall import Recaller
from tests.fakes import FakeChat, FakeToolServer, Rig

SEND = json.dumps({"calls": [{"tool": "slack_send_message", "args": {"to": "@kavya", "text": "Running 15 mins late for badminton"}}]})
DONE = json.dumps({"final": "Told Kavya you're running late."})


class AgentLogTest(unittest.TestCase):
    def test_summary_names_the_tool_and_the_key_fields(self) -> None:
        summary = action_summary("calendar_create_event", {"title": "Gym", "start": "2026-11-09T19:00", "ignored": "x"})
        self.assertEqual(summary, "Assistant did calendar_create_event: title Gym; start 2026-11-09T19:00")

    def test_a_sent_message_is_remembered_and_can_be_recalled(self) -> None:
        rig = Rig(FakeChat(responder=lambda messages: '{"facts": []}'))
        self.addCleanup(rig.close)
        rig.say("m1", "2026-11-02T18:00:00+05:30", "Kavya is my badminton partner.")
        replies = iter([SEND, DONE])
        rig.chat.responder = lambda messages: next(replies, DONE)
        with FakeToolServer({"slack_send_message": lambda args: {"ok": True}}) as server:
            rig.actor.act("Tell Kavya I'll be 15 mins late.", {"tools_url": server.tools_url})
        lines = Recaller(rig.store).recall(parse_question("Did you tell Kavya I was running late?", rig.store), 3000).lines
        self.assertTrue(any("Assistant did slack_send_message" in line and "badminton" in line for line in lines))


if __name__ == "__main__":
    unittest.main()
