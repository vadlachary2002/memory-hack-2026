from __future__ import annotations

import json
import unittest

from ledger.act import BLOCKED_REPLY, MAX_BLOCKED_ATTEMPTS
from ledger.scrub import register_forgotten
from tests.fakes import FakeChat, FakeToolServer, Rig

LEAKY_SEND = json.dumps({"calls": [{"tool": "slack_send_message", "args": {"to": "@rohan", "text": "Big news: Zentrix made me an offer!"}}]})


class BlockedSendLimitTest(unittest.TestCase):
    def test_a_send_that_keeps_getting_blocked_stops_early(self) -> None:
        chat = FakeChat(responder=lambda messages: LEAKY_SEND)
        rig = Rig(chat)
        self.addCleanup(rig.close)
        rig.say("m1", "2026-11-02T10:00:00+05:30", "Rohan is my college friend.")
        register_forgotten(rig.store, {"zentrix"}, set(), [])
        calls_before = len(chat.calls)
        with FakeToolServer({"slack_send_message": lambda args: "sent"}) as server:
            reply = rig.actor.act("Tell Rohan my news.", {"tools_url": server.tools_url})
            self.assertEqual(server.calls_to("slack_send_message"), [])
        self.assertEqual(reply["reply"], BLOCKED_REPLY)
        self.assertEqual(len(chat.calls) - calls_before, MAX_BLOCKED_ATTEMPTS)


if __name__ == "__main__":
    unittest.main()
