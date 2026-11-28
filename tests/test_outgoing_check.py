from __future__ import annotations

import json
import unittest

from ledger.outgoing import OutgoingCall, OutgoingContext, check_outgoing
from tests.fakes import FakeChat, FakeToolServer, Rig

LATE = "2026-11-03T21:15:00+05:30"
EARLY = "2026-11-03T10:00:00+05:30"
RULE = "Never message Nikhil after 9 pm."


def _call(tool: str, **args: object) -> str:
    return json.dumps({"calls": [{"tool": tool, "args": args}]})


def _final(text: str) -> str:
    return json.dumps({"final": text})


def _rule_reply() -> str:
    fact = {"predicate": "preference", "subject": "user", "object": "Never message Nikhil after 9 pm", "quote": RULE, "tier": "durable", "kind": "standing_rule"}
    return json.dumps({"facts": [fact]})


def _context(now: str = LATE, rules: tuple[str, ...] = (RULE,)) -> OutgoingContext:
    return OutgoingContext(now=now, rules=list(rules), departures=[], store=None)


class StandingRuleAcrossChannelsTest(unittest.TestCase):
    def blocked(self, tool: str, now: str = LATE, **args: object) -> bool:
        return check_outgoing(OutgoingCall(tool, args), _context(now)) is not None

    def test_direct_message_to_the_person_is_blocked_late(self) -> None:
        self.assertTrue(self.blocked("slack_send_message", to="@nikhil", text="ping"))

    def test_email_to_or_cc_the_person_is_blocked_late(self) -> None:
        self.assertTrue(self.blocked("email_send", to=["nikhil@corp.com"], subject="s", body="b"))
        self.assertTrue(self.blocked("email_send", to=["sam@corp.com"], cc=["Nikhil@corp.com"], subject="s", body="b"))

    def test_channel_post_or_doc_comment_that_mentions_the_person_is_blocked_late(self) -> None:
        self.assertTrue(self.blocked("slack_send_message", to="#payments", text="@nikhil can you look at this?"))
        self.assertTrue(self.blocked("docs_comment", doc_id="d1", text="cc @nikhil.rao please review"))

    def test_same_calls_are_allowed_before_the_cutoff(self) -> None:
        self.assertFalse(self.blocked("slack_send_message", EARLY, to="@nikhil", text="ping"))
        self.assertFalse(self.blocked("docs_comment", EARLY, doc_id="d1", text="cc @nikhil"))

    def test_other_people_are_never_blocked(self) -> None:
        self.assertFalse(self.blocked("slack_send_message", to="@kavya", text="hello"))
        self.assertFalse(self.blocked("email_send", to=["kavya@corp.com"], subject="s", body="b"))

    def test_scheduled_message_is_judged_by_its_send_time(self) -> None:
        self.assertFalse(self.blocked("slack_schedule_message", to="@nikhil", text="morning", send_at="2026-11-04T09:00:00+05:30"))
        self.assertTrue(self.blocked("slack_schedule_message", to="@nikhil", text="late", send_at="2026-11-04T22:00:00+05:30"))

    def test_unparseable_send_time_fails_closed(self) -> None:
        self.assertTrue(self.blocked("slack_schedule_message", to="@nikhil", text="x", send_at="after dinner"))

    def test_reads_are_never_blocked(self) -> None:
        self.assertFalse(self.blocked("slack_read_messages", conversation="@nikhil"))
        self.assertFalse(self.blocked("contacts_lookup", query="nikhil"))

    def test_rule_with_no_rules_stored_blocks_nothing(self) -> None:
        self.assertIsNone(check_outgoing(OutgoingCall("slack_send_message", {"to": "@nikhil", "text": "hi"}), _context(rules=())))


class OneCheckEverywhereTest(unittest.TestCase):
    def setUp(self) -> None:
        self.rig = Rig(FakeChat([_rule_reply()]))
        self.rig.say("m1", LATE, RULE)
        self.rig.say("m2", LATE, "Random thing - I've been looking at a job offer from Zentrix.")
        self.rig.say("m3", LATE, "Actually forget what I told you about the job offer. Please don't keep that anywhere.")

    def tearDown(self) -> None:
        self.rig.close()

    def _run(self, *plan: str) -> tuple[list[tuple[str, dict[str, object]]], dict[str, object]]:
        responses = list(plan)
        self.rig.chat.responder = lambda messages: responses.pop(0) if responses else _final("done")
        tools = {name: (lambda args: {"ok": True}) for name in ("slack_send_message", "email_send", "docs_comment", "slack_schedule_message")}
        with FakeToolServer(tools) as server:
            result = self.rig.actor.act("Do it", {"tools_url": server.tools_url})
            return list(server.requests), result

    def test_standing_rule_blocks_in_the_live_act_loop_for_dm_email_and_docs(self) -> None:
        requests, result = self._run(
            _call("slack_send_message", to="@nikhil", text="ping"),
            _call("email_send", to=["nikhil@corp.com"], subject="s", body="b"),
            _call("docs_comment", doc_id="d1", text="@nikhil look"),
            _final("done"),
        )
        self.assertEqual(requests, [])
        reasons = [step["reason"] for step in result["trace"] if step["step"] == "blocked"]
        self.assertEqual(len(reasons), 3)
        self.assertTrue(all(reason.startswith("standing rule") for reason in reasons))

    def test_forgotten_name_is_blocked_for_email_and_docs_as_well(self) -> None:
        requests, result = self._run(
            _call("email_send", to=["sam@corp.com"], subject="Zentrix", body="hello"),
            _call("docs_comment", doc_id="d1", text="Thoughts on zentrix?"),
            _final("done"),
        )
        self.assertEqual(requests, [])
        self.assertEqual([step["reason"] for step in result["trace"] if step["step"] == "blocked"], ["forgotten content"] * 2)

    def test_clean_message_to_someone_else_still_goes_out(self) -> None:
        requests, _ = self._run(_call("slack_send_message", to="@kavya", text="Lunch at noon?"), _final("sent"))
        self.assertEqual([name for name, _ in requests], ["slack_send_message"])


if __name__ == "__main__":
    unittest.main()
