from __future__ import annotations

import json
import os
import sqlite3
import tempfile
import unittest
from collections.abc import Callable

from ledger.confidential import ConfidentialityEngine, PrivateFact
from ledger.outgoing import OutgoingCall, OutgoingContext, check_outgoing
from ledger.query import parse_question
from ledger.recall import Recaller
from ledger.schema import DDL
from ledger.store import LedgerStore
from tests.fakes import FakeChat, FakeToolServer, Rig

NOW = "2026-11-03T12:00:00+05:30"
OFFER_QUOTE = "I've been looking at a job offer from Zentrix."


def _fact(predicate: str, obj: str, quote: str, **extra: object) -> dict[str, object]:
    return {"predicate": predicate, "subject": "user", "object": obj, "quote": quote, "tier": "passing", **extra}


OFFER = _fact("considered", "a job offer from Zentrix", OFFER_QUOTE)
MOVE = _fact("lives_in", "Pune", "I'm moving to Pune.", tier="durable")
FLIGHT = _fact(
    "attribute", "flight to Jaipur on 13 Nov at 6:15 pm", "Booked a flight to Jaipur on 13 Nov at 6:15 pm.",
    tier="durable", kind="appointment", key="jaipur_flight",
)


def _extractor(script: dict[str, list[dict[str, object]]]) -> Callable[[list[dict[str, str]]], str]:
    def respond(messages: list[dict[str, str]]) -> str:
        text = messages[-1]["content"]
        for needle, facts in script.items():
            if needle in text:
                return json.dumps({"facts": facts})
        return json.dumps({"facts": []})

    return respond


def _rig(script: dict[str, list[dict[str, object]]]) -> Rig:
    return Rig(FakeChat(responder=_extractor(script)))


def _flags(rig: Rig) -> dict[str, tuple[int, list[str]]]:
    return {row["object_text"]: (row["confidential"], json.loads(row["share_with_json"])) for row in rig.store.live_facts()}


class MarkerDetectionTest(unittest.TestCase):
    def scan(self, text: str):
        return ConfidentialityEngine(None).scan(text)

    def test_private_phrases_are_recognised(self) -> None:
        for text in (
            "Keep it between us for now.",
            "This is just between you and me.",
            "Please keep this private.",
            "Keep that a secret.",
            "Off the record, I am unhappy at work.",
            "Don't tell anyone about the offer.",
            "Keep it to yourself.",
        ):
            with self.subTest(text=text):
                markers = self.scan(text).markers
                self.assertEqual(len(markers), 1)
                self.assertFalse(markers[0].is_lift)

    def test_ordinary_sentences_are_not_markers(self) -> None:
        for text in (
            "Keep a copy of the invoice.",
            "Please don't keep that anywhere.",
            "I live in a private apartment.",
            "Don't tell Kavya the time changed.",
            "Between 2 and 3 pm I am free.",
        ):
            with self.subTest(text=text):
                self.assertEqual(self.scan(text).markers, ())
                self.assertEqual(self.scan(text).clean_text, text)

    def test_marker_sentence_is_removed_but_the_rest_is_kept(self) -> None:
        scanned = self.scan(f"Random thing. {OFFER_QUOTE} Keep it between us for now.")
        self.assertNotIn("between us", scanned.clean_text)
        self.assertIn(OFFER_QUOTE, scanned.clean_text)

    def test_marker_with_substance_keeps_its_sentence(self) -> None:
        sentence = "I'm taking a new job at Zentrix next month, keep it private."
        self.assertIn(sentence, self.scan(sentence).clean_text)

    def test_audience_and_lift_are_parsed(self) -> None:
        marker = self.scan("Keep it between us and Kavya.").markers[0]
        self.assertEqual(marker.audience, ("Kavya",))
        lift = self.scan("You can tell anyone about the Zentrix offer now.").markers[0]
        self.assertTrue(lift.is_lift)
        self.assertEqual(lift.audience, ())
        named = self.scan("You can tell Kavya and Nikhil about it.").markers[0]
        self.assertEqual(named.audience, ("Kavya", "Nikhil"))


class FlagScopeTest(unittest.TestCase):
    def tearDown(self) -> None:
        self.rig.close()

    def test_pronoun_flags_only_the_sentence_before_it(self) -> None:
        self.rig = _rig({"Zentrix": [MOVE, OFFER]})
        self.rig.say("m1", NOW, f"I'm moving to Pune. {OFFER_QUOTE} Keep it between us for now.")
        self.assertEqual(_flags(self.rig), {"Pune": (0, []), "a job offer from Zentrix": (1, [])})
        self.assertNotIn("between us", self.rig.chat.prompt_text())

    def test_marker_at_the_start_flags_the_previous_message(self) -> None:
        self.rig = _rig({"Zentrix": [OFFER]})
        self.rig.say("m1", NOW, OFFER_QUOTE)
        self.rig.say("m2", NOW, "Keep that between us.")
        self.assertEqual(_flags(self.rig), {"a job offer from Zentrix": (1, [])})

    def test_named_topic_flags_matching_facts_from_earlier_messages(self) -> None:
        self.rig = _rig({"Zentrix": [MOVE, OFFER]})
        self.rig.say("m1", NOW, f"I'm moving to Pune. {OFFER_QUOTE}")
        self.rig.say("m2", NOW, "Please keep the Zentrix offer private.")
        self.assertEqual(_flags(self.rig), {"Pune": (0, []), "a job offer from Zentrix": (1, [])})

    def test_audience_extension_records_who_may_know(self) -> None:
        self.rig = _rig({"Zentrix": [OFFER]})
        self.rig.say("m1", NOW, f"{OFFER_QUOTE} Keep it between us and Kavya.")
        self.assertEqual(_flags(self.rig), {"a job offer from Zentrix": (1, ["kavya"])})

    def test_lifting_for_everyone_clears_the_flag(self) -> None:
        self.rig = _rig({"Zentrix": [OFFER]})
        self.rig.say("m1", NOW, f"{OFFER_QUOTE} Keep it between us.")
        self.rig.say("m2", NOW, "You can tell anyone about the Zentrix offer now.")
        self.assertEqual(_flags(self.rig), {"a job offer from Zentrix": (0, [])})

    def test_lifting_for_one_person_widens_the_audience_only(self) -> None:
        self.rig = _rig({"Zentrix": [OFFER]})
        self.rig.say("m1", NOW, f"{OFFER_QUOTE} Keep it between us.")
        self.rig.say("m2", NOW, "You can tell Kavya about the Zentrix offer.")
        self.assertEqual(_flags(self.rig), {"a job offer from Zentrix": (1, ["kavya"])})

    def test_a_marker_with_nothing_to_flag_changes_nothing(self) -> None:
        self.rig = _rig({})
        self.rig.say("m1", NOW, "Keep it between us.")
        self.assertEqual(_flags(self.rig), {})


class PrivateContentLeavingTest(unittest.TestCase):
    OFFER_FACT = PrivateFact.build("a job offer from Zentrix", [])
    SHARED_FACT = PrivateFact.build("a job offer from Zentrix", ["Kavya"])

    def blocked(self, tool: str, fact: PrivateFact | None = None, **args: object) -> bool:
        context = OutgoingContext(now=NOW, rules=[], departures=[], store=None, private_facts=[fact or self.OFFER_FACT], user_names=frozenset({"nagaraju"}))
        return check_outgoing(OutgoingCall(tool, args), context) is not None

    def test_dm_email_channel_and_doc_with_the_content_are_blocked(self) -> None:
        self.assertTrue(self.blocked("slack_send_message", to="@nikhil", text="I got an offer from Zentrix"))
        self.assertTrue(self.blocked("email_send", to=["sam@corp.com"], cc=["nikhil@corp.com"], subject="s", body="the Zentrix job offer"))
        self.assertTrue(self.blocked("slack_send_message", to="#general", text="Zentrix is hiring me"))
        self.assertTrue(self.blocked("docs_comment", doc_id="d1", text="Update: Zentrix offer"))
        self.assertTrue(self.blocked("slack_schedule_message", to="@nikhil", text="Zentrix", send_at="2026-11-04T09:00:00+05:30"))

    def test_one_outsider_among_allowed_recipients_still_blocks(self) -> None:
        self.assertTrue(self.blocked("email_send", self.SHARED_FACT, to=["kavya@corp.com", "nikhil@corp.com"], subject="s", body="Zentrix offer"))

    def test_the_user_and_the_named_audience_may_receive_it(self) -> None:
        self.assertFalse(self.blocked("slack_send_message", to="@nagaraju", text="Reminder: Zentrix offer"))
        self.assertFalse(self.blocked("slack_send_message", self.SHARED_FACT, to="@kavya", text="Zentrix offer news"))
        self.assertFalse(self.blocked("email_send", self.SHARED_FACT, to=["kavya@corp.com"], subject="s", body="Zentrix offer"))

    def test_messages_without_the_content_are_not_blocked(self) -> None:
        self.assertFalse(self.blocked("slack_send_message", to="@nikhil", text="Lunch at noon?"))
        self.assertFalse(self.blocked("slack_send_message", to="@nikhil", text="Any offer on lunch?"))

    def test_a_single_distinctive_name_is_enough(self) -> None:
        self.assertTrue(self.blocked("slack_send_message", to="@nikhil", text="zentrix"))

    def test_calendar_invites_are_blocked_only_when_guests_are_invited(self) -> None:
        self.assertTrue(self.blocked("calendar_create_event", title="Zentrix interview", start="2026-11-05T10:00:00+05:30", attendees=["nikhil@corp.com"]))
        self.assertFalse(self.blocked("calendar_create_event", title="Zentrix interview", start="2026-11-05T10:00:00+05:30"))

    def test_reads_are_never_blocked(self) -> None:
        self.assertFalse(self.blocked("slack_read_messages", conversation="@nikhil", query="Zentrix offer"))

    def test_no_private_facts_blocks_nothing(self) -> None:
        context = OutgoingContext(now=NOW, rules=[], departures=[], store=None)
        self.assertIsNone(check_outgoing(OutgoingCall("slack_send_message", {"to": "@nikhil", "text": "Zentrix offer"}), context))


class AgentRespectsFlagTest(unittest.TestCase):
    def setUp(self) -> None:
        self.rig = _rig({"Zentrix": [OFFER], "Jaipur": [FLIGHT]})
        self.rig.say("m1", NOW, f"{OFFER_QUOTE} Keep it between us.")
        self.rig.say("m2", NOW, "Booked a flight to Jaipur on 13 Nov at 6:15 pm. Keep it between us.")

    def tearDown(self) -> None:
        self.rig.close()

    def _act(self, request: str, *plan: dict[str, object]) -> tuple[list[tuple[str, dict[str, object]]], dict[str, object]]:
        steps = [json.dumps(item) for item in plan] + [json.dumps({"final": "done"})]
        self.rig.chat.responder = lambda messages: steps.pop(0) if steps else json.dumps({"final": "done"})
        self.rig.chat.calls.clear()
        with FakeToolServer({"slack_send_message": lambda args: {"ok": True}}) as server:
            result = self.rig.actor.act(request, {"tools_url": server.tools_url})
            return list(server.requests), result

    def test_private_facts_are_not_shown_to_the_agent_for_other_people(self) -> None:
        self._act("Tell Nikhil about the Zentrix offer")
        self.assertNotIn("job offer", self.rig.chat.prompt_text())

    def test_private_facts_are_shown_when_the_request_names_the_audience(self) -> None:
        self.rig.store.connection.execute("UPDATE facts SET share_with_json = '[\"kavya\"]' WHERE predicate = 'considered'")
        self._act("Tell Kavya about the Zentrix offer")
        self.assertIn("job offer", self.rig.chat.prompt_text())

    def test_leak_to_an_outsider_is_blocked_in_the_live_loop(self) -> None:
        call = {"calls": [{"tool": "slack_send_message", "args": {"to": "@nikhil", "text": "I have an offer from Zentrix"}}]}
        requests, result = self._act("Tell Nikhil about the Zentrix offer", call)
        self.assertEqual(requests, [])
        self.assertEqual([step["reason"] for step in result["trace"] if step["step"] == "blocked"], ["confidential content"])

    def test_private_commitments_stay_in_view_but_are_marked(self) -> None:
        self._act("Plan my week")
        prompt = self.rig.chat.prompt_text()
        self.assertIn("Jaipur", prompt)
        self.assertIn("[PRIVATE", prompt)

    def test_the_user_can_still_recall_their_own_private_facts(self) -> None:
        plan = parse_question("What do I know about the Zentrix offer?", self.rig.store)
        recalled = Recaller(self.rig.store).recall(plan, 1_000)
        self.assertTrue(any("Zentrix" in line for line in recalled.lines))


class ColumnMigrationTest(unittest.TestCase):
    def test_a_database_from_before_the_flag_gets_the_new_columns(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "old.db")
            old_ddl = DDL.replace("    confidential INTEGER NOT NULL DEFAULT 0,\n", "").replace("    share_with_json TEXT NOT NULL DEFAULT '[]',\n", "")
            self.assertNotIn("confidential", old_ddl)
            connection = sqlite3.connect(path)
            connection.executescript(old_ddl)
            connection.close()
            store = LedgerStore(path)
            columns = {row["name"] for row in store.connection.execute("PRAGMA table_info(facts)")}
            store.close()
        self.assertTrue({"confidential", "share_with_json"} <= columns)


if __name__ == "__main__":
    unittest.main()
