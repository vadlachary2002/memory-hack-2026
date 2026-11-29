from __future__ import annotations

import json
import re
import unittest

from ledger.answer import FORGOTTEN_ANSWER, Answerer
from ledger.prompts import FORGET_MATCH_SYSTEM_PROMPT
from ledger.scrub import scrub_text
from tests.fakes import FakeChat, Rig

OFFER_TEXT = "Honestly I've been looking at random openings and got an offer from Zentrix."
NUMBERED_LINE = re.compile(r"^(\d+)\.\s*(.*)$", re.MULTILINE)
OFFER_FACT = {"facts": [{"predicate": "considered", "subject": "user", "object": "an offer from Zentrix", "quote": OFFER_TEXT, "tier": "durable"}]}


def _model(messages: list[dict[str, str]]) -> str:
    if messages[0]["content"] == FORGET_MATCH_SYSTEM_PROMPT:
        picked = [int(number) for number, line in NUMBERED_LINE.findall(messages[1]["content"]) if "zentrix" in line.lower()]
        return json.dumps({"sentences": picked})
    if "Zentrix" in messages[-1]["content"] and "Forget" not in messages[-1]["content"]:
        return json.dumps(OFFER_FACT)
    return '{"facts": []}'


class ForgetKeepsEverydayWordsTest(unittest.TestCase):
    def test_everyday_words_around_a_forgotten_offer_stay_usable(self) -> None:
        rig = Rig(FakeChat(responder=_model))
        self.addCleanup(rig.close)
        rig.say("m1", "2026-11-02T10:00:00+05:30", OFFER_TEXT)
        rig.say("m2", "2026-11-02T10:05:00+05:30", "Forget the job offer.")
        self.assertIn("[redacted]", scrub_text(rig.store, "They mentioned Zentrix again."))
        for everyday in ("I've been looking forward to the trip.", "Just a random update."):
            self.assertEqual(scrub_text(rig.store, everyday), everyday)

    def test_asking_about_the_forgotten_topic_gets_told_it_was_forgotten(self) -> None:
        rig = Rig(FakeChat(responder=_model))
        self.addCleanup(rig.close)
        rig.say("m1", "2026-11-02T10:00:00+05:30", OFFER_TEXT)
        rig.say("m2", "2026-11-02T10:05:00+05:30", "Forget what I told you about the job offer.")
        rig.chat.responder = lambda messages: "I don't know. USED: none"
        result = Answerer(rig.store, rig.llm).answer("Which company was it that made me a job offer?")
        self.assertEqual(result["answer"], FORGOTTEN_ANSWER)
        self.assertEqual([item["message_id"] for item in result["evidence"]], ["m1", "m2"])
        unrelated = Answerer(rig.store, rig.llm).answer("When does my new job start?")
        self.assertNotEqual(unrelated["answer"], FORGOTTEN_ANSWER)


if __name__ == "__main__":
    unittest.main()
