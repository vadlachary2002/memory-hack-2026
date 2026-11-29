from __future__ import annotations

import unittest

from ledger.text_utils import is_small_talk
from tests.fakes import FakeChat, Rig

CHECK_INS = ("Morning. Opening the laptop now.", "Okay, I'm around.", "Nah I'm good, thanks", "Quick check-in before I carry on.")
REAL_FACTS = ("I hate mushrooms.", "Okay, I'm free on Saturday.", "Morning Priya!", "Done with gym at 7", "Started the new job")


class SmallTalkTest(unittest.TestCase):
    def test_check_ins_are_small_talk(self) -> None:
        for text in CHECK_INS:
            self.assertTrue(is_small_talk(text), text)

    def test_anything_with_a_real_detail_is_not(self) -> None:
        for text in REAL_FACTS:
            self.assertFalse(is_small_talk(text), text)

    def test_small_talk_costs_no_model_call(self) -> None:
        rig = Rig(FakeChat(responder=lambda messages: '{"facts": []}'))
        self.addCleanup(rig.close)
        rig.say("m1", "2026-11-02T09:00:00+05:30", "Okay, I'm around.")
        self.assertEqual(rig.chat.calls, [])
        rig.say("m2", "2026-11-02T09:05:00+05:30", "I hate mushrooms.")
        self.assertEqual(len(rig.chat.calls), 1)


if __name__ == "__main__":
    unittest.main()
