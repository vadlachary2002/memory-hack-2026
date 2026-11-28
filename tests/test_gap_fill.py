from __future__ import annotations

import json
import unittest
from unittest import mock

from ledger.act import ToolCatalog
from tests.fakes import FakeChat, Rig

NOW = "2026-11-02T06:10:00+05:30"
LOCKER_MESSAGE = "Morning! Off to the gym, leg day. Btw my locker number is 214, I keep forgetting it."
TOOL_LOAD_ATTEMPTS = 3
SLEEP_PATCH = "ledger.act.time.sleep"


def _fact(object_text: str, quote: str) -> dict[str, object]:
    return {"predicate": "attribute", "subject": "user", "object": object_text, "quote": quote, "tier": "durable", "key": "gym"}


class GapFillWithLongModelQuotesTest(unittest.TestCase):
    def setUp(self) -> None:
        self.rig = Rig(FakeChat())

    def tearDown(self) -> None:
        self.rig.close()

    def stored_objects(self) -> list[str]:
        return [fact["object_text"] for fact in self.rig.store.live_facts()]

    def test_a_long_model_quote_does_not_hide_a_fact_the_model_skipped(self) -> None:
        reply = json.dumps({"facts": [_fact("leg day", LOCKER_MESSAGE)]})
        self.rig.chat.responder = lambda messages: reply
        self.rig.say("m1", NOW, LOCKER_MESSAGE)
        self.assertIn("leg day", self.stored_objects())
        self.assertTrue(any("214" in text for text in self.stored_objects()), self.stored_objects())

    def test_a_fact_the_model_did_extract_is_not_duplicated_by_the_rule_based_pass(self) -> None:
        reply = json.dumps({"facts": [_fact("214", "Btw my locker number is 214, I keep forgetting it.")]})
        self.rig.chat.responder = lambda messages: reply
        self.rig.say("m1", NOW, LOCKER_MESSAGE)
        self.assertEqual(sum("214" in text for text in self.stored_objects()), 1, self.stored_objects())


class ToolCatalogRetryTest(unittest.TestCase):
    def test_a_tool_list_that_fails_to_load_is_retried_before_giving_up(self) -> None:
        catalog = ToolCatalog("http://tools.invalid/tools")
        with mock.patch(SLEEP_PATCH), mock.patch.object(ToolCatalog, "_load_once", side_effect=[False, False, True]) as load_once:
            self.assertTrue(catalog.load())
        self.assertEqual(load_once.call_count, 3)

    def test_it_gives_up_after_the_last_attempt(self) -> None:
        catalog = ToolCatalog("http://tools.invalid/tools")
        with mock.patch(SLEEP_PATCH), mock.patch.object(ToolCatalog, "_load_once", return_value=False) as load_once:
            self.assertFalse(catalog.load())
        self.assertEqual(load_once.call_count, TOOL_LOAD_ATTEMPTS)

    def test_a_tool_list_that_loads_at_once_is_not_retried(self) -> None:
        catalog = ToolCatalog("http://tools.invalid/tools")
        with mock.patch(SLEEP_PATCH) as sleep, mock.patch.object(ToolCatalog, "_load_once", return_value=True) as load_once:
            self.assertTrue(catalog.load())
        self.assertEqual(load_once.call_count, 1)
        sleep.assert_not_called()


if __name__ == "__main__":
    unittest.main()
