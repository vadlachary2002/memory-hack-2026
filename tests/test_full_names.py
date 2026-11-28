from __future__ import annotations

import json
import unittest

from ledger.constants import USER_ENTITY_ID, EntityType, Tier
from ledger.names import expand_short_names
from ledger.recall import Recaller
from tests.fakes import FakeChat, Rig

NOW = "2026-11-03T11:20:00+05:30"


class EntityLinkingRig(unittest.TestCase):
    def setUp(self) -> None:
        self.rig = Rig(FakeChat())

    def tearDown(self) -> None:
        self.rig.close()

    def person(self, name: str, alias: str | None = None) -> int:
        return self.rig.store.upsert_entity(name, EntityType.PERSON, alias=alias)

    def people(self) -> dict[str, set[str]]:
        rows = self.rig.store.connection.execute("SELECT * FROM entities WHERE id != ?", (USER_ENTITY_ID,)).fetchall()
        return {row["canonical_name"]: set(json.loads(row["aliases_json"])) for row in rows}


class LinkingShortFormsToFullNamesTest(EntityLinkingRig):
    def test_a_handle_derived_name_is_linked_when_the_full_name_arrives_later(self) -> None:
        self.person("Kavya M", alias="@kavya.m")
        self.person("Kavya Menon")
        self.assertEqual(self.people(), {"Kavya Menon": {"Kavya M", "@kavya.m"}})

    def test_the_full_name_is_kept_when_the_short_form_arrives_later(self) -> None:
        self.person("Kavya Menon")
        self.person("Kavya M", alias="@kavya.m")
        self.assertEqual(self.people(), {"Kavya Menon": {"Kavya M", "@kavya.m"}})

    def test_the_handle_alone_links_to_the_full_name(self) -> None:
        self.person("Kavya Menon")
        self.rig.store.upsert_entity("@kavya.m", EntityType.PERSON)
        self.assertEqual(list(self.people()), ["Kavya Menon"])

    def test_a_person_with_a_different_surname_initial_is_not_linked(self) -> None:
        self.person("Kavya Rao")
        self.person("Kavya M", alias="@kavya.m")
        self.person("Kavya Menon")
        self.assertEqual(set(self.people()), {"Kavya Rao", "Kavya Menon"})

    def test_two_full_names_with_the_same_initial_are_never_merged(self) -> None:
        self.person("Kavya Rao")
        self.person("Kavya Rajan")
        self.assertEqual(set(self.people()), {"Kavya Rao", "Kavya Rajan"})

    def test_an_ambiguous_short_form_is_not_linked_to_either_person(self) -> None:
        self.person("Kavya Menon")
        self.person("Kavya Mehta")
        self.person("Kavya M", alias="@kavya.m")
        self.assertEqual(set(self.people()), {"Kavya Menon", "Kavya Mehta", "Kavya M"})

    def test_a_bare_first_name_is_never_linked(self) -> None:
        self.person("Kavya Menon")
        self.person("Kavya")
        self.assertEqual(set(self.people()), {"Kavya Menon", "Kavya"})


class RenderingFullNamesTest(EntityLinkingRig):
    def test_handles_and_initial_forms_are_expanded_to_the_full_name(self) -> None:
        self.person("Kavya M", alias="@kavya.m")
        self.person("Kavya Menon")
        text = expand_short_names(self.rig.store, "Kavya M asked, and @kavya.m wrote again.")
        self.assertEqual(text, "Kavya Menon asked, and Kavya Menon wrote again.")

    def test_a_bare_first_name_is_left_exactly_as_the_user_wrote_it(self) -> None:
        self.person("Kavya M", alias="@kavya.m")
        self.person("Kavya Menon")
        self.person("Kavya Rao")
        self.assertEqual(expand_short_names(self.rig.store, "Kavya is on the court tonight."), "Kavya is on the court tonight.")

    def test_a_full_name_is_not_expanded_twice(self) -> None:
        self.person("Kavya M", alias="@kavya.m")
        self.person("Kavya Menon")
        self.assertEqual(expand_short_names(self.rig.store, "Kavya Menon asked."), "Kavya Menon asked.")

    def test_nothing_changes_when_no_full_name_is_known(self) -> None:
        self.person("Kavya M", alias="@kavya.m")
        self.assertEqual(expand_short_names(self.rig.store, "Kavya M asked."), "Kavya M asked.")

    def test_recalled_fact_lines_show_the_full_name(self) -> None:
        session_id = self.rig.store.begin_session("m1", NOW)
        turn_id = self.rig.store.add_turn(session_id, 0, "event", "x")
        fact_id = self.rig.store.insert_fact(
            subject_entity_id=self.person("Kavya M", alias="@kavya.m"), predicate="attribute", attr_key="message:",
            object_text="review my PR by Thursday", object_entity_id=None, quote="Kavya M asked: review my PR by Thursday",
            source_turn_id=turn_id, session_id=session_id, domains=["work"], tier=Tier.DURABLE,
        )
        self.person("Kavya Menon")
        row = self.rig.store.connection.execute("SELECT * FROM facts WHERE id = ?", (fact_id,)).fetchone()
        line = Recaller(self.rig.store).line_for(row)
        self.assertIn("Kavya Menon", line)
        self.assertNotIn("Kavya M ", line + " ")


if __name__ == "__main__":
    unittest.main()
