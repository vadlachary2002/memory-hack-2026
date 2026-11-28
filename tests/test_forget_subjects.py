from __future__ import annotations

import unittest

from tests.test_forget_anything import ForgetAnythingBase


def fact(predicate: str, subject: str, obj: str, quote: str, **extra: object) -> dict[str, object]:
    return {"predicate": predicate, "subject": subject, "object": obj, "quote": quote, "tier": "durable", **extra}


class ForgetObjectsTest(ForgetAnythingBase):
    def test_a_bottle_name(self) -> None:
        self.facts = [fact("attribute", "user", "Bruno", "My water bottle is called Bruno.", key="bottle_name")]
        self.pick = "Bruno"
        self.say("My water bottle is called Bruno.", "I like tea.", "Forget my bottle name.")
        self.assertNotIn("Bruno", self.turns())
        self.assertNotIn("Bruno", self.facts_text())
        self.assertIn("tea", self.turns())

    def test_a_bottle_name_without_model_help(self) -> None:
        self.facts = [fact("attribute", "user", "Bruno", "My water bottle is called Bruno.", key="bottle_name")]
        self.say("My water bottle is called Bruno.", "I like tea.", "Forget my bottle.")
        self.assertNotIn("Bruno", self.turns())
        self.assertNotIn("Bruno", self.facts_text())

    def test_a_previous_company(self) -> None:
        self.facts = [fact("attribute", "user", "Acme Corp", "My previous company was Acme Corp.", key="previous_company")]
        self.pick = "Acme"
        self.say("My previous company was Acme Corp.", "I like tea.", "Forget my previous company name.")
        self.assertNotIn("Acme", self.turns())
        self.assertNotIn("Acme", self.facts_text())
        self.assertIn("tea", self.turns())

    def test_a_previous_company_by_its_name(self) -> None:
        self.facts = [fact("attribute", "user", "Acme Corp", "I used to work at Acme Corp.", key="previous_company")]
        self.say("I used to work at Acme Corp.", "I like tea.", "Forget Acme Corp.")
        self.assertNotIn("Acme", self.turns())
        self.assertNotIn("Acme", self.facts_text())

    def test_an_allergy(self) -> None:
        self.facts = [fact("allergic_to", "user", "peanuts", "I am allergic to peanuts.")]
        self.say("I am allergic to peanuts.", "I like tea.", "Forget my allergy.")
        self.assertNotIn("peanuts", self.facts_text())
        self.assertNotIn("peanuts", self.turns())

    def test_a_home_city(self) -> None:
        self.facts = [fact("lives_in", "user", "Pune", "I live in Pune.")]
        self.pick = "Pune"
        self.say("I live in Pune.", "I like tea.", "Forget where I live.")
        self.assertNotIn("Pune", self.turns())
        self.assertNotIn("Pune", self.facts_text())

    def test_a_project(self) -> None:
        self.facts = [fact("started_project", "user", "Project Falcon", "I started Project Falcon.")]
        self.say("I started Project Falcon.", "I like tea.", "Forget Project Falcon.")
        self.assertNotIn("Falcon", self.turns())
        self.assertNotIn("Falcon", self.facts_text())

    def test_a_trip(self) -> None:
        self.facts = [fact("attribute", "user", "flight for Jaipur", "Booked my flight for Jaipur.", kind="appointment", key="jaipur_flight")]
        self.say("Booked my flight for Jaipur.", "I like tea.", "Forget my flight.")
        self.assertNotIn("Jaipur", self.turns())
        self.assertNotIn("Jaipur", self.facts_text())


class ForgetPeopleAndPetsTest(ForgetAnythingBase):
    def test_an_ex(self) -> None:
        self.facts = [fact("partner_of", "user", "Rohan", "My ex is Rohan.", role="ex", ends=True)]
        self.pick = "Rohan"
        self.say("My ex is Rohan.", "I like tea.", "Forget my ex.")
        self.assertNotIn("Rohan", self.turns())
        self.assertNotIn("Rohan", self.facts_text())
        self.assertIn("tea", self.turns())

    def test_everything_about_an_ex(self) -> None:
        self.facts = [fact("partner_of", "user", "Rohan", "My ex is Rohan.", role="ex", ends=True)]
        self.say("My ex is Rohan.", "Rohan hated spicy food.", "Forget everything about my ex.")
        self.assertNotIn("Rohan", self.facts_text())

    def test_a_person_by_name(self) -> None:
        self.facts = [fact("reports_to", "user", "Asha", "My manager is Asha.")]
        self.say("My manager is Asha.", "I like tea.", "Forget Asha.")
        self.assertNotIn("Asha", self.turns())
        self.assertNotIn("Asha", self.facts_text())

    def test_a_person_by_relationship(self) -> None:
        self.facts = [fact("reports_to", "user", "Asha", "My manager is Asha.")]
        self.pick = "Asha"
        self.say("My manager is Asha.", "I like tea.", "Forget my manager.")
        self.assertNotIn("Asha", self.turns())
        self.assertNotIn("Asha", self.facts_text())

    def test_a_pet(self) -> None:
        self.facts = [fact("adopted_pet", "user", "Bruno", "I adopted a dog named Bruno.", role="dog")]
        self.say("I adopted a dog named Bruno.", "I like tea.", "Forget my dog.")
        self.assertNotIn("Bruno", self.turns())
        self.assertNotIn("Bruno", self.facts_text())

    def test_a_pet_by_name(self) -> None:
        self.facts = [fact("adopted_pet", "user", "Bruno", "I adopted a dog named Bruno.", role="dog")]
        self.say("I adopted a dog named Bruno.", "I like tea.", "Forget Bruno.")
        self.assertNotIn("Bruno", self.turns())
        self.assertNotIn("Bruno", self.facts_text())

    def test_a_friend_and_their_fact(self) -> None:
        self.facts = [fact("allergic_to", "Kavya", "peanuts", "Kavya is allergic to peanuts.")]
        self.say("Kavya is allergic to peanuts.", "I like tea.", "Forget what I said about Kavya.")
        self.assertNotIn("Kavya", self.turns())
        self.assertNotIn("peanuts", self.facts_text())

    def test_a_child(self) -> None:
        self.facts = [fact("parent_of", "user", "Meera", "My daughter is Meera.", role="daughter")]
        self.say("My daughter is Meera.", "I like tea.", "Forget my daughter.")
        self.assertNotIn("Meera", self.turns())
        self.assertNotIn("Meera", self.facts_text())


class ForgetPersonalInfoTest(ForgetAnythingBase):
    def test_bank_details(self) -> None:
        self.say("My bank account number is 50100234567891 and the IFSC is HDFC0001234.", "I like tea.", "Forget my bank details.")
        self.assertNotIn("50100234567891", self.turns())
        self.assertNotIn("HDFC0001234", self.turns())
        self.assertIn("tea", self.turns())

    def test_a_stripe_key(self) -> None:
        self.say(f"The Stripe secret key is {"sk-" + "live-" + "9fA3kQ7xLm2ZpR8vTb4NcY6wHd1J"}.", "I like tea.", "Forget my Stripe key.")
        self.assertNotIn("sk-live", self.turns())
        self.assertIn("tea", self.turns())

    def test_a_password_written_as_words(self) -> None:
        self.pick = "password"
        self.say("My wifi password is blue horse battery.", "I like tea.", "Forget my wifi password.")
        self.assertNotIn("battery", self.turns())
        self.assertIn("tea", self.turns())

    def test_personal_info_means_the_message_just_before(self) -> None:
        self.say("My phone is 98765 43210 and I live in Pune.", "Forget my personal info.")
        self.assertNotIn("98765", self.turns())

    def test_that_means_the_message_just_before(self) -> None:
        self.say("I like tea.", "My friend's code word is moonlight.", "Forget that.")
        self.assertNotIn("moonlight", self.turns())
        self.assertIn("tea", self.turns())

    def test_forgetting_one_thing_keeps_the_rest(self) -> None:
        self.facts = [fact("lives_in", "user", "Pune", "I live in Pune.")]
        self.say("I live in Pune.", "My mobile is 98765 43210.", "Forget my phone number.")
        self.assertNotIn("98765", self.turns())
        self.assertIn("Pune", self.facts_text())

    def test_dont_remember_wording(self) -> None:
        self.say("My mobile is 98765 43210.", "I like tea.", "Please don't remember my phone number.")
        self.assertNotIn("98765", self.turns())

    def test_pretend_i_never_said_wording(self) -> None:
        self.say("My salary is 24 lakh per year.", "I like tea.", "Pretend I never told you my salary.")
        self.assertNotIn("24 lakh", self.turns())
        self.assertIn("tea", self.turns())


if __name__ == "__main__":
    unittest.main()
