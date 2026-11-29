from __future__ import annotations

import unittest
from collections.abc import Sequence

from ledger.answer import Answerer
from ledger.bm25 import bm25_scores
from ledger.constants import AttrKind, Domain, Predicate, Tier
from ledger.extractor import CandidateFact
from ledger.query import parse_question
from ledger.recall import Recaller
from tests.fakes import FakeChat, Rig

RECORDED = "2026-11-03T09:00:00+05:30"
CONCEPTS = {
    "social": ("coffee", "meet", "badminton", "rematch", "hang"),
    "travel": ("flight", "travel", "trip", "jaipur"),
    "health": ("dentist", "allergic", "doctor"),
}


class ConceptEmbedder:
    """Deterministic stand-in for the embedding model: one axis per concept word family."""

    def __init__(self) -> None:
        self.documents_embedded = 0

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        self.documents_embedded += len(texts)
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)

    def _vector(self, text: str) -> list[float]:
        lowered = text.lower()
        raw = [1.0 if any(word in lowered for word in words) else 0.0 for words in CONCEPTS.values()] + [0.2]
        norm = sum(value * value for value in raw) ** 0.5
        return [value / norm for value in raw]


def _remember(rig: Rig, message_id: str, text: str, key: str) -> None:
    session_id = rig.store.begin_session(message_id, RECORDED)
    turn_id = rig.store.add_turn(session_id, 0, "user", text)
    candidate = CandidateFact(
        predicate=Predicate.ATTRIBUTE, object_text=text.rstrip("."), quote=text, domains=[Domain.GENERAL],
        tier=Tier.PASSING, attr_kind=AttrKind.TODO, attr_key=key,
    )
    rig.ingestor.fact_writer.write([candidate], turn_id, session_id)


class Bm25Test(unittest.TestCase):
    def test_rare_terms_outrank_common_ones(self) -> None:
        documents = {1: ["meeting", "dentist"], 2: ["meeting", "team"], 3: ["meeting", "lunch"]}
        scores = bm25_scores(["meeting", "dentist"], documents)
        self.assertEqual(max(scores, key=scores.get), 1)

    def test_no_overlap_scores_nothing(self) -> None:
        self.assertEqual(bm25_scores(["jaipur"], {1: ["coffee"]}), {})


class SemanticRecallTest(unittest.TestCase):
    def setUp(self) -> None:
        self.rig = Rig(FakeChat())
        self.addCleanup(self.rig.close)
        self.embedder = ConceptEmbedder()
        _remember(self.rig, "m1", "Rohan asked if I'm free for a badminton rematch on Saturday.", "rematch_with_rohan")
        _remember(self.rig, "m2", "Flight to Jaipur on the 14th, seat 12A.", "jaipur_flight")

    def _recall(self, question: str) -> list[str]:
        recaller = Recaller(self.rig.store, embedder=self.embedder)
        return [fact.row["quote"] for fact in recaller.recall(parse_question(question, self.rig.store), 3000).facts]

    def test_paraphrase_without_shared_words_is_found(self) -> None:
        quotes = self._recall("Any plans to hang out with friends?")
        self.assertTrue(any("badminton" in quote for quote in quotes))
        self.assertFalse(any("Jaipur" in quote for quote in quotes))

    def test_vectors_are_cached_between_questions(self) -> None:
        self._recall("Any plans to hang out with friends?")
        self._recall("Am I going on a trip?")
        self.assertEqual(self.embedder.documents_embedded, 2)

    def test_forgetting_removes_the_stored_vector(self) -> None:
        self._recall("Any plans to hang out with friends?")
        fact_ids = [int(fact["id"]) for fact in self.rig.store.live_facts()]
        self.rig.store.tombstone_fact(fact_ids[0])
        self.rig.store.delete_vectors_of_dead_facts()
        self.assertEqual(set(self.rig.store.fact_vectors(fact_ids)), {fact_ids[1]})

    def test_changed_text_is_embedded_again(self) -> None:
        self._recall("Any plans to hang out with friends?")
        fact_id = int(self.rig.store.live_facts()[1]["id"])
        self.rig.store.redact_fact_text(fact_id, "Flight on the 14th", "Flight on the 14th.")
        self.assertNotIn(fact_id, self.rig.store.fact_vectors([fact_id]))
        self._recall("Am I going on a trip?")
        self.assertEqual(self.embedder.documents_embedded, 3)

    def test_semantic_search_replaces_the_classifier_call(self) -> None:
        answerer = Answerer(self.rig.store, self.rig.llm)
        answerer.recaller = Recaller(self.rig.store, embedder=self.embedder)
        calls_before = len(self.rig.chat.calls)
        self.rig.chat.responder = lambda messages: "I don't know. USED: none"
        answerer.answer("What is the capital of Peru?")
        self.assertEqual(len(self.rig.chat.calls) - calls_before, 0)


if __name__ == "__main__":
    unittest.main()
