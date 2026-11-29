from __future__ import annotations

import math
from collections.abc import Iterable, Mapping

TERM_SATURATION = 1.2
LENGTH_NORMALISATION = 0.75


def bm25_scores(query_terms: Iterable[str], documents: Mapping[int, list[str]]) -> dict[int, float]:
    """Okapi BM25 score of each document for the query; documents are lists of normalised terms."""
    terms = set(query_terms)
    if not terms or not documents:
        return {}
    document_count = len(documents)
    average_length = sum(len(words) for words in documents.values()) / document_count or 1.0
    document_frequency = {term: sum(1 for words in documents.values() if term in words) for term in terms}
    scores: dict[int, float] = {}
    for document_id, words in documents.items():
        score = sum(
            _term_score(words.count(term), document_frequency[term], document_count, len(words), average_length)
            for term in terms
            if term in words
        )
        if score > 0:
            scores[document_id] = score
    return scores


def _term_score(frequency: int, document_frequency: int, document_count: int, length: int, average_length: float) -> float:
    rarity = math.log(1 + (document_count - document_frequency + 0.5) / (document_frequency + 0.5))
    length_factor = 1 - LENGTH_NORMALISATION + LENGTH_NORMALISATION * length / average_length
    return rarity * frequency * (TERM_SATURATION + 1) / (frequency + TERM_SATURATION * length_factor)
