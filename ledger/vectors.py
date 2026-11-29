from __future__ import annotations

import hashlib
import logging
import math
import threading
from array import array
from collections.abc import Iterable, Mapping, Sequence
from typing import Protocol

from .constants import EMBEDDING_CACHE_DIR, EMBEDDING_MODEL_NAME
from .store import LedgerStore

VECTOR_TYPECODE = "f"
LOGGER = logging.getLogger(__name__)


class TextEmbedder(Protocol):
    def embed_documents(self, texts: Sequence[str]) -> list[list[float]] | None: ...

    def embed_query(self, text: str) -> list[float] | None: ...


class LocalEmbedder:
    """Lazily loaded on-device embedding model; returns None when the model is unavailable."""

    def __init__(self, model_name: str = EMBEDDING_MODEL_NAME, cache_dir: str = EMBEDDING_CACHE_DIR) -> None:
        self.model_name = model_name
        self.cache_dir = cache_dir
        self._model: object | None = None
        self._is_unavailable = False
        self._lock = threading.Lock()

    def warm_up(self) -> None:
        self._load()

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]] | None:
        model = self._load()
        if model is None or not texts:
            return None if model is None else []
        return [_unit(list(vector)) for vector in model.embed(list(texts))]  # type: ignore[attr-defined]

    def embed_query(self, text: str) -> list[float] | None:
        model = self._load()
        if model is None:
            return None
        return _unit(list(next(iter(model.query_embed([text])))))  # type: ignore[attr-defined]

    def _load(self) -> object | None:
        with self._lock:
            if self._model is None and not self._is_unavailable:
                self._model = self._open_model()
                self._is_unavailable = self._model is None
            return self._model

    def _open_model(self) -> object | None:
        try:
            from fastembed import TextEmbedding
        except ImportError:
            LOGGER.warning("fastembed is not installed; semantic recall is off")
            return None
        for is_local_only in (True, False):
            try:
                return TextEmbedding(self.model_name, cache_dir=self.cache_dir, local_files_only=is_local_only)
            except Exception as error:  # noqa: BLE001 - any load failure just turns semantic recall off
                LOGGER.warning("embedding model load failed (local_only=%s): %s", is_local_only, error)
        return None


class FactVectorIndex:
    """Cosine similarity between a question and fact texts, with vectors cached in the ledger."""

    def __init__(self, store: LedgerStore, embedder: TextEmbedder) -> None:
        self.store = store
        self.embedder = embedder

    def similarities(self, fact_texts: Mapping[int, str], question: str) -> dict[int, float]:
        query_vector = self.embedder.embed_query(question) if fact_texts else None
        if query_vector is None:
            return {}
        vectors = self._vectors_for(fact_texts)
        return {fact_id: _dot(query_vector, vector) for fact_id, vector in vectors.items()}

    def _vectors_for(self, fact_texts: Mapping[int, str]) -> dict[int, array]:
        digests = {fact_id: text_digest(text) for fact_id, text in fact_texts.items()}
        cached = self.store.fact_vectors(fact_texts)
        vectors = {
            fact_id: _from_blob(blob) for fact_id, (digest, blob) in cached.items() if digests.get(fact_id) == digest
        }
        missing = [fact_id for fact_id in fact_texts if fact_id not in vectors]
        vectors.update(self._embed_and_cache(missing, fact_texts, digests))
        return vectors

    def _embed_and_cache(self, fact_ids: list[int], fact_texts: Mapping[int, str], digests: Mapping[int, str]) -> dict[int, array]:
        embedded = self.embedder.embed_documents([fact_texts[fact_id] for fact_id in fact_ids]) if fact_ids else []
        if not embedded:
            return {}
        fresh = {fact_id: array(VECTOR_TYPECODE, vector) for fact_id, vector in zip(fact_ids, embedded)}
        self.store.put_fact_vectors((fact_id, digests[fact_id], vector.tobytes()) for fact_id, vector in fresh.items())
        return fresh


def text_digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _from_blob(blob: bytes) -> array:
    vector = array(VECTOR_TYPECODE)
    vector.frombytes(blob)
    return vector


def _unit(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(value * value for value in vector)) or 1.0
    return [value / norm for value in vector]


def _dot(left: Iterable[float], right: Iterable[float]) -> float:
    return sum(a * b for a, b in zip(left, right))


SHARED_EMBEDDER = LocalEmbedder()
