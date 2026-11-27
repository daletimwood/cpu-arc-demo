"""CPU semantic embedding and vector index with FAISS/SentenceTransformers + deterministic fallback."""

from __future__ import annotations

import hashlib
import importlib.util
import math
import os
import re
from typing import Any, Protocol

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]


EMBEDDING_DIM = 768

_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in",
        "into", "is", "it", "of", "on", "or", "that", "the", "this", "to",
        "using", "with",
    }
)


class Embedder(Protocol):
    """Protocol for text embedding backends."""

    dim: int
    backend_name: str

    def embed(self, texts: list[str]) -> list[list[float]]:
        ...


class HashingSemanticEmbedder:
    """Deterministic offline 768-dim word + character-ngram embedder (zero external downloads).

    Produces L2-normalized dense vectors so cosine similarity works identically
    to EmbeddingGemma / SentenceTransformers in offline or sandboxed environments.
    """

    def __init__(self, dim: int = EMBEDDING_DIM) -> None:
        self.dim = dim
        self.backend_name = "hashing-ngram-offline"

    @staticmethod
    def _normalize_text(text: str) -> str:
        # Collapse numeric values to a canonical token for structural/parametric matching
        cleaned = text.lower()
        cleaned = re.sub(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", " <num> ", cleaned)
        cleaned = re.sub(r"[^a-z0-9<>_]+", " ", cleaned)
        return cleaned.strip()

    def _featurize(self, text: str) -> list[tuple[str, float]]:
        norm = self._normalize_text(text)
        tokens = [t for t in norm.split() if t]
        features: list[tuple[str, float]] = []
        for tok in tokens:
            if tok in _STOPWORDS:
                continue
            weight = 2.0 if tok != "<num>" else 0.35
            features.append((f"w:{tok}", weight))
            if len(tok) >= 3 and tok != "<num>":
                padded = f"^{tok}$"
                for n in (3, 4):
                    for i in range(max(0, len(padded) - n + 1)):
                        features.append((f"c{n}:{padded[i:i+n]}", 0.45))
        for i in range(len(tokens) - 1):
            if tokens[i] not in _STOPWORDS and tokens[i + 1] not in _STOPWORDS:
                features.append((f"bi:{tokens[i]}_{tokens[i+1]}", 1.25))
        if not features:
            features.append((f"raw:{text.lower()}", 1.0))
        return features

    def embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for feat, weight in self._featurize(text):
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign * weight
        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0.0:
            vec = [v / norm for v in vec]
        return vec

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_one(t) for t in texts]


class SentenceTransformerEmbedder:
    """Wrapper around sentence-transformers (EmbeddingGemma or MiniLM fallback)."""

    def __init__(self, model_name: str = "google/embeddinggemma-300m") -> None:
        from sentence_transformers import SentenceTransformer

        try:
            self._model = SentenceTransformer(model_name, local_files_only=bool(os.environ.get("HF_HUB_OFFLINE")))
            self.backend_name = f"sentence-transformers:{model_name}"
        except Exception:
            fallback = "sentence-transformers/all-MiniLM-L6-v2"
            self._model = SentenceTransformer(fallback, local_files_only=bool(os.environ.get("HF_HUB_OFFLINE")))
            self.backend_name = f"sentence-transformers:{fallback}"
        self.dim = int(self._model.get_sentence_embedding_dimension())

    def embed(self, texts: list[str]) -> list[list[float]]:
        arr = self._model.encode(texts, normalize_embeddings=True)
        return [[float(x) for x in row] for row in arr]


def create_embedder(prefer_transformer: bool = True) -> Embedder:
    """Create the best available semantic embedder, falling back to offline deterministic hashing."""
    if prefer_transformer and importlib.util.find_spec("sentence_transformers") is not None:
        try:
            return SentenceTransformerEmbedder()
        except Exception:
            pass
    return HashingSemanticEmbedder()


class SemanticIndex:
    """Vector-indexed semantic store backed by FAISS IndexFlatIP when available, else NumPy/stdlib cosine."""

    def __init__(self, embedder: Embedder | None = None, use_faiss: bool = True) -> None:
        self.embedder: Embedder = embedder or create_embedder(prefer_transformer=False)
        self._items: list[tuple[str, Any, list[float]]] = []
        self._faiss_mod = None
        self._faiss_index = None
        if use_faiss and importlib.util.find_spec("faiss") is not None and np is not None:
            import faiss  # type: ignore[import-not-found]

            self._faiss_mod = faiss
            self._faiss_index = faiss.IndexFlatIP(self.embedder.dim)

    @property
    def backend_name(self) -> str:
        index_kind = "faiss-flatip" if self._faiss_index is not None else "cosine-cpu"
        return f"{index_kind}+{self.embedder.backend_name}"

    def __len__(self) -> int:
        return len(self._items)

    def add(self, text: str, payload: Any) -> None:
        vec = self.embedder.embed([text])[0]
        self._items.append((text, payload, vec))
        if self._faiss_index is not None and np is not None:
            arr = np.asarray([vec], dtype="float32")
            self._faiss_index.add(arr)

    def search(self, query: str, top_k: int = 1) -> list[tuple[float, str, Any]]:
        if not self._items:
            return []
        q_vec = self.embedder.embed([query])[0]
        k = min(top_k, len(self._items))
        if self._faiss_index is not None and np is not None:
            q_arr = np.asarray([q_vec], dtype="float32")
            scores, indices = self._faiss_index.search(q_arr, k)
            results = []
            for score, idx in zip(scores[0], indices[0]):
                if idx >= 0:
                    text, payload, _ = self._items[int(idx)]
                    results.append((float(score), text, payload))
            return results

        scored: list[tuple[float, str, Any]] = []
        for text, payload, vec in self._items:
            score = sum(a * b for a, b in zip(q_vec, vec))
            scored.append((float(score), text, payload))
        scored.sort(key=lambda item: item[0], reverse=True)
        return scored[:k]

    def best_match(self, query: str, min_score: float = 0.0) -> tuple[float, str, Any] | None:
        hits = self.search(query, top_k=1)
        if not hits:
            return None
        score, text, payload = hits[0]
        if score < min_score:
            return None
        return score, text, payload

    def to_records(self) -> list[dict[str, Any]]:
        return [{"text": text, "payload": payload} for text, payload, _ in self._items]

    @classmethod
    def from_records(
        cls,
        records: list[dict[str, Any]],
        embedder: Embedder | None = None,
        use_faiss: bool = True,
    ) -> "SemanticIndex":
        idx = cls(embedder=embedder, use_faiss=use_faiss)
        for rec in records:
            idx.add(rec["text"], rec["payload"])
        return idx
