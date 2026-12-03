"""Hybrid retrieval: hand-written BM25 + a dense-ish signal, fused with Reciprocal Rank Fusion.

The default dense signal is a character n-gram TF-IDF cosine (no network, no model download).
If `sentence-transformers` is installed, `RAG_EMBEDDINGS=minilm` swaps in real embeddings.
"""

from __future__ import annotations

import math
import os
from collections import Counter
from dataclasses import dataclass
from typing import Protocol, Sequence

from .corpus import Chunk
from .text import tokens


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float       # fused RRF score
    bm25: float        # raw BM25 score, used by the evidence gate


class Ranker(Protocol):
    def scores(self, query: str) -> list[float]: ...


class BM25:
    def __init__(self, chunks: Sequence[Chunk], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = [Counter(tokens(f"{c.section} {c.text}")) for c in chunks]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avgdl = sum(self.lengths) / max(len(self.docs), 1)
        df: Counter[str] = Counter()
        for d in self.docs:
            df.update(d.keys())
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: str) -> list[float]:
        terms = set(tokens(query))
        out = []
        for doc, length in zip(self.docs, self.lengths):
            s = 0.0
            for t in terms:
                tf = doc.get(t, 0)
                if tf:
                    norm = tf + self.k1 * (1 - self.b + self.b * length / self.avgdl)
                    s += self.idf[t] * tf * (self.k1 + 1) / norm
            out.append(s)
        return out


def _ngrams(text: str, n: int = 4) -> Counter[str]:
    flat = " " + " ".join(tokens(text)) + " "
    return Counter(flat[i : i + n] for i in range(len(flat) - n + 1))


class NgramCosine:
    """TF-IDF over character 4-grams: robust to inflections and identifiers, fully offline."""

    def __init__(self, chunks: Sequence[Chunk]):
        grams = [_ngrams(f"{c.section} {c.text}") for c in chunks]
        df: Counter[str] = Counter()
        for g in grams:
            df.update(g.keys())
        n = len(grams)
        self.idf = {t: math.log(n / f) for t, f in df.items()}
        self.vectors = [self._weigh(g) for g in grams]

    def _weigh(self, grams: Counter[str]) -> dict[str, float]:
        vec = {t: c * self.idf.get(t, 0.0) for t, c in grams.items()}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {t: v / norm for t, v in vec.items()}

    def scores(self, query: str) -> list[float]:
        q = self._weigh(_ngrams(query))
        return [sum(w * vec.get(t, 0.0) for t, w in q.items()) for vec in self.vectors]


class MiniLM:  # pragma: no cover - optional, needs `pip install sentence-transformers`
    def __init__(self, chunks: Sequence[Chunk], model: str = "all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model)
        self.matrix = self.model.encode([c.text for c in chunks], normalize_embeddings=True)

    def scores(self, query: str) -> list[float]:
        q = self.model.encode([query], normalize_embeddings=True)[0]
        return [float(row @ q) for row in self.matrix]


def rrf(rankings: Sequence[Sequence[float]], k: int = 60) -> list[float]:
    """Reciprocal Rank Fusion: sum of 1/(k + rank) across rankers."""
    fused = [0.0] * len(rankings[0])
    for scores in rankings:
        order = sorted(range(len(scores)), key=lambda i: -scores[i])
        for rank, i in enumerate(order, start=1):
            fused[i] += 1.0 / (k + rank)
    return fused


class HybridRetriever:
    def __init__(self, chunks: Sequence[Chunk], dense: str | None = None):
        self.chunks = list(chunks)
        self.bm25 = BM25(self.chunks)
        dense = dense or os.environ.get("RAG_EMBEDDINGS", "ngram")
        self.dense: Ranker | None = {"ngram": NgramCosine, "minilm": MiniLM}.get(dense, lambda c: None)(self.chunks)

    def search(self, query: str, k: int = 5) -> list[Hit]:
        lexical = self.bm25.scores(query)
        fused = rrf([lexical, self.dense.scores(query)]) if self.dense else lexical
        order = sorted(range(len(self.chunks)), key=lambda i: (-fused[i], self.chunks[i].id))
        return [Hit(self.chunks[i], fused[i], lexical[i]) for i in order[:k]]
