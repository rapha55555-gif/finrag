"""Hybrid retrieval: BM25 keyword search, optionally fused with dense embeddings.

BM25 is strong on financial reports (exact line items, tickers, years). Dense
embeddings help with paraphrases ("revenue" vs "chiffre d'affaires"). The two
rankings are merged with Reciprocal Rank Fusion, which needs no score tuning.
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
from rank_bm25 import BM25Okapi

from finrag.ingest import Chunk, load_chunks, save_chunks

RRF_K = 60

STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "de",
        "des",
        "du",
        "d",
        "en",
        "et",
        "for",
        "from",
        "in",
        "is",
        "it",
        "l",
        "la",
        "le",
        "les",
        "of",
        "on",
        "or",
        "par",
        "pour",
        "que",
        "qui",
        "sa",
        "se",
        "ses",
        "sur",
        "the",
        "to",
        "un",
        "une",
        "au",
        "aux",
        "avec",
        "dans",
        "est",
        "ce",
        "cette",
        "quel",
        "quelle",
        "quels",
        "quelles",
        "what",
        "which",
        "was",
        "were",
        "how",
        "much",
        "many",
        "combien",
    ]
)


def tokenize(text: str) -> list[str]:
    """Lowercase, strip accents, drop stopwords. Numbers are kept as tokens."""
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return [tok for tok in re.findall(r"\w+", text) if tok not in STOPWORDS]


class Embedder(Protocol):
    def embed_passages(self, texts: list[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...


class SentenceTransformerEmbedder:
    """Multilingual E5 (French + English). Needs `pip install sentence-transformers`;
    the model weights are downloaded on first use."""

    def __init__(self, model_name: str = "intfloat/multilingual-e5-small") -> None:
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(
            [f"passage: {t}" for t in texts], normalize_embeddings=True, show_progress_bar=True
        )

    def embed_query(self, text: str) -> np.ndarray:
        return self.model.encode([f"query: {text}"], normalize_embeddings=True)[0]


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float  # fused RRF score (higher is better)
    rank: int  # 1-based


def _ranks(scores: np.ndarray, allowed: np.ndarray) -> dict[int, int]:
    order = [i for i in np.argsort(-scores, kind="stable") if allowed[i]]
    return {int(i): rank for rank, i in enumerate(order, start=1)}


class HybridIndex:
    def __init__(
        self,
        chunks: list[Chunk],
        embeddings: np.ndarray | None = None,
        embedder: Embedder | None = None,
    ) -> None:
        if not chunks:
            raise ValueError("Cannot build an index without chunks")
        if embeddings is not None and len(embeddings) != len(chunks):
            raise ValueError("One embedding per chunk is required")
        self.chunks = chunks
        self.embeddings = embeddings
        self.embedder = embedder
        self._bm25 = BM25Okapi([tokenize(c.text) for c in chunks])

    @classmethod
    def build(cls, chunks: list[Chunk], embedder: Embedder | None = None) -> HybridIndex:
        embeddings = embedder.embed_passages([c.text for c in chunks]) if embedder else None
        return cls(chunks, embeddings, embedder)

    @property
    def companies(self) -> list[str]:
        return sorted({c.company for c in self.chunks})

    @property
    def uses_dense(self) -> bool:
        return self.embeddings is not None and self.embedder is not None

    def search(self, query: str, k: int = 8, company: str | None = None) -> list[Hit]:
        allowed = np.array([company is None or c.company == company for c in self.chunks])
        if not allowed.any():
            return []

        bm25_scores = np.asarray(self._bm25.get_scores(tokenize(query)))
        rankings = [_ranks(bm25_scores, allowed & (bm25_scores > 0))]  # no keyword match, no rank
        if self.uses_dense:
            query_vector = self.embedder.embed_query(query)
            rankings.append(_ranks(self.embeddings @ query_vector, allowed))

        fused: dict[int, float] = {}
        for ranking in rankings:
            for i, rank in ranking.items():
                fused[i] = fused.get(i, 0.0) + 1.0 / (RRF_K + rank)

        best = sorted(fused.items(), key=lambda item: -item[1])[:k]
        return [Hit(self.chunks[i], score, rank) for rank, (i, score) in enumerate(best, start=1)]

    # --- persistence (plain JSONL + .npy: no pickle, safe to share) -------------------

    def save(self, index_dir: Path) -> None:
        index_dir.mkdir(parents=True, exist_ok=True)
        save_chunks(self.chunks, index_dir / "chunks.jsonl")
        if self.embeddings is not None:
            np.save(index_dir / "embeddings.npy", self.embeddings)
        meta = {"chunks": len(self.chunks), "dense": self.embeddings is not None}
        (index_dir / "meta.json").write_text(json.dumps(meta, indent=2))

    @classmethod
    def load(cls, index_dir: Path, embedder: Embedder | None = None) -> HybridIndex:
        chunks = list(load_chunks(index_dir / "chunks.jsonl"))
        emb_path = index_dir / "embeddings.npy"
        embeddings = np.load(emb_path) if emb_path.exists() and embedder else None
        return cls(chunks, embeddings, embedder)
