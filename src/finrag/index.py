"""Hybrid retrieval: BM25 keyword search, optionally fused with dense embeddings.

BM25 is strong on financial reports (exact line items, segment names, years). Dense
embeddings match on meaning: they find the one sentence that states the group's revenue
among hundreds of pages that merely repeat "chiffre d'affaires". The two rankings are
interleaved (see `HybridIndex.search`), which has no weight to tune.
"""

from __future__ import annotations

import json
import re
import sys
import time
import unicodedata
from dataclasses import dataclass, replace
from itertools import zip_longest
from pathlib import Path
from typing import Protocol

import numpy as np
from rank_bm25 import BM25Okapi

from finrag.ingest import Chunk, load_chunks, save_chunks

# Local multilingual embedding model served by Ollama (`ollama pull bge-m3`, 1.2 GB).
DEFAULT_EMBEDDER = "ollama:bge-m3"

# Excerpts added next to the best results (see `HybridIndex.with_neighbours`): half the
# 8 retrieved, so the text sent to the model grows by half at most and stays well inside
# the context window set for local models.
DEFAULT_NEIGHBOURS = 4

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


class OllamaEmbedder:
    """Embeddings from a local Ollama model: free, private, and no extra Python dependency
    beyond `uv sync --extra local`. Vectors are L2-normalised, so a dot product is a cosine."""

    def __init__(
        self, model: str = "bge-m3", host: str | None = None, client=None, batch: int = 32
    ) -> None:
        if client is None:
            import ollama

            client = ollama.Client(host=host)
        self.client = client
        self.model = model
        self.batch = batch
        self.name = f"ollama:{model}"
        self.retry_delays = (2.0, 10.0)  # seconds; see _call

    def _call(self, batch: list[str]) -> list[list[float]]:
        """One embed request, retried twice. Ollama can drop the connection while it swaps
        large models in and out of memory (seen during a benchmark: "EOF", status 400)."""
        for delay in (*self.retry_delays, None):
            try:
                return self.client.embed(model=self.model, input=batch)["embeddings"]
            except Exception as exc:
                if delay is None:
                    raise
                print(f"embedding failed ({exc}), retrying in {delay:.0f} s", file=sys.stderr)
                time.sleep(delay)
        raise AssertionError("unreachable")

    def _embed(self, texts: list[str], progress: bool = False) -> np.ndarray:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch):
            vectors += self._call(texts[start : start + self.batch])
            if progress and (len(vectors) % (self.batch * 25) == 0 or len(vectors) == len(texts)):
                print(f"embedded {len(vectors)}/{len(texts)} chunks", file=sys.stderr, flush=True)
        array = np.asarray(vectors, dtype=np.float32)
        return array / np.linalg.norm(array, axis=1, keepdims=True)

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        return self._embed(texts, progress=True)

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed([text])[0]


class SentenceTransformerEmbedder:
    """Multilingual E5 (French + English). Needs `uv sync --extra dense` (PyTorch);
    the model weights are downloaded on first use."""

    def __init__(self, model_name: str = "intfloat/multilingual-e5-small") -> None:
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)
        self.name = f"st:{model_name}"

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(
            [f"passage: {t}" for t in texts], normalize_embeddings=True, show_progress_bar=True
        )

    def embed_query(self, text: str) -> np.ndarray:
        return self.model.encode([f"query: {text}"], normalize_embeddings=True)[0]


def make_embedder(spec: str = DEFAULT_EMBEDDER) -> Embedder:
    """`ollama:<model>` (local Ollama, the default) or `st:<model>` (sentence-transformers)."""
    kind, _, model = spec.partition(":")
    if kind == "ollama" and model:
        return OllamaEmbedder(model)
    if kind == "st" and model:
        return SentenceTransformerEmbedder(model)
    raise ValueError(f"Unknown embedder {spec!r}: use ollama:<model> or st:<model>")


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float  # 1 / best rank in any search (1.0 = first result of a search)
    rank: int  # 1-based


def _order(scores: np.ndarray, allowed: np.ndarray) -> list[int]:
    """Allowed chunk indices, best score first."""
    return [int(i) for i in np.argsort(-scores, kind="stable") if allowed[i]]


def _merge(run: list[Chunk]) -> Chunk:
    """Consecutive excerpts of one page as a single passage. Excerpts overlap (the end of
    one is the start of the next), so the repeated words are dropped."""
    if len(run) == 1:
        return run[0]
    words = re.findall(r"\S+\s*", run[0].text)  # words keep the line break after them
    for chunk in run[1:]:
        following = re.findall(r"\S+\s*", chunk.text)
        a, b = [w.strip() for w in words], [w.strip() for w in following]
        overlap = next((n for n in range(min(len(a), len(b)), 0, -1) if a[-n:] == b[:n]), 0)
        # the space or line break that followed the last shared word
        gap = following[overlap - 1][len(b[overlap - 1]) :] if overlap else " "
        words[-1] = words[-1].rstrip() + (gap or " ")
        words += following[overlap:]
    last = run[-1].id.rsplit(":", 1)[-1]
    return replace(run[0], id=f"{run[0].id}-{last}", text="".join(words).strip())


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
        self.chunks = chunks  # in reading order, as ingested: neighbours are adjacent
        self.embeddings = embeddings
        self.embedder = embedder
        self._bm25 = BM25Okapi([tokenize(c.text) for c in chunks])
        self._position = {c.id: i for i, c in enumerate(chunks)}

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
        rankings = [_order(bm25_scores, allowed & (bm25_scores > 0))]  # no keyword match, no rank
        if self.uses_dense:
            query_vector = self.embedder.embed_query(query)
            rankings.append(_order(self.embeddings @ query_vector, allowed))

        # Interleave: each search contributes its next best chunk in turn. BM25 and embeddings
        # fail on different questions (an exact segment name vs a generic "revenue"), so each
        # one's top result must survive the fusion. Reciprocal Rank Fusion (k=60) favoured
        # chunks both rank as merely good, and pushed out a page BM25 ranked first.
        best: dict[int, int] = {}  # chunk -> depth at which a search first returned it
        for depth, tier in enumerate(zip_longest(*rankings), start=1):
            for i in tier:
                if i is not None and i not in best:
                    best[i] = depth
            if len(best) >= k:
                break
        top = list(best.items())[:k]
        return [Hit(self.chunks[i], 1.0 / d, rank) for rank, (i, d) in enumerate(top, start=1)]

    def _same_page(self, i: int, j: int) -> bool:
        a, b = self.chunks[i], self.chunks[j]
        return a.doc_id == b.doc_id and a.page == b.page

    def with_neighbours(self, hits: list[Hit], extra: int = DEFAULT_NEIGHBOURS) -> list[Hit]:
        """Add the excerpts just before and after the best results, on the same page.

        A page is cut into excerpts, and the sentence that answers can sit in the excerpt
        next to the one retrieved: on AXA's p. 25 the sale is introduced in the excerpt
        ranked 2nd and its expected gain stated in the next one, ranked 9th. Neighbours of
        the best results come first, `extra` excerpts at most, so the text sent to the model
        grows by a known amount and nothing retrieved is dropped. Excerpts that touch on a
        page are merged into one passage, in reading order, ranked as its best excerpt.
        """
        seeds = [self._position[hit.chunk.id] for hit in hits]
        chosen = set(seeds)
        for i in seeds:
            for j in (i - 1, i + 1):
                if len(chosen) - len(seeds) >= extra:
                    break
                if 0 <= j < len(self.chunks) and j not in chosen and self._same_page(i, j):
                    chosen.add(j)

        runs: list[list[int]] = []  # consecutive excerpts of the same page
        for i in sorted(chosen):
            if runs and i == runs[-1][-1] + 1 and self._same_page(i, runs[-1][-1]):
                runs[-1].append(i)
            else:
                runs.append([i])
        run_of = {i: n for n, run in enumerate(runs) for i in run}

        merged: list[Hit] = []
        placed: set[int] = set()
        for hit, i in zip(hits, seeds, strict=True):
            if run_of[i] in placed:
                continue  # already given with a better-ranked excerpt of the same passage
            placed.add(run_of[i])
            passage = _merge([self.chunks[j] for j in runs[run_of[i]]])
            merged.append(Hit(passage, hit.score, len(merged) + 1))
        return merged

    # --- persistence (plain JSONL + .npy: no pickle, safe to share) -------------------

    def save(self, index_dir: Path) -> None:
        index_dir.mkdir(parents=True, exist_ok=True)
        save_chunks(self.chunks, index_dir / "chunks.jsonl")
        emb_path = index_dir / "embeddings.npy"
        if self.embeddings is not None:
            np.save(emb_path, self.embeddings)
        elif emb_path.exists():
            emb_path.unlink()  # stale vectors from an older index would not match the chunks
        meta = {
            "chunks": len(self.chunks),
            "dense": self.embeddings is not None,
            # The query must be embedded by the same model as the chunks: record which one.
            "embedder": getattr(self.embedder, "name", None)
            if self.embeddings is not None
            else None,
        }
        (index_dir / "meta.json").write_text(json.dumps(meta, indent=2))

    @classmethod
    def load(
        cls, index_dir: Path, embedder: Embedder | None = None, dense: bool = True
    ) -> HybridIndex:
        """Load an index. If it was built with embeddings, search is hybrid and the query is
        embedded by the model recorded at build time; `dense=False` keeps BM25 only."""
        chunks = list(load_chunks(index_dir / "chunks.jsonl"))
        emb_path = index_dir / "embeddings.npy"
        if not dense or not emb_path.exists():
            return cls(chunks)
        if embedder is None:
            meta_path = index_dir / "meta.json"
            meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
            if not meta.get("embedder"):
                return cls(chunks)  # vectors of unknown origin: safer to ignore them
            try:
                embedder = make_embedder(meta["embedder"])
            except ImportError as exc:  # e.g. the Docker image has no `ollama` package
                print(
                    f"warning: cannot load the embedder {meta['embedder']} ({exc.name} is not "
                    "installed): keyword search only",
                    file=sys.stderr,
                )
                return cls(chunks)
        return cls(chunks, np.load(emb_path), embedder)
