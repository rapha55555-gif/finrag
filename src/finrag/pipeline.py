"""Retrieve, then generate."""

from __future__ import annotations

from dataclasses import dataclass

from finrag.generate import Answer, Generator
from finrag.index import Hit, HybridIndex


@dataclass
class RagResult:
    question: str
    answer: Answer
    hits: list[Hit]


class RAG:
    def __init__(self, index: HybridIndex, generator: Generator, top_k: int = 8) -> None:
        self.index = index
        self.generator = generator
        self.top_k = top_k

    def ask(self, question: str, company: str | None = None) -> RagResult:
        hits = self.index.search(question, k=self.top_k, company=company)
        return RagResult(question, self.generator.answer(question, hits), hits)
