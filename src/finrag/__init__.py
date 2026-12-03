"""finrag: question answering over annual reports, with page-level citations."""

from finrag.generate import (
    Answer,
    ClaudeGenerator,
    MistralGenerator,
    OllamaGenerator,
    make_generator,
)
from finrag.index import HybridIndex
from finrag.ingest import Chunk, ingest_dir, ingest_pdf
from finrag.pipeline import RAG, RagResult

__all__ = [
    "RAG",
    "Answer",
    "Chunk",
    "ClaudeGenerator",
    "HybridIndex",
    "MistralGenerator",
    "OllamaGenerator",
    "RagResult",
    "ingest_dir",
    "ingest_pdf",
    "make_generator",
]
