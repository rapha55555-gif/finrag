"""Turn annual-report PDFs into page-aware text chunks.

A chunk never spans two pages, so every answer can cite an exact page.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

from pypdf import PageObject, PdfReader

DEFAULT_CHUNK_WORDS = 220
DEFAULT_OVERLAP_WORDS = 40


@dataclass(frozen=True)
class Chunk:
    id: str
    doc_id: str
    company: str
    year: int | None
    page: int  # 1-indexed, as printed by a PDF viewer
    text: str

    @property
    def label(self) -> str:
        year = f" {self.year}" if self.year else ""
        return f"{self.company}{year}, p. {self.page}"

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> Chunk:
        return cls(**data)


def parse_doc_name(path: Path) -> tuple[str, int | None]:
    """`air_liquide_2025.pdf` -> ("Air Liquide", 2025); `LVMH_2025.pdf` -> ("LVMH", 2025).

    The year suffix is optional. Words that contain a capital letter are kept as written
    (`TotalEnergies`, `LVMH`); all-lowercase words are capitalized.
    """
    stem = path.stem
    match = re.match(r"^(?P<name>.+?)[_-](?P<year>(19|20)\d{2})$", stem)
    name, year = (match["name"], int(match["year"])) if match else (stem, None)
    words = [w.capitalize() if w.islower() else w for w in re.split(r"[_-]+", name) if w]
    company = " ".join(words)
    return company, year


def clean_text(text: str) -> str:
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # re-join words hyphenated across lines
    return re.sub(r"\s+", " ", text).strip()


def is_spread_half(page: PageObject) -> bool:
    """Some reports (AXA's, for one) store each page as the left or right half of a
    two-page spread: the page shows only its crop box, but its content is the whole spread."""
    return float(page.mediabox.width) > 1.5 * float(page.cropbox.width)


def visible_text(page: PageObject, margin: float = 2.0) -> str:
    """Text drawn inside the page's crop box only, i.e. what a PDF viewer shows."""
    box = page.cropbox
    left, bottom, right, top = (float(v) for v in (box.left, box.bottom, box.right, box.top))
    parts: list[str] = []

    def keep(text, cm, tm, font_dict, font_size):
        # Position of the text in page space: text matrix x current transformation matrix
        x = tm[4] * cm[0] + tm[5] * cm[2] + cm[4]
        y = tm[4] * cm[1] + tm[5] * cm[3] + cm[5]
        if left - margin <= x <= right + margin and bottom - margin <= y <= top + margin:
            parts.append(text)

    page.extract_text(visitor_text=keep)
    return "".join(parts)


def extract_pages(pdf_path: Path) -> list[str]:
    """One string per page. For a half of a two-page spread, only the visible half is kept,
    otherwise every passage would be attributed to both pages of the spread."""
    reader = PdfReader(pdf_path)
    return [
        clean_text((visible_text(page) if is_spread_half(page) else page.extract_text()) or "")
        for page in reader.pages
    ]


def split_words(text: str, size: int, overlap: int) -> list[str]:
    if overlap >= size:
        raise ValueError("overlap must be smaller than the chunk size")
    words = text.split()
    if not words:
        return []
    step = size - overlap
    windows = []
    for start in range(0, len(words), step):
        windows.append(" ".join(words[start : start + size]))
        if start + size >= len(words):
            break
    return windows


def ingest_pdf(
    pdf_path: Path,
    chunk_words: int = DEFAULT_CHUNK_WORDS,
    overlap_words: int = DEFAULT_OVERLAP_WORDS,
) -> list[Chunk]:
    company, year = parse_doc_name(pdf_path)
    doc_id = pdf_path.stem
    chunks = []
    for page_number, page_text in enumerate(extract_pages(pdf_path), start=1):
        for i, text in enumerate(split_words(page_text, chunk_words, overlap_words)):
            chunks.append(
                Chunk(
                    id=f"{doc_id}:p{page_number}:c{i}",
                    doc_id=doc_id,
                    company=company,
                    year=year,
                    page=page_number,
                    text=text,
                )
            )
    return chunks


def ingest_dir(raw_dir: Path, **kwargs) -> list[Chunk]:
    pdfs = sorted(raw_dir.glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(f"No PDF found in {raw_dir}")
    return [chunk for pdf in pdfs for chunk in ingest_pdf(pdf, **kwargs)]


def save_chunks(chunks: Iterable[Chunk], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(chunk.to_dict(), ensure_ascii=False) + "\n")


def load_chunks(path: Path) -> Iterator[Chunk]:
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield Chunk.from_dict(json.loads(line))
