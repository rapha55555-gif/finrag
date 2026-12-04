"""Turn annual-report PDFs into page-aware text chunks.

A chunk never spans two pages, so every answer can cite an exact page. Table rows keep
their cells apart ("Résultat avant impôt | 1 759 | 1 334 | + 31,8 %"), so a model can tell
which figure sits in which column (see `page_text`).
"""

from __future__ import annotations

import json
import logging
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


# --- tables -------------------------------------------------------------------------
# Plain text extraction prints a table row as one run of words: "TOTAL GROUPE 51 223 0
# 16 288 (3 890) (317) (4 207) 179 840" holds eight cells, and a model cannot tell which
# figure is in which column. Two clues tell the cells apart:
# - many reports write thousands with a non-breaking space ("51\u00a0223") and separate
#   cells with an ordinary space;
# - pypdf's layout mode places text where it is drawn, so columns are separated by wide
#   gaps. It scrambles text set in two columns, so it is only used to split table rows.

_SPACES = re.compile(r"[ \u00a0\u202f\t]+")
_COLUMN_GAP = re.compile(r" {3,}")
_THOUSANDS_NBSP = re.compile(r"\d[\u00a0\u202f]\d{3}(?!\d)")
_THOUSANDS_SPACE = re.compile(r"(?<![\d,.])\d{1,3}(?: \d{3})+(?!\d)")
_NOTE = re.compile(r"^\((?:[a-z]|\*{1,3})\)$")  # footnote marker: (a) (*)
_NUMBERED_NOTE = re.compile(r"^\(\d{1,2}\)$")  # (1): a note after a label, (41) after a figure
_VALUE = re.compile(
    r"^[+\-–−]?\s?\(?\s?[+\-–−]?\s?\d[\d\s.,/]*\s?\)?\s?(?:%|[a-zA-Z€$/]{1,4})?$"
)  # 1 234,5 | (466) | + 3,7 % | 1,5 G$ | 1,8 Mb/j | 2025/2024
_NO_VALUE = {"-", "–", "—", "n.s.", "ns", "n.d.", "nd", "n/a", "n.m.", "nm", "na"}


def _collapse(text: str) -> str:
    return _SPACES.sub(" ", text).strip()


def _is_value(cell: str) -> bool:
    core = " ".join(part for part in cell.split(" ") if not _NOTE.match(part)).strip()
    return bool(core) and (core.lower() in _NO_VALUE or bool(_VALUE.match(core)))


def _as_row(cells: list[str]) -> list[str] | None:
    """The cells, if they look like a table row: at least two figures, and figures in at
    least half of the cells. A footnote marker stays with the cell before it."""
    merged: list[str] = []
    for cell in filter(None, cells):
        parts = cell.split(" ")
        note = all(_NOTE.match(part) for part in parts) or (
            all(_NUMBERED_NOTE.match(part) for part in parts) and not _is_value(merged[-1])
            if merged
            else False
        )
        if merged and note:
            merged[-1] += " " + cell
        else:
            merged.append(cell)
    values = sum(_is_value(cell) for cell in merged)
    return merged if len(merged) >= 2 and values >= 2 and 2 * values >= len(merged) else None


def _cells_by_spaces(line: str) -> list[str] | None:
    """For reports that write thousands with a non-breaking space: an ordinary space
    between two figures separates two cells. The label is what comes before them."""
    tokens = [t for t in re.split(r"[ \t]+", line.strip()) if t.strip("\u00a0\u202f")]
    run = 0
    for token in reversed(tokens):
        if not (_NOTE.match(token.strip("\u00a0")) or _is_value(_collapse(token))):
            break
        run += 1
    if run < 2:
        return None
    label = _collapse(" ".join(tokens[: len(tokens) - run]))
    return _as_row([label] + [_collapse(t) for t in tokens[len(tokens) - run :]])


def _layout_columns(page: PageObject) -> dict[str, list[str]]:
    """Each line of the page in layout mode, keyed by its text, split at wide gaps."""
    pypdf_logger = logging.getLogger("pypdf")
    level = pypdf_logger.level
    pypdf_logger.setLevel(logging.ERROR)  # font warnings do not affect positions
    try:
        layout = page.extract_text(extraction_mode="layout")
    except Exception:  # layout mode is best effort: plain text is still extracted
        return {}
    finally:
        pypdf_logger.setLevel(level)
    columns: dict[str, list[str]] = {}
    for line in layout.splitlines():
        cells = [_collapse(cell) for cell in _COLUMN_GAP.split(line.strip())]
        if len(cells) >= 2:
            columns.setdefault(_collapse(line), cells)
    return columns


def _raw_text(page: PageObject) -> str:
    raw = (visible_text(page) if is_spread_half(page) else page.extract_text()) or ""
    return re.sub(r"(\w)-\n(\w)", r"\1\2", raw)  # re-join words hyphenated across lines


def thousands_with_nbsp(texts: list[str]) -> bool:
    """Does the report write thousands with a non-breaking space ("51\u00a0223")? A report
    writes them one way, so this is decided on the whole report, not page by page."""
    nbsp = sum(len(_THOUSANDS_NBSP.findall(text)) for text in texts)
    return nbsp > sum(len(_THOUSANDS_SPACE.findall(text)) for text in texts)


def page_text(page: PageObject, nbsp: bool | None = None, raw: str | None = None) -> str:
    """The page's text: running text as paragraphs, and each table row or key figure on a
    line of its own, cells separated by " | ". `nbsp`: how the report writes thousands
    (see `thousands_with_nbsp`), decided on this page alone if not given."""
    raw = _raw_text(page) if raw is None else raw
    nbsp = thousands_with_nbsp([raw]) if nbsp is None else nbsp
    columns: dict[str, list[str]] | None = None  # layout mode, read only if needed

    lines: list[str] = []
    paragraph: list[str] = []
    for line in raw.splitlines():
        text = _collapse(line)
        if not text:
            continue
        # Even such reports print a few figures with ordinary spaces: "22 023" could be one
        # figure or two cells, so ambiguous lines are left to the layout.
        if nbsp and (_THOUSANDS_NBSP.search(line) or not _THOUSANDS_SPACE.search(line)):
            cells = _cells_by_spaces(line)
        else:
            columns = _layout_columns(page) if columns is None else columns
            cells = _as_row(columns[text]) if text in columns else None
        if cells or _is_value(text):
            if paragraph:
                lines.append(" ".join(paragraph))
                paragraph = []
            lines.append(" | ".join(cells) if cells else text)
        else:
            paragraph.append(text)
    if paragraph:
        lines.append(" ".join(paragraph))
    return "\n".join(lines)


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
    """One string per page (see `page_text`). For a half of a two-page spread, only the
    visible half is kept, otherwise every passage would be attributed to both pages."""
    pages = PdfReader(pdf_path).pages
    raws = [_raw_text(page) for page in pages]
    nbsp = thousands_with_nbsp(raws)
    return [page_text(page, nbsp, raw) for page, raw in zip(pages, raws, strict=True)]


def split_words(text: str, size: int, overlap: int) -> list[str]:
    """Overlapping windows of `size` words. Line breaks are kept, so table rows stay rows."""
    if overlap >= size:
        raise ValueError("overlap must be smaller than the chunk size")
    words = re.findall(r"\S+\s*", text)  # each word with the space or line break after it
    if not words:
        return []
    step = size - overlap
    windows = []
    for start in range(0, len(words), step):
        windows.append("".join(words[start : start + size]).strip())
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
