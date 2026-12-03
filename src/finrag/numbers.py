"""Read figures written the French or the English way, and compare them.

Shared by the grader (is the expected figure in the answer?) and by the local backend
(which excerpt actually contains the figure the model gave?).
"""

from __future__ import annotations

import re
import unicodedata

NUMBER_RE = re.compile(
    r"(?<![\d.,])-?(?:\d{1,3}(?:[ \u00a0\u202f]\d{3})+(?:[.,]\d+)?|\d+(?:[.,]\d+)*)"
)
SCALES = (1.0, 1e3, 1e-3, 1e6, 1e-6, 1e9, 1e-9)


def _to_float(raw: str) -> float | None:
    s = re.sub(r"[ \u00a0\u202f]", "", raw)
    if "," in s and "." in s:  # the last separator is the decimal one
        if s.rfind(",") > s.rfind("."):
            s = s.replace(".", "").replace(",", ".")
        else:
            s = s.replace(",", "")
    elif s.count(",") == 1 and len(s.split(",")[1]) != 3:
        s = s.replace(",", ".")  # French decimal comma: "7,2"
    elif "," in s:
        s = s.replace(",", "")  # English thousands: "1,234"
    elif s.count(".") > 1:
        s = s.replace(".", "")  # "1.234.567"
    try:
        return float(s)
    except ValueError:
        return None


def parse_numbers(text: str) -> list[float]:
    """Extract numbers written the French or the English way."""
    values = (_to_float(m.group()) for m in NUMBER_RE.finditer(text))
    return [v for v in values if v is not None]


def numbers_match(expected: list[float], found: list[float], tolerance: float = 0.01) -> bool:
    def close(e: float) -> bool:
        return any(abs(f * s - e) <= tolerance * max(abs(e), 1e-9) for f in found for s in SCALES)

    return all(close(e) for e in expected)


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.lower())
    return "".join(ch for ch in text if not unicodedata.combining(ch))


def key_figures(text: str) -> list[float]:
    """Figures that identify an answer: citation markers and bare years are left out."""
    text = re.sub(r"\[\d+\]", " ", text)
    return [v for v in parse_numbers(text) if not (v.is_integer() and 1900 <= v <= 2100)]
