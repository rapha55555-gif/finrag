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


def _normalize(raw: str) -> str:
    """Turn a figure written "1 234,5" or "1,234.5" into "1234.5"."""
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
    return s


def _to_float(raw: str) -> float | None:
    try:
        return float(_normalize(raw))
    except ValueError:
        return None


def parse_numbers(text: str) -> list[float]:
    """Extract numbers written the French or the English way."""
    values = (_to_float(m.group()) for m in NUMBER_RE.finditer(text))
    return [v for v in values if v is not None]


def parse_figures(text: str) -> list[tuple[float, int]]:
    """Like `parse_numbers`, with the number of decimals as written ("2,6" -> (2.6, 1))."""
    figures = []
    for match in NUMBER_RE.finditer(text):
        s = _normalize(match.group())
        try:
            figures.append((float(s), len(s.split(".")[1]) if "." in s else 0))
        except ValueError:
            continue
    return figures


def decimals(value: float) -> int:
    """Decimals of a reference figure stored as a float: 2.6 -> 1, 26940.0 -> 0."""
    text = f"{value:f}".rstrip("0")
    return len(text.split(".")[1]) if "." in text else 0


def numbers_match(expected: list[float], found: list[float], tolerance: float = 0.01) -> bool:
    def close(e: float) -> bool:
        return any(abs(f * s - e) <= tolerance * max(abs(e), 1e-9) for f in found for s in SCALES)

    return all(close(e) for e in expected)


def answer_has_figures(expected: list[float], answer: str, tolerance: float = 0.01) -> bool:
    """Every expected figure is in the answer, at any unit scale, either:
    - within `tolerance` (1 %): "1 234,5 M\u20ac" matches 1.2345 billion; or
    - written more precisely than the reference and rounding to it: "2 558 M$" matches a
      reference of "2,6 G$". Only for references with at least two significant digits,
      so that "4,6 %" does not pass for "5 %".
    """
    found = parse_figures(answer)

    def close(e: float) -> bool:
        unit_e = 10.0 ** -decimals(e)
        for f, d in found:
            for s in SCALES:
                gap = abs(f * s - e)
                if gap <= tolerance * max(abs(e), 1e-9):
                    return True
                more_precise = 10.0**-d * s <= unit_e
                if more_precise and unit_e * 10 <= abs(e) + 1e-9 and gap <= unit_e / 2 + 1e-9:
                    return True
        return False

    return all(close(e) for e in expected)


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.lower())
    return "".join(ch for ch in text if not unicodedata.combining(ch))


def key_figures(text: str) -> list[float]:
    """Figures that identify an answer: citation markers and bare years are left out."""
    text = re.sub(r"\[\d+\]", " ", text)
    return [v for v in parse_numbers(text) if not (v.is_integer() and 1900 <= v <= 2100)]
