from pathlib import Path

import pytest
from pypdf import PdfReader, PdfWriter
from pypdf.generic import RectangleObject
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

from finrag.ingest import extract_pages, is_spread_half, parse_doc_name, split_words


@pytest.mark.parametrize(
    ("filename", "expected"),
    [
        ("air_liquide_2025.pdf", ("Air Liquide", 2025)),
        ("LVMH_2025.pdf", ("LVMH", 2025)),
        ("TotalEnergies_2025.pdf", ("TotalEnergies", 2025)),
        ("Exemple_SA-2024.pdf", ("Exemple SA", 2024)),
        ("totalenergies.pdf", ("Totalenergies", None)),
    ],
)
def test_parse_doc_name(filename, expected):
    assert parse_doc_name(Path(filename)) == expected


def test_split_words_overlap():
    words = [str(i) for i in range(10)]
    windows = split_words(" ".join(words), size=4, overlap=1)
    assert windows[0] == "0 1 2 3"
    assert windows[1].startswith("3")  # one word of overlap
    assert windows[-1].endswith("9")  # nothing lost at the end


def test_split_words_rejects_bad_overlap():
    with pytest.raises(ValueError):
        split_words("a b c", size=2, overlap=2)


def test_chunks_keep_company_year_and_page(chunks):
    revenue = [c for c in chunks if "1 234,5" in c.text]
    assert revenue, "the revenue sentence should be extracted from the PDF"
    chunk = revenue[0]
    assert (chunk.company, chunk.year, chunk.page) == ("Exemple SA", 2025, 2)
    assert chunk.label == "Exemple SA 2025, p. 2"
    assert chunk.id.startswith("Exemple_SA_2025:p2:")


def test_chunks_never_span_pages(chunks):
    for chunk in chunks:
        assert chunk.id.split(":")[1] == f"p{chunk.page}"


def test_two_page_spread_keeps_only_the_visible_half(tmp_path):
    """Like AXA's report: each PDF page is one half of a spread that holds both halves' text."""
    spread = tmp_path / "spread.pdf"
    pdf = canvas.Canvas(str(spread), pagesize=(2 * A4[0], A4[1]))
    pdf.drawString(50, 800, "Gauche : message du president.")
    pdf.drawString(A4[0] + 50, 800, "Droite : la croissance des primes atteint 5 %.")
    pdf.save()

    writer = PdfWriter()
    for left in (0, A4[0]):  # left half, then right half, of the same spread
        page = writer.add_page(PdfReader(spread).pages[0])
        page.cropbox = RectangleObject((left, 0, left + A4[0], A4[1]))
    halves = tmp_path / "Spread_2025.pdf"
    writer.write(halves)

    assert all(is_spread_half(page) for page in PdfReader(halves).pages)
    left_page, right_page = extract_pages(halves)
    assert "Gauche" in left_page and "Droite" not in left_page
    assert "Droite" in right_page and "Gauche" not in right_page
