from pathlib import Path

import pytest
from pypdf import PdfReader, PdfWriter
from pypdf.generic import RectangleObject
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

from finrag.ingest import (
    extract_pages,
    is_spread_half,
    page_text,
    parse_doc_name,
    split_words,
)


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


# --- tables -------------------------------------------------------------------------


def _pdf(path: Path, draw) -> Path:
    pdf = canvas.Canvas(str(path), pagesize=A4)
    draw(pdf)
    pdf.save()
    return path


def test_table_row_keeps_its_cells_from_their_positions(tmp_path):
    """Thousands written with an ordinary space: the gap between columns splits the cells."""

    def draw(pdf):
        for y, row in (
            (700, ("En millions d'euros", "2025", "2024")),
            (680, ("Résultat net", "2 452", "1 318")),
        ):
            for x, cell in zip((50, 330, 430), row, strict=True):
                pdf.drawString(x, y, cell)

    [text] = extract_pages(_pdf(tmp_path / "Table_2025.pdf", draw))
    assert "Résultat net | 2 452 | 1 318" in text.splitlines()
    assert "En millions d'euros | 2025 | 2024" in text.splitlines()


def test_table_row_keeps_its_cells_from_non_breaking_spaces():
    """Thousands written with a non-breaking space, as in BNP Paribas' and AXA's reports:
    an ordinary space separates cells. (A generated PDF cannot carry the non-breaking
    space through extraction, so the page is a stand-in returning the extracted text.)"""
    from types import SimpleNamespace

    raw = "Effectifs par pays\nTOTAL GROUPE 51\u00a0223 0 (4\u00a0207) 179\u00a0840\n"
    box = SimpleNamespace(width=595)
    page = SimpleNamespace(mediabox=box, cropbox=box, extract_text=lambda **_: raw)
    assert page_text(page).splitlines() == [
        "Effectifs par pays",
        "TOTAL GROUPE | 51 223 | 0 | (4 207) | 179 840",
    ]


def test_running_text_is_one_paragraph_and_a_key_figure_its_own_line(tmp_path):
    def draw(pdf):
        lines = [
            "Le secteur Raffinage-Chimie comprend",
            "les activités de trading.",
            "40%",
            "Réduction des émissions",
            "par rapport à 2015",
        ]
        for i, line in enumerate(lines):
            pdf.drawString(50, 700 - 16 * i, line)

    [text] = extract_pages(_pdf(tmp_path / "Prose_2025.pdf", draw))
    assert text.splitlines() == [
        "Le secteur Raffinage-Chimie comprend les activités de trading.",
        "40%",
        "Réduction des émissions par rapport à 2015",
    ]


def test_split_words_keeps_line_breaks():
    assert split_words("a | 1\nb | 2", size=4, overlap=1) == ["a | 1\nb", "b | 2"]


def test_a_figure_in_brackets_is_a_cell_and_a_letter_a_footnote():
    from finrag.ingest import _cells_by_spaces

    assert _cells_by_spaces("Australie 294 0 107 (41) 10 (31) 529") == [
        "Australie",
        "294",
        "0",
        "107",
        "(41)",
        "10",
        "(31)",
        "529",
    ]
    assert _cells_by_spaces("Dividende 3,70 (a) 579\u00a0384\u00a0423") == [
        "Dividende",
        "3,70 (a)",
        "579 384 423",
    ]


def test_an_ambiguous_line_is_left_to_the_layout():
    """In a report that writes thousands with non-breaking spaces, "2 000 1 500" printed
    with ordinary spaces could be one figure or several: the layout's columns decide."""
    from types import SimpleNamespace

    raw = "Primes 2\u00a0000 1\u00a0500\nSinistres 2 000 1 500\nAutres 22 023\n"
    layout = "Primes      2 000      1 500\nSinistres      2 000      1 500\nAutres 22 023\n"
    box = SimpleNamespace(width=595)

    def extract_text(extraction_mode="plain", **_):
        return layout if extraction_mode == "layout" else raw

    page = SimpleNamespace(mediabox=box, cropbox=box, extract_text=extract_text)
    assert page_text(page).splitlines() == [
        "Primes | 2 000 | 1 500",
        "Sinistres | 2 000 | 1 500",
        "Autres 22 023",
    ]
