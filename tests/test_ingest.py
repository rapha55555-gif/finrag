from pathlib import Path

import pytest

from finrag.ingest import parse_doc_name, split_words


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
