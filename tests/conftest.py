"""A small, entirely fictional annual report, generated as a real PDF for the tests."""

from pathlib import Path

import pytest
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

from finrag.index import HybridIndex
from finrag.ingest import ingest_dir

PAGES = [
    "Exemple SA - Document d'enregistrement universel 2025. Société fictive créée pour les tests.",
    "Résultats financiers. Le chiffre d'affaires consolidé s'élève à 1 234,5 millions d'euros "
    "en 2025, en hausse de 7,2 % par rapport à 2024. Le résultat net part du groupe atteint "
    "98,7 millions d'euros.",
    "Ressources humaines. Les effectifs atteignent 3 210 salariés au 31 décembre 2025. "
    "Le taux de féminisation du comité exécutif est de 40 %.",
    "Environnement. Les émissions de gaz à effet de serre (scopes 1 et 2) ont baissé de 12 % "
    "grâce à l'électrification du parc de véhicules.",
]


def write_pdf(path: Path, pages: list[str]) -> None:
    pdf = canvas.Canvas(str(path), pagesize=A4)
    for text in pages:
        y = 800
        words, line = text.split(), ""
        for word in words:  # naive line wrapping
            if len(line) + len(word) > 85:
                pdf.drawString(50, y, line)
                y, line = y - 16, ""
            line = f"{line} {word}".strip()
        pdf.drawString(50, y, line)
        pdf.showPage()
    pdf.save()


@pytest.fixture(scope="session")
def raw_dir(tmp_path_factory) -> Path:
    directory = tmp_path_factory.mktemp("raw")
    write_pdf(directory / "Exemple_SA_2025.pdf", PAGES)
    write_pdf(
        directory / "autre_groupe_2025.pdf",
        ["Autre Groupe. Chiffre d'affaires : 50 millions d'euros."],
    )
    return directory


@pytest.fixture(scope="session")
def chunks(raw_dir):
    return ingest_dir(raw_dir, chunk_words=40, overlap_words=10)


@pytest.fixture(scope="session")
def index(chunks) -> HybridIndex:
    return HybridIndex.build(chunks)
