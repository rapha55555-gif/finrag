import json

import pytest

from finrag.evaluate import (
    EvalItem,
    format_summary,
    grade,
    load_items,
    numbers_match,
    parse_numbers,
    run_eval,
    summarize,
)
from finrag.generate import Answer, Citation
from finrag.pipeline import RAG


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("1 234,5 millions d'euros", [1234.5]),
        ("1,234.5 million", [1234.5]),
        ("hausse de 7,2 %", [7.2]),
        ("3 210 salariés", [3210.0]),
        ("1.234.567 €", [1234567.0]),
        ("revenue of 12.3bn in 2025", [12.3, 2025.0]),
        ("perte de -4,5", [-4.5]),
    ],
)
def test_parse_numbers(text, expected):
    assert parse_numbers(text) == expected


def test_numbers_match_any_scale_and_tolerance():
    assert numbers_match([1234.5], [1.2345])  # millions vs billions
    assert numbers_match([1234.5], [1235.0])  # within 1 %
    assert not numbers_match([1234.5], [1300.0])
    assert numbers_match([], [])


class StaticGenerator:
    model = "fake"

    def __init__(self, text):
        self.text = text

    def answer(self, question, hits):
        hit = hits[0].chunk if hits else None
        citations = [Citation(hit.id, hit.company, hit.page, "")] if hit else []
        return Answer(
            text=self.text, citations=citations, not_found=self.text == "NOT_FOUND", model="fake"
        )


def run_one(index, item, text):
    return grade(item, RAG(index, StaticGenerator(text)).ask(item.question, item.company))


REVENUE = EvalItem(
    id="q1",
    question="Quel est le chiffre d'affaires consolidé 2025 ?",
    company="Exemple SA",
    doc_id="Exemple_SA_2025",
    numbers=[1234.5],
    keywords=["millions"],
    pages=[2],
)


def test_grade_correct_answer(index):
    row = run_one(index, REVENUE, "Il s'élève à 1 234,5 millions d'euros.")
    assert row.correct and row.retrieval_hit and row.citation_hit and row.cited_pages == [2]


def test_grade_wrong_number(index):
    assert run_one(index, REVENUE, "Il s'élève à 1 500 millions d'euros.").correct is False


def test_grade_unanswerable(index):
    item = EvalItem(id="q2", question="Quel est le cours de bourse ?", unanswerable=True)
    assert run_one(index, item, "NOT_FOUND").correct is True
    assert run_one(index, item, "Le cours est de 42 €.").correct is False  # hallucination


def test_summary_and_report(index, tmp_path):
    items = [
        REVENUE,
        EvalItem(id="q2", question="Quel est le cours de bourse ?", unanswerable=True),
    ]
    rows = run_eval(RAG(index, StaticGenerator("1 234,5 millions")), items, progress=False)
    summary = summarize(rows)
    assert summary["accuracy_answerable"] == 1.0
    assert summary["hallucination_rate"] == 1.0  # it answered the unanswerable question
    assert "| Accuracy (answerable) | 100.0% |" in format_summary(summary)


def test_load_items_skips_unverified(tmp_path):
    path = tmp_path / "q.jsonl"
    rows = [{"id": "a", "question": "?"}, {"id": "b", "question": "?", "verified": False}]
    path.write_text("\n".join(json.dumps(r) for r in rows))
    assert [i.id for i in load_items(path)] == ["a"]
    assert len(load_items(path, only_verified=False)) == 2
