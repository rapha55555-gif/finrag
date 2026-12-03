"""Evaluation harness: is the answer right, is it grounded, what did it cost?

Grading is deterministic (no LLM judge), so a score can be reproduced and audited:
- numbers: every expected figure must appear in the answer, at any unit scale, within
  1% ("1 234,5 M€" matches 1.2345 billion) or written more precisely and rounding to it
  ("2 558 M$" matches a reference of "2,6 G$");
- keywords: every expected keyword must appear (case and accents ignored);
- unanswerable questions: the only correct answer is to abstain (NOT_FOUND). Answering
  them anyway is counted as a hallucination;
- an empty answer (the model was cut off or failed) is wrong, but it is not a
  hallucination: nothing was made up. Empty answers are counted separately.
"""

from __future__ import annotations

import json
import statistics
from dataclasses import asdict, dataclass
from pathlib import Path

from pydantic import BaseModel, Field

from finrag.numbers import answer_has_figures, normalize_text
from finrag.pipeline import RAG, RagResult


class EvalItem(BaseModel):
    id: str
    question: str
    company: str | None = None
    doc_id: str | None = None
    answer: str = ""  # reference answer, for humans reading the report
    numbers: list[float] = Field(default_factory=list)
    keywords: list[str] = Field(default_factory=list)
    pages: list[int] = Field(default_factory=list)  # pages that contain the answer
    unanswerable: bool = False
    verified: bool = True  # False = drafted by a model, not yet checked by a human


def load_items(path: Path, only_verified: bool = True) -> list[EvalItem]:
    items = [
        EvalItem.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return [item for item in items if item.verified or not only_verified]


@dataclass
class Graded:
    id: str
    question: str
    reference: str
    answer: str
    correct: bool | None  # None = no automatic criterion, needs a human
    abstained: bool
    empty: bool  # no answer at all: the model was cut off or failed
    unanswerable: bool
    retrieval_hit: bool | None  # the excerpt holding the answer was retrieved
    citation_hit: bool | None  # the answer cited a gold page
    cited_pages: list[int]
    model: str
    cost_usd: float
    latency_s: float


def _page_hit(pairs: set[tuple[str, int]], item: EvalItem) -> bool | None:
    if not item.pages:
        return None
    return any(page in item.pages and (item.doc_id in (None, doc)) for doc, page in pairs)


def _answer_retrieved(hits: list, item: EvalItem) -> bool | None:
    """The excerpt that holds the answer reached the model: on a gold page, with the expected
    figures and keywords. A page is cut into several excerpts, so retrieving one of its
    excerpts proves nothing (AXA p. 25: six excerpts, and the one retrieved was about
    another deal)."""
    if not item.pages:
        return None
    for hit in hits:
        chunk = hit.chunk
        if chunk.page not in item.pages or item.doc_id not in (None, chunk.doc_id):
            continue
        text = normalize_text(chunk.text)
        if (not item.numbers or answer_has_figures(item.numbers, chunk.text)) and all(
            normalize_text(kw) in text for kw in item.keywords
        ):
            return True
    return False


def grade(item: EvalItem, result: RagResult) -> Graded:
    answer = result.answer
    empty = not answer.text.strip()
    if item.unanswerable:
        correct: bool | None = answer.not_found
    elif answer.not_found or answer.refused or empty:
        correct = False
    elif not item.numbers and not item.keywords:
        correct = None
    else:
        text = normalize_text(answer.text)
        correct = answer_has_figures(item.numbers, answer.text) and all(
            normalize_text(kw) in text for kw in item.keywords
        )

    cited = answer.cited_pages
    return Graded(
        id=item.id,
        question=item.question,
        reference=item.answer,
        answer=answer.text,
        correct=correct,
        abstained=answer.not_found,
        empty=empty,
        unanswerable=item.unanswerable,
        retrieval_hit=_answer_retrieved(result.hits, item),
        citation_hit=_page_hit(cited, item) if not answer.not_found else None,
        cited_pages=sorted(page for _, page in cited),
        model=answer.model,
        cost_usd=answer.cost_usd,
        latency_s=answer.latency_s,
    )


def run_eval(rag: RAG, items: list[EvalItem], progress: bool = True) -> list[Graded]:
    rows = []
    for i, item in enumerate(items, start=1):
        result = rag.ask(item.question, company=item.company)
        rows.append(grade(item, result))
        if progress:
            mark = {True: "ok", False: "FAIL", None: "?"}[rows[-1].correct]
            print(f"[{i}/{len(items)}] {mark:4} {item.id}", flush=True)
    return rows


def _rate(values: list[bool | None]) -> float | None:
    known = [v for v in values if v is not None]
    return sum(known) / len(known) if known else None


def summarize(rows: list[Graded]) -> dict:
    answerable = [r for r in rows if not r.unanswerable]
    unanswerable = [r for r in rows if r.unanswerable]
    latencies = [r.latency_s for r in rows]
    return {
        "questions": len(rows),
        "accuracy": _rate([r.correct for r in rows]),
        "accuracy_answerable": _rate([r.correct for r in answerable]),
        "hallucination_rate": _rate([not (r.abstained or r.empty) for r in unanswerable]),
        "false_abstention_rate": _rate([r.abstained for r in answerable]),
        "retrieval_hit_rate": _rate([r.retrieval_hit for r in answerable]),
        "citation_accuracy": _rate([r.citation_hit for r in answerable]),
        "empty_answers": sum(r.empty for r in rows),
        "needs_human_review": sum(r.correct is None for r in rows),
        "mean_cost_usd": statistics.fmean(r.cost_usd for r in rows) if rows else 0.0,
        "total_cost_usd": sum(r.cost_usd for r in rows),
        "median_latency_s": statistics.median(latencies) if latencies else 0.0,
        "models": sorted({r.model for r in rows}),
    }


SUMMARY_LABELS = {
    "accuracy": "Accuracy (all questions)",
    "accuracy_answerable": "Accuracy (answerable)",
    "hallucination_rate": "Hallucination rate (unanswerable questions answered anyway)",
    "false_abstention_rate": "False abstention rate",
    "retrieval_hit_rate": "Retrieval hit rate (excerpt holding the answer in top-k)",
    "citation_accuracy": "Citation accuracy (gold page cited)",
    "mean_cost_usd": "Mean cost per question (USD)",
    "median_latency_s": "Median latency",
}


def format_summary(summary: dict) -> str:
    lines = [
        f"Model: {', '.join(summary['models'])} - {summary['questions']} questions",
        "",
        "| Metric | Value |",
        "|---|---|",
    ]
    for key, label in SUMMARY_LABELS.items():
        lines.append(f"| {label} | {_shown(key, summary[key])} |")
    if summary["empty_answers"]:
        lines.append(
            f"\n{summary['empty_answers']} empty answer(s): the model was cut off or failed. "
            "Counted as wrong, not as hallucinations."
        )
    if summary["needs_human_review"]:
        lines.append(f"\n{summary['needs_human_review']} answer(s) have no automatic criterion.")
    return "\n".join(lines)


COMPARISON_COLUMNS = {
    "accuracy": "Accuracy",
    "hallucination_rate": "Hallucination rate",
    "citation_accuracy": "Citation accuracy",
    "empty_answers": "Empty answers",
    "mean_cost_usd": "Cost / question",
    "median_latency_s": "Median latency",
}


def _shown(key: str, value: float | None) -> str:
    if value is None:
        return "n/a"
    if key == "empty_answers":
        return str(value)
    if key.endswith("_usd"):
        return f"${value:.4f}"
    if key.endswith("_s"):
        return f"{value:.1f} s"
    return f"{value:.1%}"


def format_comparison(summaries: dict[str, dict]) -> str:
    """One row per configuration, on the same questions: the benchmark table."""
    lines = [
        "| Configuration | Questions | " + " | ".join(COMPARISON_COLUMNS.values()) + " |",
        "|---|---|" + "---|" * len(COMPARISON_COLUMNS),
    ]
    for label, summary in summaries.items():
        cells = [_shown(key, summary[key]) for key in COMPARISON_COLUMNS]
        lines.append(f"| `{label}` | {summary['questions']} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_report(rows: list[Graded], summary: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "results.jsonl").open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(asdict(row), ensure_ascii=False) + "\n")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    (out_dir / "summary.md").write_text(format_summary(summary) + "\n", encoding="utf-8")
