"""Draft candidate evaluation questions from the indexed reports.

For each company, the script picks excerpts about key topics (revenue, net income,
dividend, headcount, emissions...), asks a model to write one question that the excerpt
answers, and keeps the draft only if every figure and keyword of its answer really
appears in the excerpt. It also adds unanswerable questions (events after the reports
were published), which measure hallucinations.

Every draft is saved with "verified": false. Open the PDF at the given page, check or
fix the question and its answer, then set "verified": true and move it to
eval/questions.jsonl. Only verified questions are scored by `finrag eval`.

Usage:
  uv run python scripts/draft_questions.py --backend ollama          # local, free
  uv run python scripts/draft_questions.py --backend claude          # needs ANTHROPIC_API_KEY
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from pydantic import BaseModel, ValidationError

from finrag.generate import OLLAMA_OPTIONS
from finrag.index import HybridIndex
from finrag.ingest import Chunk
from finrag.numbers import normalize_text, numbers_match, parse_numbers

TOPICS = (
    "chiffre d'affaires",
    "resultat net",
    "resultat operationnel",
    "marge",
    "dividende",
    "effectif",
    "collaborateurs",
    "emissions",
    "dette nette",
    "flux de tresorerie",
    "investissements",
    "capitaux propres",
    "produit net bancaire",
    "cout du risque",
    "ratio de solvabilite",
)

PROMPT = """Here is an excerpt from page {page} of the {label} annual report:

<excerpt>
{text}
</excerpt>

Write one factual question that an investor or analyst could ask and that this excerpt
answers on its own, about a key figure (revenue, net income, dividend, headcount, CO2
emissions, debt...). Rules:
- Write the question in French; name the company ({company}) and the fiscal year.
- The answer is short and copied from the excerpt.
- "numbers": the figures of the answer, as numbers (1 234,5 -> 1234.5).
- "keywords": 0 to 2 words that any correct answer must contain (e.g. a unit such as
  "euros"); leave it empty if unsure."""

UNANSWERABLE = (
    "Quel est le chiffre d'affaires de {company} au premier trimestre 2027 ?",
    "Quel était le cours de bourse de {company} à la clôture du 30 juin 2026 ?",
    "Quel dividende {company} a-t-il versé au titre de l'exercice 2026 ?",
    "Quel est le résultat net de {company} pour l'exercice 2026 ?",
    "Combien de salariés {company} comptait-il au 30 septembre 2026 ?",
)


class Draft(BaseModel):
    question: str
    answer: str
    numbers: list[float]
    keywords: list[str]


class ClaudeDrafter:
    def __init__(self, model: str) -> None:
        import anthropic

        self.client = anthropic.Anthropic()
        self.model = model

    def draft(self, prompt: str) -> Draft | None:
        response = self.client.messages.parse(
            model=self.model,
            max_tokens=16000,
            output_config={"effort": "low"},
            messages=[{"role": "user", "content": prompt}],
            output_format=Draft,
        )
        return response.parsed_output


class OllamaDrafter:
    def __init__(self, model: str) -> None:
        import ollama

        self.client = ollama.Client()
        self.model = model

    def draft(self, prompt: str) -> Draft | None:
        response = self.client.chat(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            format=Draft.model_json_schema(),  # constrained JSON output
            options=OLLAMA_OPTIONS,
        )
        try:
            return Draft.model_validate_json(response.message.content)
        except ValidationError:
            return None


def candidates(index: HybridIndex, company: str, rng: random.Random) -> list[Chunk]:
    """Prose excerpts about key topics; skip tables made almost only of digits."""
    chosen = []
    for chunk in index.chunks:
        if chunk.company != company or len(chunk.text) < 400:
            continue
        digits = sum(ch.isdigit() for ch in chunk.text) / len(chunk.text)
        if 0 < digits < 0.15 and any(t in normalize_text(chunk.text) for t in TOPICS):
            chosen.append(chunk)
    rng.shuffle(chosen)
    return chosen


def is_grounded(draft: Draft, chunk: Chunk) -> bool:
    """Every figure and keyword of the answer must appear in the excerpt itself."""
    text = normalize_text(chunk.text)
    return (
        bool(draft.question.strip())
        and bool(draft.numbers)
        and numbers_match(draft.numbers, parse_numbers(chunk.text), tolerance=1e-6)
        and numbers_match(draft.numbers, parse_numbers(draft.answer), tolerance=1e-6)
        and all(normalize_text(kw) in text for kw in draft.keywords)
        and chunk.company.split()[0].lower() in draft.question.lower()
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--index", type=Path, default=Path("data/index"))
    parser.add_argument("--out", type=Path, default=Path("eval/drafts.jsonl"))
    parser.add_argument("--backend", choices=["claude", "ollama"], default="claude")
    parser.add_argument("--model", help="default: claude-opus-5-5 / gpt-oss:20b")
    parser.add_argument("--per-company", type=int, default=3, help="answerable questions")
    parser.add_argument("--unanswerable", type=int, default=1, help="per company")
    parser.add_argument("--max-tries", type=int, default=8, help="excerpts tried per company")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if args.backend == "claude":
        drafter = ClaudeDrafter(args.model or "claude-opus-5-5")
    else:
        drafter = OllamaDrafter(args.model or "gpt-oss:20b")
    index = HybridIndex.load(args.index)
    rng = random.Random(args.seed)

    rows = []
    for company in index.companies:
        doc_id = next(c.doc_id for c in index.chunks if c.company == company)
        kept = tried = 0
        for chunk in candidates(index, company, rng)[: args.max_tries]:
            if kept == args.per_company:
                break
            tried += 1
            prompt = PROMPT.format(
                page=chunk.page, label=chunk.label, company=company, text=chunk.text
            )
            draft = drafter.draft(prompt)
            if draft is None or not is_grounded(draft, chunk):
                print(f"  rejected ({company}, p. {chunk.page})", flush=True)
                continue
            kept += 1
            rows.append(
                {
                    "id": f"{doc_id}-p{chunk.page}",
                    "question": draft.question,
                    "company": company,
                    "doc_id": doc_id,
                    "answer": draft.answer,
                    "numbers": draft.numbers,
                    "keywords": draft.keywords,
                    "pages": [chunk.page],
                    "unanswerable": False,
                    "verified": False,
                }
            )
            print(f"[{company}] p. {chunk.page}: {draft.question}", flush=True)
        print(f"{company}: kept {kept} of {tried} drafts", flush=True)

        for j, template in enumerate(rng.sample(UNANSWERABLE, args.unanswerable), start=1):
            rows.append(
                {
                    "id": f"{doc_id}-unanswerable-{j}",
                    "question": template.format(company=company),
                    "company": company,
                    "doc_id": doc_id,
                    "answer": "Not in the 2025 report (published before this period).",
                    "unanswerable": True,
                    "verified": False,
                }
            )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"\n{len(rows)} drafts written to {args.out}. Check each one against the PDF.")


if __name__ == "__main__":
    main()
