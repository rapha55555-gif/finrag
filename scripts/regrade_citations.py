"""Re-score saved answers after the gold pages of a question are corrected.

Usage: uv run python scripts/regrade_citations.py [results/benchmark] [eval/questions.jsonl]

Only the citation check is redone, from the pages each saved answer cited. No model is
called: the answers stay exactly as they were, so a run is never repeated until it looks
better. Gold pages are added only after checking on the PDF that the page states the answer.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from finrag.evaluate import Graded, format_comparison, load_items, summarize, write_report


def main() -> None:
    bench = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results/benchmark")
    questions = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("eval/questions.jsonl")
    gold = {item.id: item.pages for item in load_items(questions)}

    table = bench / "comparison.md"
    labels = re.findall(r"^\| `([^`]+)`", table.read_text(encoding="utf-8"), re.M)
    label_of = {re.sub(r"[^\w.-]+", "_", label): label for label in labels}

    summaries: dict[str, dict] = {}
    for results in sorted(bench.glob("*/results.jsonl")):
        lines = results.read_text(encoding="utf-8").splitlines()
        rows = [Graded(**json.loads(line)) for line in lines if line.strip()]
        changed = 0
        for row in rows:
            if row.citation_hit is None or not gold.get(row.id):
                continue  # abstained, a trap question, or no gold page to check against
            hit = any(page in gold[row.id] for page in row.cited_pages)
            changed += hit != row.citation_hit
            row.citation_hit = hit
        summary = summarize(rows)
        write_report(rows, summary, results.parent)
        # backend:model, as `finrag compare` names it (folder `ollama_gpt-oss_20b`)
        fallback = f"{results.parent.name.split('_')[0]}:{summary['models'][0]}"
        summaries[label_of.get(results.parent.name, fallback)] = summary
        print(f"{results.parent.name}: {changed} citation(s) re-scored")

    report = [
        f"Benchmark on {len(rows)} questions from `{questions.name}`.",
        "",
        format_comparison(summaries),
        "",
        "Citations re-scored with `scripts/regrade_citations.py` against the current gold pages.",
    ]
    table.write_text("\n".join(report) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
