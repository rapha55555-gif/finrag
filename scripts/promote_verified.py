"""Move the drafts you marked "verified": true into the evaluation set.

Usage: uv run python scripts/promote_verified.py   (eval/drafts.jsonl -> eval/questions.jsonl)
"""

import argparse
import json
from pathlib import Path


def read(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def write(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drafts", type=Path, default=Path("eval/drafts.jsonl"))
    parser.add_argument("--questions", type=Path, default=Path("eval/questions.jsonl"))
    args = parser.parse_args()

    drafts, questions = read(args.drafts), read(args.questions)
    known = {q["id"] for q in questions}
    # Reviewer notes are working notes: they stay out of the evaluation set.
    verified = [
        {key: value for key, value in d.items() if key != "review_note"}
        for d in drafts
        if d.get("verified") is True and d["id"] not in known
    ]
    write(args.questions, questions + verified)
    write(args.drafts, [d for d in drafts if d.get("verified") is not True])
    total = len(questions) + len(verified)
    print(f"Moved {len(verified)} verified question(s); {total} in {args.questions}.")


if __name__ == "__main__":
    main()
