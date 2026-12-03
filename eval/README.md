# Evaluation set

One question per line (`questions.jsonl`):

```json
{"id": "tte-2025-01", "question": "Quel est le chiffre d'affaires 2025 de TotalEnergies ?",
 "company": "TotalEnergies", "doc_id": "totalenergies_2025", "answer": "…",
 "numbers": [195.6], "keywords": ["milliards"], "pages": [12], "unanswerable": false, "verified": true}
```

| Field | Meaning |
|---|---|
| `numbers` | figures every correct answer must contain (1% tolerance, any unit scale) |
| `keywords` | words every correct answer must contain (case and accents ignored) |
| `pages` | pages of the PDF that contain the answer: used to score retrieval and citations |
| `unanswerable` | the reports do not contain the answer: the only correct reply is to abstain |
| `verified` | `false` for drafts; only human-checked questions are scored |

Aim for about 100 questions: roughly 80 answerable (figures, text, multi-page) and 20 unanswerable, which measure hallucinations.

## Building the set

1. `uv run python scripts/draft_questions.py --backend ollama` drafts questions into
   `eval/drafts.jsonl` (3 per company from key-topic excerpts, plus 1 unanswerable one).
   A draft is kept only if every figure of its answer appears in the source excerpt.
2. **Check every draft against the PDF** (open it at the page in `pages`):
   - the figure is right *for the year and scope asked* (group vs. segment, 2025 vs. 2024,
     reported vs. adjusted);
   - the question is unambiguous: one correct answer, which an analyst would phrase the same way;
   - `numbers` and `keywords` are what a correct answer *must* contain, nothing more;
   - for an unanswerable question, the report really does not contain the answer.
   Fix what is wrong, delete what cannot be fixed, then set `"verified": true`.
3. `uv run python scripts/promote_verified.py` moves verified drafts into `eval/questions.jsonl`.
4. Write some questions by hand too: drafts from single excerpts are easy; real analyst
   questions often need a table or two pages.

An eval set is only as good as its answers.

`example.jsonl` runs against the fictional report used in the tests (`tests/conftest.py`).

## Running the benchmark

```bash
cp .env.example .env            # add ANTHROPIC_API_KEY and MISTRAL_API_KEY
uv sync --extra mistral --extra local
uv run --env-file .env finrag compare eval/questions.jsonl
```

Every model answers the same verified questions. The table is written to
`results/benchmark/comparison.md`, with one folder of detailed answers per model. A model
whose key is missing is skipped and listed as not run, so a partial benchmark is still
usable. To limit the cost of a first run, add `--limit 10` or choose the models with
`--configs mistral:mistral-small-latest claude:claude-haiku-5-5 ollama:gpt-oss:20b`.
