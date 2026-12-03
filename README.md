# finrag — an AI analyst for annual reports

[![CI](https://github.com/rapha55555-gif/finrag/actions/workflows/ci.yml/badge.svg)](https://github.com/rapha55555-gif/finrag/actions/workflows/ci.yml) ![Python](https://img.shields.io/badge/python-3.12%2B-3776AB?logo=python&logoColor=white) ![Claude API](https://img.shields.io/badge/Claude%20API-citations-D97757) ![Mistral API](https://img.shields.io/badge/Mistral%20API-supported-FA520F) ![Ollama](https://img.shields.io/badge/Ollama-local-000000?logo=ollama&logoColor=white) ![Ruff](https://img.shields.io/badge/code%20style-ruff-261230) ![License](https://img.shields.io/badge/license-MIT-blue)

Ask a question about a company's annual report (in French or English) and get a short
answer **with the exact page of every source**, or an honest *"not in the report"*.
Every change is measured on an evaluation set: accuracy, hallucinations, citation
accuracy, cost and latency.

![finrag answering a question on the LVMH 2025 annual report, with the cited page](docs/demo.png)

*A real question on LVMH's 2025 annual report (local model, no API cost). The figure is on
the cited page, and the quote shows the passage it comes from.*

## Why this project

Annual reports (the French *Document d'enregistrement universel*) run to 400+ pages. Analysts
need figures they can **trust and check**. A chatbot that answers fluently but invents a
number is worse than useless. So the project is built around three rules:

1. **Answer only from the report.** If the retrieved pages do not contain the answer, the
   model must say so (`NOT_FOUND`). Hallucinations are measured on purpose with
   unanswerable questions.
2. **Cite the page.** With the Claude API, citations come from its native citation feature,
   which links each sentence to the excerpt it comes from. Open models cite excerpts as
   `[n]`, and each citation is checked: it must hold a figure of the answer.
3. **Measure everything.** A deterministic grader (no LLM judge) scores each run, so
   results are reproducible and every design choice is backed by numbers.

## How it works

```mermaid
flowchart LR
    subgraph Indexing
        P["PDF reports"] --> C["Page-aware chunks<br/>(never cross a page)"]
        C --> B["BM25 index"]
        C -. optional .-> E["Dense embeddings<br/>multilingual E5"]
    end
    Q["Question"] --> R["Retrieval<br/>RRF fusion + company filter"]
    B --> R
    E -.-> R
    R --> G["Claude API<br/>one document block per excerpt,<br/>native citations"]
    R --> M["Mistral API<br/>numbered citations, checked<br/>against the figures"]
    R -.-> O["Local open models (Ollama)<br/>gpt-oss 20B, Mistral Small 3.2"]
    G --> A["Answer + page citations<br/>or NOT_FOUND"]
    M --> A
    O -.-> A
    A --> V["Eval harness<br/>accuracy, hallucinations,<br/>citations, cost, latency"]
```

| Design choice | Why |
|---|---|
| A chunk never crosses a page | Citations point to one exact page |
| BM25 first, dense embeddings optional | Financial questions hinge on exact terms (line items, years); dense retrieval adds paraphrase recall. The two are fused with Reciprocal Rank Fusion, which needs no tuning |
| Company filter | Avoids mixing up two companies' figures, the most damaging error in practice |
| Native citations (`document` blocks with `citations: enabled`) | The API returns which excerpt backs each sentence, so citations are checked rather than trusted |
| `NOT_FOUND` contract | Makes abstention measurable: the hallucination rate is a first-class metric |
| Three backends, one interface | Claude and Mistral APIs, plus local open models (Ollama: `gpt-oss:20b`, `mistral-small3.2`) for free, private runs. The same questions run on all of them, so the choice of model is a measured trade-off between accuracy, cost and latency |
| Citation check on Mistral and local models | Models asked to cite as `[n]` tend to over-cite: an excerpt is kept only if it contains a figure of the answer, and the quote shown is the passage that holds it |
| Refusal fallbacks on Opus/Sonnet | If a safety classifier declines, the API retries on another model inside the same call |
| No pickle, JSONL + `.npy` index | Safe to share and inspect |

## Evaluation

`finrag eval <questions.jsonl>` scores one model and writes `results/<run>/summary.md`.
`finrag compare <questions.jsonl>` runs the same questions through several models and writes
one table (`results/benchmark/comparison.md`); a model whose API key is missing is skipped
and listed as not run.

| Metric | Definition |
|---|---|
| Accuracy | Expected figures and keywords are in the answer. A figure matches within 1% at any unit scale, or when the answer is more precise and rounds to it (`2 558 M$` for a reference of `2,6 G$`) |
| Hallucination rate | Share of **unanswerable** questions answered anyway |
| Empty answers | The model was cut off or failed: counted as wrong, not as a hallucination, since nothing was made up |
| False abstention rate | Share of answerable questions answered with `NOT_FOUND` |
| Retrieval hit rate | A page containing the answer is among the top-k excerpts (every page that shows the answer counts) |
| Citation accuracy | The answer cites a page that contains the answer |
| Cost / latency | From the API's token usage and wall-clock time |

### How the question set is built

Writing 100 questions by hand is slow; letting a model write them unchecked would grade
the system against its own mistakes. So the set is built in three steps:

1. **A model drafts** a question from a random excerpt on a key topic (revenue, net income,
   dividend, headcount, emissions...) with `scripts/draft_questions.py`.
2. **A grounding filter rejects** any draft whose figures or keywords do not appear in the
   excerpt (7 of the first 22 drafts were rejected).
3. **A human checks** every remaining draft against the PDF and sets `"verified": true`.
   Only verified questions are scored. Checking the first batch against the source pages
   caught drafts that gave a business segment's figure as the group's.

About one question in five is **unanswerable** (periods after the report was published), so
the hallucination rate is measured, not assumed. Format: [`eval/README.md`](eval/README.md).

### Results

Corpus: the 2025 annual reports of TotalEnergies, LVMH, Air Liquide, BNP Paribas and AXA
(~3,100 pages, 12,100 chunks; sources in [`data/README.md`](data/README.md)).

**Spot check on the real reports** (local model `gpt-oss:20b`, every answer checked on the
cited page):

| Question | Answer | Cited page | Check |
|---|---|---|---|
| LVMH 2025 revenue | €80,807m | p. 84 | correct |
| BNP Paribas 2025 net income, group share | €12,225m | p. 155 | correct |
| TotalEnergies 2025 adjusted net income | $15,587m | p. 56 | correct |
| AXA dividend for fiscal 2025 | €2.32 per share | p. 20 | correct |
| Air Liquide headcount, end of 2025 | 65,168 | p. 333 | correct |
| Air Liquide revenue, Q1 2027 *(not in the report)* | abstains | none | correct |

**Benchmark: two open models, run locally.** The 16 verified questions of
[`eval/questions.jsonl`](eval/questions.jsonl) (11 answerable, 5 traps whose answer is not
in the report) through `finrag compare`, with the same retrieval for both models.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/benchmark-dark.svg">
  <img src="docs/benchmark.svg" width="880" alt="Benchmark of gpt-oss 20B and Mistral Small 3.2 24B on 16 questions. Accuracy 81% for both. Citation accuracy 100% for gpt-oss, 89% for Mistral Small. Hallucination rate 0% for both. False abstention 9% for gpt-oss, 18% for Mistral Small. Median time per answer 13.3 s for gpt-oss, 29.9 s for Mistral Small.">
</picture>

| Model | Accuracy | Answerable questions | Hallucinations (5 traps) | False abstentions | Citation accuracy | Median time | Cost |
|---|---|---|---|---|---|---|---|
| gpt-oss 20B (OpenAI, open weights) | 81% (13/16) | 8/11 | 0/5 | 1/11 | 10/10 | 13.3 s | $0 |
| Mistral Small 3.2 24B (Mistral AI, open weights) | 81% (13/16) | 8/11 | 0/5 | 2/11 | 8/9 | 29.9 s | $0 |

Both models run with Ollama on an Apple M4 Pro (24 GB); the raw answers are in
[`results/benchmark/`](results/benchmark/) and the chart is drawn by
`scripts/plot_benchmark.py`. What the numbers say:

- **A tie on accuracy, and no invented answer.** Neither model answered a trap question:
  both said the figure was not in the report.
- **gpt-oss is the better default here:** twice as fast, and every answer cites a page that
  holds the expected figure. Mistral Small gave up more often (`NOT_FOUND` on a question whose page
  was retrieved) and gave one answer without a valid citation.
- **The errors are the interesting part.** Each was checked on the report page:

| Question (expected) | gpt-oss 20B | Mistral Small 3.2 | Cause |
|---|---|---|---|
| AXA: capital gain expected from the sale of AXA IM (about €2.2bn) | €5.1bn, the **sale price** on the same page | `NOT_FOUND`, although the page was retrieved | Two amounts for the same deal on one page |
| Air Liquide: 2025 revenue (€26,940m) | `NOT_FOUND` | `NOT_FOUND` | Retrieval miss (see below): both abstained rather than guess |
| TotalEnergies: Refining & Chemicals Scope 1+2 cut vs 2015 (40%) | "$1.5bn", the next figure in a flattened key-figures block | correct | Flattened layout |
| BNP Paribas: full-time equivalents at end 2025 (179,840) | correct | 177,952, the **2024** column of a flattened table | Flattened table |

With 16 questions, one question moves accuracy by 6 points: the set is being grown to about
100 questions before finer conclusions. The Claude and Mistral API backends are
implemented and tested offline with fakes; they are not in this benchmark because their
APIs are paid.

### What the errors taught me

| Failure seen | Fix in the project |
|---|---|
| When drafting questions, the model took a **segment** figure for the **group** figure (one division's cash flow given as TotalEnergies' total) | Scope is checked by hand on every question; these cases make good trap questions |
| Local-model citations pointed to the right page but **showed an unrelated passage** (the LVMH revenue quote started on greenhouse-gas emissions) | The quote shown is now the passage that holds the answer's figures, and a cited excerpt that contains none of them is dropped |
| It sometimes writes citation markers in its own format (`【1†L2】`) | Normalised before parsing, covered by a test |
| Two AXA citations pointed to a page where the figure is **not visible**. AXA's PDF stores each page as one half of a two-page spread, and text extraction read the whole spread for both halves | Only the text inside the visible area (crop box) is kept. AXA went from 4,018 to 2,113 chunks: half were duplicates filed under the wrong page |
| The local model returned an **empty answer** to a trap question, and the grader counted it as a hallucination | Ollama gives models a 4,096-token window by default; eight excerpts plus gpt-oss's reasoning overflowed it. The window is now 8,192 tokens, and empty answers are counted apart from hallucinations |
| The grader **rejected a correct answer**: `2 558 M$` from a detailed table, against a reference of `2,6 G$` from a key-figures page | A more precise figure that rounds to the reference now counts (references with at least two significant digits only), and each question lists every page that shows its answer |
| Retrieval **missed the simplest question**, Air Liquide's total revenue: BM25 ranked green-taxonomy pages, which repeat "chiffre d'affaires" dozens of times, above the key-figures table | Open. Next step: hybrid dense retrieval or a reranker, measured on the same questions |
| PDF text extraction **flattens tables** (`% % % m€ ...`). In the benchmark, each model once read a neighbouring figure: the next one in a key-figures block (gpt-oss, TotalEnergies), or the 2024 column for 2025 (Mistral Small, BNP Paribas) | Next step: table-aware extraction (see roadmap) |

## Quick start

```bash
git clone https://github.com/rapha55555-gif/finrag && cd finrag
uv sync                                   # Python 3.12+, https://docs.astral.sh/uv/

# 1. Data: put annual reports in data/raw/ as <company>_<year>.pdf (see data/README.md)
#    or try the fictional example report:
uv run python scripts/make_example_report.py
uv run finrag ingest

# 2. API keys: copy .env.example to .env and fill in the keys you have (.env is git-ignored)
cp .env.example .env

# 3. Ask locally and for free with Ollama (no key, nothing leaves the machine) ...
uv sync --extra local && ollama pull gpt-oss:20b
uv run finrag ask "Combien de salariés compte Exemple SA fin 2025 ?" --backend ollama
#    ... or through a paid API: Claude ...
uv run --env-file .env finrag ask "Combien de salariés compte Exemple SA fin 2025 ?"
#    ... or Mistral
uv sync --extra mistral
uv run --env-file .env finrag ask "Combien de salariés compte Exemple SA fin 2025 ?" --backend mistral

# 4. Web demo
uv run --env-file .env streamlit run app/streamlit_app.py

# 5. Evaluate one model, or compare several on the same questions (free local models by default)
uv run finrag eval eval/example.jsonl --backend ollama --out results/gpt-oss
ollama pull mistral-small3.2
uv run finrag compare eval/example.jsonl
```

Options: `--backend claude|mistral|ollama`, `--model` (defaults: `claude-opus-5-5`,
`mistral-large-4-0`, `gpt-oss:20b`), `--effort low|medium|high` (Claude), `--top-k`,
`--company`, `--dense` (hybrid retrieval, needs `uv sync --extra dense`). `finrag compare`
runs `gpt-oss:20b` and `mistral-small3.2` locally by default; `--configs backend:model ...`
chooses other models, including paid API ones.

Docker: `docker build -t finrag . && docker run -p 8501:8501 -v "$PWD/data:/app/data" -e ANTHROPIC_API_KEY -e MISTRAL_API_KEY finrag`

## Project layout

```
src/finrag/
  ingest.py     PDF -> page-aware chunks
  index.py      BM25 + optional dense embeddings, Reciprocal Rank Fusion, persistence
  generate.py   Claude (native citations, refusal fallbacks), Mistral and Ollama backends
  pipeline.py   retrieve -> generate
  evaluate.py   deterministic grader, metrics, reports
  numbers.py    French/English figure parsing, shared by the grader and the citation check
  pricing.py    cost per answer from token usage
  cli.py        finrag ingest | ask | eval | compare
app/            Streamlit demo (URL parameters: ?q=...&company=LVMH&backend=ollama)
docs/           screenshot, benchmark chart
scripts/        draft eval questions, plot the benchmark, write the example report
eval/           question format, example set
tests/          61 tests on generated PDFs, no network or API key needed
```

## Development

```bash
uv run pytest            # tests run offline: API clients are replaced by fakes
uv run ruff check . && uv run ruff format --check .
```

CI runs both on every push (GitHub Actions).

## Roadmap

- [x] First hand-checked questions (16) and a benchmark of two open models
- [ ] Grow the hand-checked set to ~100 questions, including multi-page ones
- [ ] Retrieval for key-figures questions: hybrid dense retrieval or a reranker
- [ ] Native Mistral citations (reference chunks through a tool message) instead of `[n]` markers
- [ ] Table extraction (many figures live in tables that plain text extraction flattens)
- [ ] Compare chunk sizes, top-k and BM25 vs hybrid on the eval set
- [ ] Questions that span several pages or compare two years

## License

MIT for the code. Annual reports belong to their publishers and are not redistributed.
