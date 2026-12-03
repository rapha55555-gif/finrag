# finrag — an AI analyst for annual reports

[![CI](https://github.com/rapha55555-gif/finrag/actions/workflows/ci.yml/badge.svg)](https://github.com/rapha55555-gif/finrag/actions/workflows/ci.yml) ![Python](https://img.shields.io/badge/python-3.12%2B-3776AB?logo=python&logoColor=white) ![Claude API](https://img.shields.io/badge/Claude%20API-citations-D97757) ![Ollama](https://img.shields.io/badge/Ollama-local-000000?logo=ollama&logoColor=white) ![Ruff](https://img.shields.io/badge/code%20style-ruff-261230) ![License](https://img.shields.io/badge/license-MIT-blue)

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
2. **Cite the page.** Citations come from the Claude API's native citation feature, which
   links each sentence to the excerpt it comes from. They are not parsed from free text.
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
    R -.-> O["Local model<br/>Ollama gpt-oss:20b"]
    G --> A["Answer + page citations<br/>or NOT_FOUND"]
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
| Two backends | Claude for quality; a local model (Ollama, `gpt-oss:20b`) for free, private runs |
| Citation check on the local model | A local model over-cites: an excerpt is kept only if it contains a figure of the answer, and the quote shown is the passage that holds it |
| Refusal fallbacks on Opus/Sonnet | If a safety classifier declines, the API retries on another model inside the same call |
| No pickle, JSONL + `.npy` index | Safe to share and inspect |

## Evaluation

`finrag eval <questions.jsonl>` scores a run and writes `results/<run>/summary.md`.

| Metric | Definition |
|---|---|
| Accuracy | Expected figures (1% tolerance, any unit scale) and keywords are in the answer |
| Hallucination rate | Share of **unanswerable** questions answered anyway |
| False abstention rate | Share of answerable questions answered with `NOT_FOUND` |
| Retrieval hit rate | A page containing the answer is among the top-k excerpts |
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
(~3,100 pages, 14,000 chunks; sources in [`data/README.md`](data/README.md)).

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

**Benchmark (in progress):** ~100 hand-checked questions, comparing Claude Opus 5.5,
Sonnet 5.5, Haiku 5.5 and the local model on accuracy, hallucination rate, citation accuracy,
cost and latency. Results will be published here from `results/*/summary.md`.

### What the errors taught me

| Failure seen | Fix in the project |
|---|---|
| When drafting questions, the model took a **segment** figure for the **group** figure (one division's cash flow given as TotalEnergies' total) | Scope is checked by hand on every question; these cases make good trap questions |
| Local-model citations pointed to the right page but **showed an unrelated passage** (the LVMH revenue quote started on greenhouse-gas emissions) | The quote shown is now the passage that holds the answer's figures, and a cited excerpt that contains none of them is dropped |
| It sometimes writes citation markers in its own format (`【1†L2】`) | Normalised before parsing, covered by a test |
| PDF text extraction **flattens tables** (`% % % m€ ...`) | Next step: table-aware extraction (see roadmap) |

## Quick start

```bash
git clone https://github.com/rapha55555-gif/finrag && cd finrag
uv sync                                   # Python 3.12+, https://docs.astral.sh/uv/

# 1. Data: put annual reports in data/raw/ as <company>_<year>.pdf (see data/README.md)
#    or try the fictional example report:
uv run python scripts/make_example_report.py
uv run finrag ingest

# 2. Ask, with Claude (needs ANTHROPIC_API_KEY) ...
uv run finrag ask "Combien de salariés compte Exemple SA fin 2025 ?"
#    ... or locally and for free with Ollama
uv sync --extra local && ollama pull gpt-oss:20b
uv run finrag ask "Combien de salariés compte Exemple SA fin 2025 ?" --backend ollama

# 3. Web demo
uv run streamlit run app/streamlit_app.py

# 4. Evaluate
uv run finrag eval eval/example.jsonl --model claude-haiku-5-5 --out results/haiku
```

Options: `--model` (`claude-opus-5-5` by default, `claude-sonnet-5-5`, `claude-haiku-5-5`),
`--effort low|medium|high`, `--top-k`, `--company`, `--dense` (hybrid retrieval, needs
`uv sync --extra dense`).

Docker: `docker build -t finrag . && docker run -p 8501:8501 -v "$PWD/data:/app/data" -e ANTHROPIC_API_KEY finrag`

## Project layout

```
src/finrag/
  ingest.py     PDF -> page-aware chunks
  index.py      BM25 + optional dense embeddings, Reciprocal Rank Fusion, persistence
  generate.py   Claude (native citations, refusal fallbacks) and Ollama backends
  pipeline.py   retrieve -> generate
  evaluate.py   deterministic grader, metrics, reports
  numbers.py    French/English figure parsing, shared by the grader and the citation check
  pricing.py    cost per answer from token usage
  cli.py        finrag ingest | ask | eval
app/            Streamlit demo (URL parameters: ?q=...&company=LVMH&backend=ollama)
docs/           screenshot
scripts/        draft eval questions, write the example report
eval/           question format, example set
tests/          40 tests on a generated PDF, no network or API key needed
```

## Development

```bash
uv run pytest            # tests run offline: API clients are replaced by fakes
uv run ruff check . && uv run ruff format --check .
```

CI runs both on every push (GitHub Actions).

## Roadmap

- [ ] Hand-checked evaluation set on 5 CAC 40 reports and benchmark results above
- [ ] Table extraction (many figures live in tables that plain text extraction flattens)
- [ ] Compare chunk sizes, top-k and BM25 vs hybrid on the eval set
- [ ] Questions that span several pages or compare two years

## License

MIT for the code. Annual reports belong to their publishers and are not redistributed.
