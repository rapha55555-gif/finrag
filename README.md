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
        P["PDF reports"] --> C["Page-aware chunks<br/>(never cross a page),<br/>table rows keep their cells"]
        C --> B["BM25 index"]
        C -. optional .-> E["Dense embeddings<br/>bge-m3, local via Ollama"]
    end
    Q["Question"] --> R["Retrieval<br/>BM25 and embeddings interleaved,<br/>company filter,<br/>neighbouring excerpts"]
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
| Table rows keep their cells | Plain text extraction prints a table row as one run of words: in "TOTAL GROUPE 51 223 0 16 288 (3 890) (317) (4 207) 179 840", nothing tells where a cell ends, and models took the wrong cell. Rows now keep their cells, separated by a vertical bar. Reports that write thousands with a non-breaking space (AXA, BNP Paribas) are split on ordinary spaces; for the others, the columns come from pypdf's layout mode, used only for table rows because it scrambles text set in two columns. Every word of every page is kept, in the same order (checked on the five reports) |
| BM25 plus dense embeddings (hybrid) | BM25 catches exact terms (a segment name, a line item, a year); embeddings (`bge-m3`, multilingual, run locally by Ollama) catch meaning, such as the one sentence that states the group's revenue among hundreds of pages that repeat "chiffre d'affaires". Each search fails where the other succeeds (see the errors below) |
| The two rankings are interleaved | Each search contributes its next best excerpt in turn, so the first result of each always reaches the model. Reciprocal Rank Fusion (k=60) was tried first: it favoured excerpts both searches rank as merely good and pushed out a page BM25 ranked first. Interleaving has no weight to tune on a small question set |
| Neighbouring excerpts | The answer can sit in the excerpt next to the one retrieved (AXA: the sale is introduced in the excerpt ranked 2nd, its gain stated in the next one). The excerpts just before and after the best results, on the same page, are added, 4 at most, and excerpts that touch are merged into one passage. Nothing retrieved is dropped, and the prompt grows by about 40% (4,900 tokens at most on the benchmark) |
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
| Retrieval hit rate | The excerpt that holds the answer (on a page that shows it, with the expected figures) is among the top-k excerpts given to the model. Another excerpt of the same page does not count: a page is cut into several excerpts |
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
(~3,100 pages, 12,500 chunks; sources in [`data/README.md`](data/README.md)).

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
in the report) through `finrag compare`, with the same retrieval for both models: hybrid
search (BM25 + `bge-m3` embeddings), the neighbouring excerpts of the best results, and
table rows that keep their cells.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/benchmark-dark.svg">
  <img src="docs/benchmark.svg" width="880" alt="Benchmark of gpt-oss 20B and Mistral Small 3.2 24B on 16 questions. Accuracy 81% for gpt-oss, 100% for Mistral Small. Citation accuracy 91% for gpt-oss, 100% for Mistral Small. Hallucination rate 20% for gpt-oss, 0% for Mistral Small. False abstention 0% for both. Median time per answer 12.4 s for gpt-oss, 34.1 s for Mistral Small.">
</picture>

| Model | Accuracy | Answerable questions | Hallucinations (5 traps) | False abstentions | Citation accuracy | Median time | Cost |
|---|---|---|---|---|---|---|---|
| gpt-oss 20B | 81% (13/16) | 9/11 | 1/5 | 0/11 | 10/11 | 12.4 s | $0 |
| Mistral Small 3.2 | 100% (16/16) | 11/11 | 0/5 | 0/11 | 11/11 | 34.1 s | $0 |

**What each change did.** The same models and questions, run four times. Between the first
two runs, the AXA question was reworded to name the group's scope (see below):

| | Keywords only (BM25) | Hybrid (BM25 + `bge-m3`) | + neighbouring excerpts | + table rows with their cells |
|---|---|---|---|---|
| The excerpt holding the answer reaches the model | 9/11 | 10/11 | 11/11 | 11/11 |
| Correct answers, gpt-oss 20B | 13/16 | 13/16 | 13/16 | 13/16 |
| Correct answers, Mistral Small 3.2 | 13/16 | 15/16 | 16/16 | 16/16 |
| False abstentions, gpt-oss / Mistral Small | 1 / 2 | 1 / 0 | 0 / 0 | 0 / 0 |
| Traps answered anyway, gpt-oss / Mistral Small | 0 / 0 | 0 / 0 | 1 / 0 | 1 / 0 |
| Median time, gpt-oss / Mistral Small | 13.3 s / 29.9 s | 10.3 s / 27.3 s | 11.4 s / 35.9 s | 12.4 s / 34.1 s |

Both models run with Ollama on an Apple M4 Pro (24 GB); the raw answers are in
[`results/benchmark/`](results/benchmark/) and the chart is drawn by
`scripts/plot_benchmark.py`. What the numbers say:

- **Retrieval was the bottleneck for Mistral Small.** Once the excerpt that holds the answer
  reaches it, it answers all 16 questions and abstains on all five traps.
- **More text has a cost.** Neighbouring excerpts make prompts about 40% longer. Mistral
  Small reads about 140 tokens per second on this machine, so its median time rises from
  27.3 s to 35.9 s; gpt-oss is barely slower.
- **With table rows, search alone reaches 11 of 11.** The excerpt holding the answer now
  reaches the model even without neighbouring excerpts, which add about 36% more text. The
  rows that mislead gpt-oss (below) come from search itself, not from the neighbours, so
  removing them would only save time. They stay on until the larger question set shows
  whether they still help.
- **gpt-oss stays at 13: clean tables fixed one error and exposed another.** Neighbouring
  excerpts fixed AXA but brought in more tables, flattened into runs of numbers, and gpt-oss
  took the wrong cell in two of them. Table rows now keep their cells, and it reads BNP
  Paribas' headcount right. None of its three errors is a misread cell any more: each time,
  both figures are on the page, cleanly laid out, and it picks the wrong one. Mistral Small,
  given the same passages, picks the right one each time.
- **Each error was checked on the report page:**

| Question (expected) | gpt-oss 20B | Cause |
|---|---|---|
| Air Liquide: dividend for fiscal 2026 *(trap: not in the report)* | €3.70 per share "for fiscal 2026": the dividend for 2025, paid on 20 May 2026 | **Payment year taken for the fiscal year.** The dividend history now reads "2025 \| 20 mai 2026 \| 3,70", and the notes to the accounts state "au titre de 2025" in a sentence. Same answer before the tables were fixed |
| BNP Paribas: BCEF pre-tax income (€1,563m) | €1,759m, the line "Résultat avant impôt" just above, before the share of Wealth Management is removed | **Wrong line** in a table it now gets cell by cell (same answer in every run since hybrid search) |
| TotalEnergies: Refining & Chemicals, cut in Scope 1+2 CO2 emissions since 2015 (40%) | "8 Mt CO2e, from 22 to 14": the segment's **Scope 1** row in the emissions table (p. 181) | **Wrong scope.** The segment's key-figures page (p. 111), also given, states 40% for Scope 1+2. gpt-oss gave the right 40% in the previous run only; in the first runs it gave $1.5bn, the next figure of the flattened key-figures block |

Mistral Small 3.2 answered every question correctly.

Citations count when they point to any page that states the answer; they check the source,
not the answer (gpt-oss's wrong BNP figure cites a page that holds both figures). Four
questions gained pages after a check on the PDF (Air Liquide's revenue is printed on 11
pages; TotalEnergies' figure on p. 54 and 102; AXA's premium growth on p. 35; BNP Paribas'
headcount in a country table on p. 916), and the runs were re-scored with
`scripts/regrade_citations.py`, which reuses the saved answers and calls no model.

With 16 questions, one question moves accuracy by 6 points, and a model can read the same
page differently when the other excerpts change (gpt-oss on BNP Paribas, then on
TotalEnergies): the set is being
grown to about 100 questions before finer conclusions. The Claude and Mistral API backends
are implemented and tested offline with fakes; they are not in this benchmark because their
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
| Retrieval **missed the simplest question**, Air Liquide's total revenue. The report says "chiffre d'affaires" 257 times, 68 of them in green-taxonomy passages: BM25 ranked nine passages above the first page that states the figure, and the plainest sentence 133rd | Hybrid search: BM25 plus `bge-m3` embeddings, a multilingual model run locally by Ollama. The excerpt holding the answer now reaches the model for 10 of 11 questions (9 before), and no question ranks it lower. A simpler change does as well on this small set: BM25 statistics computed on the searched report only (10 of 11, the same miss). It is next in line, to be measured on the larger set |
| The retrieval metric **counted a page as found** when any of its excerpts was retrieved. On AXA's p. 25, cut into six excerpts, the one retrieved was about another deal: the models never saw the answer, yet retrieval looked perfect | Retrieval now counts only the excerpt that holds the expected figures. The published "gold page found" counts (10 and 11 of 11) became 9 and 10 |
| Embeddings alone ranked TotalEnergies' Refining & Chemicals page **82nd**: they matched the group's climate targets, not the segment name. Reciprocal Rank Fusion then pushed out the page BM25 ranked first | The two rankings are **interleaved**, so the first result of each search always reaches the model |
| On AXA, the excerpt with the group's €2.2bn gain ranked **9th**, just outside the 8 given to the model, right after the excerpt retrieved from the same page. Mistral Small gave the €1,656m gain from the **parent company's own accounts** (AXA SA) instead; naming the group in the question did not help | **Neighbouring excerpts**: the excerpts just before and after the best results, on the same page, are added (4 at most) and merged into passages. The excerpt holding the answer now reaches the model for 11 of 11 questions, and both models answer AXA. The cost: prompts about 40% longer, and more flattened tables in them (next row) |
| PDF text extraction **flattens tables** (`% % % m€ ...`): a row loses its column headers. Across the runs, models took the wrong cell five times: the next figure in a key-figures block (TotalEnergies), the 2024 column for 2025, the line above the right one, the first column of a total row (BNP Paribas), and the payment year for the fiscal year (Air Liquide). It was the main source of errors | **Table rows keep their cells** (see the design choices). gpt-oss now reads BNP Paribas' headcount row right. A clean table is not enough, though: it still takes the line above the right one and the payment year for the fiscal year, and a table it can now read led it to a new error (next row) |
| With TotalEnergies' emissions table now readable, gpt-oss answered with the **Scope 1** row of the refining segment (22 → 14 Mt, a 36% fall) instead of the 40% **Scope 1+2** reduction printed on the segment's key-figures page | Not fixed: a scope error, like the segment-for-group one in the first row, not a reading error. The model was given both pages |

## Quick start

```bash
git clone https://github.com/rapha55555-gif/finrag && cd finrag
uv sync                                   # Python 3.12+, https://docs.astral.sh/uv/

# 1. Data: put annual reports in data/raw/ as <company>_<year>.pdf (see data/README.md)
#    or try the fictional example report:
uv run python scripts/make_example_report.py
uv run finrag ingest                      # keyword search (BM25) only
#    Hybrid search, recommended: embeddings from a free local model (1.2 GB)
uv sync --extra local && ollama pull bge-m3
uv run finrag ingest --dense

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
`--neighbours` (excerpts added next to the best results, 4 by default, 0 for none),
`--company`, `--bm25-only` (ignore the index's embeddings). `finrag ingest --dense` embeds
the excerpts with `bge-m3` through Ollama, or with a sentence-transformers model
(`--dense st:<model>`, needs `uv sync --extra dense`); the query is then always embedded by
the model recorded in the index. `finrag compare`
runs `gpt-oss:20b` and `mistral-small3.2` locally by default; `--configs backend:model ...`
chooses other models, including paid API ones.

Docker: `docker build -t finrag . && docker run -p 8501:8501 -v "$PWD/data:/app/data" -e ANTHROPIC_API_KEY -e MISTRAL_API_KEY finrag`

## Project layout

```
src/finrag/
  ingest.py     PDF -> page-aware chunks, table rows with their cells
  index.py      BM25 + optional dense embeddings (Ollama or sentence-transformers), interleaving,
                neighbouring excerpts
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
tests/          85 tests on generated PDFs, no network or API key needed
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
- [x] Hybrid retrieval (BM25 + local embeddings), measured question by question
- [x] Neighbouring excerpts of the best results, merged into passages
- [x] Table rows that keep their cells (plain text extraction flattened them, the main source of errors)
- [ ] BM25 statistics per report, then a reranker on the top 50 excerpts, once the question set is large enough to show a gain
- [ ] Section titles in each excerpt, and removal of duplicate pages
- [ ] Native Mistral citations (reference chunks through a tool message) instead of `[n]` markers
- [ ] Compare chunk sizes and top-k on the eval set
- [ ] Questions that span several pages or compare two years

## License

MIT for the code. Annual reports belong to their publishers and are not redistributed.
