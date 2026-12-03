Benchmark on 16 questions from `questions.jsonl`.

| Configuration | Questions | Accuracy | Hallucination rate | Citation accuracy | Empty answers | Cost / question | Median latency |
|---|---|---|---|---|---|---|---|
| `ollama:gpt-oss:20b` | 16 | 81.2% | 20.0% | 100.0% | 0 | $0.0000 | 11.4 s |
| `ollama:mistral-small3.2` | 16 | 100.0% | 0.0% | 100.0% | 0 | $0.0000 | 35.9 s |

Citations re-scored with `scripts/regrade_citations.py` against the current gold pages.
