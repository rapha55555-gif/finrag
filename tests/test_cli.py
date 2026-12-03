"""`finrag compare`: several models on the same questions, one table."""

import json

from finrag import cli
from finrag.generate import Answer, Citation, MissingKeyError


class FakeGenerator:
    def __init__(self, model, text):
        self.model, self.text = model, text

    def answer(self, question, hits):
        chunk = hits[0].chunk
        return Answer(
            text=self.text,
            citations=[Citation(chunk.id, chunk.company, chunk.page, "")],
            model=self.model,
            cost_usd=0.002,
            latency_s=1.0,
        )


def test_compare_writes_one_row_per_model_and_reports_missing_keys(index, tmp_path, monkeypatch):
    index.save(tmp_path / "index")
    question = {
        "id": "q1",
        "question": "Quel est le chiffre d'affaires consolidé 2025 ?",
        "company": "Exemple SA",
        "numbers": [1234.5],
        "pages": [2],
    }
    (tmp_path / "q.jsonl").write_text(json.dumps(question), encoding="utf-8")

    def fake_make_generator(backend, model, effort):
        if backend == "mistral":
            raise MissingKeyError("MISTRAL_API_KEY is not set")
        text = "1 234,5 millions d'euros" if model == "good" else "1 500 millions d'euros"
        return FakeGenerator(model, text)

    monkeypatch.setattr(cli, "make_generator", fake_make_generator)
    out = tmp_path / "benchmark"
    configs = ["ollama:good", "ollama:bad", "mistral:mistral-large-4-0"]
    cli.main(
        ["compare", str(tmp_path / "q.jsonl"), "--index", str(tmp_path / "index")]
        + ["--out", str(out), "--configs", *configs]
    )

    table = (out / "comparison.md").read_text(encoding="utf-8")
    assert "| `ollama:good` | 1 | 100.0% |" in table
    assert "| `ollama:bad` | 1 | 0.0% |" in table
    assert "- `mistral:mistral-large-4-0`: MISTRAL_API_KEY is not set" in table
    assert (out / "ollama_good" / "summary.md").exists()
