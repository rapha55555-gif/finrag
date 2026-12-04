"""The Claude and Ollama backends, tested against recorded-shape fake clients (no network)."""

from types import SimpleNamespace as NS

import pytest

from finrag.generate import (
    FALLBACK_BETA,
    NOT_FOUND,
    ClaudeGenerator,
    MissingKeyError,
    MistralGenerator,
    OllamaGenerator,
    best_quote,
)


def text_block(text, citations=None):
    return NS(type="text", text=text, citations=citations)


def cite(document_index, cited_text):
    return NS(type="char_location", document_index=document_index, cited_text=cited_text)


class FakeMessages:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self.response


class FakeClaude:
    def __init__(self, response):
        self.messages = FakeMessages(response)
        self.beta = NS(messages=FakeMessages(response))


def claude_response(content, stop_reason="end_turn", model="claude-haiku-5-5"):
    usage = NS(input_tokens=2000, output_tokens=100)
    return NS(content=content, stop_reason=stop_reason, model=model, usage=usage)


def test_citations_map_to_pages(index):
    hits = index.search("chiffre d'affaires consolidé", k=3)
    revenue = next(i for i, h in enumerate(hits) if "1 234,5" in h.chunk.text)
    response = claude_response(
        [
            NS(type="thinking", thinking=""),
            text_block(
                "Le chiffre d'affaires 2025 est de 1 234,5 M€", [cite(revenue, "1 234,5 millions")]
            ),
            text_block("."),
        ]
    )
    generator = ClaudeGenerator(model="claude-haiku-5-5", client=FakeClaude(response))
    answer = generator.answer("Chiffre d'affaires 2025 ?", hits)

    assert answer.text == "Le chiffre d'affaires 2025 est de 1 234,5 M€ [1]."
    assert [(c.company, c.page) for c in answer.citations] == [("Exemple SA", 2)]
    assert not answer.not_found
    assert answer.cost_usd > 0 and answer.input_tokens == 2000


def test_request_shape_and_fallbacks(index):
    hits = index.search("effectifs", k=2)
    client = FakeClaude(claude_response([text_block("ok")], model="claude-opus-5-5"))
    ClaudeGenerator(model="claude-opus-5-5", client=client).answer("Effectifs ?", hits)

    assert not client.messages.calls  # opus goes through the beta endpoint, with fallbacks
    call = client.beta.messages.calls[0]
    assert call["betas"] == [FALLBACK_BETA] and call["fallbacks"] == "default"
    content = call["messages"][0]["content"]
    assert [b["type"] for b in content] == ["document"] * len(hits) + ["text"]
    assert all(b["citations"] == {"enabled": True} for b in content[:-1])
    assert content[0]["title"] == hits[0].chunk.label


def test_haiku_uses_plain_endpoint(index):
    client = FakeClaude(claude_response([text_block("ok")]))
    ClaudeGenerator(model="claude-haiku-5-5", client=client).answer("q", index.search("effectifs"))
    assert client.messages.calls and not client.beta.messages.calls


def test_not_found_and_refusal(index):
    hits = index.search("effectifs", k=1)
    not_found = ClaudeGenerator(client=FakeClaude(claude_response([text_block(NOT_FOUND)])))
    assert not_found.answer("q", hits).not_found

    refusal = ClaudeGenerator(client=FakeClaude(claude_response([], stop_reason="refusal")))
    answer = refusal.answer("q", hits)
    assert answer.refused and not answer.citations


def test_no_hits_skips_the_api():
    client = FakeClaude(claude_response([text_block("should not be called")]))
    answer = ClaudeGenerator(client=client).answer("q", [])
    assert answer.not_found and not client.beta.messages.calls


def test_ollama_parses_bracket_citations(index):
    hits = index.search("effectifs salariés", k=3)
    reply = NS(
        message=NS(content="3 210 salariés fin 2025 [1] [9]."),
        prompt_eval_count=900,
        eval_count=20,
    )
    requests = []
    client = NS(chat=lambda **kwargs: requests.append(kwargs) or reply)
    answer = OllamaGenerator(client=client).answer("Effectifs ?", hits)
    assert [c.page for c in answer.citations] == [hits[0].chunk.page]  # [9] is out of range
    assert answer.text == "3 210 salariés fin 2025 [1]."
    assert answer.cost_usd == 0.0
    # Ollama's default window (4,096 tokens) is too short for eight excerpts plus reasoning
    assert requests[0]["options"]["num_ctx"] >= 8192


def test_ollama_retries_when_the_model_runner_stops(index):
    hits = index.search("effectifs salariés", k=3)
    reply = NS(message=NS(content="3 210 salariés [1]."), prompt_eval_count=1, eval_count=1)
    calls = []

    def chat(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            raise RuntimeError("unexpected EOF (status code: 500)")
        return reply

    generator = OllamaGenerator(client=NS(chat=chat))
    generator.retry_delays = (0.0, 0.0)
    assert generator.answer("q", hits).text == "3 210 salariés [1]." and len(calls) == 2

    def dead(**kwargs):
        raise ConnectionError("Ollama is not running")

    generator = OllamaGenerator(client=NS(chat=dead))
    generator.retry_delays = (0.0, 0.0)
    with pytest.raises(ConnectionError):
        generator.answer("q", hits)


def test_ollama_markers_are_renumbered_to_match_the_citation_list(index):
    hits = index.search("chiffre d'affaires effectifs salariés", k=3)
    reply = NS(message=NS(content="A [3], B [1], A again [3]."), prompt_eval_count=1, eval_count=1)
    answer = OllamaGenerator(client=NS(chat=lambda **kwargs: reply)).answer("q", hits)
    assert answer.text == "A [1], B [2], A again [1]."
    assert [c.chunk_id for c in answer.citations] == [hits[2].chunk.id, hits[0].chunk.id]


def test_ollama_drops_citations_that_do_not_contain_the_figure(index):
    hits = index.search("chiffre d'affaires effectifs salariés", k=3)
    revenue = next(i for i, h in enumerate(hits) if "1 234,5" in h.chunk.text)
    other = next(i for i, h in enumerate(hits) if "1 234,5" not in h.chunk.text)
    content = f"Le chiffre d'affaires 2025 est de 1 234,5 M€ [{revenue + 1}] / [{other + 1}]."
    reply = NS(message=NS(content=content), prompt_eval_count=1, eval_count=1)
    answer = OllamaGenerator(client=NS(chat=lambda **kwargs: reply)).answer("q", hits)
    assert answer.text == "Le chiffre d'affaires 2025 est de 1 234,5 M€ [1]."
    assert [c.page for c in answer.citations] == [2]
    assert "1 234,5" in answer.citations[0].quote


def test_best_quote_picks_the_passage_with_the_answer_figures():
    text = (
        " ".join(["intro"] * 60)
        + " revenue reached 80 807 million euros "
        + " ".join(["outro"] * 60)
    )
    quote = best_quote(text, "Revenue was 80 807 million euros in 2025 [1].", width=10)
    assert "80 807" in quote and quote.startswith("… ") and quote.endswith(" …")
    assert len(quote.strip("… ").split()) == 10
    assert best_quote(text, "No figure here.", width=5) == "intro intro intro intro intro"


def test_ollama_accepts_fullwidth_citation_brackets(index):
    hits = index.search("effectifs salariés", k=3)
    reply = NS(message=NS(content="3 210 salariés 【1†L2】."), prompt_eval_count=1, eval_count=1)
    answer = OllamaGenerator(client=NS(chat=lambda **kwargs: reply)).answer("q", hits)
    assert answer.text == "3 210 salariés [1]." and len(answer.citations) == 1


def mistral_reply(content, model="mistral-large-4-0"):
    usage = NS(prompt_tokens=1_000_000, completion_tokens=1_000_000)
    return NS(choices=[NS(message=NS(content=content))], model=model, usage=usage)


class FakeMistral:
    def __init__(self, reply):
        self.calls = []
        self.chat = NS(complete=lambda **kwargs: self.calls.append(kwargs) or reply)


def test_mistral_checks_citations_and_prices_the_answer(index):
    hits = index.search("chiffre d'affaires effectifs salariés", k=3)
    revenue = next(i for i, h in enumerate(hits) if "1 234,5" in h.chunk.text)
    client = FakeMistral(mistral_reply(f"Le chiffre d'affaires est de 1 234,5 M€ [{revenue + 1}]."))
    answer = MistralGenerator(client=client).answer("Chiffre d'affaires 2025 ?", hits)

    assert answer.text == "Le chiffre d'affaires est de 1 234,5 M€ [1]."
    assert [c.page for c in answer.citations] == [2]
    assert answer.cost_usd == 0.70 + 2.10  # 1M tokens in and out, Mistral Large family price
    call = client.calls[0]
    assert call["model"] == "mistral-large-4-0" and call["temperature"] == 0
    assert [m["role"] for m in call["messages"]] == ["system", "user"]


def test_mistral_reads_chunked_content_and_abstains(index):
    hits = index.search("effectifs", k=1)
    chunks = [NS(type="thinking", thinking=[]), NS(type="text", text=NOT_FOUND)]
    answer = MistralGenerator(client=FakeMistral(mistral_reply(chunks))).answer("q", hits)
    assert answer.not_found and not answer.citations


def test_mistral_needs_a_key(monkeypatch):
    monkeypatch.delenv("MISTRAL_API_KEY", raising=False)
    with pytest.raises(MissingKeyError, match="MISTRAL_API_KEY"):
        MistralGenerator()
