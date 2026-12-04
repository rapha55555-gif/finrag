"""Answer a question from retrieved excerpts, with citations to exact pages.

Three backends share one interface:
- `ClaudeGenerator` uses the Claude API's native citations: each excerpt is sent as a
  document block, and the API returns which excerpt (hence which page) backs each
  sentence. Citations come from the API, not from parsing the model's text.
- `MistralGenerator` (Mistral API) and `OllamaGenerator` (local model, free) are asked to
  cite excerpts as [n]. Models tend to over-cite, so each citation is checked: an excerpt
  that does not contain any figure of the answer is dropped, and the quote shown is the
  passage of the excerpt that holds the answer's figures.
"""

from __future__ import annotations

import os
import re
import sys
import time
from dataclasses import dataclass, field
from typing import Protocol

from finrag.index import Hit
from finrag.numbers import key_figures, numbers_match, parse_numbers
from finrag.pricing import cost_usd

DEFAULT_MODEL = "claude-opus-5-5"
DEFAULT_MODELS = {  # backend -> default model
    "claude": DEFAULT_MODEL,
    "mistral": "mistral-large-4-0",
    "ollama": "gpt-oss:20b",
}
NOT_FOUND = "NOT_FOUND"

# Ollama gives every model a short context window (4,096 tokens) unless told otherwise.
# Eight excerpts already take ~3,000 tokens, so a reasoning model such as gpt-oss ran out
# of room mid-reasoning and returned an empty answer. 8,192 leaves room to reason and
# still fits a 24B model in 24 GB of memory. With their neighbouring excerpts, prompts
# reach 4,900 tokens at most on the benchmark questions.
OLLAMA_OPTIONS = {"temperature": 0, "num_ctx": 8192}

# Models that support server-side refusal fallbacks (re-run on another model inside
# the same call if a safety classifier declines).
FALLBACK_MODELS = {"claude-opus-5-5", "claude-sonnet-5-5"}
FALLBACK_BETA = "server-side-fallback-2026-07-01"

SYSTEM_PROMPT = f"""You are a financial analyst assistant. Answer the question using only \
the annual-report excerpts provided by the user.

- Give figures exactly as they appear in the excerpts, with unit, currency and fiscal year.
- If the excerpts do not contain the answer, reply with exactly {NOT_FOUND} and nothing else. \
Do not use outside knowledge and do not estimate.
- Answer in the language of the question, in at most four sentences."""


@dataclass(frozen=True)
class Citation:
    chunk_id: str
    company: str
    page: int
    quote: str


@dataclass
class Answer:
    text: str
    citations: list[Citation] = field(default_factory=list)
    not_found: bool = False
    refused: bool = False
    model: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    latency_s: float = 0.0

    @property
    def cited_pages(self) -> set[tuple[str, int]]:
        return {(c.chunk_id.split(":")[0], c.page) for c in self.citations}


class MissingKeyError(RuntimeError):
    """The API key of a hosted backend is not set."""


class Generator(Protocol):
    model: str

    def answer(self, question: str, hits: list[Hit]) -> Answer: ...


def _is_not_found(text: str) -> bool:
    return text.strip().upper().startswith(NOT_FOUND)


class ClaudeGenerator:
    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        effort: str = "medium",
        max_tokens: int = 16000,
        client=None,
    ) -> None:
        if client is None:
            import anthropic

            client = anthropic.Anthropic()  # credentials come from the environment
        self.client = client
        self.model = model
        self.effort = effort
        self.max_tokens = max_tokens

    @staticmethod
    def _documents(hits: list[Hit]) -> list[dict]:
        return [
            {
                "type": "document",
                "source": {"type": "text", "media_type": "text/plain", "data": hit.chunk.text},
                "title": hit.chunk.label,
                "citations": {"enabled": True},
            }
            for hit in hits
        ]

    def _create(self, **kwargs):
        if self.model in FALLBACK_MODELS:
            return self.client.beta.messages.create(
                **kwargs, betas=[FALLBACK_BETA], fallbacks="default"
            )
        return self.client.messages.create(**kwargs)

    def answer(self, question: str, hits: list[Hit]) -> Answer:
        if not hits:
            return Answer(text=NOT_FOUND, not_found=True, model=self.model)

        start = time.perf_counter()
        response = self._create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=SYSTEM_PROMPT,
            output_config={"effort": self.effort},
            messages=[
                {
                    "role": "user",
                    "content": [*self._documents(hits), {"type": "text", "text": question}],
                }
            ],
        )
        latency = time.perf_counter() - start

        usage = response.usage
        answer = Answer(
            text="",
            model=response.model,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cost_usd=cost_usd(response.model, usage.input_tokens, usage.output_tokens),
            latency_s=latency,
        )
        if response.stop_reason == "refusal":
            answer.text, answer.refused = "The model declined to answer this question.", True
            return answer

        parts: list[str] = []
        numbers: dict[str, int] = {}  # chunk id -> citation marker
        for block in response.content:
            if block.type != "text":  # thinking, fallback, ... blocks are not shown
                continue
            parts.append(block.text)
            markers = []
            for cit in block.citations or []:
                if cit.type != "char_location" or not 0 <= cit.document_index < len(hits):
                    continue
                chunk = hits[cit.document_index].chunk
                if chunk.id not in numbers:
                    numbers[chunk.id] = len(numbers) + 1
                    answer.citations.append(
                        Citation(chunk.id, chunk.company, chunk.page, cit.cited_text.strip())
                    )
                markers.append(numbers[chunk.id])
            if markers:
                parts.append("".join(f" [{n}]" for n in sorted(set(markers))))

        answer.text = "".join(parts).strip()
        answer.not_found = _is_not_found(answer.text)
        return answer


def _contains_any(text: str, figures: list[float]) -> bool:
    found = parse_numbers(text)
    return any(numbers_match([f], found, tolerance=1e-6) for f in figures)


def best_quote(text: str, answer: str, width: int = 24) -> str:
    """The `width`-word passage of an excerpt that holds the most figures of the answer,
    centred on them."""
    words = text.split()
    figures = key_figures(answer)
    if len(words) <= width or not figures:
        return " ".join(words[:width])
    starts = range(0, len(words) - width + 1, 2)

    def score(start: int) -> int:
        found = parse_numbers(" ".join(words[start : start + width]))
        return sum(numbers_match([f], found, tolerance=1e-6) for f in figures)

    scores = {start: score(start) for start in starts}
    top = [start for start, value in scores.items() if value == max(scores.values())]
    best = top[len(top) // 2]  # among equally good passages, the one centred on the figures
    before = "… " if best > 0 else ""
    after = " …" if best + width < len(words) else ""
    return before + " ".join(words[best : best + width]) + after


def numbered_prompt(question: str, hits: list[Hit]) -> str:
    """Excerpts numbered [1]..[n], for backends without native citations."""
    excerpts = "\n\n".join(
        f"[{i}] {hit.chunk.label}\n{hit.chunk.text}" for i, hit in enumerate(hits, start=1)
    )
    return (
        f"Excerpts:\n\n{excerpts}\n\nQuestion: {question}\n\n"
        "Cite the excerpts you use with their number in brackets, e.g. [2]."
    )


def cite_from_markers(raw: str, hits: list[Hit]) -> tuple[str, list[Citation]]:
    """Turn the [n] markers written by a model into checked citations.

    A citation is kept only if the excerpt exists and contains a figure of the answer
    (when the answer has figures). Markers are then renumbered 1..n in order of first
    citation, the same convention as ClaudeGenerator.
    """
    raw = re.sub(r"【(\d+)[^】]*】", r"[\1]", raw)  # gpt-oss style markers
    raw = re.sub(r"\]\s*[/,;]\s*\[", "] [", raw)  # "[1] / [2]" -> "[1] [2]"
    figures = key_figures(raw)
    citations: list[Citation] = []
    renumber: dict[int, int] = {}

    def replace(match: re.Match) -> str:
        i = int(match.group(1)) - 1
        if not 0 <= i < len(hits):
            return ""  # hallucinated excerpt number
        chunk = hits[i].chunk
        if figures and not _contains_any(chunk.text, figures):
            return ""  # cited excerpt does not back the figures
        if i not in renumber:
            renumber[i] = len(renumber) + 1
            quote = best_quote(chunk.text, raw)
            citations.append(Citation(chunk.id, chunk.company, chunk.page, quote))
        return f"[{renumber[i]}]"

    text = re.sub(r"\[(\d+)\]", replace, raw).strip()
    text = re.sub(r"\s+([.,;])", r"\1", re.sub(r"[ \t]{2,}", " ", text))
    return text, citations


class MistralGenerator:
    """Mistral API (La Plateforme). Needs `uv sync --extra mistral` and MISTRAL_API_KEY."""

    def __init__(self, model: str = DEFAULT_MODELS["mistral"], client=None) -> None:
        if client is None:
            api_key = os.environ.get("MISTRAL_API_KEY")
            if not api_key:
                raise MissingKeyError("MISTRAL_API_KEY is not set")
            from mistralai.client import Mistral

            client = Mistral(api_key=api_key)
        self.client = client
        self.model = model

    @staticmethod
    def _text(content) -> str:
        """Message content is a string, or a list of chunks (text, thinking, ...)."""
        if isinstance(content, str):
            return content
        return "".join(c.text for c in content or [] if getattr(c, "type", "") == "text")

    def answer(self, question: str, hits: list[Hit]) -> Answer:
        if not hits:
            return Answer(text=NOT_FOUND, not_found=True, model=self.model)

        start = time.perf_counter()
        response = self.client.chat.complete(
            model=self.model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": numbered_prompt(question, hits)},
            ],
            temperature=0,
        )
        latency = time.perf_counter() - start

        text, citations = cite_from_markers(self._text(response.choices[0].message.content), hits)
        model = response.model or self.model
        tokens_in = response.usage.prompt_tokens or 0
        tokens_out = response.usage.completion_tokens or 0
        return Answer(
            text=text,
            citations=citations,
            not_found=_is_not_found(text),
            model=model,
            input_tokens=tokens_in,
            output_tokens=tokens_out,
            cost_usd=cost_usd(model, tokens_in, tokens_out),
            latency_s=latency,
        )


class OllamaGenerator:
    """Local, free, private. Needs `uv sync --extra local` and a running Ollama."""

    def __init__(
        self, model: str = DEFAULT_MODELS["ollama"], host: str | None = None, client=None
    ) -> None:
        if client is None:
            import ollama

            client = ollama.Client(host=host)
        self.client = client
        self.model = model
        self.retry_delays = (2.0, 10.0)  # seconds; see _chat

    def _chat(self, messages: list[dict]):
        """One chat request, retried twice, as for embeddings: Ollama's model runner can
        stop mid-answer (seen during a benchmark: "unexpected EOF", status 500). Returns
        the response and the time taken by the request that succeeded."""
        for delay in (*self.retry_delays, None):
            start = time.perf_counter()
            try:
                response = self.client.chat(
                    model=self.model, messages=messages, options=OLLAMA_OPTIONS
                )
                return response, time.perf_counter() - start
            except Exception as exc:
                if delay is None:
                    raise
                print(f"{self.model} failed ({exc}), retrying in {delay:.0f} s", file=sys.stderr)
                time.sleep(delay)
        raise AssertionError("unreachable")

    def answer(self, question: str, hits: list[Hit]) -> Answer:
        if not hits:
            return Answer(text=NOT_FOUND, not_found=True, model=self.model)

        response, latency = self._chat(
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": numbered_prompt(question, hits)},
            ]
        )

        text, citations = cite_from_markers(response.message.content, hits)
        return Answer(
            text=text,
            citations=citations,
            not_found=_is_not_found(text),
            model=self.model,
            input_tokens=response.prompt_eval_count or 0,
            output_tokens=response.eval_count or 0,
            cost_usd=0.0,
            latency_s=latency,
        )


def make_generator(backend: str = "claude", model: str | None = None, effort: str = "medium"):
    if backend not in DEFAULT_MODELS:
        raise ValueError(f"Unknown backend: {backend!r} (expected one of {list(DEFAULT_MODELS)})")
    model = model or DEFAULT_MODELS[backend]
    if backend == "claude":
        return ClaudeGenerator(model=model, effort=effort)
    if backend == "mistral":
        return MistralGenerator(model=model)
    return OllamaGenerator(model=model)
