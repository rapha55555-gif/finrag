"""Command line: `finrag ingest`, `finrag ask`, `finrag eval`, `finrag compare`."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from finrag.evaluate import (
    format_comparison,
    format_summary,
    load_items,
    run_eval,
    summarize,
    write_report,
)
from finrag.generate import DEFAULT_MODELS, MissingKeyError, make_generator
from finrag.index import DEFAULT_EMBEDDER, DEFAULT_NEIGHBOURS, HybridIndex, make_embedder
from finrag.ingest import ingest_dir
from finrag.pipeline import RAG

DEFAULT_RAW = Path("data/raw")
DEFAULT_INDEX = Path("data/index")
# backend:model pairs compared by `finrag compare`. Free, local open-weight models by default.
# API models are paid and opt-in: --configs claude:claude-haiku-5-5 mistral:mistral-small-latest
DEFAULT_CONFIGS = [
    "ollama:gpt-oss:20b",
    "ollama:mistral-small3.2",
]
KEY_HELP = {
    "claude": "set ANTHROPIC_API_KEY (or run `ant auth login`)",
    "mistral": "set MISTRAL_API_KEY (see .env.example)",
}


def _load_index(args: argparse.Namespace) -> HybridIndex:
    return HybridIndex.load(args.index, dense=not args.bm25_only)


def _load_rag(args: argparse.Namespace) -> RAG:
    generator = make_generator(args.backend, args.model, args.effort)
    return RAG(_load_index(args), generator, top_k=args.top_k, neighbours=args.neighbours)


def _auth_problem(exc: Exception) -> str | None:
    """A short reason if the error means "missing or rejected API key", else None."""
    if isinstance(exc, MissingKeyError):
        return str(exc)
    status = getattr(exc, "status_code", None)
    if status is None:
        status = getattr(getattr(exc, "raw_response", None), "status_code", None)
    name = type(exc).__name__
    if status == 401 or name == "AuthenticationError":
        return "the API rejected the key"
    if name == "TypeError" and "api_key" in str(exc):  # anthropic: no credentials at all
        return "no API key found"
    return None


def cmd_ingest(args: argparse.Namespace) -> None:
    chunks = ingest_dir(args.raw)
    embedder = make_embedder(args.dense) if args.dense else None
    index = HybridIndex.build(chunks, embedder=embedder)
    index.save(args.index)
    docs = len({c.doc_id for c in chunks})
    mode = f"hybrid, embeddings from {args.dense}" if args.dense else "BM25 only"
    print(f"Indexed {len(chunks)} chunks from {docs} document(s) into {args.index} ({mode})")


def cmd_ask(args: argparse.Namespace) -> None:
    result = _load_rag(args).ask(args.question, company=args.company)
    answer = result.answer
    print("Not found in the reports." if answer.not_found else answer.text, "\n")
    for n, cit in enumerate(answer.citations, start=1):
        short = cit.quote if len(cit.quote) <= 200 else cit.quote[:200] + "…"
        quote = f' - "{short}"' if cit.quote else ""
        print(f"[{n}] {cit.company}, p. {cit.page}{quote}")
    print(
        f"\n{answer.model} | {answer.input_tokens} in / {answer.output_tokens} out tokens"
        f" | ${answer.cost_usd:.4f} | {answer.latency_s:.1f}s"
    )


def cmd_eval(args: argparse.Namespace) -> None:
    items = load_items(args.questions, only_verified=not args.include_unverified)
    if args.limit:
        items = items[: args.limit]
    rows = run_eval(_load_rag(args), items)
    summary = summarize(rows)
    write_report(rows, summary, args.out)
    print("\n" + format_summary(summary))
    print(f"\nDetailed results in {args.out}/")


def cmd_compare(args: argparse.Namespace) -> None:
    """Run the same questions through several models and write one comparison table."""
    items = load_items(args.questions, only_verified=not args.include_unverified)
    if args.limit:
        items = items[: args.limit]
    if not items:
        raise SystemExit('error: no question to run (are they marked "verified": true?)')
    index = _load_index(args)

    summaries: dict[str, dict] = {}
    skipped: dict[str, str] = {}
    for config in args.configs:
        backend, _, model = config.partition(":")
        if backend not in DEFAULT_MODELS:
            raise SystemExit(f"error: unknown backend in {config!r} (use backend:model)")
        print(f"\n== {config} ==", flush=True)
        try:
            generator = make_generator(backend, model or None, args.effort)
            rag = RAG(index, generator, top_k=args.top_k, neighbours=args.neighbours)
            rows = run_eval(rag, items)
        except ImportError as exc:
            skipped[config] = f"missing package ({exc.name}): install the optional extra"
        except Exception as exc:
            reason = _auth_problem(exc)
            if reason is None:
                raise
            skipped[config] = f"{reason}: {KEY_HELP.get(backend, 'check the backend')}"
        else:
            summaries[config] = summarize(rows)
            write_report(rows, summaries[config], args.out / re.sub(r"[^\w.-]+", "_", config))
        if config in skipped:
            print(f"skipped: {skipped[config]}")

    report = [f"Benchmark on {len(items)} questions from `{args.questions.name}`.", ""]
    report.append(format_comparison(summaries) if summaries else "No configuration could run.")
    if skipped:
        report += ["", "Not run:"] + [f"- `{c}`: {why}" for c, why in skipped.items()]
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "comparison.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n" + "\n".join(report))
    print(f"\nTable written to {args.out / 'comparison.md'}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="finrag", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    defaults = " / ".join(DEFAULT_MODELS.values())

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--index", type=Path, default=DEFAULT_INDEX)

    def add_search(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--bm25-only",
            action="store_true",
            help="keyword search only, even if the index has embeddings",
        )

    def add_generation(p: argparse.ArgumentParser, single: bool = True) -> None:
        if single:
            p.add_argument("--backend", choices=list(DEFAULT_MODELS), default="claude")
            p.add_argument("--model", help=f"default: {defaults}")
        p.add_argument("--effort", default="medium", choices=["low", "medium", "high"])
        p.add_argument("--top-k", type=int, default=8)
        p.add_argument(
            "--neighbours",
            type=int,
            default=DEFAULT_NEIGHBOURS,
            help="excerpts added next to the best results, on the same page (0: none)",
        )

    def add_questions(p: argparse.ArgumentParser, out: str) -> None:
        p.add_argument("questions", type=Path)
        p.add_argument("--out", type=Path, default=Path(out))
        p.add_argument("--limit", type=int)
        p.add_argument("--include-unverified", action="store_true")

    p = sub.add_parser("ingest", help="parse PDFs and build the index")
    p.add_argument("--raw", type=Path, default=DEFAULT_RAW)
    p.add_argument(
        "--dense",
        nargs="?",
        const=DEFAULT_EMBEDDER,
        metavar="EMBEDDER",
        help=f"also embed the chunks for hybrid search (default: {DEFAULT_EMBEDDER}, "
        "run `ollama pull bge-m3` first; or st:<sentence-transformers model>)",
    )
    add_common(p)
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("ask", help="ask one question")
    p.add_argument("question")
    p.add_argument("--company", help="restrict retrieval to one company")
    add_common(p)
    add_search(p)
    add_generation(p)
    p.set_defaults(func=cmd_ask)

    p = sub.add_parser("eval", help="run the evaluation set with one model")
    add_questions(p, "results/latest")
    add_common(p)
    add_search(p)
    add_generation(p)
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("compare", help="run the evaluation set with several models")
    add_questions(p, "results/benchmark")
    p.add_argument(
        "--configs",
        nargs="+",
        default=DEFAULT_CONFIGS,
        metavar="BACKEND:MODEL",
        help=f"default: {' '.join(DEFAULT_CONFIGS)}",
    )
    add_common(p)
    add_search(p)
    add_generation(p, single=False)
    p.set_defaults(func=cmd_compare)

    args = parser.parse_args(argv)
    try:
        args.func(args)
    except FileNotFoundError as exc:
        hint = "Run `finrag ingest` after adding PDFs to data/raw/."
        raise SystemExit(f"error: {exc}. {hint}") from exc
    except ImportError as exc:
        raise SystemExit(f"error: {exc}. Install the optional extra (see README).") from exc
    except Exception as exc:
        reason = _auth_problem(exc)
        if reason is None:
            raise
        backend = getattr(args, "backend", "claude")
        raise SystemExit(
            f"error: {reason}. To fix it, {KEY_HELP.get(backend, 'check the backend')}, "
            "or use `--backend ollama` to run locally."
        ) from exc


if __name__ == "__main__":
    main()
