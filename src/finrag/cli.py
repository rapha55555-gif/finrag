"""Command line: `finrag ingest`, `finrag ask`, `finrag eval`."""

from __future__ import annotations

import argparse
from pathlib import Path

from finrag.evaluate import format_summary, load_items, run_eval, summarize, write_report
from finrag.generate import make_generator
from finrag.index import HybridIndex, SentenceTransformerEmbedder
from finrag.ingest import ingest_dir
from finrag.pipeline import RAG

DEFAULT_RAW = Path("data/raw")
DEFAULT_INDEX = Path("data/index")


def _load_rag(args: argparse.Namespace) -> RAG:
    embedder = SentenceTransformerEmbedder() if args.dense else None
    index = HybridIndex.load(args.index, embedder=embedder)
    generator = make_generator(args.backend, args.model, args.effort)
    return RAG(index, generator, top_k=args.top_k)


def cmd_ingest(args: argparse.Namespace) -> None:
    chunks = ingest_dir(args.raw)
    embedder = SentenceTransformerEmbedder() if args.dense else None
    index = HybridIndex.build(chunks, embedder=embedder)
    index.save(args.index)
    docs = len({c.doc_id for c in chunks})
    print(f"Indexed {len(chunks)} chunks from {docs} document(s) into {args.index}")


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


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="finrag", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--index", type=Path, default=DEFAULT_INDEX)
        p.add_argument("--dense", action="store_true", help="add dense embeddings (hybrid)")

    def add_generation(p: argparse.ArgumentParser) -> None:
        p.add_argument("--backend", choices=["claude", "ollama"], default="claude")
        p.add_argument("--model", help="default: claude-opus-5-5 / gpt-oss:20b")
        p.add_argument("--effort", default="medium", choices=["low", "medium", "high"])
        p.add_argument("--top-k", type=int, default=8)

    p = sub.add_parser("ingest", help="parse PDFs and build the index")
    p.add_argument("--raw", type=Path, default=DEFAULT_RAW)
    add_common(p)
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("ask", help="ask one question")
    p.add_argument("question")
    p.add_argument("--company", help="restrict retrieval to one company")
    add_common(p)
    add_generation(p)
    p.set_defaults(func=cmd_ask)

    p = sub.add_parser("eval", help="run the evaluation set")
    p.add_argument("questions", type=Path)
    p.add_argument("--out", type=Path, default=Path("results/latest"))
    p.add_argument("--limit", type=int)
    p.add_argument("--include-unverified", action="store_true")
    add_common(p)
    add_generation(p)
    p.set_defaults(func=cmd_eval)

    args = parser.parse_args(argv)
    try:
        args.func(args)
    except FileNotFoundError as exc:
        hint = "Run `finrag ingest` after adding PDFs to data/raw/."
        raise SystemExit(f"error: {exc}. {hint}") from exc
    except ImportError as exc:
        raise SystemExit(f"error: {exc}. Install the optional extra (see README).") from exc
    except Exception as exc:
        import anthropic

        if isinstance(exc, anthropic.AuthenticationError):
            raise SystemExit(
                "error: the Claude API rejected the API key. Set a valid ANTHROPIC_API_KEY "
                "(or run `ant auth login`), or use `--backend ollama` to run locally."
            ) from exc
        raise


if __name__ == "__main__":
    main()
