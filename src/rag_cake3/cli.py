"""Command line entry point."""

import argparse
import sys

from rich.console import Console
from rich.table import Table

from .chunker import chunk_documents, measure
from .config import IN_SCOPE_TARGETS, config
from .embedder import get_embedder
from .loader import load_documents
from .pipeline import build_pipeline
from .retrieval import build_store, open_store

console = Console()


def cmd_index(args: argparse.Namespace) -> int:
    docs = load_documents(config, targets=IN_SCOPE_TARGETS)
    console.print(f"Loaded [bold]{len(docs)}[/] documents from {config.book_root}")

    chunks = chunk_documents(docs)
    if not chunks:
        console.print("[red]No indexable documents found in book/.[/]")
        return 1
    sizes = sorted(measure(c.text) for c in chunks)
    console.print(
        f"Split into [bold]{len(chunks)}[/] chunks "
        f"(median {sizes[len(sizes) // 2]} units, max {sizes[-1]})"
    )

    console.print(f"Loading embedding model [bold]{config.embedding_model}[/] …")
    embedder = get_embedder(config.embedding_model)
    console.print(f"  dimension {embedder.dimension}")

    with console.status("Embedding and indexing …"):
        store = build_store(chunks, embedder, config)

    console.print(f"[green]Indexed {store.count} chunks[/] into {config.chroma_path}")
    return 0


def cmd_search(args: argparse.Namespace) -> int:
    pipe = build_pipeline(config, rerank=not args.no_rerank, route=args.route)
    store = open_store(pipe.embedder, config)
    if store.count == 0:
        console.print("[red]Index is empty. Run `rag-cake3 index` first.[/]")
        return 1

    where = {"target": args.target} if args.target else None
    hits = pipe.query(args.query, k=args.k, where=where)

    table = Table(title=f"{len(hits)} results for {args.query!r}", show_lines=True)
    table.add_column("sim", justify="right", style="cyan", no_wrap=True)
    table.add_column("source", style="magenta", max_width=38)
    table.add_column("section", max_width=60)

    for hit in hits:
        table.add_row(
            f"{hit.similarity:.3f}",
            hit.rel_path.replace("handbook/", "hb/").replace("cookbook/", "cb/"),
            hit.heading_trail or "—",
        )
    console.print(table)

    if args.show:
        for hit in hits:
            console.rule(f"{hit.rel_path}  ({hit.similarity:.3f})")
            console.print(hit.text[: args.show])
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    from .generator import Generator

    pipe = build_pipeline(config, rerank=not args.no_rerank, route=args.route)
    if open_store(pipe.embedder, config).count == 0:
        console.print("[red]Index is empty. Run `rag-cake3 index` first.[/]")
        return 1

    try:
        generator = Generator(pipe.retriever)
    except Exception as exc:
        console.print(f"[red]Could not reach Claude:[/] {exc}")
        console.print("Set ANTHROPIC_API_KEY in .env.")
        return 1

    with console.status("Retrieving and answering …"):
        answer = generator.answer(args.question, k=args.k, target=args.target)

    console.print(answer.text)
    console.rule("sources")
    for source in answer.sources:
        console.print(f"  {source}", style="magenta")
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    from .evaluate import evaluate, load_questions, summarize, validate_questions

    from pathlib import Path
    questions = load_questions(Path(args.questions))
    missing = validate_questions(questions)
    if missing:
        console.print("[red]Question set names files that do not exist:[/]")
        for path in missing:
            console.print(f"  {path}")
        return 1

    runs: dict[str, list] = {}

    if not args.baseline_only:
        embedder = get_embedder(config.embedding_model)
        store = open_store(embedder, config)
        if store.count == 0:
            console.print("[red]Index is empty. Run `rag-cake3 index` first.[/]")
            return 1
        with console.status(f"Evaluating {len(questions)} questions on embeddings …"):
            runs["embeddings"] = evaluate(store, questions, k=args.k)

        if args.rerank:
            # Same construction the product serves, so the number reported here
            # is the number a user gets.
            pipe = build_pipeline(config, rerank=True, route=args.route,
                                  embedder=embedder)
            console.print(f"Evaluating [bold]{pipe.description}[/] …")
            with console.status("Evaluating with reranking …"):
                runs[pipe.description] = evaluate(pipe.retriever, questions, k=args.k)

    if args.baseline or args.baseline_only:
        from .baseline import BM25Retriever
        from .chunker import chunk_documents

        with console.status("Building BM25 baseline …"):
            bm25 = BM25Retriever(chunk_documents(load_documents()))
            runs["BM25"] = evaluate(bm25, questions, k=args.k)

    _print_per_question(runs, args.k)

    for name, results in runs.items():
        console.print(f"[bold]{name:<12}[/] {summarize(results, args.k)}")

    for name, results in runs.items():
        misses = [r for r in results if not r.hit]
        if misses:
            console.print(f"\n[red]{name}: {len(misses)} misses[/]")
            for r in misses:
                console.print(f"  [bold]{r.question.id}[/]: {r.question.question}")
                console.print(f"    expected: {', '.join(r.question.expect)}")
                console.print(f"    got:      {', '.join(r.retrieved[:2]) or '—'}")
    return 0


def _print_per_question(runs: dict[str, list], k: int) -> None:
    table = Table(title=f"Rank of the expected document (k={k})")
    table.add_column("question", style="magenta", max_width=26)
    for name in runs:
        table.add_column(name, justify="right")
    table.add_column("top result", max_width=40)

    for i, q in enumerate(next(iter(runs.values()))):
        row = [q.question.id]
        for results in runs.values():
            r = results[i]
            rank = r.first_rank
            style = "green" if rank == 1 else "yellow" if rank else "red"
            row.append(f"[{style}]{rank or '—'}[/]")
        best = next(iter(runs.values()))[i]
        row.append(best.retrieved[0] if best.retrieved else "—")
        table.add_row(*row)
    console.print(table)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="rag-cake3",
        description="Inspect and evaluate retrieval over technical Markdown.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_index = sub.add_parser("index", help="build the vector index from book/")
    p_index.set_defaults(func=cmd_index)

    p_search = sub.add_parser("search", help="retrieve chunks for a query")
    p_search.add_argument("query")
    p_search.add_argument("-k", type=int, default=config.top_k)
    p_search.add_argument("--target", help="restrict to one target, e.g. 2201")
    p_search.add_argument(
        "--show", type=int, metavar="CHARS", help="print this much of each chunk"
    )
    p_search.add_argument("--no-rerank", action="store_true",
                       help="skip the optional reranker")
    p_search.add_argument("--route", action="store_true",
                       help="filter by document selection keys (experimental: cues are unanchored)")
    p_search.set_defaults(func=cmd_search)

    p_ask = sub.add_parser("ask", help="answer a question from retrieved sections")
    p_ask.add_argument("question")
    p_ask.add_argument("-k", type=int, default=config.top_k)
    p_ask.add_argument("--target", help="restrict to one target, e.g. 2201")
    p_ask.add_argument("--no-rerank", action="store_true",
                       help="skip the optional reranker")
    p_ask.add_argument("--route", action="store_true",
                       help="filter by document selection keys (experimental: cues are unanchored)")
    p_ask.set_defaults(func=cmd_ask)

    p_eval = sub.add_parser("eval", help="measure retrieval against your question set")
    p_eval.add_argument("--questions", required=True, help="YAML file with questions and expected source paths")
    p_eval.add_argument("-k", type=int, default=5)
    p_eval.add_argument(
        "--baseline", action="store_true", help="also score the BM25 baseline"
    )
    p_eval.add_argument(
        "--baseline-only",
        action="store_true",
        help="score only BM25, without loading an embedding model",
    )
    p_eval.add_argument(
        "--rerank", action="store_true", help="also score embeddings plus reranking"
    )
    p_eval.add_argument("--no-rerank", action="store_true",
                       help="skip the optional reranker")
    p_eval.add_argument("--route", action="store_true",
                       help="filter by document selection keys (experimental: cues are unanchored)")
    p_eval.set_defaults(func=cmd_eval)

    args = parser.parse_args(argv)
    if hasattr(args, "k") and args.k < 1:
        parser.error("-k must be a positive integer")
    try:
        return args.func(args)
    except (FileNotFoundError, ValueError) as exc:
        console.print(f"[red]{exc}[/]")
        return 1
    except ModuleNotFoundError as exc:
        console.print(f"[red]Missing optional integration: {exc.name}. Install the matching project extra.[/]")
        return 1


if __name__ == "__main__":
    sys.exit(main())
