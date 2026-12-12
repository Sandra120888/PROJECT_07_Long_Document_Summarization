"""Command-line interface for the LongSum project."""

import argparse
import json
from pathlib import Path

from .chunking import split_document
from .evaluate import run_benchmark
from .ollama_client import OllamaClient
from .pipeline import map_reduce_summarize
from .text_io import read_document


def build_parser() -> argparse.ArgumentParser:
    """Create the project CLI parser and its documented commands."""
    parser = argparse.ArgumentParser(
        prog="longsum", description="Summarize long documents with local Ollama Map-Reduce."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    summarize = commands.add_parser("summarize", help="summarize one local document")
    summarize.add_argument("--input", required=True)
    summarize.add_argument("--out", required=True)
    summarize.add_argument("--model", default="llama3")
    summarize.add_argument("--base-url", default="http://localhost:11434")
    summarize.add_argument("--chunk-size", type=int, default=2000)
    summarize.add_argument("--overlap", type=int, default=200)
    summarize.add_argument("--max-words", type=int, default=300)
    summarize.add_argument("--context-window", type=int, default=8192)
    summarize.add_argument("--max-chunks", type=int, default=50)

    dry_run = commands.add_parser("inspect", help="show chunk count without calling the model")
    dry_run.add_argument("--input", required=True)
    dry_run.add_argument("--chunk-size", type=int, default=2000)
    dry_run.add_argument("--overlap", type=int, default=200)

    benchmark = commands.add_parser("benchmark", help="run the four-method comparison")
    benchmark.add_argument("--data", required=True)
    benchmark.add_argument("--out-dir", required=True)
    benchmark.add_argument("--model", default="llama3")
    benchmark.add_argument("--base-url", default="http://localhost:11434")
    benchmark.add_argument("--limit", type=int)
    benchmark.add_argument("--context-window", type=int, default=8192)
    benchmark.add_argument("--max-chunks", type=int, default=50)
    return parser


def main() -> None:
    """Run the selected CLI command."""
    args = build_parser().parse_args()
    if args.command == "inspect":
        text = read_document(args.input)
        chunks = split_document(text, args.chunk_size, args.overlap)
        print(json.dumps({
            "input": args.input,
            "characters": len(text),
            "words": len(text.split()),
            "chunk_size": args.chunk_size,
            "overlap": args.overlap,
            "chunks": len(chunks),
            "chunk_token_estimates": [chunk.token_count for chunk in chunks],
        }, indent=2))
        return
    if args.command == "summarize":
        text = read_document(args.input)
        client = OllamaClient(
            model=args.model,
            base_url=args.base_url,
            context_window=args.context_window,
        )
        result = map_reduce_summarize(
            text,
            client.chat,
            chunk_size=args.chunk_size,
            overlap=args.overlap,
            max_words=args.max_words,
            max_chunks=args.max_chunks,
        )
        output = Path(args.out)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(result["summary"] + "\n", encoding="utf-8")
        metadata_path = output.with_suffix(".json")
        metadata = {key: value for key, value in result.items() if key != "map_summaries"}
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        print(f"Summary saved to {output}")
        print(f"Used {result['chunk_count']} chunks; metadata saved to {metadata_path}")
        return
    run_benchmark(
        input_path=args.data,
        output_dir=args.out_dir,
        model=args.model,
        base_url=args.base_url,
        limit=args.limit,
        context_window=args.context_window,
        max_chunks=args.max_chunks,
    )


if __name__ == "__main__":
    main()
