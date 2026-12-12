"""Stream 20 long papers from the ArXiv summarization test split."""

import argparse
import json
import re
from pathlib import Path


def word_count(text: str) -> int:
    """Count whitespace-delimited words, matching the dataset card convention."""
    return len(text.split())


def main() -> None:
    """Download a small deterministic benchmark subset without saving the full corpus."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="data/arxiv_sample.jsonl")
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--min-words", type=int, default=5000)
    parser.add_argument("--max-words", type=int, default=20000)
    parser.add_argument("--split", default="test", choices=["train", "validation", "test"])
    args = parser.parse_args()
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit("Install project requirements to download the benchmark dataset.") from exc

    stream = load_dataset("ccdv/arxiv-summarization", "document", split=args.split, streaming=True)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    selected = []
    for index, row in enumerate(stream):
        article = row.get("article", "")
        abstract = row.get("abstract", "")
        words = word_count(article)
        if args.min_words <= words <= args.max_words and article.strip() and abstract.strip():
            selected.append({
                "id": str(row.get("id", f"{args.split}-{index}")),
                "article": article,
                "abstract": abstract,
                "article_words": words,
                "split": args.split,
            })
            print(f"Selected {len(selected)}/{args.count}: {words} words")
            if len(selected) >= args.count:
                break
    if len(selected) < args.count:
        raise SystemExit(
            f"Only found {len(selected)} records matching the word range. "
            "Try a wider range or another dataset split."
        )
    with output_path.open("w", encoding="utf-8") as output:
        for row in selected:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Saved {len(selected)} records to {output_path}")


if __name__ == "__main__":
    main()
