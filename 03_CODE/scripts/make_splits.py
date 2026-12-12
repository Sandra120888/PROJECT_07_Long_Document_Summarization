"""Split the deterministic 20-record sample into development and held-out files."""

import argparse
import json
from pathlib import Path


def main() -> None:
    """Write the first half as development data and the second half as held-out data."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="data/arxiv_sample.jsonl")
    parser.add_argument("--output-dir", default="data")
    args = parser.parse_args()
    source = Path(args.input)
    rows = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rows) != 20:
        raise SystemExit(f"Expected 20 selected records; found {len(rows)} in {source}.")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for filename, subset in (("development.jsonl", rows[:10]), ("heldout.jsonl", rows[10:])):
        (output_dir / filename).write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in subset),
            encoding="utf-8",
        )
    print("Wrote 10 development records and 10 held-out records.")


if __name__ == "__main__":
    main()
