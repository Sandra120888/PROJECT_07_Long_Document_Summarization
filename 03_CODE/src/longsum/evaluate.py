"""Run the project comparison on a JSONL article/abstract dataset."""

import csv
import json
from pathlib import Path
from statistics import mean
from datetime import datetime, timezone
from typing import Iterable

from .chunking import TokenCounter
from .metrics import score_summary
from .ollama_client import OllamaClient
from .pipeline import direct_summarize, lead_three, map_reduce_summarize


def read_jsonl(path: str, limit: int | None = None) -> list[dict]:
    """Read records with article and abstract fields from JSON Lines."""
    rows = []
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                rows.append(json.loads(line))
            if limit is not None and len(rows) >= limit:
                break
    return rows


def run_benchmark(
    input_path: str,
    output_dir: str,
    model: str = "llama3",
    base_url: str = "http://localhost:11434",
    limit: int | None = None,
    context_window: int = 8192,
    max_chunks: int = 50,
) -> list[dict]:
    """Compare Lead-3, direct-if-fit, Map-Reduce 1k, and Map-Reduce 2k."""
    rows = read_jsonl(input_path, limit=limit)
    if not rows:
        raise ValueError("No evaluation rows found. Prepare the dataset first.")
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    client = OllamaClient(model=model, base_url=base_url, context_window=context_window)
    counter = TokenCounter()
    (out / "experiment_metadata.json").write_text(json.dumps({
        "dataset_file": str(Path(input_path)),
        "records_requested": len(rows),
        "model": model,
        "base_url": base_url,
        "context_window": context_window,
        "temperature": 0.0,
        "seed": 42,
        "token_counter": "cl100k_base when available; otherwise whitespace estimate",
        "chunk_conditions": {"map_reduce_1k": {"chunk_size": 1000, "overlap": 100}, "map_reduce_2k": {"chunk_size": 2000, "overlap": 200}},
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }, indent=2), encoding="utf-8")
    results = []
    generated = out / "summaries.jsonl"
    with generated.open("w", encoding="utf-8") as output_stream:
        for row_number, row in enumerate(rows, start=1):
            article = row.get("article", "")
            reference = row.get("abstract", row.get("highlights", ""))
            if not article.strip() or not reference.strip():
                continue
            record_id = str(row.get("id", row_number))
            methods = {"lead_3": lead_three(article)}
            details = {"lead_3": {"chunk_count": 0, "reduce_levels": 0}}
            direct_tokens = counter.count(article)
            if direct_tokens <= int(context_window * 0.78):
                methods["direct"] = direct_summarize(article, client.chat)
                details["direct"] = {"chunk_count": 1, "reduce_levels": 0}
            else:
                methods["direct"] = ""
                details["direct"] = {"chunk_count": None, "reduce_levels": None}
            run_1k = map_reduce_summarize(
                article, client.chat, chunk_size=1000, overlap=100, max_chunks=max_chunks
            )
            run_2k = map_reduce_summarize(
                article, client.chat, chunk_size=2000, overlap=200, max_chunks=max_chunks
            )
            methods["map_reduce_1k"] = run_1k["summary"]
            methods["map_reduce_2k"] = run_2k["summary"]
            details["map_reduce_1k"] = {"chunk_count": run_1k["chunk_count"], "reduce_levels": run_1k["reduce_levels"]}
            details["map_reduce_2k"] = {"chunk_count": run_2k["chunk_count"], "reduce_levels": run_2k["reduce_levels"]}
            for method, summary in methods.items():
                scores = score_summary(summary, reference) if summary else {
                    "rouge_1": None, "rouge_2": None, "rouge_l": None
                }
                results.append({
                    "id": record_id,
                    "method": method,
                    "article_words": len(article.split()),
                    "approx_input_tokens": direct_tokens,
                    "chunk_count": details[method]["chunk_count"],
                    "reduce_levels": details[method]["reduce_levels"],
                    "summary_words": len(summary.split()) if summary else 0,
                    **scores,
                })
                output_stream.write(json.dumps({
                    "id": record_id,
                    "method": method,
                    "summary": summary,
                    "reference": reference,
                    "article_words": len(article.split()),
                    "approx_input_tokens": direct_tokens,
                    **details[method],
                }, ensure_ascii=False) + "\n")
            print(f"Finished {record_id} ({row_number}/{len(rows)})")

    with (out / "rouge_by_document.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    grouped = {}
    for row in results:
        grouped.setdefault(row["method"], []).append(row)
    summary_rows = []
    for method, entries in grouped.items():
        summary_rows.append({
            "method": method,
            "documents": len(entries),
            "rouge_1_mean": _mean_present(entries, "rouge_1"),
            "rouge_2_mean": _mean_present(entries, "rouge_2"),
            "rouge_l_mean": _mean_present(entries, "rouge_l"),
        })
    with (out / "rouge_summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    with (out / "human_ratings_template.csv").open("w", newline="", encoding="utf-8") as stream:
        fields = ["id", "method", "coherence_1_5", "faithfulness_1_5", "coverage_1_5", "comments"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for record_id in sorted({row["id"] for row in results}):
            for method in ("lead_3", "direct", "map_reduce_1k", "map_reduce_2k"):
                writer.writerow({"id": record_id, "method": method})
    return results


def _mean_present(rows: list[dict], key: str) -> float | str:
    """Average defined metric values; return blank when direct mode never fits."""
    values = [row[key] for row in rows if row[key] is not None]
    return round(mean(values), 4) if values else ""
