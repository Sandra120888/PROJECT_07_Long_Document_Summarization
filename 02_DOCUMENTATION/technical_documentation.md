# Technical Documentation

University Ferhat Abbas Setif 1 | Project 7

Section: [add] | Group: [add] | Members: [add names and IDs]

## System overview

LongSum implements Project 7: long-document summarization with a local Map-Reduce pipeline. It extracts text from TXT, Markdown, PDF, and DOCX; estimates token counts; creates overlapping windows; calls an Ollama-hosted Llama 3 model; recursively reduces partial summaries; and writes a summary plus JSON metadata.
The repository separates extraction, chunking, prompts, inference, pipeline logic, metrics, and benchmark orchestration. Model calls use Python's standard-library HTTP client against the local Ollama endpoint. The benchmark does not require a hosted API key. The principal final parameter choices are 2,000 tokens, 200 overlap, an 8,192 context budget, a 300-word final cap, temperature 0, seed 42, and at most 50 chunks.
The report, source code, and presentation files are included in this package. Experiment results remain pending until the group downloads the sample and runs Ollama on the held-out set.

## Installation and configuration

Install Python 3.10 or newer and Ollama. From the `03_CODE` folder, create a virtual environment, install `requirements.txt`, install the package in editable mode, and pull the `llama3` model. Start the Ollama service before using a model command.
The CLI accepts `--model`, `--base-url`, and `--context-window`. Keep the model tag constant during the main comparison. If the course instructor approves another local model, record the new tag and repeat all conditions with the same model. The client sends `stream: false`, `temperature: 0`, `seed: 42`, and `num_ctx` in each API request.
The chunk counter uses cl100k_base as an approximation. Install tiktoken through the requirements file so the same counter runs in every experiment. If tiktoken is missing, the code falls back to a whitespace-word estimate; do not combine scores from different counters without recording that change.

## Architecture and data flow

Figure 1 presents the processing path. Text extraction is separated from the local model client. The chunker emits a list of text windows and count estimates. Each window is summarized in its own request. The reducer merges groups of six if there are more than six partials, then issues a final reduction prompt. The benchmark reuses the same pipeline under two chunk-size configurations.
The Ollama chat adapter expects a JSON response with `message.content`. It reports a clear error if the local service is unavailable or the server returns an HTTP error. Model outputs and references are written as JSON Lines; per-document and summary ROUGE tables are written as CSV. The benchmark keeps empty direct scores blank when a full input is too large.
The project uses JSON Lines for the downloaded subset because each record remains self-contained and can include the article, abstract, ID, word count, and source split. The full corpus is not stored in the repository.

## Dataset preparation and chunking

Run `python scripts/download_arxiv_sample.py --output data/arxiv_sample.jsonl --count 20 --split test`. The script streams ccdv/arxiv-summarization and filters article text to 5,000-20,000 whitespace-delimited words. It stops when it has 20 eligible records or reports that the selected split did not supply enough examples.
Run `python scripts/make_splits.py --input data/arxiv_sample.jsonl --output-dir data`. The first ten records become development data; the last ten become held-out data. Do not change prompts after looking at held-out results. Preserve the original JSONL file and record the selected IDs in the final report.
The main chunk parameters are 2,000 target tokens and 200 overlap. For the smaller comparison, use 1,000 and 100. These are estimated tokens, not exact Llama token counts. Overlap carries context across boundaries. The maximum of 50 chunks prevents an unexpectedly large input from triggering unbounded local inference calls.

## Map and reduce behavior

The map prompt requests three to five sentences, preserves central ideas, names, dates, and numerical values, and tells the model not to add information. The reduce prompt asks for a coherent summary under 300 words and removes repeated content. Both prompts tell the model not to guess when intermediate summaries disagree.
The pipeline maps every chunk in order. If the partial-summary list has more than six entries, it groups six at a time and creates intermediate summaries with a 220-word cap. It repeats until six or fewer summaries remain, then generates the final summary. A final deterministic word limit guarantees the configured maximum length, although truncation can remove a qualification and must be reviewed.
Every model call is sequential in this version. That makes behavior easier to reproduce and avoids overloading a student's machine. A future implementation could add bounded concurrency, retry/backoff, and token-aware reduce grouping, then test the effect on latency and output stability.

## Command-line usage

Inspect text extraction and chunk count without calling Ollama: `python -m longsum.cli inspect --input path/to/file.pdf --chunk-size 2000 --overlap 200`.
Summarize one document: `python -m longsum.cli summarize --input path/to/file.pdf --out outputs/summary.txt --model llama3`. The command saves the summary and a companion JSON metadata file. Supported source types are TXT, Markdown, PDF, and DOCX. Scanned PDFs need OCR before the current reader can use them.
Run a quick five-paper comparison: `python -m longsum.cli benchmark --data data/heldout.jsonl --out-dir results/heldout --limit 5`. For the final report, omit `--limit` to use all ten held-out records. The output directory contains summaries, per-document ROUGE, average ROUGE, and a human-ratings template.

## Evaluation and reproducibility

ROUGE-1, ROUGE-2, and ROUGE-L use F1 values between 0 and 1. The included implementation computes clipped n-gram overlap and longest-common-subsequence overlap without a separate ROUGE package. It is intended for transparent course-level comparison. If external scores are needed, document the package and options and recompute every condition consistently.
The benchmark reports each method for each paper. Direct mode is included only when its estimated input length is at most 78 percent of the context window; an unavailable direct result is blank, not zero. Compare means only over available documents, and report the coverage count. Add the human ratings before writing conclusions.
Record operating system, Python version, Ollama version, model tag, dataset record IDs, and date. Keep generated summaries, CSV files, and configuration together. The default generation seed and temperature are fixed, but different Ollama or model versions may still yield different results. Replace the result placeholders below with the held-out run and add screenshots from the real CLI and model run before final submission.

## Troubleshooting and failure handling

If Ollama cannot be reached, start the Ollama service and confirm the model appears in its local model list. If the model tag is missing, pull it using Ollama before rerunning. If PDF extraction returns very little text, inspect whether the PDF is scanned or encrypted; this version does not perform OCR or bypass document protection.
If the selected data split does not yield 20 papers in the requested word range, try another split or document the wider range. Do not silently change the sample. If a document exceeds the 50-chunk limit, either raise `--max-chunks` after confirming local resources or use a larger chunk size and record the deviation.
If a summary exceeds 300 words, the pipeline trims it at a word boundary. Review the JSON and summary file because the last sentence may be incomplete. If a summary includes unsupported content, mark it in human ratings and error analysis. Do not hide a model failure by editing generated output before scoring it.

## Packaging and ownership

Before submission, complete section, group, leader, member, and student ID fields in the README and project documents. Keep scripts as `.py`, notebooks as `.ipynb`, and include `requirements.txt`. The course brief asks for a Git repository or bundled `.git` folder, final report (15-20 pages), technical documentation (8-12 pages), user manual, architecture PNG, presentation (10-15 slides), demo video (3-5 minutes), dataset links, screenshots, and peer-evaluation forms.
The flash-drive structure requires an uncompressed project folder and one `.rar` archive with identical contents. ZIP, 7z, and other compressed formats are not accepted by the brief. Make the archive using WinRAR after the final project files are ready. The development environment used to prepare this package does not have WinRAR installed.
The report and result slides must be updated from actual outputs. The demo script is a guide for recording a real run; it is not a substitute for the required video. The group should copy the completed project to a new USB drive, verify both versions on another computer, and follow the instructor's instructions for printed and digital copies.
