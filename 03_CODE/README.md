# Project 7: Long-Document Summarization

## Group details to complete


- Project: 7 - Long-Document Summarization with Map-Reduce

- Members : [ Berarma Racha ,Kahlet Rahma , Akrour Sandra , Bensridi Afaf ]
- Work split: [record each member's code, data, evaluation, writing, and presentation tasks]

## What the system does

LongSum reads a local TXT, Markdown, PDF, or DOCX document, divides it into overlapping token windows, summarizes each window with a local Llama 3 model served by Ollama, and merges the partial summaries into a final summary of at most 300 words. It also compares an extractive Lead-3 baseline, direct summarization when the document fits, and Map-Reduce with 1,000-token and 2,000-token chunks.

The token counter uses the `cl100k_base` encoding as a practical proxy for Llama 3 tokens. The report records this approximation so that token counts are not presented as exact Llama tokenizer measurements.

## Requirements

- Python 3.10 or newer
- Ollama installed and running locally
- The `llama3` model pulled locally (the instructor may approve another model)
- Internet access only to obtain the small benchmark sample and Python dependencies
- About 5 GB free disk space for the default model, plus space for the dataset sample

## Installation

From this folder:

~~~text
python -m venv .venv
.venv\\Scripts\\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
ollama pull llama3
~~~

On macOS or Linux, activate the environment with `source .venv/bin/activate`.

## Run one document

~~~text
python -m longsum.cli inspect --input path/to/document.pdf --chunk-size 2000 --overlap 200
python -m longsum.cli summarize --input path/to/document.pdf --out outputs/summary.txt
~~~

The inspection command checks text extraction and chunking without contacting the model. The summarize command writes the final summary and a JSON file with chunk counts and reduction details.

## Prepare the evaluation subset

The full ArXiv corpus is not copied into this repository. The script streams the official `ccdv/arxiv-summarization` test split and stores only 20 papers with 5,000 to 20,000 whitespace-delimited words and their reference abstracts.

~~~text
python -m pip install datasets
python scripts/download_arxiv_sample.py --output data/arxiv_sample.jsonl --count 20 --split test
python scripts/make_splits.py --input data/arxiv_sample.jsonl --output-dir data
~~~

Keep the first 10 selected papers for prompt development and use the last 10 as the held-out evaluation set. Do not tune prompts against the held-out subset.

## Run the comparison

~~~text
python -m longsum.cli benchmark --data data/arxiv_sample.jsonl --out-dir results --limit 5
~~~

For a quick run, use `data/heldout.jsonl` with `--limit 5`. For the final evaluation, omit `--limit` to run all 10 held-out records. The command writes `summaries.jsonl`, `rouge_by_document.csv`, `rouge_summary.csv`, and a blank `human_ratings_template.csv`. Direct summarization is recorded as unavailable when the input exceeds 78% of the configured context window. ROUGE values use a 0-to-1 scale.

Have at least two group members independently rate the summaries for coherence, faithfulness, and coverage from 1 to 5. Discuss disagreements before writing the analysis. Do not publish a rating as an objective truth.

## Reproducibility

- Default model: `llama3`
- Default Ollama context window: 8,192
- Default generation temperature: 0
- Generation seed: 42
- Map chunk sizes: 1,000 and 2,000 estimated tokens
- Overlap: 10% of the corresponding chunk size (100 or 200 tokens)
- Final output target: at most 300 words
- Maximum chunks: 50
- Evaluation: ROUGE-1, ROUGE-2, ROUGE-L, plus human ratings

The package records the model name and settings in the technical documentation. Keep the generated results and environment versions with the submitted code.

## Project files

- `src/longsum/`: CLI, local model client, chunking, prompts, pipeline, metrics, document reading, and evaluation.
- `scripts/download_arxiv_sample.py`: small streaming dataset subset downloader.
- `notebooks/01_experiment.ipynb`: guided project workflow.
- `data/sample_short.txt`: original short sample for checking text extraction and chunking.
- `results/`: created when the benchmark runs.

## Known limitations

The Map-Reduce system can lose relationships that span chunk boundaries. Chunk overlap reduces this risk but does not remove it. ROUGE measures reference overlap, not factual correctness. Review every summary against the original paper. The local model can still omit or invent details. PDF extraction quality depends on the source PDF; scanned images need OCR, which this version does not provide.

## Attribution and data handling

The benchmark uses the ArXiv summarization dataset described by Cohan et al. (2018). The project downloads only a small sample at run time; it does not redistribute the complete dataset. Check the dataset terms and the rights for each input before sharing the USB package or published outputs. The sample text in `data/sample_short.txt` is written for this project.

## Submission checklist

Before the instructor's deadline, replace every group placeholder, run the 20-document dataset preparation, complete the held-out evaluation and human ratings, update both reports with measured values, record the 3-to-5-minute demo, add the required 10-to-15-slide final presentation, complete peer-evaluation forms, and make the `.rar` copy with WinRAR. Keep the uncompressed folder and `.rar` contents identical. The project brief also requires a new physical USB flash drive.

Use each member's actual Git account for commits so the contribution history reflects the team's work. The included repository is initialized but has no invented member commits.
