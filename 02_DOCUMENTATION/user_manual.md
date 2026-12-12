# User Manual

University Ferhat Abbas Setif 1 | Project 7

Section: [add] | Group: [add] | Members: [add names and IDs]

## Before the first run

Install Python 3.10 or newer and Ollama. From the `03_CODE` folder, create a virtual environment, install the listed packages, install the project, then download the Llama 3 model. Start Ollama before using any summarization command. The first model load may take several minutes and requires local memory and disk space.
The project sends input to the local Ollama service. Use public, non-sensitive papers for the demonstration. The benchmark downloader needs internet access for dataset files and Python packages; once a local paper and model are available, the summarization command can run without a hosted LLM account.

## Summarize a paper

Place a TXT, Markdown, PDF, or DOCX file in a local folder. First run `python -m longsum.cli inspect --input path/to/paper.pdf --chunk-size 2000 --overlap 200`. Check the extracted word count and chunk count. If the PDF contains images of text, run OCR separately before using the project.
Run `python -m longsum.cli summarize --input path/to/paper.pdf --out outputs/paper_summary.txt`. The output folder receives a summary and a JSON metadata file. The JSON lists the chunk count, approximate token count for each chunk, and number of recursive reduction levels. Keep it with your evaluation notes.
The expected final length is at most 300 words. Compare the summary with the paper before using it. The model may omit a finding, mishandle a number, or add a claim not supported by the text.

## Prepare and run the experiment

Run `python scripts/download_arxiv_sample.py --output data/arxiv_sample.jsonl --count 20 --split test` to stream a 20-paper subset. Then run `python scripts/make_splits.py --input data/arxiv_sample.jsonl --output-dir data` to create separate ten-paper development and held-out files. Keep the held-out split for the final evaluation.
Run `python -m longsum.cli benchmark --data data/heldout.jsonl --out-dir results/heldout`. The first run can take a long time because each paper requires multiple model calls. The generated CSV files include ROUGE scores; direct summarization may be blank when a paper is too large for the context budget.
Two group members should independently rate coherence, faithfulness, and coverage from 1 to 5. Add short comments for serious errors, then summarize the results in the report. Do not replace the model's raw outputs before scoring them.

## Read outputs and get help

`rouge_by_document.csv` contains one row per method and paper. `rouge_summary.csv` contains method averages. `summaries.jsonl` contains the generated summaries and reference abstracts. `human_ratings_template.csv` is a blank rating sheet. Results use 0-to-1 ROUGE values, with larger values indicating more word overlap with the reference.
If the connection fails, start Ollama and verify the `llama3` model is installed. If the reader returns empty text, check the input file type and whether the PDF contains selectable text. If the sample script cannot find 20 papers in the requested word range, widen the range only with a written note in the report.
This version does not OCR scanned PDFs, does not fine-tune a model, and does not guarantee factual accuracy. Use it as a reading aid and verify important claims against the source paper.
