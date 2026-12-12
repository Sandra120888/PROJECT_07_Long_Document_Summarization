# Long-Document Summarization with Map-Reduce

University Ferhat Abbas Setif 1 | Project 7

Results updated: 11 December 2026

Group: 02

**Team Members and Task Distribution**

- Berarma Racha (Task 2)
- Kahlet Rahma (Task 1)
- Akrour Sandra (Task 3)
- Bensridi Afaf (Task 4)

## Abstract and keywords

Long documents often exceed the context limit of a language model. This project implements a local Map-Reduce system that divides a scientific paper into overlapping sections, summarizes each section with Llama 3 through Ollama, and merges the partial summaries into a final summary of at most 300 words. The selected dataset is the ArXiv Summarization corpus, which pairs full research-paper text with abstracts. The implementation compares an extractive Lead-3 baseline, direct summarization when the document fits the context budget, and Map-Reduce with 1,000-token and 2,000-token chunk targets.
The experiment used a prepared 20-paper subset of the ArXiv Summarization dataset: ten development papers and ten held-out papers. On the ten-paper held-out set, Lead-3 achieved mean ROUGE-1/ROUGE-2/ROUGE-L F1 scores of 0.2351/0.0433/0.1305. Map-Reduce with 1,000-token chunks achieved 0.3548/0.1081/0.1874, and the 2,000-token setting achieved 0.3547/0.1150/0.1942. Direct summarization was unavailable for all ten papers because their estimated input lengths exceeded the configured fit threshold. One member rated each held-out paper. Mean coherence/faithfulness/coverage scores were 4.10/5.00/1.70 for Lead-3, 4.00/3.80/3.10 for Map-Reduce 1k, and 3.30/3.60/3.90 for Map-Reduce 2k; Direct had no available summaries to rate. A source check found a math-placeholder interpretation and an irrelevant self-evaluation note in two outputs. The project also provides a local browser interface that calls the same CLI pipeline. It uses pretrained Llama 3 without training or fine-tuning.
Keywords: long-document summarization; Map-Reduce; local language model; Llama 3; Ollama; ArXiv; ROUGE; human evaluation.

## 1. Introduction

Summarization helps readers locate the central question, method, evidence, and conclusion of a document without reading every sentence first. Short news articles fit within a single model prompt, but research papers can contain thousands of words, tables, references, and several sections with different roles. Passing the entire paper to a model may exceed its context window, raise computation costs, or cause the model to overlook details in the middle of the input.
This project addresses the context limit with a Map-Reduce pipeline. The map stage splits a paper into sections and summarizes them independently. The reduce stage merges the partial summaries, removes repeated points, and produces a final summary. The structure follows the project brief's required strategy and uses the 2,000-token chunk target with 200-token overlap as its main setting. A 1,000-token setting is included for comparison.
The project asks three questions. First, can a local Llama 3 model summarize a long scientific document without sending the paper to a paid hosted API? Second, how does the target chunk size affect ROUGE overlap with the reference abstract and human judgments? Third, what errors remain after partial summaries are merged? The project does not train or fine-tune a model. It evaluates inference-time behavior on a small held-out sample.
The output is intended as a reading aid. It does not replace an abstract written by the authors, a careful reading of the paper, or expert review of scientific claims. This limit matters because abstractive models can state unsupported facts even when their summaries sound fluent [4, 5].

## 2. Background and related work

Earlier neural summarizers used sequence-to-sequence models to generate a shorter text. See, Liu, and Manning introduced a pointer-generator network that could copy words from the article while generating new text; their coverage mechanism addressed repetition [1]. Later work used large pretrained sequence-to-sequence models. BART corrupts input text and learns to reconstruct it, then applies the pretrained model to tasks such as summarization [6]. PEGASUS proposed gap-sentence generation as a pretraining objective suited to abstractive summarization [7]. These models establish useful context for modern generation but still require a strategy for documents longer than their input limit.
Research on long scientific documents has explored hierarchical encoders that preserve document structure. Cohan et al. proposed a discourse-aware attention model for papers and evaluated it on long-document scientific datasets [2]. Long-document approaches can model global structure directly, but they require specialized training and more compute than the fixed local instruction-following model used here. A practical student project can instead keep the model unchanged and divide the input into bounded prompts.
Map-Reduce treats each passage as a local summary task and then combines the outputs. Recursive reduction is useful when the first set of partial summaries is still too large for a single request. It is simple to implement and supports documents of varying lengths, although it can lose facts that connect separate sections. Overlap and a later comparison against the source help reveal some boundary errors, but cannot guarantee complete preservation.
ROUGE compares n-gram overlap between a generated summary and a reference summary [3]. ROUGE-L uses the longest common subsequence. These measures are reproducible and useful for comparison, but word overlap does not prove factual consistency. Prior work has documented that abstractive systems can distort or invent facts [4, 5]. For this reason, this project pairs ROUGE with human review and source-level error analysis.

## 3. Problem definition and objectives

Input: one English research paper with a reference abstract available for evaluation. The input may be TXT, Markdown, PDF, or DOCX. The current PDF reader extracts selectable text; image-only scanned pages require OCR and are outside the current build. Output: a concise summary no longer than 300 words, intermediate chunk summaries, chunk metadata, and optional evaluation files.
The system has six objectives: (1) handle papers that exceed a single prompt; (2) split text into overlapping windows; (3) summarize each window with a local Llama 3 model; (4) recursively merge partial summaries; (5) compare methods on held-out papers using ROUGE-1, ROUGE-2, and ROUGE-L; and (6) collect human ratings for coherence, faithfulness, and coverage. The code also provides an inspection command that reports extraction and chunk counts without making model calls.
Success will be judged by whether the pipeline completes on the selected evaluation papers, whether every final summary respects the 300-word limit, whether the Map-Reduce methods produce measurable output, and whether the report explains both results and failures. The project does not define a target ROUGE score in advance. A lower score can be informative if it exposes a clear trade-off between chunk size, information coverage, and summary coherence.
The base model is Llama 3 served locally through the Ollama chat API [10]. The experiment defaults to an 8,192-token context, temperature 0, and seed 42. These are project settings rather than a claim that every Ollama build uses identical sampling or tokenizer behavior. The model tag and installed software versions must be recorded with the final results.

## 4. Dataset

The selected dataset is ccdv/arxiv-summarization, a dataset for scientific-paper summarization with `article` and `abstract` fields. The dataset card reports 203,037 training records, 6,436 validation records, and 6,440 test records. Its reported average lengths are 5,905 whitespace-based tokens for articles and 174 for abstracts in the test split [9]. The dataset card notes that text is pre-tokenized and rejoined with spaces, so these records do not preserve every original PDF layout detail.
The preparation script streamed the test split and selected 20 examples whose whitespace-delimited article length is between 5,000 and 20,000 words. The prepared `data/development.jsonl` contains ten papers for installation checks and prompt review; `data/heldout.jsonl` contains the ten papers used for the final benchmark. The held-out IDs are test-22, test-24, test-28, test-29, test-30, test-31, test-32, test-34, test-37, and test-38. The benchmark compares generated summaries with the reference abstracts supplied in the dataset. This is a small sample and should not be generalized to all scientific disciplines or all long documents.
The full corpus is not bundled in the source repository. The downloader saved only the selected records in JSON Lines format. This keeps the project package small and avoids redistributing the full dataset. Before external sharing, the group should review the dataset card and the rights attached to each included article. The group should keep only material needed for evaluation and avoid placing unrelated or personal data on the USB drive.
Dataset preparation records the source, split, selected record ID, word count, and reference abstract. If fewer than 20 records satisfy the word-length range in the chosen split, the script stops with an explicit message rather than silently using shorter examples. The group can widen the range only after documenting the change and explaining its effect on the experiment.

## 5. System architecture

![Figure 1. LongSum processing path and evaluation outputs.](figures/architecture_diagram.png)

Figure 1 shows the data path. The reader extracts source text, the chunker creates overlapping windows, and the map stage obtains one short summary per window. The recursive reducer groups intermediate summaries when necessary, then makes one final merge request. The output writer saves the summary and JSON metadata. For evaluation, a separate benchmark module compares each method with the reference abstract and exports per-document and aggregate ROUGE files.
The boundaries between modules are deliberate. Document extraction does not call the model. Chunking can be inspected independently. The Ollama client is a small HTTP adapter around the local chat endpoint. Prompt templates are kept in one module so that a prompt revision can be documented. Evaluation writes outputs without replacing source data. This separation makes failures easier to diagnose and supports a reproducible experiment.
The map stage sends one chunk per request to avoid exceeding the context window. The reduce stage first groups no more than six partial summaries. It repeats that operation until the remaining set can fit in one final reduction prompt. This fixed grouping rule is simple and does not depend on model-generated token estimates. The group size, context budget, overlap, and chunk target are saved as experiment settings.

The project also includes an optional browser interface in `LongSum_HTML_Interface`. It serves the page locally at `127.0.0.1:8765` with Python's standard-library HTTP server. A user can upload TXT, Markdown, PDF, or DOCX files, inspect a document, or request a summary. The server stores uploads locally and invokes the existing project's virtual-environment Python when available, running `python -m longsum.cli inspect` or `summarize`. The same extraction, chunking, and Ollama pipeline produces the result; the summary and its JSON metadata are saved to the chosen output location and shown in the browser. The interface is a front end to the existing engine, not a second summarizer.

## 6. Chunking method

The main configuration follows the course brief: 2,000 target tokens and 200 tokens of overlap. The comparison configuration uses 1,000 target tokens and 100 tokens of overlap, preserving the brief's 10 percent overlap rationale [11]. Each chunk begins at the previous chunk's end minus the overlap. This carries some sentences across boundaries and reduces abrupt loss at a split point.
The implementation uses `cl100k_base` as a practical token-count proxy. Ollama's Llama tokenizer is not exposed through the chat endpoint used by this build, so the resulting counts are estimates, not exact Llama token counts. The report must describe this limitation. The local context setting includes both the source chunk and prompt overhead; 2,000 estimated input tokens leaves room for instructions and generated text under the default 8,192-token window. The tiktoken project documents this encoding for OpenAI models, so this use with Llama is an approximation [12].
When the optional tokenizer package is unavailable, the code falls back to a transparent whitespace-word estimate at roughly 1.3 tokens per word. The final environment should install the listed tokenizer dependency so both chunk-size conditions use the same counter. The `inspect` command records each chunk's estimate before model calls begin. The system stops after 50 chunks by default, which covers approximately 100,000 estimated input tokens at the 2,000-token setting.
A future improvement could use the exact tokenizer associated with the installed Ollama model or adapt chunk sizes from the model's prompt-evaluation counts. Another improvement would split at section headings first and then enforce the token budget, preserving scientific-paper structure. The current build favors simple, repeatable windows because the experiment compares two chunk-size settings.

## 7. Model prompts and reduction

Each map prompt asks for three to five sentences and names the information to preserve: central ideas, names, dates, and numerical results. It explicitly instructs the model not to add information. The reduce prompt asks for a coherent summary of at most 300 words, removes redundancy, and instructs the model not to resolve disagreements by guessing. The direct baseline uses a separate whole-document prompt with the same source-faithfulness goal.
The prompt asks for a short partial summary so that dozens of map outputs can be reduced without exceeding context. If there are more than six partials, the reducer merges groups of six into intermediate summaries. The last call produces the final summary. A deterministic word cap truncates any overlong response at a word boundary. This guarantees a length ceiling but may remove an important final sentence; such cases should be checked in the error analysis.
The project uses Ollama's local chat endpoint and sends one non-streaming user message per request [10]. For the held-out run, the metadata records model tag `llama3`, temperature 0, seed 42, and an 8,192-token context. These choices reduce sampling variation but do not make different runtime versions identical. The saved metadata does not record the Ollama or Python package versions, which limits exact environment reproduction.
No system prompt or model fine-tuning is used. The partial summaries and final summary remain in the local project output folder. The group should avoid using private or regulated documents during the demonstration. A local inference setup reduces exposure to a hosted service, but the machine and local files still need ordinary access controls.

## 8. Experimental design

The comparison has four conditions. Lead-3 returns the first three sentences as an extractive baseline. Direct summarization sends the whole article in one prompt only when the estimated article length is at most 78 percent of the configured context window; otherwise the direct result is recorded as unavailable. Map-Reduce 1k uses a 1,000-token target and 100-token overlap. Map-Reduce 2k uses a 2,000-token target and 200-token overlap.
The first ten records formed the development split for installation checks and prompt review. After settings were selected, the full benchmark was run on all ten held-out papers. The results below come from `results/heldout`; the output folder contains per-document ROUGE scores, aggregate scores, generated summaries, and experiment metadata. The metadata records the model tag, date, and generation settings.
For each method and document, the benchmark records article word count, approximate input tokens, output word count, and ROUGE scores against the abstract. It also writes the generated summaries to JSON Lines for qualitative inspection. Direct summarization may not fit for every paper. Its absent scores should remain blank and should not be treated as zero performance.
The main comparison should report averages across the held-out set and per-document variability. With ten documents, the group should avoid strong statistical claims. A larger experiment, multiple model tags, or repeated human ratings would be needed to support broader conclusions. The current scope is a course project demonstration, not a benchmark paper.

## 9. Evaluation metrics

ROUGE-1 measures unigram overlap, ROUGE-2 measures bigram overlap, and ROUGE-L measures the longest common subsequence between a candidate and its reference [3]. The project computes F1 scores on a 0-to-1 scale. A higher score indicates greater surface overlap with the abstract, but it does not establish that the generated summary is factually correct or useful.
Human raters scored coherence, faithfulness, and coverage from 1 to 5. Coherence concerns organization and readability; faithfulness concerns support from the paper; coverage concerns the paper's purpose, method, and key findings. The completed rating sheets used for Table 2 were submitted by Members 2 and 3. Member 3 rated test-22, test-24, test-28, test-29, and test-30; Member 2 rated test-31, test-32, test-34, test-37, and test-38. The members rated separate papers, so each held-out paper received one member rating for each available method. Direct summaries were unavailable and left unrated. The results are summarized by method in Table 2; inter-rater reliability could not be calculated because papers were not independently double-rated.
Human ratings are judgments, not ground truth. Comments were used to identify possible omissions, contradictions, and other errors, then selected cases were checked against the source article. The report describes those examples without treating them as frequency estimates.

## 10. Results

The prepared dataset and held-out benchmark have now been run. Table 1 reports mean ROUGE F1 values from `results/heldout/rouge_summary.csv`. A dash means no score was available; it does not mean a score of zero.

| Method | Papers scored | ROUGE-1 F1 | ROUGE-2 F1 | ROUGE-L F1 |
|:--|--:|--:|--:|--:|
| Lead-3 | 10/10 | 0.2351 | 0.0433 | 0.1305 |
| Direct | 0/10 | — | — | — |
| Map-Reduce, 1k | 10/10 | 0.3548 | 0.1081 | 0.1874 |
| Map-Reduce, 2k | 10/10 | 0.3547 | 0.1150 | 0.1942 |

**Table 1.** Mean ROUGE F1 on the ten held-out ArXiv papers (test-22, test-24, test-28, test-29, test-30, test-31, test-32, test-34, test-37, and test-38). Run generated 11 December 2026 UTC with model tag `llama3`, context window 8,192, temperature 0, and seed 42. Chunk settings were 1,000/100 and 2,000/200 target tokens/overlap.

Direct summarization produced no summaries for this sample because all ten articles exceeded the implementation's 78-percent-of-context fit threshold. Lead-3 and both Map-Reduce settings were scored on all ten papers. The two Map-Reduce conditions had similar ROUGE-1 means; 1k was higher by 0.0001. The 2k setting had higher ROUGE-2 by 0.0069 and ROUGE-L by 0.0068. On this small sample, these are descriptive differences, not evidence of universal superiority. Map-Reduce outscored Lead-3 on all three reported ROUGE means.

| Method | Completed human ratings | Coherence mean | Faithfulness mean | Coverage mean |
|:--|--:|--:|--:|--:|
| Lead-3 | 10 | 4.10 | 5.00 | 1.70 |
| Direct | 0 | — | — | — |
| Map-Reduce, 1k | 10 | 4.00 | 3.80 | 3.10 |
| Map-Reduce, 2k | 10 | 3.30 | 3.60 | 3.90 |

**Table 2.** Mean human ratings on a 1–5 scale. One member rated each held-out paper, giving 10 ratings per available method across the ten papers. Direct was unavailable and not rated.

Lead-3 received the highest mean faithfulness rating (5.00) but the lowest coverage (1.70), consistent with an extractive method that preserves opening text while omitting later findings. Map-Reduce 2k received the highest coverage mean (3.90). Map-Reduce 1k had slightly higher coherence and faithfulness means than 2k. These small-sample ratings are descriptive; no agreement statistic was calculated.

ROUGE overlap and human judgments measure different aspects of summary quality. Neither establishes factual correctness on its own.

## 11. Human evaluation protocol

The benchmark generated a rating template for each paper and method in `results/heldout/human_ratings_template.csv`. Members 2 and 3 completed the evaluation on all ten held-out papers, each rating a separate group of five. They reviewed each source and its available summaries, then scored coherence, faithfulness, and coverage from 1 to 5. Coherence assesses readability; faithfulness checks support from the source; coverage checks the paper's purpose, approach, and findings. Scores of 1, 3, and 5 indicate serious problems, mixed quality, and strong quality. Comments note notable omissions or questionable claims. Each paper therefore has one rating per available method (10 ratings per method); Direct was unavailable and not rated. Means are descriptive; because papers were not independently double-rated, inter-rater reliability cannot be calculated. Future work should use two independent raters per paper, randomized method order, and an agreement statistic.
## 12. Error analysis

Map-Reduce creates errors at more than one stage. A map call can omit a result from one section or misstate a number. A reduce call can flatten important differences between methods, repeat an idea, or merge claims that belonged to separate experiments. Overlap can repeat text, while a word cap can remove the final qualification. PDF extraction can also join columns or omit text embedded in figures.
Two outputs were checked against their source articles. **test-38, Map-Reduce 2k:** the article encodes the dimension with the math token `@xmath19` in a phrase such as `@xmath19-dimensional flat space`; the generated summary states `19-dimensional flat torus`, turning the encoded placeholder into a specific numeric claim. The summary also ends with an incomplete list: `including J. Ambjorn, B. Durhuus, and.` **Impact:** a reader could take an unsupported dimension literally and receive an unfinished final sentence.

**test-31, Map-Reduce 2k:** the generated summary ends with a self-evaluation note saying it “does not appear to be a coherent summary of the partial summaries.” That sentence is absent from the source article and is unrelated meta-text, not a scientific finding. It also contradicts the preceding summary by undermining the output itself.

These are two verified examples from the ten-paper sample. They illustrate specific failure modes but do not estimate how often they occur.
The project does not claim that its prompt prevents hallucination. It asks the model to stay within the source and provides a human check. Prior research documents factual inconsistency in abstractive summaries [4, 5]. Any unsupported claim should be treated as a failure even when ROUGE is high. Likewise, a faithful summary can receive a modest ROUGE score if it uses different wording from the abstract.
The generated outputs for all ten held-out papers are saved in `results/heldout/summaries.jsonl`. The two examples above were checked against their source texts. The review is illustrative rather than exhaustive, so it does not support claims about the frequency of hallucinations, omissions, or other qualitative errors.

## 13. Discussion, limitations, and ethics

The design is low-cost and locally runnable, and it can process papers longer than a single model prompt. Its main trade-off is that independent chunks do not share global context. Chunk overlap helps at local boundaries, but the model may still miss relationships between a paper's introduction, methods, and results. Recursive reduction also compresses already-compressed text, so errors can accumulate across stages.
The local model choice supports offline inference after model setup and avoids sending a paper to a remote API. It does not remove privacy and security obligations. The group should use public papers, keep the local system updated, and avoid personal or confidential data. Scientific abstracts can contain authors' interpretations and may not be a complete summary of the full paper. The system should retain uncertainty and limitations rather than presenting a confident but simplified claim.
The evaluation sample comes from one scientific-paper dataset. It may overrepresent particular disciplines, writing styles, and abstract conventions. ROUGE is an overlap measure and can penalize accurate paraphrases. The tokenizer is an approximation for the Llama model. The current PDF reader cannot OCR scans. The project does not evaluate Arabic, compare a range of model families, or establish superiority over a trained long-context summarizer.
Future work could use the exact Llama tokenizer, respect section headings when chunking, include a source citation for each final claim, add OCR for scans, compare another local model, and test on a second long-document dataset. A larger, blinded human evaluation would provide stronger evidence than the small course sample.

## 14. Conclusion

This project builds a local Map-Reduce pipeline for summarizing scientific papers that exceed a model's context window. The implementation reads common document formats, creates overlapping chunks, summarizes them through Ollama, recursively merges intermediate outputs, and limits the final summary to 300 words. It includes a Lead-3 baseline, a direct method for inputs that fit, two chunk-size settings, ROUGE scoring, and a human review template.
The held-out experiment was completed on ten papers. Map-Reduce scored higher than Lead-3 on mean ROUGE, with 1k slightly higher on ROUGE-1 and 2k higher on ROUGE-2 and ROUGE-L. Human ratings show a different pattern: Lead-3 had the strongest faithfulness mean but the lowest coverage, while 2k had the strongest coverage. Direct was unavailable for all ten papers. Two source checks identified a misread math placeholder and an irrelevant self-evaluation note. These findings describe this sample and do not prove one chunk size is generally best. The local browser interface provides a user-facing way to run the same CLI pipeline.
The expected contribution is a transparent student implementation that makes long-document summarization reproducible and inspectable. The project should be judged on both its quantitative scores and its ability to preserve supported facts. The final defense should demonstrate one real paper, show an actual generated summary, compare the methods using measured outputs, and discuss the limits observed during the run.

## References

[1] See, A., Liu, P. J., and Manning, C. D. (2017). Get To The Point: Summarization with Pointer-Generator Networks. ACL 2017, 1073-1083. https://aclanthology.org/P17-1099/
[2] Cohan, A. et al. (2018). A Discourse-Aware Attention Model for Abstractive Summarization of Long Documents. NAACL-HLT 2018, 615-621. https://aclanthology.org/N18-2097/
[3] Lin, C.-Y. (2004). ROUGE: A Package for Automatic Evaluation of Summaries. Text Summarization Branches Out, 74-81. https://aclanthology.org/W04-1013/
[4] Kryscinski, W., McCann, B., Xiong, C., and Socher, R. (2020). Evaluating the Factual Consistency of Abstractive Text Summarization. EMNLP 2020. https://aclanthology.org/2020.emnlp-main.750/
[5] Zhu, C. et al. (2021). Enhancing Factual Consistency of Abstractive Summarization. NAACL-HLT 2021, 718-733. https://aclanthology.org/2021.naacl-main.58/
[6] Lewis, M. et al. (2020). BART: Denoising Sequence-to-Sequence Pre-training for Natural Language Generation, Translation, and Comprehension. ACL 2020. https://aclanthology.org/2020.acl-main.703/
[7] Zhang, J. et al. (2020). PEGASUS: Pre-training with Extracted Gap-sentences for Abstractive Summarization. ICML 2020. https://proceedings.mlr.press/v119/zhang20ae.html
[8] Moussaoui, A. (2026). LLM Final Projects 2026-2027. University Ferhat Abbas Setif 1, course project brief, Project 7, pages 39-43 and general deliverables pages 21-30.
[9] Cohan, A. et al. ArXiv Summarization dataset card, `ccdv/arxiv-summarization`. https://huggingface.co/datasets/ccdv/arxiv-summarization
[10] Ollama. Generate a chat message: API documentation. https://docs.ollama.com/api/chat
[11] LangChain. Recursive text splitter documentation. https://docs.langchain.com/oss/python/integrations/splitters/recursive_text_splitter
[12] OpenAI. tiktoken: fast BPE tokeniser for use with OpenAI models. https://github.com/openai/tiktoken

## 15. Tools Used

ChatGPT (OpenAI) assisted with project planning, development of some code, and drafting and editing this report. The group ran the summarization and benchmark locally. The ROUGE values in Table 1 come from `results/heldout/rouge_summary.csv`; ChatGPT did not generate or estimate them.

Ollama with local model tag `llama3` generated the candidate summaries. The Python `longsum.cli benchmark` command computed ROUGE-1, ROUGE-2, and ROUGE-L against the held-out abstracts. Excel was used to prepare the member rating forms. The completed ratings from Members 2 and 3 were averaged in Table 2. The project did not train or fine-tune a model.
