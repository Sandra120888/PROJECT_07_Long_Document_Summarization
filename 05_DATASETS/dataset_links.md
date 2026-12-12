# Dataset and resource links

## Primary benchmark

- Dataset: ArXiv Summarization (`ccdv/arxiv-summarization`), English scientific papers with `article` text and `abstract` references.
- Dataset page and card: https://huggingface.co/datasets/ccdv/arxiv-summarization
- Configuration: `document`; splits: `train`, `validation`, and `test`.
- The dataset card reports a test split of 6,440 instances and average whitespace-token lengths of 5,905 for article text and 174 for abstracts.
- This project streams a 20-record subset from the test split, filtered to 5,000-20,000 whitespace-delimited words. It stores no full corpus in the submission package.
- The first 10 selected records are for development; the final 10 are held out from prompt adjustments.
- Check access conditions and the relevant paper or article rights before redistribution. The project itself stores only the selected records locally after the downloader runs.

## Model and software

- Ollama local chat API: https://docs.ollama.com/api/chat
- LangChain recursive splitter background: https://docs.langchain.com/oss/python/integrations/splitters/recursive_text_splitter
- ROUGE original paper: https://aclanthology.org/W04-1013/
- Long-document summarization paper: https://aclanthology.org/N18-2097/

## Alternate datasets named in the course brief

- CNN/DailyMail 3.0.0: https://huggingface.co/datasets/cnn_dailymail
- arXiv source corpus: https://www.kaggle.com/datasets/Cornell-University/arxiv
- PubMed download: https://pubmed.ncbi.nlm.nih.gov/download/
