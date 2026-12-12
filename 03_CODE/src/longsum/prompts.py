"""Prompt templates with explicit source-faithfulness constraints."""

MAP_PROMPT = """You are a careful academic summarization assistant.
Summarize only information stated in the source passage in 3 to 5 sentences.
Preserve the central claim, important evidence, names, dates, and numerical results.
Do not infer missing facts. If a passage is unclear, say so briefly.

SOURCE PASSAGE
{text}

CHUNK SUMMARY"""

REDUCE_PROMPT = """You are a careful academic summarization assistant.
Merge the partial summaries into one coherent summary of at most {max_words} words.
Preserve the document's main question, approach, key findings, and stated limitations.
Remove repetition. Do not introduce facts that do not appear in the partial summaries.
If the summaries disagree or omit a detail, do not guess.

PARTIAL SUMMARIES
{summaries}

FINAL SUMMARY"""

DIRECT_PROMPT = """Summarize the source document in at most {max_words} words.
Keep the central question, approach, findings, and limitations. Use only facts stated
in the source. Do not add background facts or make unsupported causal claims.

SOURCE DOCUMENT
{text}

SUMMARY"""
