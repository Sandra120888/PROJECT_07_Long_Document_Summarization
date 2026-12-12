"""Map-Reduce, direct, and extractive baseline summarization methods."""

import re
from typing import Callable, List

from .chunking import split_document
from .prompts import DIRECT_PROMPT, MAP_PROMPT, REDUCE_PROMPT


def _limit_words(text: str, max_words: int) -> str:
    """Enforce the requested summary limit without cutting inside a word."""
    words = text.split()
    if len(words) <= max_words:
        return text.strip()
    limited = " ".join(words[:max_words]).rstrip(" ,;:")
    if limited and limited[-1] not in ".!?":
        limited += "."
    return limited


def map_reduce_summarize(
    text: str,
    chat: Callable[[str], str],
    chunk_size: int = 2000,
    overlap: int = 200,
    max_words: int = 300,
    max_chunks: int = 50,
) -> dict:
    """Summarize a document in map and recursive reduce stages."""
    chunks = split_document(text, chunk_size=chunk_size, overlap=overlap)
    if not chunks:
        raise ValueError("The input document contains no readable text.")
    if len(chunks) > max_chunks:
        raise ValueError(
            f"Document produced {len(chunks)} chunks; the configured limit is {max_chunks}. "
            "Increase --max-chunks or use a larger chunk size."
        )
    partials: List[str] = []
    for chunk in chunks:
        partials.append(chat(MAP_PROMPT.format(text=chunk.text)))

    levels = 0
    current = partials
    while len(current) > 6:
        levels += 1
        next_level = []
        for start in range(0, len(current), 6):
            group = current[start : start + 6]
            prompt = REDUCE_PROMPT.format(max_words=220, summaries="\n\n".join(group))
            next_level.append(chat(prompt))
        current = next_level
    final_prompt = REDUCE_PROMPT.format(max_words=max_words, summaries="\n\n".join(current))
    summary = _limit_words(chat(final_prompt), max_words)
    return {
        "summary": summary,
        "chunk_count": len(chunks),
        "chunk_tokens": [chunk.token_count for chunk in chunks],
        "map_summaries": partials,
        "reduce_levels": levels,
    }


def direct_summarize(text: str, chat: Callable[[str], str], max_words: int = 300) -> str:
    """Summarize a whole document in one model call."""
    prompt = DIRECT_PROMPT.format(max_words=max_words, text=text)
    return _limit_words(chat(prompt), max_words)


def lead_three(text: str) -> str:
    """Return the first three sentences as a reproducible extractive baseline."""
    sentences = re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", text.strip()))
    return _limit_words(" ".join(sentence for sentence in sentences[:3] if sentence), 300)
