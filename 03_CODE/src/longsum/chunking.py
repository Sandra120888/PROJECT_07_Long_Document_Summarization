"""Token-aware chunking for the Map-Reduce summarizer."""

from dataclasses import dataclass
import math
import re
from typing import List


@dataclass(frozen=True)
class Chunk:
    """A text chunk with its sequence number and estimated token count."""

    index: int
    text: str
    token_count: int


class TokenCounter:
    """Count tokens with tiktoken, falling back to a documented word estimate."""

    def __init__(self, encoding_name: str = "cl100k_base") -> None:
        self.encoding = None
        try:
            import tiktoken

            self.encoding = tiktoken.get_encoding(encoding_name)
        except (ImportError, ValueError, OSError):
            self.encoding = None

    def encode(self, text: str) -> List[int]:
        """Return token IDs when tiktoken is installed."""
        if self.encoding is None:
            raise RuntimeError("Token IDs require the optional tiktoken package.")
        return self.encoding.encode(text, disallowed_special=())

    def decode(self, tokens: List[int]) -> str:
        """Decode token IDs created by this counter."""
        if self.encoding is None:
            raise RuntimeError("Token IDs require the optional tiktoken package.")
        return self.encoding.decode(tokens)

    def count(self, text: str) -> int:
        """Estimate token count; cl100k is a proxy for the local Llama tokenizer."""
        if self.encoding is not None:
            return len(self.encoding.encode(text, disallowed_special=()))
        words = re.findall(r"\S+", text)
        return math.ceil(len(words) * 1.3)


def split_document(text: str, chunk_size: int = 2000, overlap: int = 200) -> List[Chunk]:
    """Split text into overlapping token windows, keeping paragraph boundaries nearby."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be non-negative and smaller than chunk_size")
    cleaned = re.sub(r"\n{3,}", "\n\n", text).strip()
    if not cleaned:
        return []

    counter = TokenCounter()
    if counter.encoding is None:
        words = re.findall(r"\S+", cleaned)
        words_per_chunk = max(1, int(chunk_size / 1.3))
        overlap_words = min(words_per_chunk - 1, int(overlap / 1.3))
        stride = words_per_chunk - overlap_words
        result = []
        for start in range(0, len(words), stride):
            part = words[start : start + words_per_chunk]
            if not part:
                break
            result.append(Chunk(len(result) + 1, " ".join(part), math.ceil(len(part) * 1.3)))
            if start + words_per_chunk >= len(words):
                break
        return result

    tokens = counter.encode(cleaned)
    stride = chunk_size - overlap
    result = []
    for start in range(0, len(tokens), stride):
        window = tokens[start : start + chunk_size]
        if not window:
            break
        result.append(Chunk(len(result) + 1, counter.decode(window), len(window)))
        if start + chunk_size >= len(tokens):
            break
    return result
