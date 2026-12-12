"""Small, dependency-free ROUGE-1, ROUGE-2, and ROUGE-L F1 metrics."""

from collections import Counter
import re
from typing import Iterable, Tuple


def _tokens(text: str) -> list[str]:
    """Lowercase alphanumeric tokens for simple English ROUGE scoring."""
    return re.findall(r"[a-z0-9]+", text.lower())


def _f1(overlap: int, candidate_count: int, reference_count: int) -> float:
    """Compute precision-recall F1, returning zero for empty inputs."""
    if candidate_count == 0 or reference_count == 0 or overlap == 0:
        return 0.0
    precision = overlap / candidate_count
    recall = overlap / reference_count
    return 2 * precision * recall / (precision + recall)


def _rouge_n(candidate: list[str], reference: list[str], n: int) -> float:
    """Compute ROUGE-n F1 from clipped n-gram overlap."""
    candidate_grams = Counter(tuple(candidate[i : i + n]) for i in range(max(0, len(candidate) - n + 1)))
    reference_grams = Counter(tuple(reference[i : i + n]) for i in range(max(0, len(reference) - n + 1)))
    overlap = sum((candidate_grams & reference_grams).values())
    return _f1(overlap, sum(candidate_grams.values()), sum(reference_grams.values()))


def _lcs_length(left: list[str], right: list[str]) -> int:
    """Return the longest common subsequence length using linear memory."""
    if len(left) < len(right):
        left, right = right, left
    previous = [0] * (len(right) + 1)
    for left_token in left:
        current = [0]
        for index, right_token in enumerate(right, start=1):
            if left_token == right_token:
                current.append(previous[index - 1] + 1)
            else:
                current.append(max(previous[index], current[-1]))
        previous = current
    return previous[-1]


def score_summary(candidate_text: str, reference_text: str) -> dict:
    """Return ROUGE F1 scores on a 0-1 scale."""
    candidate = _tokens(candidate_text)
    reference = _tokens(reference_text)
    lcs = _lcs_length(candidate, reference)
    return {
        "rouge_1": _rouge_n(candidate, reference, 1),
        "rouge_2": _rouge_n(candidate, reference, 2),
        "rouge_l": _f1(lcs, len(candidate), len(reference)),
    }
