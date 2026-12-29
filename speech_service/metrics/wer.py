from __future__ import annotations

import re
import string


_PUNCT_RE = re.compile(f"[{re.escape(string.punctuation)}]")
_SPACE_RE = re.compile(r"\s+")


def normalize_wer_text(text: str) -> str:
    text = text.lower()
    text = _PUNCT_RE.sub(" ", text)
    return _SPACE_RE.sub(" ", text).strip()


def _fallback_counts(reference_words: list[str], hypothesis_words: list[str]) -> dict[str, int]:
    """Levenshtein alignment fallback used only when jiwer is unavailable."""
    n, m = len(reference_words), len(hypothesis_words)
    # cell = (cost, hits, substitutions, deletions, insertions)
    dp = [[None] * (m + 1) for _ in range(n + 1)]
    dp[0][0] = (0, 0, 0, 0, 0)
    for i in range(1, n + 1):
        dp[i][0] = (i, 0, 0, i, 0)
    for j in range(1, m + 1):
        dp[0][j] = (j, 0, 0, 0, j)

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if reference_words[i - 1] == hypothesis_words[j - 1]:
                cost, h, s, d, ins = dp[i - 1][j - 1]
                candidates = [(cost, h + 1, s, d, ins)]
            else:
                cost, h, s, d, ins = dp[i - 1][j - 1]
                candidates = [(cost + 1, h, s + 1, d, ins)]

            cost, h, s, d, ins = dp[i - 1][j]
            candidates.append((cost + 1, h, s, d + 1, ins))
            cost, h, s, d, ins = dp[i][j - 1]
            candidates.append((cost + 1, h, s, d, ins + 1))

            # Stable tie-break: match/substitution, then deletion, then insertion.
            dp[i][j] = min(candidates, key=lambda x: x[0])

    _, hits, substitutions, deletions, insertions = dp[n][m]
    return {
        "hits": hits,
        "substitutions": substitutions,
        "deletions": deletions,
        "insertions": insertions,
    }


def score_wer(reference: str, hypothesis: str) -> dict[str, float | int]:
    reference = normalize_wer_text(reference)
    hypothesis = normalize_wer_text(hypothesis)

    try:
        from jiwer import process_words
    except ImportError:
        ref_words = reference.split() if reference else []
        hyp_words = hypothesis.split() if hypothesis else []
        counts = _fallback_counts(ref_words, hyp_words)
        h = counts["hits"]
        s = counts["substitutions"]
        d = counts["deletions"]
        i = counts["insertions"]
        n = h + s + d
        predicted = h + s + i
        errors = s + d + i
        wer = errors / n if n else (0.0 if predicted == 0 else float("inf"))
        mer_denom = n + i
        mer = errors / mer_denom if mer_denom else 0.0
        wip = (h / n) * (h / predicted) if n and predicted else 0.0
        return {
            "wer": wer,
            "mer": mer,
            "wil": 1.0 - wip,
            "wip": wip,
            **counts,
            "reference_words": n,
        }

    result = process_words(reference, hypothesis)
    return {
        "wer": result.wer,
        "mer": result.mer,
        "wil": result.wil,
        "wip": result.wip,
        "hits": result.hits,
        "substitutions": result.substitutions,
        "deletions": result.deletions,
        "insertions": result.insertions,
        "reference_words": result.hits + result.substitutions + result.deletions,
    }
