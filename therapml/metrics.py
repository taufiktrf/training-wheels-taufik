import re
from collections import Counter


def _tokenize(text):
    # Matches rouge_score default tokenization (lowercase alphanumeric tokens)
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).split()


def lcs_length(a, b):
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    return prev[-1]


def rouge_l(reference, candidate):
    ref, cand = _tokenize(reference), _tokenize(candidate)
    lcs = lcs_length(ref, cand) if ref and cand else 0
    if lcs == 0:
        return {"precision": 0.0, "recall": 0.0, "fmeasure": 0.0}

    p = lcs / len(cand)
    r = lcs / len(ref)
    return {"precision": p, "recall": r, "fmeasure": 2 * p * r / (p + r)}
