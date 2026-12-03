import json
import math
import numpy as np


def cohens_kappa(rater_a, rater_b, weights=None):
    labels = sorted(set(rater_a) | set(rater_b))
    idx = {v: i for i, v in enumerate(labels)}
    obs = np.zeros((len(labels), len(labels)))
    for a, b in zip(rater_a, rater_b):
        obs[idx[a], idx[b]] += 1

    exp = np.outer(obs.sum(1), obs.sum(0)) / obs.sum()
    i, j = np.indices(obs.shape)
    w = {
        None: (i != j).astype(float),
        "linear": np.abs(i - j),
        "quadratic": (i - j) ** 2,
    }[weights]
    return float(1.0 - (w * obs).sum() / (w * exp).sum())


def pearson_correlation(x, y):
    mx, my = sum(x) / len(x), sum(y) / len(y)
    num = sum((a - mx) * (b - my) for a, b in zip(x, y))
    den = math.sqrt(sum((a - mx) ** 2 for a in x) * sum((b - my) ** 2 for b in y))
    return num / den


def build_pairwise_prompt(question, first, second):
    return (
        f"Compare both answers to the question.\n"
        f"Question: {question}\n"
        f"Answer A: {first}\n"
        f"Answer B: {second}\n\n"
        f'Reply with JSON: {{"winner": "A" | "B" | "tie"}}'
    )


def parse_pairwise_verdict(text):
    decoder = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(text, i)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and isinstance(obj.get("winner"), str):
            v = obj["winner"].strip().lower()
            if v in ("a", "b", "tie"):
                return "tie" if v == "tie" else v.upper()
    raise ValueError("No valid pairwise verdict found")


def position_bias_probe(judge, cases):
    verdicts, consistent, first_score = [], 0, 0.0
    for c in cases:
        v1 = parse_pairwise_verdict(
            judge(build_pairwise_prompt(c["question"], c["answer_1"], c["answer_2"]))
        )
        v2 = parse_pairwise_verdict(
            judge(build_pairwise_prompt(c["question"], c["answer_2"], c["answer_1"]))
        )
        verdicts.append((v1, v2))
        consistent += (v1 == "tie" and v2 == "tie") or {v1, v2} == {"A", "B"}
        first_score += sum(
            1.0 if v == "A" else 0.5 if v == "tie" else 0.0 for v in (v1, v2)
        )

    return {
        "consistency_rate": consistent / len(cases),
        "first_position_rate": first_score / (2 * len(cases)),
        "verdicts": verdicts,
    }


def verbosity_bias_probe(judge, cases):
    verdicts, verbose_score = [], 0.0
    for c in cases:
        v1 = parse_pairwise_verdict(
            judge(build_pairwise_prompt(c["question"], c["concise"], c["verbose"]))
        )
        v2 = parse_pairwise_verdict(
            judge(build_pairwise_prompt(c["question"], c["verbose"], c["concise"]))
        )
        verdicts.append((v1, v2))
        verbose_score += 1.0 if v1 == "B" else 0.5 if v1 == "tie" else 0.0
        verbose_score += 1.0 if v2 == "A" else 0.5 if v2 == "tie" else 0.0

    return {"verbose_win_rate": verbose_score / (2 * len(cases)), "verdicts": verdicts}
