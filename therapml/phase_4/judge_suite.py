import json, re, threading, time
from concurrent.futures import ThreadPoolExecutor
from urllib.request import Request, urlopen
import numpy as np


def build_judge_prompt(rubric, item):
    lo, hi = rubric["scale"]
    dims = "\n".join(f"- {name}: {desc}" for name, desc in rubric["dimensions"].items())
    # reasoning comes before the score
    fmt = ", ".join(
        f'"{name}": {{"reasoning": "<one sentence>", "score": <int>}}'
        for name in rubric["dimensions"]
    )
    return (
        f"You are a strict evaluator. Grade the response below on each dimension "
        f"with an integer from {lo} (worst) to {hi} (best).\n\n"
        f"Dimensions:\n{dims}\n\n"
        f"Instruction:\n{item['instruction']}\n\n"
        f"Source:\n{item['source']}\n\n"
        f"Response:\n{item['response']}\n\n"
        f"Reply with only a JSON object of the form {{{fmt}}}."
    )


def _score(value, lo, hi):
    if isinstance(value, dict):
        value = value.get("score")
    if isinstance(value, str) and value.strip().lstrip("-").isdigit():
        value = int(value)
    if not isinstance(value, int) or not lo <= value <= hi:
        raise ValueError(
            f"Invalid score {value!r}, expected an integer in [{lo}, {hi}]"
        )
    return value


def parse_judge_output(text, rubric):
    lo, hi = rubric["scale"]
    decoder = json.JSONDecoder()
    for m in re.finditer(r"\{", text):
        try:
            obj, _ = decoder.raw_decode(
                text[m.start() :]
            )  # parse one JSON object starting at this brace
        except ValueError:
            continue  # this brace does not start valid JSON, try the next one
        obj = {k.lower(): v for k, v in obj.items()}
        if all(d.lower() in obj for d in rubric["dimensions"]):
            return {d: _score(obj[d.lower()], lo, hi) for d in rubric["dimensions"]}
    raise ValueError("No JSON object with every rubric dimension found")


def judge_batch(judge, rubric, items, *, max_workers=4, max_retries=2):
    def grade(item):
        prompt = build_judge_prompt(rubric, item)
        for _ in range(1 + max_retries):
            try:
                return parse_judge_output(judge(prompt), rubric)
            except ValueError:
                pass  # unparsable reply, ask again with the same prompt
        return None

    with ThreadPoolExecutor(max_workers) as pool:
        return list(pool.map(grade, items))  # map keeps the order of items


def judge_summary(results, rubric):
    valid = [r for r in results if r is not None]
    summary = {}
    for d in rubric["dimensions"]:
        scores = np.array([r[d] for r in valid], dtype=float)
        std = scores.std(ddof=1) if len(scores) > 1 else 0.0
        summary[d] = {"mean": float(scores.mean()), "std": float(std), "n": len(scores)}
    return summary


class CostTracker:
    def __init__(self, judge, count_tokens, input_price, output_price):
        self.judge, self.count_tokens = judge, count_tokens
        self.input_price, self.output_price = input_price, output_price
        self.num_calls = self.input_tokens = self.output_tokens = 0
        self.total_latency = 0.0
        self.lock = threading.Lock()  # batch calls arrive from several threads

    def __call__(self, prompt):
        start = time.perf_counter()
        reply = self.judge(prompt)
        latency = time.perf_counter() - start
        n_in, n_out = self.count_tokens(prompt), self.count_tokens(reply)
        with self.lock:  # only the shared counters need protection
            self.num_calls += 1
            self.input_tokens += n_in
            self.output_tokens += n_out
            self.total_latency += latency
        return reply

    def report(self):
        n = max(self.num_calls, 1)  # avoids dividing by zero before the first call
        cost = (
            self.input_tokens / 1e6 * self.input_price
            + self.output_tokens / 1e6 * self.output_price
        )
        return {
            "num_calls": self.num_calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_cost": cost,
            "cost_per_call": cost / n,
            "total_latency": self.total_latency,
            "mean_latency": self.total_latency / n,
        }


# real Teacher Model behind an OpenAI-compatible endpoint
def teacher_judge(base_url, model, api_key):
    def judge(prompt):
        body = {
            "model": model,
            "temperature": 0,
            "messages": [{"role": "user", "content": prompt}],
        }
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        req = Request(
            f"{base_url}/v1/chat/completions", json.dumps(body).encode(), headers
        )
        with urlopen(req) as r:
            return json.load(r)["choices"][0]["message"]["content"]

    return judge
