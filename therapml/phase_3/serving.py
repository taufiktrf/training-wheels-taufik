import json
import time
import torch
from urllib.request import urlopen, Request
from concurrent.futures import ThreadPoolExecutor
from therapml.phase_3.decoding import _make_caches, _forward_cached, sample_next_token


def stream_decode(
    model,
    prompt_ids,
    max_new_tokens,
    temperature=1.0,
    top_k=None,
    top_p=None,
    context_length=64,
    use_kv_cache=False,
):
    t = next(iter(model.state_dict().values()), None)
    device = (
        t.device if t is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    tokens = list(prompt_ids)
    caches = _make_caches(model) if use_kv_cache else None

    with torch.no_grad():
        for step in range(max_new_tokens):
            ctx = [tokens[-1]] if use_kv_cache and step else tokens[-context_length:]
            inp = torch.tensor([ctx], dtype=torch.long, device=device)
            logits = _forward_cached(model, inp, caches) if use_kv_cache else model(inp)
            next_tok = sample_next_token(
                logits[0, -1], temperature, top_k, top_p
            ).item()
            tokens.append(next_tok)
            yield next_tok


def load_test(send_request, prompts, concurrency):
    # results indexed by prompt order
    results = [None] * len(prompts)

    def _run_one(idx, prompt):
        stream = send_request(prompt)
        t_start = time.perf_counter()
        t_first = None
        count = 0
        for _ in stream:
            if t_first is None:
                t_first = time.perf_counter()
            count += 1
        t_end = time.perf_counter()

        latency = t_end - t_start
        ttft = (t_first - t_start) if t_first is not None else latency
        results[idx] = {
            "ttft": ttft,
            "latency": latency,
            "num_tokens": count,
            "tokens_per_sec": count / latency,
            "_start": t_start,
            "_end": t_end,
        }

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = []
        for i, prompt in enumerate(prompts):
            futures.append(pool.submit(_run_one, i, prompt))
        for f in futures:
            f.result()

    # compute wall-clock time
    earliest = min(r["_start"] for r in results)
    latest = max(r["_end"] for r in results)
    total_time = latest - earliest
    total_tokens = sum(r["num_tokens"] for r in results)

    # clean up internal fields
    for r in results:
        del r["_start"], r["_end"]

    return {
        "requests": results,
        "total_time": total_time,
        "throughput": total_tokens / total_time,
    }


def server_client(base_url, model, max_tokens):
    url = f"{base_url.rstrip('/')}/v1/completions"

    def send_request(prompt):
        body = json.dumps(
            {
                "model": model,
                "prompt": prompt,
                "max_tokens": max_tokens,
                "temperature": 0,
                "stream": True,
            }
        ).encode()
        req = Request(url, data=body, headers={"Content-Type": "application/json"})

        # parse SSE stream line by line and yield
        with urlopen(req) as resp:
            for raw in resp:
                line = raw.decode().strip()
                if not line.startswith("data: "):
                    continue
                data = line[6:]
                if data == "[DONE]":
                    break
                text = json.loads(data)["choices"][0].get("text", "")
                if text:
                    yield text

    return send_request
