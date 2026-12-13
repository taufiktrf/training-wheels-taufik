def faithfulness(answer, contexts, extract_claims, is_supported):
    claims = extract_claims(answer)
    if not claims:
        return float("nan")
    context = "\n\n".join(contexts)
    supported = sum(1 for claim in claims if is_supported(claim, context))
    return supported / len(claims)


def _chunk_order(chunks, scores, strategy):
    indices = range(len(chunks))
    if strategy == "naive":
        return indices
    if strategy not in ("relevance_first", "relevance_last"):
        raise ValueError(f"Unknown context strategy {strategy!r}")
    return sorted(
        indices, key=lambda i: scores[i], reverse=strategy == "relevance_first"
    )


def build_context(chunks, scores, strategy, separator="\n\n"):
    return separator.join(chunks[i] for i in _chunk_order(chunks, scores, strategy))


def context_budget(chunks, scores, budget, encode, decode):
    selected = []
    for i in _chunk_order(chunks, scores, "relevance_first"):
        if budget <= 0:
            break
        chunk = chunks[i]
        tokens = encode(chunk)
        if len(tokens) > budget:
            return selected + [decode(tokens[:budget])]
        selected.append(chunk)
        budget -= len(tokens)
    return selected


def fit_prompt(
    chunks,
    scores,
    context_window,
    max_new_tokens,
    render_prompt,
    encode,
    decode,
    *,
    strategy="naive",
    separator="\n\n",
):
    """Fit a rendered prompt plus its reserved output tokens into the model window."""
    input_limit = context_window - max_new_tokens
    order = _chunk_order(chunks, scores, strategy)

    def render_if_fits(selected):
        context = separator.join(selected[i] for i in order if i in selected)
        prompt = render_prompt(context)
        return prompt if len(encode(prompt)) <= input_limit else None

    selected = {}
    best_prompt = render_if_fits(selected)

    full_prompt = render_if_fits(dict(enumerate(chunks)))
    if full_prompt is not None:
        return full_prompt

    for i in _chunk_order(chunks, scores, "relevance_first"):
        selected[i] = chunks[i]
        candidate = render_if_fits(selected)
        if candidate is not None:
            best_prompt = candidate
            continue

        tokens = encode(chunks[i])
        best_size, too_long = 0, len(tokens)
        while best_size + 1 < too_long:
            size = (best_size + too_long) // 2
            selected[i] = decode(tokens[:size])
            candidate = render_if_fits(selected)
            if candidate is None:
                too_long = size
            else:
                best_prompt, best_size = candidate, size
        return best_prompt

    return best_prompt
