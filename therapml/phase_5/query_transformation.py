import re
import numpy as np
from therapml.phase_5.hybrid_search import reciprocal_rank_fusion


def hyde_retrieve(query, llm, embed_fn, search_fn, k, num_hypotheses=1):
    if num_hypotheses < 1:
        raise ValueError("num_hypotheses must be at least one")
    if k <= 0:
        return []

    prompt = (
        "Write a short reference passage that could answer the question. "
        "Include the names and facts that would help find relevant documents.\n\n"
        f"{query}"
    )
    passages = [llm(prompt).strip() for _ in range(num_hypotheses)]
    texts = [passage for passage in passages if passage] or [query]
    query_vector = np.asarray(embed_fn(texts)).mean(axis=0)
    return search_fn(query_vector, k)


def decompose_query(query, llm):
    prompt = (
        "Break this question into short search questions, each covering one fact needed for the answer. "
        "Use explicit names where possible so each question can be searched on its own. "
        "Output one question per line, with no headings or answers.\n\n"
        f"{query}"
    )
    lines = [
        re.sub(r"^\s*(?:\d+[.)]|[-*•])\s*", "", line).strip()
        for line in llm(prompt).splitlines()
    ]
    sub_queries = list(dict.fromkeys(line for line in lines if line))
    return sub_queries or [query]


def decomposed_retrieve(query, llm, retrieve_fn, k, rrf_k=60):
    if k <= 0:
        return []

    rankings = [retrieve_fn(sub_query) for sub_query in decompose_query(query, llm)]
    return [doc_id for doc_id, _ in reciprocal_rank_fusion(rankings, rrf_k)[:k]]
