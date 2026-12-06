import time
import numpy as np


def cosine_scores(queries, docs):
    q = np.asarray(queries, dtype=np.float64)
    d = np.asarray(docs, dtype=np.float64)
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    d = d / np.linalg.norm(d, axis=1, keepdims=True)
    return q @ d.T


def recall_at_k(retrieved, relevant, k):
    return float(
        np.mean(
            [len(set(r[:k]) & rel) / len(rel) for r, rel in zip(retrieved, relevant)]
        )
    )


def precision_at_k(retrieved, relevant, k):
    return float(
        np.mean([len(set(r[:k]) & rel) / k for r, rel in zip(retrieved, relevant)])
    )


def benchmark_embedder(embed_fn, documents, queries, relevant, ks=(5, 10)):
    t0 = time.perf_counter()
    doc_vecs = embed_fn(documents)
    ms_per_doc = (time.perf_counter() - t0) * 1000.0 / len(documents)

    sims = cosine_scores(embed_fn(queries), doc_vecs)
    ranked = [np.argsort(-row, kind="stable").tolist() for row in sims]

    out = {"dimension": int(doc_vecs.shape[1]), "latency_ms_per_doc": ms_per_doc}
    for k in ks:
        out[f"recall@{k}"] = recall_at_k(ranked, relevant, k)
    return out


def embedding_model(name):
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(name)
    return lambda texts: model.encode(list(texts), convert_to_numpy=True)
