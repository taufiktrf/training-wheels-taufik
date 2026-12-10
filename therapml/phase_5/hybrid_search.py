import math
import re
from collections import Counter, defaultdict
import numpy as np
from therapml.phase_5.vector_store import VectorStore


def tokenize(text):
    return re.findall(r"\w+", text.casefold())


class BM25Index:
    def __init__(self, corpus, k1=1.5, b=0.75):
        self.k1 = k1
        self.num_docs = len(corpus)
        lengths = np.array([len(doc) for doc in corpus], dtype=float)
        avg_length = lengths.mean() if self.num_docs else 0.0
        self.length_norm = k1 * (1 - b + b * lengths / (avg_length or 1))

        self.postings = defaultdict(list)
        for doc_index, doc in enumerate(corpus):
            for term, frequency in Counter(doc).items():
                self.postings[term].append((doc_index, frequency))

    def get_scores(self, query_tokens):
        scores = np.zeros(self.num_docs)
        for term in query_tokens:
            postings = self.postings.get(term, ())
            doc_frequency = len(postings)
            idf = math.log1p(
                (self.num_docs - doc_frequency + 0.5) / (doc_frequency + 0.5)
            )
            for doc_index, frequency in postings:
                norm = self.length_norm[doc_index]
                tf_weight = frequency * (self.k1 + 1) / (frequency + norm)
                scores[doc_index] += idf * tf_weight
        return scores


def reciprocal_rank_fusion(rankings, k=60):
    if k < 0:
        raise ValueError("k must be non-negative")

    scores = defaultdict(float)
    for ranking in rankings:
        for rank, doc_id in enumerate(dict.fromkeys(ranking), start=1):
            scores[doc_id] += 1 / (k + rank)
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)


class HybridSearch:
    def __init__(self, documents, embed_fn):
        self.ids = list(documents)
        self.embed_fn = embed_fn
        texts = list(documents.values())
        self.bm25 = BM25Index([tokenize(text) for text in texts])
        self.vector_store = None
        if texts:
            vectors = np.asarray(embed_fn(texts))
            self.vector_store = VectorStore(vectors.shape[1])
            self.vector_store.upsert(self.ids, vectors)

    def bm25_search(self, query, limit):
        if limit <= 0:
            return []
        scores = self.bm25.get_scores(tokenize(query))
        order = np.argsort(-scores, kind="stable")[:limit]
        return [(self.ids[i], float(scores[i])) for i in order if scores[i] > 0]

    def dense_search(self, query, limit):
        if self.vector_store is None or limit <= 0:
            return []
        return self.vector_store.search(self.embed_fn([query])[0], limit)

    def rankings(self, query, num_candidates=20, rrf_k=60):
        bm25 = self.bm25_search(query, num_candidates)
        dense = self.dense_search(query, num_candidates)
        ranked_ids = [[doc_id for doc_id, _ in ranking] for ranking in (bm25, dense)]
        hybrid = reciprocal_rank_fusion(ranked_ids, rrf_k)
        return {"bm25": bm25, "dense": dense, "hybrid": hybrid}

    def search(self, query, k=5, *, num_candidates=20, rrf_k=60):
        if k <= 0:
            return []
        return self.rankings(query, max(k, num_candidates), rrf_k)["hybrid"][:k]
