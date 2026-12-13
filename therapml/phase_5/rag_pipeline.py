from therapml.phase_5.context_engineering import context_budget
from therapml.phase_5.hybrid_search import HybridSearch
from therapml.phase_5.query_transformation import decomposed_retrieve
from therapml.phase_5.rerank import rerank


class RAGPipeline:
    def __init__(
        self,
        documents,
        embed_fn,
        llm,
        *,
        encode,
        decode,
        context_budget,
        min_relevance,
        score_fn=None,
        num_candidates=20,
        top_n=5,
    ):
        self.documents = documents
        self.search = HybridSearch(documents, embed_fn)
        self.llm = llm
        self.encode = encode
        self.decode = decode
        self.token_budget = context_budget
        self.min_relevance = min_relevance
        self.score_fn = score_fn
        self.num_candidates = num_candidates
        self.top_n = top_n

    def _top_documents(self, query, hybrid_ranking):
        ids = [doc_id for doc_id, _ in hybrid_ranking[: self.num_candidates]]
        if self.score_fn is not None and ids:
            candidates = [(doc_id, self.documents[doc_id]) for doc_id in ids]
            return rerank(query, candidates, self.score_fn, self.top_n)
        return ids[: self.top_n]

    def retrieve(self, query):
        rankings = self.search.rankings(query, len(self.documents))
        return self._top_documents(query, rankings["hybrid"])

    def answer(self, query, *, decompose=False):
        rankings = self.search.rankings(query, len(self.documents))
        has_dense_match = any(
            score >= self.min_relevance for _, score in rankings["dense"]
        )
        if not rankings["bm25"] and not has_dense_match:
            return {
                "answer": "I couldn't find relevant context.",
                "doc_ids": [],
                "contexts": [],
                "abstained": True,
            }

        if decompose:
            doc_ids = decomposed_retrieve(query, self.llm, self.retrieve, self.top_n)
        else:
            doc_ids = self._top_documents(query, rankings["hybrid"])
        chunks = [self.documents[doc_id] for doc_id in doc_ids]
        scores = range(len(chunks), 0, -1)
        contexts = context_budget(
            chunks, scores, self.token_budget, self.encode, self.decode
        )
        context = "\n\n".join(contexts)
        fallback = "Insufficient evidence."
        prompt = (
            "Answer the question using only the context below. "
            f'If the context does not answer the question, reply exactly "{fallback}"\n\n'
            f"{context}\n\nQuestion\n{query}"
        )
        answer = self.llm(prompt)
        return {
            "answer": answer,
            "doc_ids": doc_ids[: len(contexts)],
            "contexts": contexts,
            "abstained": answer.strip() == fallback,
        }
 