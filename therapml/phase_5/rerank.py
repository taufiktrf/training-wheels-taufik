def cross_encoder(name="cross-encoder/ms-marco-MiniLM-L-6-v2"):
    from sentence_transformers import CrossEncoder

    model = CrossEncoder(name)
    return lambda pairs: model.predict(pairs).tolist()


def rerank(query, candidates, score_fn, top_n=5):
    ids, texts = zip(*candidates)
    scores = score_fn([(query, text) for text in texts])
    ranked = sorted(
        zip(ids, scores, strict=True), key=lambda item: item[1], reverse=True
    )
    return [doc_id for doc_id, _ in ranked[:top_n]]


def retrieve_and_rerank(query, search, documents, score_fn):
    candidates = [
        (doc_id, documents[doc_id]) for doc_id, _ in search.search(query, k=20)
    ]
    return rerank(query, candidates, score_fn)
