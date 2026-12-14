from therapml.phase_5.embeddings import cosine_scores


def context_precision(retrieved, relevant):
    hits, total = 0, 0.0
    for rank, doc_id in enumerate(retrieved, start=1):
        if doc_id in relevant:
            hits += 1
            total += hits / rank
    return total / hits if hits else 0.0


def context_recall(retrieved, relevant):
    return len(relevant.intersection(retrieved)) / len(relevant) if relevant else 0.0


def answer_relevancy(question, answer, generate_questions, embed_fn, n=3):
    questions = generate_questions(answer, n)
    if not questions:
        return 0.0
    return float(cosine_scores(embed_fn([question]), embed_fn(questions)).mean())
