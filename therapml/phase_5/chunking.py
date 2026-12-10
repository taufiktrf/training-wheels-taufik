import numpy as np
from therapml.phase_5.embeddings import cosine_scores

DEFAULT_SEPARATORS = ("\n\n", "\n", ". ", " ", "")


def fixed_size_chunks(tokens, chunk_size, overlap):
    chunks = []
    for start in range(0, len(tokens), chunk_size - overlap):
        end = start + chunk_size
        chunks.append(tokens[start:end])
        if end >= len(tokens):
            break
    return chunks


def recursive_split(text, chunk_size, separators=DEFAULT_SEPARATORS):
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    for index, separator in enumerate(separators):
        if not separator or separator in text:
            break
    else:
        separator = ""

    if not separator:
        return [
            text[start : start + chunk_size]
            for start in range(0, len(text), chunk_size)
        ]

    parts = text.split(separator)
    pieces = [part + separator for part in parts[:-1]] + parts[-1:]
    chunks = []
    current = ""
    for piece in pieces:
        if len(current) + len(piece) > chunk_size:
            if current:
                chunks.append(current)
            current = ""
        if len(piece) > chunk_size:
            chunks.extend(recursive_split(piece, chunk_size, separators[index + 1 :]))
        else:
            current += piece
    if current:
        chunks.append(current)
    return chunks


def rank_parent_ids(owners, scores, k):
    """Rank parents by their best child's score, with ties in chunk order."""
    order = np.argsort(-scores.round(12), kind="stable")
    return list(dict.fromkeys(owners[i] for i in order))[:k]


def parent_document_retrieval(query, parents, embed_fn, split_fn, k):
    """Return IDs that can be used to look up the full parent text."""
    children = [
        (parent_id, chunk)
        for parent_id, text in parents.items()
        for chunk in split_fn(text)
    ]
    if k <= 0 or not children:
        return []

    owners, chunks = zip(*children)
    scores = cosine_scores(embed_fn([query]), embed_fn(list(chunks)))[0]
    return rank_parent_ids(owners, scores, k)
