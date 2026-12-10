import argparse
from collections import defaultdict
from pathlib import Path

from therapml.phase_5.chunking import (
    fixed_size_chunks,
    rank_parent_ids,
    recursive_split,
)
from therapml.phase_5.embeddings import cosine_scores, recall_at_k

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
RESULTS_PATH = Path(__file__).resolve().parent / "artifacts" / "chunking.txt"


def narrativeqa_batches(shards):
    from pyarrow import memory_map, ipc

    for shard in shards:
        with memory_map(str(shard)) as source, ipc.open_stream(source) as reader:
            yield from reader


def load_top_stories(data_dir):
    shards = sorted(data_dir.glob("narrativeqa-*.arrow"))
    questions = defaultdict(list)
    for batch in narrativeqa_batches(shards):
        ids = batch.column("document").field("id").to_pylist()
        texts = batch.column("question").field("text").to_pylist()
        for doc_id, question in zip(ids, texts):
            questions[doc_id].append(question)

    top_ids = sorted(questions, key=lambda doc_id: (-len(questions[doc_id]), doc_id))[
        :10
    ]
    # Read each selected story once even though it appears in several question rows.
    documents = {}
    for batch in narrativeqa_batches(shards):
        records = batch.column("document")
        for index, doc_id in enumerate(records.field("id").to_pylist()):
            if doc_id in top_ids and doc_id not in documents:
                text = records.field("text")[index].as_py()
                title = records.field("summary").field("title")[index].as_py()
                documents[doc_id] = (title, text)

    return {doc_id: documents[doc_id] for doc_id in top_ids}, questions


def fixed_token_texts(text, tokenizer, chunk_size, overlap):
    encoded = tokenizer(
        text,
        add_special_tokens=False,
        return_offsets_mapping=True,
        truncation=False,
        verbose=False,
    )
    windows = fixed_size_chunks(encoded["offset_mapping"], chunk_size, overlap)
    return [text[window[0][0] : window[-1][1]] for window in windows]


def recursive_texts(text, tokenizer, char_limit, token_limit):
    chunks = recursive_split(text, char_limit)
    lengths = tokenizer(
        chunks,
        add_special_tokens=False,
        return_length=True,
        truncation=False,
        verbose=False,
    )["length"]
    # Preserve the text and split overlong chunks again at finer boundaries.
    fitted = []
    for chunk, length in zip(chunks, lengths):
        if length <= token_limit:
            fitted.append(chunk)
        else:
            fitted.extend(
                recursive_texts(chunk, tokenizer, len(chunk) // 2, token_limit)
            )
    return fitted


def measure_strategy(chunks_by_doc, model, query_vectors, relevant, parent_retrieval):
    chunks = [chunk for doc_chunks in chunks_by_doc.values() for chunk in doc_chunks]
    owners = [
        doc_id for doc_id, doc_chunks in chunks_by_doc.items() for _ in doc_chunks
    ]
    scores = cosine_scores(query_vectors, model.encode(chunks))

    retrieved = []
    for row in scores:
        if parent_retrieval:
            retrieved.append(rank_parent_ids(owners, row, 5))
        else:
            top_chunks = (-row.round(12)).argsort(kind="stable")[:5]
            retrieved.append([owners[i] for i in top_chunks])

    recall = recall_at_k(retrieved, relevant, 5)
    avg_chars = sum(map(len, chunks)) / len(chunks)
    chunks_per_doc = len(chunks) / len(chunks_by_doc)
    return recall, avg_chars, chunks_per_doc


def main():
    parser = argparse.ArgumentParser(
        description="Compare chunking strategies on NarrativeQA"
    )
    parser.add_argument(
        "data_dir", type=Path, help="directory containing the NarrativeQA Arrow shards"
    )
    documents, questions = load_top_stories(parser.parse_args().data_dir)
    queries = [question for doc_id in documents for question in questions[doc_id]]
    relevant = [{doc_id} for doc_id in documents for _ in questions[doc_id]]

    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(MODEL_NAME)
    tokenizer = model.tokenizer
    query_vectors = model.encode(queries)
    token_budget = model.max_seq_length - tokenizer.num_special_tokens_to_add(
        pair=False
    )
    strategies = [
        (
            "Fixed (250 tokens, 50 overlap)",
            lambda text: fixed_token_texts(text, tokenizer, 250, 50),
            False,
        ),
        (
            "Recursive (1,000 chars max)",
            lambda text: recursive_texts(text, tokenizer, 1_000, token_budget),
            False,
        ),
        (
            "Parent document (200-char children)",
            lambda text: recursive_texts(text, tokenizer, 200, token_budget),
            True,
        ),
    ]

    lines = [f"{'Strategy':<38} {'Recall@5':>8} {'Avg chars':>10} {'Chunks/doc':>11}"]
    counts_by_strategy = []
    for name, split, parent_retrieval in strategies:
        chunks_by_doc = {doc_id: split(text) for doc_id, (_, text) in documents.items()}
        recall, size, count = measure_strategy(
            chunks_by_doc, model, query_vectors, relevant, parent_retrieval
        )
        lines.append(f"{name:<38} {recall:>8.3f} {size:>10.1f} {count:>11.1f}")
        counts_by_strategy.append(
            {doc_id: len(chunks) for doc_id, chunks in chunks_by_doc.items()}
        )

    lines.extend(
        [
            "",
            f"{'Story':<36} {'Questions':>9} {'Fixed':>7} {'Recursive':>9} {'Children':>8}",
        ]
    )
    for doc_id, (title, _) in documents.items():
        fixed, recursive, children = (counts[doc_id] for counts in counts_by_strategy)
        lines.append(
            f"{title:<36} {len(questions[doc_id]):>9} {fixed:>7} {recursive:>9} {children:>8}"
        )
    RESULTS_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved {RESULTS_PATH}")


if __name__ == "__main__":
    main()
