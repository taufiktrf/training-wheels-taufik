from pathlib import Path
from statistics import fmean
import pysqlite3, sys
from datasets import load_dataset
from transformers import pipeline
from therapml.phase_5.embeddings import embedding_model, recall_at_k
from therapml.phase_5.query_transformation import decomposed_retrieve, hyde_retrieve
from therapml.phase_5.vector_store import VectorStore

sys.modules["sqlite3"] = pysqlite3

LLM_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
HOTPOTQA_REVISION = "1908d6afbbead072334abe2965f91bd2709910ab"
REPORT_PATH = Path(__file__).with_name("artifacts") / "query_transformation.txt"


def load_llm():
    text_generator = pipeline(
        "text-generation", model=LLM_MODEL, device="cpu", dtype="auto"
    )

    def generate(prompt):
        messages = [{"role": "user", "content": prompt}]
        result = text_generator(
            messages, max_new_tokens=128, do_sample=False, return_full_text=False
        )
        return result[0]["generated_text"]

    return generate


rows = load_dataset(
    "hotpotqa/hotpot_qa",
    "distractor",
    split="validation",
    streaming=True,
    revision=HOTPOTQA_REVISION,
)
documents, queries, relevant = {}, [], []
for row in rows.take(12):
    context = row["context"]
    for title, sentences in zip(context["title"], context["sentences"], strict=True):
        documents[title] = " ".join(sentences)
    queries.append(row["question"])
    relevant.append(set(row["supporting_facts"]["title"]))

llm = load_llm()
embed = embedding_model(EMBEDDING_MODEL)
vectors = embed(list(documents.values()))
store = VectorStore(vectors.shape[1])
store.upsert(list(documents), vectors)


def search_ids(vector, k):
    return [doc_id for doc_id, _ in store.search(vector, k)]


def retrieve(query):
    return search_ids(embed([query])[0], 5)


rankings = {
    "Original query": [retrieve(query) for query in queries],
    "HyDE": [hyde_retrieve(query, llm, embed, search_ids, k=5) for query in queries],
    "Decomposition": [
        decomposed_retrieve(query, llm, retrieve, k=5) for query in queries
    ],
}

lines = [
    "Task 6 — Query transformation",
    f"First {len(queries)} questions from HotpotQA distractor validation at revision {HOTPOTQA_REVISION}.",
    f"Indexed {len(documents)} passages by title. HotpotQA supporting-fact titles are the evidence labels.",
    f"All methods use {EMBEDDING_MODEL} and the same ChromaDB index.",
    f"HyDE uses one passage from {LLM_MODEL}.",
    "Decomposition uses the same LLM and fuses the top five per sub-query with RRF (k=60).",
    "All@2 is the percentage of questions with all labeled evidence in the first two hits.",
    "",
    f"{'Method':<18} {'Recall@2':>9} {'Recall@5':>9} {'All@2':>9}",
]
for method, results in rankings.items():
    all_at_2 = fmean(
        evidence.issubset(ids[:2])
        for ids, evidence in zip(results, relevant, strict=True)
    )
    recall_2 = recall_at_k(results, relevant, 2)
    recall_5 = recall_at_k(results, relevant, 5)
    lines.append(f"{method:<18} {recall_2:>9.2%} {recall_5:>9.2%} {all_at_2:>9.2%}")

report = "\n".join(lines) + "\n"
REPORT_PATH.write_text(report, encoding="utf-8")
print(report, end="")
