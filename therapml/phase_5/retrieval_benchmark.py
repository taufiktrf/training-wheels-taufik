import argparse
from collections import defaultdict
from pathlib import Path
from statistics import fmean
from sentence_transformers import SentenceTransformer
from therapml.phase_5.chunking_benchmark import (
    MODEL_NAME,
    load_top_stories,
    recursive_texts,
)
from therapml.phase_5.hybrid_search import HybridSearch
from therapml.phase_5.rerank import cross_encoder, rerank

RESULTS_PATH = Path(__file__).resolve().parent / "artifacts" / "retrieval_benchmark.txt"


parser = argparse.ArgumentParser()
parser.add_argument("data_dir", type=Path, help="NarrativeQA Arrow shard directory")
stories, questions = load_top_stories(parser.parse_args().data_dir)
if len(stories) < 10:
    parser.error("expected at least ten stories in the NarrativeQA Arrow shards")

model = SentenceTransformer(MODEL_NAME)
score_fn = cross_encoder()
token_limit = model.max_seq_length - model.tokenizer.num_special_tokens_to_add(
    pair=False
)
chunks, owners = {}, {}
for story_id, (_, text) in stories.items():
    for index, chunk in enumerate(
        recursive_texts(text, model.tokenizer, 200, token_limit)
    ):
        chunk_id = f"{story_id}:{index}"
        chunks[chunk_id] = chunk
        owners[chunk_id] = story_id

search = HybridSearch(chunks, model.encode)
hits = defaultdict(list)
for story_id in stories:
    for question in questions[story_id]:
        rankings = {
            method: [chunk_id for chunk_id, _ in ranking[:20]]
            for method, ranking in search.rankings(
                question, num_candidates=20, rrf_k=60
            ).items()
        }
        candidates = [(chunk_id, chunks[chunk_id]) for chunk_id in rankings["hybrid"]]
        rankings["reranked"] = rerank(question, candidates, score_fn, top_n=5)
        for method, ranking in rankings.items():
            hits[method].append(
                sum(owners[chunk_id] == story_id for chunk_id in ranking[:5])
            )

lines = [f"{'Method':<12} {'Recall@5':>9} {'Precision@5':>12}"]
for method, counts in hits.items():
    recall = fmean(count > 0 for count in counts)
    precision = fmean(counts) / 5
    lines.append(f"{method:<12} {recall:>9.2%} {precision:>12.2%}")
before = fmean(hits["hybrid"]) / 5
after = fmean(hits["reranked"]) / 5
lines.append(
    f"Precision@5 after re-ranking  {before:.2%} → {after:.2%} ({100 * (after - before):+.2f} pp)"
)
report = "\n".join(lines) + "\n"
RESULTS_PATH.write_text(report, encoding="utf-8")
print(report, end="")
