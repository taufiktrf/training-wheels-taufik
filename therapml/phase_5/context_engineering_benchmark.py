from pathlib import Path
from random import Random
from transformers import pipeline
from therapml.phase_5.context_engineering import build_context

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
REPORT_PATH = Path(__file__).with_name("artifacts") / "context_engineering.txt"
EVIDENCE_POSITIONS = {
    "naive": "middle",
    "relevance_first": "first",
    "relevance_last": "last",
}
NUM_CASES = 100
NUM_CHUNKS = 41

generate = pipeline("text-generation", model=MODEL, device="cuda", dtype="auto")
results = {strategy: [] for strategy in EVIDENCE_POSITIONS}
rng = Random(0)
middle = NUM_CHUNKS // 2
scores = [0] * NUM_CHUNKS
scores[middle] = 1
for _ in range(NUM_CASES):
    item_ids = rng.sample(range(1000, 10000), NUM_CHUNKS)
    codes = rng.sample(range(100000, 1000000), NUM_CHUNKS * 2)
    chunks = [
        f"Inventory record for item {item_id}. The catalog code for item {item_id} is {codes[i]}. "
        f"Its shipping reference is {codes[i + NUM_CHUNKS]}. The item is ready for transfer."
        for i, item_id in enumerate(item_ids)
    ]
    question = f"What is the six-digit catalog code for item {item_ids[middle]}?"
    expected_code = str(codes[middle])

    for strategy in EVIDENCE_POSITIONS:
        context = build_context(chunks, scores, strategy)
        prompt = (
            "Use the inventory records to answer the question. "
            "Reply with only the six-digit catalog code, or UNKNOWN if the code is missing.\n\n"
            f"{context}\n\n{question}"
        )
        response = generate(
            [{"role": "user", "content": prompt}],
            max_new_tokens=16,
            do_sample=False,
            return_full_text=False,
        )
        answer = response[0]["generated_text"].strip().strip('`". ')
        if answer and answer.casefold() != "unknown":
            results[strategy].append(answer == expected_code)

lines = [
    f"{MODEL} on {NUM_CASES} synthetic questions per strategy.",
    f"Each question used the same {NUM_CHUNKS} chunks across all three orders.",
    "",
    f"{'Strategy':<18} {'Evidence position':<19} Faithfulness",
]
for strategy, position in EVIDENCE_POSITIONS.items():
    supported = sum(results[strategy])
    answered = len(results[strategy])
    result = (
        f"{supported / answered:.2%} ({supported}/{answered})" if answered else "n/a"
    )
    lines.append(f"{strategy:<18} {position:<19} {result}")

report = "\n".join(lines) + "\n"
REPORT_PATH.write_text(report, encoding="utf-8")
print(report, end="")
