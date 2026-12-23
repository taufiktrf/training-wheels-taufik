import json
import random
from pathlib import Path

DATASET = "anisafifi/bd-laws"
REVISION = "9f82bbae72ba7e7ab88c1755ffdb032de4ec64c3"
DATA_DIR = Path("data/finetune")
REPORT_PATH = Path(__file__).with_name("artifacts") / "quality_report.json"
NUM_EXAMPLES = 10_000
SEED = 42


def load_legal_examples():
    from datasets import load_dataset

    rows = load_dataset(DATASET, split="train", revision=REVISION)
    prompt = "Write a short heading in the language of this Bangladeshi legal text."
    examples = []
    for row in rows:
        text = (row["text"] or "").strip()
        example = {
            "instruction": f"{prompt}\n\n{text}" if text else "",
            "response": row["heading"] or "",
            "source": row["url"],
        }
        examples.append(example)
    return examples


def quality_filter(examples, min_response_words=3):
    kept = []
    seen = set()
    removed = {"empty": 0, "too_short": 0, "duplicate": 0}

    for example in examples:
        instruction = " ".join(example["instruction"].lower().split())
        response = " ".join(example["response"].lower().split())
        pair = (instruction, response)

        if not instruction or not response:
            removed["empty"] += 1
        elif len(response.split()) < min_response_words:
            removed["too_short"] += 1
        elif pair in seen:
            removed["duplicate"] += 1
        else:
            seen.add(pair)
            kept.append(example)

    return kept, removed


def train_val_split(examples, val_fraction=0.1, seed=0, limit=None):
    shuffled = examples.copy()
    random.Random(seed).shuffle(shuffled)
    if limit is not None:
        shuffled = shuffled[:limit]
    n_val = round(len(shuffled) * val_fraction)
    return shuffled[n_val:], shuffled[:n_val]


def save_jsonl(path, examples):
    with path.open("w", encoding="utf-8") as file:
        for example in examples:
            file.write(json.dumps(example, ensure_ascii=False) + "\n")


def main():
    examples = load_legal_examples()
    kept, removed = quality_filter(examples)
    if len(kept) < NUM_EXAMPLES:
        raise ValueError(
            f"Need {NUM_EXAMPLES:,} usable pairs, kept {len(kept)}. Removed: {removed}"
        )

    train, val = train_val_split(kept, seed=SEED, limit=NUM_EXAMPLES)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    save_jsonl(DATA_DIR / "train.jsonl", train)
    save_jsonl(DATA_DIR / "validation.jsonl", val)

    report = {
        "dataset": DATASET,
        "revision": REVISION,
        "seed": SEED,
        "raw": len(examples),
        "removed_total": sum(removed.values()),
        "removed": removed,
        "kept": len(kept),
        "selected": len(train) + len(val),
        "train": len(train),
        "validation": len(val),
    }
    summary = json.dumps(report, indent=2)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(summary + "\n", encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
