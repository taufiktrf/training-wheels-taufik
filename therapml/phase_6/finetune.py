import argparse
import json
import math
import os
import random
from pathlib import Path
import torch
import torch.nn.functional as F

DATASET = "anisafifi/bd-laws"
REVISION = "9f82bbae72ba7e7ab88c1755ffdb032de4ec64c3"
DATA_DIR = Path("data/finetune")
REPORT_PATH = Path(__file__).with_name("artifacts") / "quality_report.json"
NUM_EXAMPLES = 10_000
SEED = 42
MODEL_NAME = os.getenv("PHASE6_TOKENIZER", "meta-llama/Llama-3.1-8B-Instruct")
MAX_LENGTH = 2048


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


def prepare_dataset():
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


def tokenize_with_loss_mask(tokenizer, example, max_length=None, system_prompt=None):
    messages = []
    if system_prompt is not None:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": example["instruction"]})

    # Mask the assistant header along with the prompt.
    prompt_ids = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_dict=False
    )
    messages.append({"role": "assistant", "content": example["response"]})
    input_ids = tokenizer.apply_chat_template(
        messages, tokenize=True, return_dict=False
    )

    n_prompt = len(prompt_ids)
    if input_ids[:n_prompt] != prompt_ids:
        raise ValueError("Chat template changed the prompt after adding the response")

    labels = [-100] * n_prompt + input_ids[n_prompt:]
    input_ids = input_ids[:max_length]
    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": labels[:max_length],
    }


def tokenize_legal_example(example, tokenizer, max_length):
    prompt, _, passage = example["instruction"].partition("\n\n")
    while True:
        feature = tokenize_with_loss_mask(tokenizer, example)
        length = len(feature["input_ids"])
        if length <= max_length:
            return feature

        # Shorten only the passage to keep the full heading.
        keep = len(passage) * max_length // length
        if keep == 0:
            raise ValueError("No room for the passage after the prompt and heading")
        passage = passage[:keep]
        example = {**example, "instruction": f"{prompt}\n\n{passage}"}


def collate(features, pad_token_id, label_pad_token_id=-100, pad_to_multiple_of=None):
    length = max(len(row["input_ids"]) for row in features)
    if pad_to_multiple_of:
        length = math.ceil(length / pad_to_multiple_of) * pad_to_multiple_of

    def pad(key, value):
        rows = [row[key] for row in features]
        padded = [row + [value] * (length - len(row)) for row in rows]
        return torch.tensor(padded, dtype=torch.long)

    return {
        "input_ids": pad("input_ids", pad_token_id),
        "attention_mask": pad("attention_mask", 0),
        "labels": pad("labels", label_pad_token_id),
    }


def masked_lm_loss(logits, labels):
    # Each position predicts the next token.
    predictions = logits[:, :-1].reshape(-1, logits.size(-1)).float()
    targets = labels[:, 1:].reshape(-1)
    return F.cross_entropy(predictions, targets, ignore_index=-100)


def preprocess(tokenizer):
    from datasets import load_dataset

    splits = ("train", "validation")
    files = {split: str(DATA_DIR / f"{split}.jsonl") for split in splits}
    data = load_dataset("json", data_files=files)
    tokenized = data.map(
        tokenize_legal_example,
        fn_kwargs={"tokenizer": tokenizer, "max_length": MAX_LENGTH},
        remove_columns=data["train"].column_names,
    )

    labels = tokenized["train"][0]["labels"]
    response_ids = [token for token in labels if token != -100]
    heading = data["train"][0]["response"].strip()
    decoded = tokenizer.decode(response_ids, skip_special_tokens=True).strip()
    print("Original heading:", heading)
    print("Decoded labels:", tokenizer.decode(response_ids))
    if decoded != heading:
        raise ValueError("Decoded labels do not match the original heading")
    return tokenized


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--preprocess", action="store_true", help="Use the saved JSONL splits"
    )
    if not parser.parse_args().preprocess:
        prepare_dataset()
        return

    from transformers import AutoTokenizer

    print("Loading tokenizer:", MODEL_NAME)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    train = preprocess(tokenizer)["train"]
    batch = collate([train[0], train[1]], tokenizer.pad_token_id)
    print("Batch shape:", batch["input_ids"].shape)


if __name__ == "__main__":
    main()
