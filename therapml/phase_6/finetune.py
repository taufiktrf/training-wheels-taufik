import argparse
import csv
import json
import math
import os
import random
from functools import partial
from pathlib import Path
import torch
import torch.nn.functional as F

DATASET = "anisafifi/bd-laws"
REVISION = "9f82bbae72ba7e7ab88c1755ffdb032de4ec64c3"
DATA_DIR = Path("data/finetune")
ARTIFACTS_DIR = Path(__file__).with_name("artifacts")
REPORT_PATH = ARTIFACTS_DIR / "quality_report.json"
NUM_EXAMPLES = 10_000
SEED = 42
MODEL_NAME = os.getenv("PHASE6_TOKENIZER", "meta-llama/Llama-3.2-1B-Instruct")
MAX_LENGTH = 2048
TARGET_MODULES = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
]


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


def finetune_memory_gb(num_params, num_trainable_params, method):
    # Estimate weights, gradients and AdamW states, excluding activations.
    if method == "full":
        return 16 * num_params / 1e9

    adapter_bytes = 16 * num_trainable_params
    if method == "lora":
        return (2 * num_params + adapter_bytes) / 1e9
    if method == "qlora":
        return (0.5 * num_params + adapter_bytes) / 1e9
    raise ValueError(f"Unknown fine-tuning method: {method}")


def lora_trainable_params(config, r, target_modules):
    hidden = config["hidden_size"]
    heads = config["num_attention_heads"]
    head_dim = config.get("head_dim", hidden // heads)
    query = heads * head_dim
    key_value = config["num_key_value_heads"] * head_dim
    mlp = config["intermediate_size"]

    # Each projection adds r * (input size + output size) parameters.
    sizes = {
        "q_proj": hidden + query,
        "k_proj": hidden + key_value,
        "v_proj": hidden + key_value,
        "o_proj": query + hidden,
        "gate_proj": hidden + mlp,
        "up_proj": hidden + mlp,
        "down_proj": mlp + hidden,
    }
    per_layer = 0
    for name in target_modules:
        if name not in sizes:
            raise ValueError(f"Unknown projection: {name}")
        per_layer += r * sizes[name]
    return config["num_hidden_layers"] * per_layer


def lora_init(d_out, d_in, r):
    A = torch.empty(r, d_in)
    torch.nn.init.kaiming_uniform_(A, a=math.sqrt(5))
    B = torch.zeros(d_out, r)
    return A, B


def lora_forward(x, weight, A, B, alpha, r):
    base = x @ weight.T
    adapter = (x @ A.T) @ B.T
    return base + (alpha / r) * adapter


def lora_merge(weight, A, B, alpha, r):
    return weight + (alpha / r) * (B @ A)


def apply_lora(model, r, lora_alpha, lora_dropout, target_modules):
    from peft import LoraConfig, get_peft_model

    config = LoraConfig(
        r=r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=target_modules,
        task_type="CAUSAL_LM",
    )
    expected = lora_trainable_params(model.config.to_dict(), r, target_modules)
    model = get_peft_model(model, config)
    model.print_trainable_parameters()
    actual, _ = model.get_nb_trainable_parameters()
    if actual != expected:
        raise ValueError(f"Expected {expected:,} trainable parameters, got {actual:,}")
    print(f"Part 1 count matches: {expected:,}")
    return model


def merge_lora_model(peft_model):
    if getattr(peft_model.get_base_model(), "is_loaded_in_4bit", False):
        raise ValueError("Reload the base model in bf16 and attach the adapter before merging")
    return peft_model.merge_and_unload()


def setup_model(model_name, rank=16):
    from peft import prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    print("Loading model:", model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, quantization_config=quantization, device_map={"": 0}
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model)
    return apply_lora(model, r=rank, lora_alpha=2 * rank, lora_dropout=0.05, target_modules=TARGET_MODULES)


def training_arguments(
    output_dir,
    per_device_train_batch_size,
    num_devices=1,
    effective_batch_size=32,
    num_train_epochs=1,
    seed=SEED,
):
    batch_size = per_device_train_batch_size * num_devices
    return {
        "output_dir": output_dir,
        "seed": seed,
        "learning_rate": 2e-4,
        "lr_scheduler_type": "cosine",
        "warmup_steps": 0.03,
        "per_device_train_batch_size": per_device_train_batch_size,
        "per_device_eval_batch_size": per_device_train_batch_size,
        "gradient_accumulation_steps": math.ceil(effective_batch_size / batch_size),
        "num_train_epochs": num_train_epochs,
        "optim": "paged_adamw_32bit",
        "bf16": True,
        "gradient_checkpointing": True,
        "logging_steps": 1,
        "eval_strategy": "steps",
        "eval_steps": 50,
        "save_strategy": "epoch",
        "save_total_limit": 1,
        "report_to": "wandb",
    }


def save_rank_comparison(path, rank, val_loss, trainable, peak_gb):
    rows = {}
    if path.exists():
        with path.open(newline="") as file:
            for row in csv.DictReader(file):
                rows[int(row["rank"])] = row

    rows[rank] = {
        "rank": rank,
        "validation_loss": val_loss,
        "trainable_params": trainable,
        "peak_gpu_gb": round(peak_gb, 3),
    }
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[rank].keys())
        writer.writeheader()
        for r in sorted(rows):
            writer.writerow(rows[r])
    print(path.read_text())


def train(args, tokenizer, data):
    import wandb
    from transformers import Trainer, TrainingArguments, set_seed

    set_seed(SEED)
    model = setup_model(args.model, args.rank)
    trainable, _ = model.get_nb_trainable_parameters()
    experiment = f"{args.model.split('/')[-1]}-bs{args.batch_size}-e{args.epochs}"
    run_name = f"{experiment}-r{args.rank}"
    output_dir = ARTIFACTS_DIR / "checkpoints" / run_name
    kwargs = training_arguments(str(output_dir), args.batch_size, num_train_epochs=args.epochs)
    trainer = Trainer(
        model=model,
        args=TrainingArguments(**kwargs, run_name=run_name),
        train_dataset=data["train"],
        eval_dataset=data["validation"],
        processing_class=tokenizer,
        data_collator=partial(collate, pad_token_id=tokenizer.pad_token_id),
    )

    with wandb.init(
        project="therapml-training-taufik",
        name=run_name,
        dir=ARTIFACTS_DIR,
        mode=os.getenv("WANDB_MODE", "offline"),
        config={
            "base_model": args.model,
            "rank": args.rank,
            "dataset": DATASET,
            "dataset_revision": REVISION,
            "max_length": MAX_LENGTH,
        },
    ):
        torch.cuda.reset_peak_memory_stats()
        trainer.train()
        peak_gb = torch.cuda.max_memory_allocated() / 1e9
        trainer.log({"peak_gpu_gb": peak_gb, "trainable_params": trainable})

    # Trainer evaluates at the final step, even between scheduled evaluations.
    losses = [row["eval_loss"] for row in trainer.state.log_history if "eval_loss" in row]
    path = ARTIFACTS_DIR / f"{experiment}-ranks.csv"
    save_rank_comparison(path, args.rank, losses[-1], trainable, peak_gb)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=MODEL_NAME, help="Hugging Face model and tokenizer ID")
    parser.add_argument("--rank", type=int, choices=[4, 16, 64], default=16)
    parser.add_argument("--batch-size", type=int, default=2, help="Examples per GPU before accumulation")
    parser.add_argument("--epochs", type=int, choices=[1, 2], default=1)
    task = parser.add_mutually_exclusive_group()
    task.add_argument("--preprocess", action="store_true", help="Use the saved JSONL splits")
    task.add_argument("--setup-model", action="store_true", help="Load QLoRA and check the parameter count")
    task.add_argument("--train", action="store_true", help="Train QLoRA on the saved JSONL splits")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    if args.setup_model:
        setup_model(args.model, args.rank)
        return
    if not args.preprocess and not args.train:
        prepare_dataset()
        return

    from transformers import AutoTokenizer

    print("Loading tokenizer:", args.model)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    data = preprocess(tokenizer)
    if args.train:
        train(args, tokenizer, data)
        return

    batch = collate([data["train"][0], data["train"][1]], tokenizer.pad_token_id)
    print("Batch shape:", batch["input_ids"].shape)


if __name__ == "__main__":
    main()
