import time
import torch
from awq import AutoAWQForCausalLM
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen3-8B"
MODEL_ID_AWQ = "Qwen/Qwen3-8B-AWQ"
MAX_SEQ_LEN = 2048  # context window for perplexity evaluation
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def compute_perplexity(model, encodings, max_seq_len):
    nlls = []
    total_tokens = 0

    for start in range(0, encodings.size(1) - max_seq_len, max_seq_len):
        input_ids = encodings[:, start : start + max_seq_len].to(DEVICE)
        targets = input_ids.clone()

        with torch.no_grad():
            logits = model(input_ids).logits
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = targets[:, 1:].contiguous()

        loss = torch.nn.functional.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            reduction="sum",
        )
        nlls.append(loss.item())
        total_tokens += shift_labels.numel()

    return torch.exp(torch.tensor(sum(nlls) / total_tokens)).item()


# Load wikitext-2 test split and tokenize
print(f"Loading tokenizer from {MODEL_ID}...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
dataset = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
text = "\n\n".join(dataset["text"])
encodings = tokenizer(text, return_tensors="pt")["input_ids"]
print(f"  wikitext-2 test: {encodings.size(1):,} tokens")

# fp16 model
print(f"\nLoading fp16 model: {MODEL_ID}...")
model_fp16 = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, dtype=torch.float16, device_map="auto", trust_remote_code=True
).eval()

t0 = time.perf_counter()
ppl_fp16 = compute_perplexity(model_fp16, encodings, MAX_SEQ_LEN)
time_fp16 = time.perf_counter() - t0
size_fp16 = sum(p.numel() * p.element_size() for p in model_fp16.parameters()) / 1e9
print(f"  fp16 perplexity: {ppl_fp16:.3f}  ({time_fp16:.1f}s, ~{size_fp16:.2f} GB)")
del model_fp16
torch.cuda.empty_cache()

# AWQ 4-bit model
print(f"\nLoading AWQ 4-bit model: {MODEL_ID_AWQ}...")
model_awq = AutoAWQForCausalLM.from_quantized(MODEL_ID_AWQ, fuse_layers=False).eval()

t0 = time.perf_counter()
ppl_awq = compute_perplexity(model_awq, encodings, MAX_SEQ_LEN)
time_awq = time.perf_counter() - t0
size_awq = sum(p.numel() * p.element_size() for p in model_awq.parameters()) / 1e9
print(f"  AWQ 4-bit perplexity: {ppl_awq:.3f}  ({time_awq:.1f}s, ~{size_awq:.2f} GB)")

# Summary table
print("\n" + "=" * 60)
print(f"{'Model':<25} {'Size (GB)':>10} {'Perplexity':>12} {'Δ ppl':>10}")
print("-" * 60)
print(f"{'fp16':<25} {size_fp16:>10.2f} {ppl_fp16:>12.3f} {'baseline':>10}")
print(
    f"{'AWQ 4-bit':<25} {size_awq:>10.2f} {ppl_awq:>12.3f} {100*(ppl_awq/ppl_fp16-1):>+9.2f}%"
)
print("=" * 60)
print(f"\nCompression: {size_fp16/size_awq:.1f}x smaller")
print(f"Perplexity change: {100*(ppl_awq/ppl_fp16-1):+.2f}%")
