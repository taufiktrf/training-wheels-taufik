import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from tests.common import load_tinyshakespeare
from tests.phase_2.common import BPE_TRAIN_CHARS
from therapml.phase_1.pt_optimizers import MyAdamW
from therapml.phase_2.bpe import BPETokenizer
from therapml.phase_2.model import MiniLlama
from therapml.phase_2.training import clip_gradients, lr_schedule
from therapml.phase_4.mmlu import mmlu_eval

SUBJECTS = ["college_computer_science", "elementary_mathematics", "jurisprudence"]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class HFLogitsWrapper(torch.nn.Module):
    def __init__(self, hf_model):
        super().__init__()
        self.hf_model = hf_model

    def forward(self, idx):
        return self.hf_model(idx).logits


# 1. Load 3 real MMLU subjects (dev for 5-shot examples, test for scoring)
dev, test = {}, {}
for s in SUBJECTS:
    ds = load_dataset("cais/mmlu", s)
    dev[s] = [dict(r) for r in ds["dev"]]
    test[s] = [dict(r) for r in ds["test"]]

# 2. Train Mini-Llama on TinyShakespeare (same config as Phase 3/4 integration)
text = load_tinyshakespeare()
bpe = BPETokenizer().train(text[:BPE_TRAIN_CHARS], vocab_size=512)
data = torch.tensor(bpe.encode(text[:300_000]), dtype=torch.long)

torch.manual_seed(0)
mini_llama = MiniLlama(
    512, 64, 128, 4, 4, 2, 344, rope_theta=10000.0, tie_weights=True
).to(DEVICE)
opt = MyAdamW(mini_llama.parameters(), lr=3e-3, betas=(0.9, 0.95), weight_decay=0.1)
gen = torch.Generator().manual_seed(0)

mini_llama.train()
for step in range(600):
    for g in opt.param_groups:
        g["lr"] = lr_schedule(step, 600, 3e-3, 3e-4)
    starts = torch.randint(0, len(data) - 65, (32,), generator=gen)
    x = torch.stack([data[i : i + 64] for i in starts]).to(DEVICE)
    y = torch.stack([data[i + 1 : i + 65] for i in starts]).to(DEVICE)
    loss = F.cross_entropy(mini_llama(x).reshape(-1, 512), y.reshape(-1))
    opt.zero_grad()
    loss.backward()
    clip_gradients(mini_llama.parameters(), max_norm=1.0)
    opt.step()

# 3. Evaluate Mini-Llama vs. GPT-2 small using the same mmlu_eval loop
print("Evaluating Mini-Llama...")
llama_res = mmlu_eval(
    mini_llama.eval(), bpe.encode, dev, test, num_shots=5, context_length=64
)

print("Evaluating GPT-2 small...")
gpt2_tok = AutoTokenizer.from_pretrained("gpt2")
gpt2_hf = AutoModelForCausalLM.from_pretrained("gpt2").to(DEVICE).eval()
gpt2_res = mmlu_eval(
    HFLogitsWrapper(gpt2_hf),
    lambda s: gpt2_tok.encode(s, add_special_tokens=False),
    dev,
    test,
    num_shots=5,
    context_length=1024,
)

# 4. Print comparison table
print("\n" + "=" * 62)
print(f"{'Subject':<28} {'Mini-Llama':>14} {'GPT-2 (124M)':>16}")
print("-" * 62)
for s in SUBJECTS:
    print(
        f"{s:<28} {llama_res['per_subject'][s]:>13.1%} {gpt2_res['per_subject'][s]:>15.1%}"
    )
print("-" * 62)
print(
    f"{'Overall (micro avg)':<28} {llama_res['overall']:>13.1%} {gpt2_res['overall']:>15.1%}"
)
print("=" * 62)
