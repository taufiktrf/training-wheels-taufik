import torch
import matplotlib.pyplot as plt

from therapml.phase_2.attention import causal_self_attention
from therapml.phase_2 import ARTIFACTS_DIR

torch.manual_seed(42)

seq, d_in, d_k, d_v = 12, 32, 16, 24

x = torch.randn(1, seq, d_in)
wq = torch.randn(d_k, d_in) / d_in**0.5
wk = torch.randn(d_k, d_in) / d_in**0.5
wv = torch.randn(d_v, d_in) / d_in**0.5

# Call causal_self_attention
attn_weights = causal_self_attention(wq, wk, wv, x, return_attn_weights=True)
attn_matrix = attn_weights[0].detach()

fig, ax = plt.subplots(figsize=(6, 5))
im = ax.imshow(attn_matrix, cmap="Blues", vmin=0, vmax=1)
fig.colorbar(im, ax=ax, label="Attention Weight")
ax.set_title("Causal Self-Attention Weights\n(lower triangle only — no future leakage)")
ax.set_xlabel("Key Position")
ax.set_ylabel("Query Position")
fig.tight_layout()
plot_path = ARTIFACTS_DIR / "causal_attention_heatmap.png"
fig.savefig(plot_path, dpi=150)
plt.close(fig)
print(f"Saved → {plot_path}")
