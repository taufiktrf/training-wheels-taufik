# Phase 2 — Tokenization & Transformer Architecture

Run these commands from the repository root with the virtual environment active. Training uses the bundled TinyShakespeare text.

```bash
# Week 3 · Tokenization and attention
python -m therapml.phase_2.vocab_size_experiment  # BPE compression by vocabulary size
python -m therapml.phase_2.causal_attention_heatmap  # Which earlier tokens each token attends to
python -m therapml.phase_2.gqa_memory_comparison  # Cache memory by number of key/value heads
python -m therapml.phase_2.kv_cache_benchmark  # Generation speed with and without caching

# Week 4 · Mini-Llama
python -m therapml.phase_2.train  # Train for 600 steps (adjust with --steps)
python -m therapml.phase_2.mixed_precision_benchmark  # Training speed by numeric precision
python -m therapml.phase_2.evaluation_and_monitoring  # Track gradients and sample text over 2,000 steps
python -m therapml.phase_2.ablation_study  # Compare grouped-query and multi-head attention

pytest tests/phase_2
```

Plots and Mini-Llama completions go in [`artifacts/`](artifacts/). Offline training logs go in `artifacts/wandb/`. The same artifacts folder contains notes on BPE vocabulary size and edge cases, the attention scaling derivation, and the ablation analysis.

## Task and test reference

### Part 1: Tokenization & Attention Mechanisms (Week 3)

All attention adapters take plain weight tensors (no biases) and must support autograd and arbitrary leading batch dimensions.

| Test File | Task | What You Implement | Key Acceptance Criteria |
|---|---|---|---|
| [`test_bpe.py`](../../tests/phase_2/part_1/test_bpe.py) | BPE from Scratch | `run_train_bpe`, `run_bpe_encode`, `run_bpe_decode`, `get_bpe_vocab` | Exact vocab size; ids 0–255 = raw bytes; merges follow pair frequency; `decode(encode(s)) == s` for every test string; ≥1.8 bytes/token on held-out text (V=1000); training ≤30 s, encoding ≥10 KB/s |
| [`test_vocab_size.py`](../../tests/phase_2/part_1/test_vocab_size.py) | Vocabulary Size Experiment | *(reuses the BPE adapters)* | Compression ratio ↑ and tokens/sentence ↓ as V ∈ {256, 512, 1000, 2000} grows; rare words still round-trip |
| [`test_special_tokens.py`](../../tests/phase_2/part_1/test_special_tokens.py) | Special Tokens & Edge Cases | `special_tokens=["<PAD>","<BOS>","<EOS>","<UNK>"]` | Each special token is one atomic id after the merges and is never learned as a merge; Unicode/emoji/whitespace round-trip losslessly; `<UNK>` never emitted; invalid UTF-8 decodes to U+FFFD |
| [`test_scaled_dot_product_attention.py`](../../tests/phase_2/part_1/test_scaled_dot_product_attention.py) | Scaled Dot-Product Attention | `run_scaled_dot_product_attention(Q, K, V, mask)` | Matches `F.scaled_dot_product_attention` + snapshots (values & gradients); stable for large scores; ≤20× latency |
| [`test_causal_attention.py`](../../tests/phase_2/part_1/test_causal_attention.py) | Causal Self-Attention | `run_causal_self_attention` | Matches PyTorch; no information flows from future tokens; ≤20× latency |
| [`test_multihead_attention.py`](../../tests/phase_2/part_1/test_multihead_attention.py) | Multi-Head Attention | `run_multihead_self_attention` | Matches `torch.nn.MultiheadAttention` + snapshot; heads split in order and independent; ≤20× latency |
| [`test_gqa.py`](../../tests/phase_2/part_1/test_gqa.py) | Grouped Query Attention | `run_grouped_query_attention` | Matches `F.scaled_dot_product_attention(enable_gqa=True)`; equals MHA when `num_kv_heads == num_heads`; with RoPE equals MHA with repeated K/V weights; ≤20× latency |
| [`test_rope.py`](../../tests/phase_2/part_1/test_rope.py) | RoPE | `run_rope`, `run_multihead_self_attention_with_rope` | Snapshots; θᵢ = θ^(−2i/d) with (2i, 2i+1) pairs; norm-preserving; q·k score depends only on relative position |
| [`test_kv_cache.py`](../../tests/phase_2/part_1/test_kv_cache.py) | KV-Cache | `get_kv_cached_attention`, `run_kv_cached_attention`, `get_kv_cache` | Prefill / token-by-token output = uncached output; K cached post-RoPE, V raw; GQA cache is `num_heads/num_kv_heads`× smaller; ≥3× faster decoding at seq_len 512 |

**Conventions the Part 1 tests rely on** (also documented in [`tests/adapters.py`](../../tests/adapters.py)):

- **BPE:** byte-level. Token id `i < 256` is `bytes([i])`. Merges take ids 256, 257, … in the order they are learned, and special tokens come last. `vocab_size` counts all of them. Pre-tokenization and tie-breaking are up to you. Encoding must be lossless, so do not normalize whitespace.
- **Masks:** boolean, `True` = "may attend" (same as `F.scaled_dot_product_attention`).
- **Head layout:** projection rows are ordered head by head. In GQA, query head `i` uses KV head `i // (num_heads // num_kv_heads)`.
- **RoPE:** RoFormer-style interleaved pairs `(x[2i], x[2i+1])`. Positions broadcast against the leading dimensions.

### Part 2: The Assembly — Mini-Llama from Scratch (Week 4)

| Test File | Task | What You Implement | Key Acceptance Criteria |
|---|---|---|---|
| [`test_transformer_block.py`](../../tests/phase_2/part_2/test_transformer_block.py) | TransformerBlock | `run_transformer_block` | Snapshot; GQA block = MHA block with repeated K/V; pre-norm residual structure; causal; ≤20× latency vs. a PyTorch-built-ins block |
| [`test_mini_llama.py`](../../tests/phase_2/part_2/test_mini_llama.py) | MiniLlama + Parameter Audit | `run_transformer_lm`, `get_mini_llama`, `run_parameter_audit` | Snapshots (full & truncated input); **exact parameter count** (tied embedding, GQA, SwiGLU, RMSNorm, no biases); single shared embedding/output matrix; initial loss within 1 nat of ln V; audit rows/percentages correct |
| [`test_training_loop.py`](../../tests/phase_2/part_2/test_training_loop.py) | Training Loop | `run_lr_schedule`, `run_gradient_clipping` | Linear warmup (10%) → cosine decay to `min_lr`; clipping matches `clip_grad_norm_` and returns the pre-clip norm; model works under bf16 autocast (CPU). *GPU only:* fp16 + `GradScaler` training and fp32 vs. bf16 speed |
| [`test_evaluation.py`](../../tests/phase_2/part_2/test_evaluation.py) | Evaluation | `run_perplexity`, `run_generate` | Perplexity = exp(CE), shift-invariant; `temperature=0` is greedy; samples follow softmax(logits/T); seeded generation is reproducible; context window cropping |
| [`test_tinyshakespeare_integration.py`](../../tests/phase_2/part_2/test_tinyshakespeare_integration.py) | End-to-End Training | *(reuses everything)* | Your BPE (V=512) + your `MiniLlama` + your `MyAdamW` (Phase 1) + schedule + clipping, 600 steps on TinyShakespeare: loss starts ≈ ln V and drops by >1.5 nats, gradient norms stay healthy, **validation perplexity < 0.5× the unigram baseline**, and samples at T ∈ {0.1, 0.7, 1.0} decode to text |

**Weight-dict layout for `run_transformer_block` / `run_transformer_lm`** (block keys are prefixed with `layers.{i}.` in the LM):

| Key | Shape | Meaning |
|---|---|---|
| `attn.q_proj.weight` | `(d_model, d_model)` | Query projection |
| `attn.k_proj.weight`, `attn.v_proj.weight` | `(num_kv_heads · d_head, d_model)` | Key / value projections (GQA) |
| `attn.output_proj.weight` | `(d_model, d_model)` | Output projection |
| `ln1.weight`, `ln2.weight` | `(d_model,)` | RMSNorm gains (eps = 1e-5) before attention / FFN |
| `ffn.w1.weight`, `ffn.w3.weight` | `(d_ff, d_model)` | SwiGLU gate / up projections |
| `ffn.w2.weight` | `(d_model, d_ff)` | SwiGLU down projection: `w2(SiLU(w1·x) ⊙ w3·x)` |
| `token_embeddings.weight`, `lm_head.weight` | `(vocab_size, d_model)` | LM only |
| `ln_final.weight` | `(d_model,)` | LM only — final RMSNorm |

> The reference checkpoint in [`tests/fixtures/ts_tests/`](../../tests/fixtures/ts_tests/) is **untied**, so `run_transformer_lm` must be able to load a separate `lm_head`. The model returned by `get_mini_llama` must be **tied**.

> The ablation study (Task 6) is a written deliverable and has no automated tests.
