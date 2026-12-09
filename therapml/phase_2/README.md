# Phase 2 — Tokenization & Transformer Architecture

## Run the phase suite

Run from the repository root with the training environment active and a CUDA GPU visible to PyTorch.

```sh
pytest tests/phase_2
```

## Part 1: Tokenization & Attention Mechanisms (Week 3)

### Tokenization Tasks

1. **Byte Pair Encoding (BPE) from Scratch:**
   * Implement a complete BPE tokenizer from scratch in Python (no `tiktoken`, no `sentencepiece`):
     * `train(corpus,vocab_size)` — Learn merge rules from a training corpus.
     * `encode(text) → list[int]` — Encode text into token IDs.
     * `decode(token_ids) → str` — Decode token IDs back into text.
   * Train on a subset of TinyShakespeare.
   * Verify that `decode(encode(text)) == text` for all test strings (roundtrip invariant).
2. **Vocabulary Size Experiment:**
   * Train BPE tokenizers with vocab sizes $V\in \{256,1000,5000,10000,32000\}$.
   * For each, measure: average tokens per sentence, compression ratio (bytes/token), and the ability to represent rare words.
   * Plot compression ratio vs. vocab size. Discuss the trade-off between vocabulary size and sequence length.
3. **Special Tokens & Edge Cases:**
   * Add special tokens: `<PAD>`, `<BOS>`, `<EOS>`, `<UNK>`.
   * Handle edge cases: Unicode characters, emoji, whitespace normalization, mixed-language text.
   * Document how your tokenizer handles each case.

### Attention Tasks

4. **Scaled Dot-Product Attention:**
   * Implement from scratch: $Attention(Q,\ K,\ V)\ =softmax(\frac{Q{K}^{T}}{\sqrt{{d}_{k}}})V{\ }$
   * Explain on paper *why* we scale by $\sqrt{{d}_{k}}$ (hint: variance of dot products grows with dimension).
5. **Causal Self-Attention:**
   * Implement the full causal self-attention mechanism including the Q, K, V projections.
   * Implement the "Causal Mask" (upper triangular mask set to $-\infty$) to prevent attending to future tokens.
   * Visualize the attention weights as a heatmap for a sample input sequence.
6. **Multi-Head Attention (MHA):**
   * Implement splitting${d}_{model}$ into $h$ heads.
   * Use transpose and view operations to compute attention for all heads in parallel (Batch Matrix Multiplication).
   * Verify that your MHA output matches `torch.nn.MultiheadAttention` to within numerical tolerance.
7. **Grouped Query Attention (GQA):**
   * Implement GQA: use fewer Key-Value heads than Query heads (e.g., 8 Query heads, 2 KV heads).
   * Compare memory footprint of MHA vs. GQA for a given ${d}_{model}$ and sequence length.
   * *This is the default in Llama 3, Mistral, and Gemma. Not optional.*
8. **Positional Embedding — Rotary Positional Embeddings (RoPE):**
   * Implement RoPE from scratch. Generate the frequency matrix using ${\theta }_{i}=1000{0}^{-2i/d}$
   * Apply rotation to Query and Key vectors.
   * Demonstrate that attention scores between tokens at fixed relative distance remain constant regardless of absolute position.
9. **KV-Cache for Efficient Inference:**
   * Implement a KV-Cache that stores previously computed Key and Value tensors during autoregressive generation.
   * Benchmark generation speed: with cache vs. without cache for sequences of length 128, 256, 512\. Plot tokens-per-second vs. sequence length.

### File reference

* **Tokenizer** — BPE implementation, vocabulary experiments. [bpe.py](bpe.py), [vocab_size_experiment.py](vocab_size_experiment.py), [vocab_tradeoff.txt](artifacts/vocab_tradeoff.txt), [tokenization_edge_cases.txt](artifacts/tokenization_edge_cases.txt)
* **Attention** — All attention implementations (scaled dot-product, causal, MHA, GQA, RoPE, KV-Cache). [attention.py](attention.py), [rope.py](rope.py), [kv_cache.py](kv_cache.py)
* **Plots:** Compression ratio vs. vocab size, attention heatmaps, MHA vs. GQA memory comparison, KV-Cache speed benchmark. [causal_attention_heatmap.py](causal_attention_heatmap.py), [gqa_memory_comparison.py](gqa_memory_comparison.py), [kv_cache_benchmark.py](kv_cache_benchmark.py), [vocab_size_experiment.png](artifacts/vocab_size_experiment.png), [causal_attention_heatmap.png](artifacts/causal_attention_heatmap.png), [gqa_memory_comparison.png](artifacts/gqa_memory_comparison.png), [kv_cache_benchmark.png](artifacts/kv_cache_benchmark.png)

## Part 2: The Assembly — Mini-Llama from Scratch (Week 4)

### Tasks

1. **Architecture — Build "Mini-Llama 3":**
   * Pre-normalization with `RMSNorm`.
   * `SwiGLU` activation in the Feed-Forward Network.
   * `RoPE` for positional embeddings.
   * `GQA` (Grouped Query Attention) — **required**.
   * Weight Tying: Tie the weights of the embedding layer and the final output projection layer.
2. **The Assembly:**
   * Create class `TransformerBlock(nn.Module)` — contains attention \+ FFN \+ residual connections \+ RMSNorm.
   * Create class `MiniLlama(nn.Module)` that stacks $N$ blocks.
   * **Model Parameter Audit:** Write a utility function that prints a table of every parameter tensor (name, shape, \# parameters, % of total). Know exactly how many parameters your model has and where they are.
3. **The Training Loop:**
   * Use your `MyAdamW` optimizer.
   * Implement Gradient Clipping (`torch.nn.utils.clip_grad_norm_`, max\_norm=1.0).
   * Implement a Learning Rate schedule: **Linear Warmup** (first 10% of steps) \+ **Cosine Decay** (remaining 90%).
   * Implement **Mixed-Precision Training** using `torch.cuda.amp.autocast` and `GradScaler`. Compare training speed (steps/sec) in fp32 vs. bf16/fp16.
   * Log everything to **W\&B / MLflow**: loss curves, learning rate schedule, gradient norms, generation samples.
4. **Tokenization:** Use *your BPE tokenizer* from Part 1 (or `tiktoken` as a fallback). Do NOT use character-level tokenization — the model must learn subword representations.

5. **Evaluation Strategy:**
   * **Dataset:** TinyShakespeare tokenized with your BPE tokenizer.
   * **Metric 1 — Perplexity:** Compute perplexity \= ${e}^{cross-entropyloss}$ on a held-out validation set. Report perplexity, not just raw loss.
   * **Metric 2 — Qualitative Generation:** Every 500 steps, generate 100 tokens with temperature $T\in \{0.1,0.7,1.0\}$:
     * *Step 0:* `"aghjs djk"` (Random noise)
     * *Step 500:* `"The and the of..."` (Learning common tokens)
     * *Step 2000:* `"KING HENRY: What say you..."` (Learning grammar and structure)
   * **Metric 3 — Gradient Health:** Plot gradient norms per layer over training. They should remain stable (no explosions, no vanishing).
6. **Ablation Study:** Train at least two model variants to study the effect of a design choice:
   * Example: RMSNorm vs. LayerNorm, SwiGLU vs. GELU, GQA vs. MHA, different model depths/widths.
   * Compare perplexity and training speed. Write a short analysis.

### File reference

* **PyTorch library** — Custom autograd engine, activations, optimizers, layers, normalization. [phase_1/](../phase_1/)
* **Tokenizer** — BPE implementation, vocabulary experiments. [bpe.py](bpe.py)
* **Attention** — All attention implementations. [attention.py](attention.py), [rope.py](rope.py), [kv_cache.py](kv_cache.py)
* `model.py` — The Mini-Llama architecture. [model.py](model.py)
* `train.py` — The training script with W\&B logging. [train.py](train.py), [training.py](training.py), [mixed_precision_benchmark.py](mixed_precision_benchmark.py), [mixed_precision_benchmark.png](artifacts/mixed_precision_benchmark.png)
* **Tests** — Unit comparison scripts verifying each custom component against PyTorch equivalents. [phase_2/](../../tests/phase_2/)
* **Training logs** — Loss curves, perplexity plots, gradient norms, and generated text samples. [evaluation.py](evaluation.py), [evaluation_and_monitoring.py](evaluation_and_monitoring.py), [training_curves.png](artifacts/training_curves.png), [gradient_health.png](artifacts/gradient_health.png), [generation_samples.txt](artifacts/generation_samples.txt), [evaluation_generation_samples.txt](artifacts/evaluation_generation_samples.txt)
* **Ablation study** — Ablation study results and analysis. [ablation_study.py](ablation_study.py), [ablation_results.png](artifacts/ablation_results.png), [ablation_analysis.txt](artifacts/ablation_analysis.txt)
* **PDF Report:** All hand-derived equations (backpropagation, MLE, cross-entropy, scaling factor for attention) \+ ablation analysis. [backprop.pdf](../phase_1/artifacts/backprop.pdf), [MLE.pdf](../phase_1/artifacts/MLE.pdf), [crossentropy.pdf](../phase_1/artifacts/crossentropy.pdf), [attention_Scaling.pdf](artifacts/attention_Scaling.pdf)
