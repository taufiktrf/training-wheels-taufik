# Phase 3 — The LLM Lifecycle & Inference

## Run the experiments

Run from the repository root with the training environment active and vLLM installed. If needed, install it with `uv pip install vllm --python .venv/bin/python`. Triton attention avoids the CUDA PTX error from the default backend on the RTX 5090.

### Live-serving benchmark only

Start the server in the first terminal.

```sh
vllm serve Qwen/Qwen2.5-0.5B-Instruct --host 127.0.0.1 --max-model-len 1024 --gpu-memory-utilization 0.5 --attention-backend TRITON_ATTN
```

Once vLLM reports `Application startup complete`, run the benchmark in a second terminal.

```sh
PHASE3_SERVER_URL=http://127.0.0.1:8000 PHASE3_SERVER_MODEL=Qwen/Qwen2.5-0.5B-Instruct pytest tests/phase_3/test_serving.py::TestServerBenchmark::test_server_load
```

### Full Phase 3 suite in one terminal

With port 8000 free, paste this block to start vLLM, wait for the model, and run the whole phase. The server stops when pytest finishes.

```bash
bash -ec 'model=Qwen/Qwen2.5-0.5B-Instruct; url=http://127.0.0.1:8000; setsid vllm serve "$model" --host 127.0.0.1 --max-model-len 1024 --gpu-memory-utilization 0.5 --attention-backend TRITON_ATTN & pid=$!
trap "kill -- -$pid 2>/dev/null || true; wait $pid 2>/dev/null || true" EXIT; until curl -fsS --max-time 2 "$url/v1/models" 2>/dev/null | grep -Fq "\"$model\""; do kill -0 "$pid" && (( SECONDS < 180 )) || exit 1; sleep 1; done
PHASE3_SERVER_URL="$url" PHASE3_SERVER_MODEL="$model" pytest tests/phase_3'
```

## Tasks

1. **Pipeline Mapping:** Draw a detailed, annotated diagram of the modern LLM lifecycle:

   * **Pre-training** → **Supervised Fine-Tuning (SFT)** → **Preference Alignment (RLHF / DPO)** → **Quantization** → **Serving & Inference**
   * For each stage, annotate: input data format, computational cost, what changes in the model, and key papers.
   * Include the DPO branch as the modern alternative to PPO-based RLHF. Explain the key difference (DPO eliminates the need for a separate reward model).
2. **Decoding Strategies — Implementation:**

   * Using your Mini-Llama from Phase 2, implement the following decoding strategies from scratch:
     * **Greedy Decoding:** Always pick the highest-probability token.
     * **Temperature Sampling:** Scale logits by $T$ before softmax. Demonstrate output diversity at $T\in \{0.1,0.5,1.0,1.5\}$.
     * **Top-k Sampling:** Zero out all logits except the top\-$k$.
     * **Top-p (Nucleus) Sampling:** Zero out logits below the cumulative probability threshold $p$.
     * **Combined:** Implement a `generate()` function that supports all strategies simultaneously (temperature \+ top-k \+ top-p).
   * For each strategy, generate 10 completions from the same prompt and qualitatively compare diversity vs. coherence.
   * Use your **KV-Cache** from Phase 2 Part 1 for all generations.
3. **Post-Training Quantization — Hands On:**

   * Implement **naive INT8 quantization** from scratch:
     * For each weight tensor $W$, compute scale $s=\frac{\max\limits_{}(|W|)}{127}$ and quantized weights `$W_q = \text{round}(W / s)$`.
     * Store ${W}_{q}$ as `int8` and $s$ as `float32`.
     * Implement dequantization: $W\approx {W}_{q}\cdot s$.
   * Apply to your Mini-Llama. Measure:
     * Model size reduction (bytes).
     * Perplexity change on the validation set.
     * Inference speed change.
   * **GPTQ / AWQ exploration:** Use the `auto-gptq` or `autoawq` library to quantize a public model (e.g., Llama-3-8B) to 4-bit. Compare perplexity of the 4-bit model vs. the original fp16 model.
4. **Model Serving — Local Deployment:**

   * Serve your Mini-Llama locally using **vLLM** or **Hugging Face TGI** (pick one).
   * If your model is too small for vLLM, use a public model (e.g., Phi-3-mini or Llama-3-8B-Instruct).
   * Write a load-testing script: send 10 concurrent requests and measure:
     * Time to First Token (TTFT)
     * Tokens per second (throughput)
     * Total latency per request
   * Compare serving performance: vLLM/TGI vs. naive PyTorch inference loop.

## File reference

* **Diagram:** An annotated visual map of the LLM lifecycle (Pre-training → SFT → DPO/RLHF → Quantization → Serving). [llm_lifecycle.pdf](artifacts/llm_lifecycle.pdf)
* **Script:** `decoding.py` implementing all decoding strategies with KV-cache. [decoding.py](decoding.py), [test_decoding.py](../../tests/phase_3/test_decoding.py)
* **Script:** `quantize.py` implementing INT8 quantization from scratch \+ perplexity comparison. [quantize.py](quantize.py), [awq_comparison.py](awq_comparison.py), [test_quantization.py](../../tests/phase_3/test_quantization.py), [test_inference_integration.py](../../tests/phase_3/test_inference_integration.py)
* **Report:** Serving benchmark table (TTFT, throughput, latency) comparing serving frameworks. [serving.py](serving.py), [test_serving.py](../../tests/phase_3/test_serving.py)
