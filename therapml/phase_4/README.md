# Phase 4 — Modern LLM Evaluation

## Run the phase suite

```sh
mkdir -p /tmp/mmlu && curl -sL https://people.eecs.berkeley.edu/~hendrycks/data.tar | tar -xf - -C /tmp/mmlu && \
PHASE4_JUDGE_URL=http://localhost:11434 PHASE4_JUDGE_MODEL=qwen2.5:32b PHASE4_MMLU_DIR=/tmp/mmlu/data uv run pytest tests/phase_4 -v -s
```

## Tasks

1. **Benchmark Evaluation — MMLU:**

   * Run a subset of MMLU (3 subjects: Computer Science, Elementary Math, Jurisprudence) on your Mini-Llama from Phase 2\.
   * **Implementation:** Use `lm-evaluation-harness` or write a simple few-shot loop.
   * Compare your model's accuracy against a public baseline (GPT-2 small or Phi-1.5).
   * **Note:** Your Mini-Llama will likely score near 25% (random chance for 4-way MCQ). This is expected and correct — the point is to learn the evaluation framework, not to achieve SOTA. Document *why* your model scores randomly (insufficient training data, model scale, no instruction tuning).
2. **Programmatic Metrics — NLG Evaluation:**

   * Generate 10 summaries (or completions) using your model (or a public model if quality is insufficient).
   * Implement **ROUGE-L** from scratch (Longest Common Subsequence based scoring). Verify against the `rouge_score` library.
   * Compute **BLEU-4** using `nltk.translate.bleu_score`. Understand the formula: n-gram precision with brevity penalty.
   * Discuss limitations: why do ROUGE/BLEU fail for open-ended generation?
3. **LLM-as-a-Judge:**

   * Write a structured evaluation prompt for a Teacher Model (GPT-4o, Claude, or a local Llama-3-70B) to grade Student Model outputs.
   * Evaluation dimensions (scored 1–5 each):
     * **Coherence** — Is the text logically structured and readable?
     * **Informativeness** — Does it contain relevant, accurate information?
     * **Faithfulness** — Is it grounded in the source material (no hallucination)?
     * **Instruction Following** — Does it address the actual instruction/question?
   * Use a JSON rubric format for structured output.
   * Run the judge on your 10 summaries. Report mean and standard deviation per dimension.
4. **Human Evaluation Baseline & Bias Detection:**

   * Manually grade 5 of the outputs yourself using the same rubric (1–5 on each dimension).
   * Compute **inter-rater agreement** between human scores and LLM-judge scores (use Cohen's Kappa or Pearson correlation).
   * **Bias probing:** Test for known LLM-judge biases:
     * *Verbosity bias:* Generate two answers (one concise, one verbose but equivalent). Does the judge prefer the verbose one?
     * *Position bias:* In a pairwise comparison, swap the order of two answers. Does the judge's preference change?
   * Document findings.
5. **Cost & Latency Analysis:**

   * Track the API cost (or local compute time) of running your entire evaluation suite.
   * Report: cost per evaluation and total evaluation time.

## File reference

* **Evaluation Report:** MMLU scores table, ROUGE/BLEU results, LLM-judge scores with error bars, human vs. LLM-judge agreement analysis, bias probing results. [mmlu.py](mmlu.py), [mmlu_comparison.py](mmlu_comparison.py), [mmlu_comparison.png](artifacts/mmlu_comparison.png), [why_bleu_rouge_fail.txt](artifacts/why_bleu_rouge_fail.txt), [test_evaluation_integration.py](../../tests/phase_4/test_evaluation_integration.py)
* `metrics.py`: ROUGE-L implemented from scratch \+ BLEU-4 usage. [metrics.py](metrics.py), [test_nlg_metrics.py](../../tests/phase_4/test_nlg_metrics.py)
* `judge_suite.py`: A reusable Python module that uses a Teacher Model to grade Student Model outputs using a configurable JSON rubric. Must support batch evaluation and structured JSON output parsing. [judge_suite.py](judge_suite.py), [test_llm_judge.py](../../tests/phase_4/test_llm_judge.py)
* `bias_probe.py`: Script testing for verbosity and position bias in LLM-as-a-Judge. [bias_probe.py](bias_probe.py), [test_bias_and_agreement.py](../../tests/phase_4/test_bias_and_agreement.py)
