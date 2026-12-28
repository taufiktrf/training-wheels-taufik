# Phase 6 — Fine-Tuning Essentials

## Run tasks

Run from the repository root with the training environment active. Use a Hugging Face account with access to the selected model. Evaluation uses the Phase 4 MMLU files and judge.

```sh
export PHASE6_TOKENIZER=meta-llama/Llama-3.2-1B-Instruct
pytest tests/phase_6/ -v -s

python -m therapml.phase_6.finetune
python -m therapml.phase_6.finetune --preprocess
python -m therapml.phase_6.finetune --setup-model
python -m therapml.phase_6.finetune --train
python -m therapml.phase_6.finetune --export
python -m therapml.phase_6.finetune --evaluate
python -m therapml.phase_6.finetune --judge
```

For the full run, set `PHASE6_TOKENIZER` to `meta-llama/Meta-Llama-3-8B-Instruct` before running the commands. The model, batch size, epoch count and rank select the checkpoint.

Review `adapter/README.md` in the run's artifact directory after the merge check passes. To publish the adapter, sign in with write access and replace `YOUR_USERNAME` with your Hub username.

```sh
hf auth login
python -m therapml.phase_6.finetune --publish YOUR_USERNAME/Llama-BD-Legal-Headings
```

## Part 1: Concepts (Week 8, Days 1–2)

### Tasks

1. **When to fine-tune.** Prompting changes instructions, RAG (Phase 5) changes knowledge, and fine-tuning changes behavior: format, style, domain vocabulary and task skill. Fine-tuning is a poor way to inject facts that change over time.
2. **Full fine-tuning vs. PEFT.** Full fine-tuning with AdamW needs about 16 bytes per parameter: weights, gradients and two optimizer moments, plus activations. For an 8B model that is about 128 GB. Parameter-Efficient Fine-Tuning (PEFT) freezes the base model and trains a small number of new parameters.
   - Check: Estimate the memory for full fine-tuning vs. LoRA on Llama-3-8B.
3. **LoRA.** The hypothesis is that the weight update ΔW needed for a new task has low intrinsic rank. Recall the SVD/low-rank approximation from Phase 1.
   - Decomposition: W′ = W₀ + (α / r) · BA, with B ∈ ℝ^(d × r) and A ∈ ℝ^(r × k), where r ≪ min(d, k).
   - Initialization: A is random and B = 0, so ΔW = 0 at step 0 and training starts exactly at the base model.
   - Parameters per adapted matrix: r(d + k) instead of dk.
   - Target modules: The attention projections (q_proj, k_proj, v_proj, o_proj) and MLP projections (gate_proj, up_proj, down_proj). These are the same layers you built in the Phase 2 Mini-Llama.
   - Merging: BA can be folded into W₀ after training, so a merged model has no extra inference latency. If you keep adapters separate, one base model can host many adapters.
   - Check: Derive the trainable-parameter count for LoRA at rank r across all 7 projections of Llama-3-8B. Note that GQA makes k_proj and v_proj smaller.
4. **QLoRA.** Quantize the frozen base model to 4-bit NF4 (a data type designed for normally distributed weights), use double quantization of the scale constants, and use paged optimizers to absorb memory spikes. Gradients flow through the dequantized weights into higher-precision LoRA matrices. This builds on your Phase 3 quantization work.
   - Check: Why are the LoRA matrices kept in bf16 rather than 4-bit?
5. **Instruction data (SFT).** Data quality matters more than data volume. Deduplicate the data, filter out short or incorrect examples, and balance the categories. Format every example with the model's chat template. Apply loss masking, which sets prompt-token labels to -100 so that the model trains only on response tokens.
   - Check: What goes wrong if you train an Instruct model with the wrong chat template, or without loss masking?
6. **Hyperparameters.** The main settings are:
   - Rank r (4–64) and α (often 2r).
   - Learning rate. LoRA tolerates a much higher learning rate than full fine-tuning: about 1e-4 to 2e-4, compared with about 1e-5.
   - Effective batch size, which you can raise with gradient accumulation.
   - Epochs (1–3; more epochs means a higher overfitting risk).
   - Warmup plus a cosine schedule.
   - Gradient checkpointing, which trades extra compute for lower memory.
   - Note: Learning rate and data quality usually matter more than rank.
   - Check: Which hyperparameter would you change first if validation loss rises after epoch 1?
7. **Catastrophic forgetting.** Narrow fine-tuning can degrade general ability. LoRA reduces forgetting but does not eliminate it. Mitigations include mixing 5–10% general instruction data into the training set, using fewer epochs, and using a lower rank or learning rate.
   - Check: How would you measure forgetting using your Phase 4 tools?
8. **Preference alignment: RLHF vs. DPO.** RLHF trains a reward model on human preference pairs, then optimizes the policy with PPO under a KL penalty to a reference model. DPO shows that the optimal policy has a closed form, which removes the reward model and the RL loop:
9. `L_DPO = −log σ( β · log[ π_θ(y_w | x) / π_ref(y_w | x) ] − β · log[ π_θ(y_l | x) / π_ref(y_l | x) ] )`
10. In practice, alignment runs after SFT (Pre-training → SFT → DPO, the Phase 3 lifecycle) and can itself be LoRA-based.
    - Check: Explain each term of the loss in words, the role of β, and one trade-off of DPO vs. PPO.
11. **The PEFT landscape (awareness only).** Other PEFT methods include adapters (Houlsby), prefix/prompt tuning, IA³ and DoRA. Know one sentence about how each differs from LoRA.

## Part 2: Hands-On — LoRA Fine-Tuning with the Hugging Face Trainer

Build a single script, finetune.py, using transformers.Trainer and peft. Use the plain Trainer rather than SFTTrainer, so that you write the tokenization, loss masking, and collation yourself.

### Tasks

1. **Dataset**
   - Choose a domain (e.g., Medical, Legal, Code, Finance).
   - Build at least 5,000 instruction–response pairs from public sources (e.g., medalpaca/medical_meadow_medqa, sahil2801/CodeAlpaca-20k).
   - Do a quality pass: deduplicate and filter. Log how many examples were removed and why.
   - Split the data 90/10 into train and validation sets. Save the splits to data/finetune/ in the capstone layout.
2. **Preprocessing**
   - Format each example with tokenizer.apply_chat_template.
   - Tokenize with a fixed max_length and set prompt-token labels to -100. Verify the masking by decoding one example's labels.
   - Use DataCollatorForSeq2Seq (or a custom collator) to pad input_ids and labels correctly.
3. **Model and LoRA Setup**
   - Base model: Llama-3-8B-Instruct. Phase 7 uses this same model as its baseline. You may iterate first on a 1B-class model (e.g., Llama-3.2-1B-Instruct) to debug quickly.
   - If you have less than about 40 GB of VRAM, load the base model in 4-bit NF4 with BitsAndBytesConfig and call prepare_model_for_kbit_training. This makes the run QLoRA; everything else stays the same.
   - Use LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=[all 7 projections], task_type="CAUSAL_LM") and wrap the model with get_peft_model.
   - Call print_trainable_parameters() and confirm the number matches your Part 1 derivation.
4. **Training**
   - Configure TrainingArguments:
     - Learning rate 2e-4 with a cosine schedule and about 3% warmup
     - Effective batch size of about 32, using gradient accumulation
     - 1–2 epochs
     - bf16=True and gradient_checkpointing=True
     - Per-step logging and periodic evaluation (eval_strategy="steps")
     - report_to="wandb"
   - Log the training loss, validation loss, learning rate, gradient norm, and peak GPU memory (Appendix B).
   - Optional stretch: Repeat the run at r=4 and r=64, and compare validation loss, trainable parameters, and memory in one table.
5. **Save, Merge, and Publish**
   - Save the adapter with model.save_pretrained. Then produce a merged model with merge_and_unload(). Merge into the bf16 base model, not the 4-bit one.
   - Verify that the adapter and merged models give the same logits on a few prompts, within numerical tolerance.
   - Push the adapter to the Hugging Face Hub with a short model card covering the base model, data, hyperparameters, and intended use.
6. **Evaluation (Reuse Phase 4)**
   - Run the base and fine-tuned models on 50 validation prompts and score both with judge_suite.py.
   - Run a small MMLU subset (the same 3 subjects as Phase 4) on both models to quantify forgetting.
   - Inspect 5 generations side-by-side and note qualitative changes in format, tone, and correctness.

## File reference

- **Concept Note** — Handwritten answers to the Part 1 checks. [Phase_6_Part_1.pdf](Phase_6_Part_1.pdf)
- **Legal Dataset** — Prepare and split the instruction–response pairs. [finetune.py](finetune.py), [quality_report.json](artifacts/quality_report.json)
- **Preprocessing** — Format chats, mask prompt labels, decode a sample heading and pad batches. [finetune.py](finetune.py)
- **Model and LoRA Setup** — Load Llama in 4-bit NF4, add LoRA to all seven projections and check the trainable parameter count against Part 1. [finetune.py](finetune.py)
- **Training** — Train with the Hugging Face Trainer, log metrics to W&B and compare LoRA ranks by validation loss, trainable parameters and peak GPU memory. [finetune.py](finetune.py)
- **Save, Merge, and Publish** — Save the adapter, merge it into the bf16 base and compare next-token logits on three validation prompts. Publish the adapter and model card to the Hugging Face Hub. [finetune.py](finetune.py)
- **Evaluation** — Compare base and fine-tuned headings on 50 validation prompts, score them with the Phase 4 judge, measure changes in MMLU accuracy and review five pairs side by side. [finetune.py](finetune.py)
