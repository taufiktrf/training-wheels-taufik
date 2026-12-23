# Phase 6 — Fine-Tuning Essentials

## Run tasks

Run from the repository root with the training environment active.

```sh
pytest tests/phase_6/ -v -s
```

## Part 1: Concepts (Week 8, Days 1–2)

### Tasks

1. **Full Fine-Tuning vs. PEFT**
   - Estimate the memory required for full fine-tuning and LoRA on Llama-3-8B.
2. **LoRA**
   - Derive the trainable parameter count at rank $r$ across all seven projections, accounting for grouped-query attention.
3. **QLoRA**
   - Explain why the LoRA matrices use bf16 when the frozen base model uses 4-bit weights.
4. **Instruction Data**
   - Explain the effects of using the wrong chat template or omitting loss masking.
5. **Hyperparameters**
   - Identify which hyperparameter to change first if validation loss rises after the first epoch.
6. **Catastrophic Forgetting**
   - Explain how to measure forgetting with the Phase 4 evaluation tools.
7. **Preference Alignment**
   - Explain each term of the DPO loss, the role of $\beta$ and one trade-off between DPO and PPO.

## Part 2: LoRA Fine-Tuning with the Hugging Face Trainer

### Tasks

1. **Dataset**
2. **Preprocessing**
3. **Model and LoRA Setup**
4. **Training**
5. **Save, Merge, and Publish**
6. **Evaluation**

## File reference

- **Concept Note** — Handwritten answers to the Part 1 checks. [Phase_6_Part_1.pdf](Phase_6_Part_1.pdf)
