# Phase 1 — Mathematical Foundations & PyTorch Internals

Run from the repository root with the virtual environment active. The PCA experiment and the MNIST classifier test download the handwritten digits into `.mnist_data/` on first use.

```bash
python -m therapml.phase_1.pca_mnist  # Project and reconstruct MNIST digits
python -m therapml.phase_1.svd_compression  # Compress a photograph at different ranks
python -m therapml.phase_1.stability_demo  # Print overflow, underflow and log-space results
WANDB_MODE=offline python -m therapml.phase_1.optimizer_comparison
python -m therapml.phase_1.init_variance_demo  # Compare Xavier and Kaiming initialization
python -m therapml.phase_1.vanishing_gradient_demo  # Compare gradients with sigmoid and ReLU
python -m therapml.phase_1.residual_demo  # Compare training with and without residual connections
pytest tests/phase_1  # Includes the 10-epoch MNIST classifier
```

Plots go in [`artifacts/`](artifacts/). It also contains `grayscale.jpg`, the SVD input, and the PDFs for backpropagation, Gaussian MLE, and cross-entropy. The optimizer comparison plots SGD, momentum, and Adam and saves its offline W&B run under `artifacts/wandb/`.

## Task and test reference

### Part 1: Mathematical Foundations (Week 1)

All implementations in this part use **NumPy only** (no PyTorch).

| Test File | Task | What You Implement | Key Acceptance Criteria |
|---|---|---|---|
| [`test_pca.py`](../../tests/phase_1/part_1/test_pca.py) | PCA from Scratch | `run_pca(data, k)` | Correct centering, eigenvalue ordering, reconstruction error ↓ with k, ≤50× latency |
| [`test_svd.py`](../../tests/phase_1/part_1/test_svd.py) | SVD & Low-Rank | `run_truncated_svd(matrix, rank)` | U·S·Vᵀ = reconstruction, error ↓ with rank, ≤50× latency |
| [`test_mle.py`](../../tests/phase_1/part_1/test_mle.py) | MLE Gaussian | `run_mle_gaussian(data)` | μ, σ² match closed-form within tolerance |
| [`test_info_theory.py`](../../tests/phase_1/part_1/test_info_theory.py) | Info Theory Toolkit | `run_entropy`, `run_kl_divergence`, `run_cross_entropy_info`, `run_mutual_information` | H(fair coin)=1 bit, KL≥0, H(P,Q)=H(P)+KL(P‖Q) |
| [`test_numerical_stability.py`](../../tests/phase_1/part_1/test_numerical_stability.py) | Log-Sum-Exp | `run_log_sum_exp(x)` | No overflow/underflow on extreme inputs, ≤20× latency |
| [`test_optimizers.py`](../../tests/phase_1/part_1/test_optimizers.py) | Optimizer Comparison | `run_numpy_sgd_fit`, `run_numpy_sgd_momentum_fit`, `run_numpy_adam_fit` | Convergence on linear regression, momentum beats vanilla SGD |

### Part 2: The PyTorch Toolbox (Week 2)

All implementations use **PyTorch** and must be compatible with `torch.autograd`.

| Test File | Task | What You Implement | Key Acceptance Criteria |
|---|---|---|---|
| [`test_autograd.py`](../../tests/phase_1/part_2/test_autograd.py) | Autograd Engine | `get_value_class()` → `Value` with +, \*, tanh, backward | Gradients match numerical check |
| [`test_linear.py`](../../tests/phase_1/part_2/test_linear.py) | Linear + Init | `run_linear`, `run_kaiming_init`, `run_xavier_init` | Matches `F.linear`; Kaiming variance ≈ 2/fan\_in; 50-layer variance stable |
| [`test_activations.py`](../../tests/phase_1/part_2/test_activations.py) | Activations | `run_sigmoid`, `run_relu`, `run_gelu`, `run_softmax`, `run_swiglu` | Match PyTorch equivalents; softmax numerically stable |
| [`test_loss.py`](../../tests/phase_1/part_2/test_loss.py) | Loss Functions | `run_cross_entropy_loss`, `run_kl_divergence_loss` | Within 10⁻⁶ of `nn.CrossEntropyLoss`; shift-invariant; KL≥0 |
| [`test_optimizers.py`](../../tests/phase_1/part_2/test_optimizers.py) | SGD + AdamW | `get_sgd_cls()`, `get_adam_cls()` | Match `torch.optim` weights after 100 & 1000 steps |
| [`test_dropout.py`](../../tests/phase_1/part_2/test_dropout.py) | Inverted Dropout | `run_dropout(input, prob)` | Correct drop ratio, 1/(1−p) scaling, E[out]=E[in] |
| [`test_normalization.py`](../../tests/phase_1/part_2/test_normalization.py) | LayerNorm + RMSNorm | `run_layernorm`, `run_rmsnorm` | Match PyTorch; zero-mean & unit-var for LayerNorm |
| [`test_mnist_integration.py`](../../tests/phase_1/part_2/test_mnist_integration.py) | MNIST Classifier | `get_custom_mnist_model`, `get_custom_loss_fn`, `get_custom_optimizer` | **≥97% test accuracy** using only your custom components |
