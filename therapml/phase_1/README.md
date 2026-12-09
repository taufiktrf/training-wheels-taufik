# Phase 1 — Mathematical Foundations & PyTorch Internals

## Run the phase suite

Run from the repository root with the training environment active.

```sh
pytest tests/phase_1
```

## Part 1: Math Through Implementation (Week 1)

### Tasks

1. **PCA from Scratch:** Implement Principal Component Analysis without using sklearn:
   * Center the data (subtract mean).
   * Compute the covariance matrix.
   * Compute eigenvalues and eigenvectors (use numpy.linalg.eig).
   * Project data onto the top-*k* principal components.
   * Apply PCA to the MNIST dataset: visualize 10,000 digits projected onto 2 principal components, colored by label. Measure reconstruction error at *k*\=2,10,50,100,784.
2. **SVD & Low-Rank Approximation:** Implement Truncated SVD. Use it to compress a grayscale image at different rank values (*r*\=1,5,10,50,100). Plot the Frobenius norm of the reconstruction error vs. rank. *This directly connects to why LoRA works in Phase 6\.*
3. **Calculus — Backpropagation by Hand:** Derive the full gradient computation for a 2-layer MLP with Sigmoid activation, step by step:
   * Forward pass equations.
   * Loss function (MSE).
   * Chain rule application through every layer.
   * Explicit partial derivatives$\frac{∂L}{∂W2}$, $\frac{∂L}{∂W1}$, $\frac{∂L}{∂b2}$, $\frac{∂L}{∂b1}$
   * Scan or typeset the derivation.
4. **Maximum Likelihood Estimation (MLE):** Given a dataset of samples from a Gaussian distribution:
   * Derive the MLE estimators for *μ* and *${\sigma }^{2}$*on paper.
   * Implement MLE in Python: fit a Gaussian to data by maximizing the log-likelihood using gradient descent.
   * Compare your gradient-descent solution against the closed-form MLE solution.
   * *This is exactly what language model training does — maximizing the likelihood of the training data.*
5. **Cross-Entropy Derivation:** Starting from KL divergence ${D}_{KL}(P||Q)$derive why minimizing cross-entropy *H*(*P*,*Q*) is equivalent to minimizing KL divergence when *P* is fixed. Write this up formally. This derivation explains *why cross-entropy is the standard loss function for classification*.
6. **Information Theory Toolkit:** Implement the following from scratch (no library functions):
   * entropy(P) — Shannon entropy of a discrete distribution.
   * kl\_divergence(P, Q) — KL divergence between two distributions.
   * cross\_entropy(P, Q) — Cross-entropy between two distributions.
   * mutual\_information(X, Y) — Mutual information from a joint distribution table.
   * Verify all implementations with known examples (e.g., entropy of a fair coin \= 1 bit).
7. **Numerical Stability:** Write a script demonstrating "Underflow" by multiplying small probabilities until they become zero, then fix it using Log-Sum-Exp. Demonstrate "Overflow" with large exponents. Show both failure and fix. You may use C/C++ if needed for the low-level demonstration.
8. **Optimization Deep Dive:** Implement and compare three optimizers from scratch, all fitting a linear regression to synthetic data:
   * **SGD** (vanilla stochastic gradient descent), **SGD with Momentum, Adam**
   * Plot the loss landscape (if 2D) and overlay the trajectory of each optimizer. Plot convergence speed (loss vs. iteration) for all three on the same chart.

### File reference

* **PDF Report:** Hand-derived backpropagation equations \+ MLE derivation \+ cross-entropy from KL divergence derivation. [backprop.pdf](artifacts/backprop.pdf), [MLE.pdf](artifacts/MLE.pdf), [crossentropy.pdf](artifacts/crossentropy.pdf)
* **Script:** stability\_demo.py showing log(∑(exp(*x*))) vs. naive summation and overflow/underflow cases. [stability_demo.py](stability_demo.py)
* **Script:** pca\_mnist.py with 2D MNIST visualization and reconstruction error analysis. [pca.py](pca.py), [pca_mnist.py](pca_mnist.py), [pca_mnist_2d_projection.png](artifacts/pca_mnist_2d_projection.png), [pca_mnist_reconstruction_error.png](artifacts/pca_mnist_reconstruction_error.png), [pca_mnist_sample_reconstruction.png](artifacts/pca_mnist_sample_reconstruction.png)
* **Script:** svd\_compression.py with image compression at varying ranks. [svd.py](svd.py), [svd_compression.py](svd_compression.py), [grayscale.jpg](artifacts/grayscale.jpg), [svd_image_reconstructions.png](artifacts/svd_image_reconstructions.png), [svd_reconstruction_error.png](artifacts/svd_reconstruction_error.png)
* **Script:** info\_theory.py implementing entropy, KL divergence, cross-entropy, mutual information. [info_theory.py](info_theory.py)
* **Script:** optimizer\_comparison.py with convergence plots for SGD vs. Momentum vs. Adam. [optimizers.py](optimizers.py), [optimizer_comparison.py](optimizer_comparison.py), [optimizer_convergence.png](artifacts/optimizer_convergence.png), [optimizer_trajectories.png](artifacts/optimizer_trajectories.png)
* **W\&B / MLflow:** Begin experiment tracking from this phase (log optimizer comparison runs). [optimizer_comparison.py](optimizer_comparison.py)

## Part 2: The PyTorch Toolbox — Building Blocks (Week 2)

### Tasks

1. **Autograd Intuition:**
   * Watch Karpathy's *micrograd* video. Implement a minimal scalar-valued autograd engine (Value class with \+, \*, tanh, backward). Train a tiny MLP on a toy dataset.
   * *Purpose:* Understand computational graphs and reverse-mode automatic differentiation before using torch.autograd.
2. **Linear Layers & Initialization**
   * Learn how matrix multiplication (*Wx*\+*b*) transforms data and why initializing weights correctly (Xavier/Kaiming) prevents gradients from exploding or vanishing early in training.
   * Implement MyLinear: A class that performs xWT+b. Must support torch.autograd (register as nn.Module or use torch.autograd.Function).
   * Implement Initialization: Kaiming He Normal and Xavier Glorot initialization manually for weights. Write a test that initializes a 50-layer MLP with each scheme and measures the variance of activations at each layer (should stay \~1.0 with correct init).
3. **Activations**
   * Learn how specific non-linearities shape the manifold of the data.
   * Implement MySigmoid: The classic. Demonstrate the vanishing gradient problem by training a 10-layer MLP with Sigmoid vs. ReLU.
   * Implement MySoftmax: Use the Log-Sum-Exp trick for numerical stability.
   * Implement MyReLU: The standard baseline.
   * Implement MyGELU: The tanh approximation used in GPT-2.
   * Implement MySwiGLU: The Llama 3 standard. This is a gated activation:
   * SwiGLU(x)=(Swish(xW1)⊙xW2)W3
4. **Loss Functions**
   * Learn how "Logits" are converted to probabilities and how Log-Space arithmetic prevents numerical underflow.
   * Implement MyCrossEntropyLoss (combine log-softmax and NLL loss manually). Verify numerical equivalence with torch.nn.CrossEntropyLoss to within $1{0}^{-6}$
   * Implement MyKLDivergenceLoss.
5. **Optimization**
   * Learn how gradients update weights and how Momentum/Adaptive stats help navigate complex loss landscapes.
   * Implement MySGD: Stochastic Gradient Descent with Momentum.
   * Implement MyAdamW: Adam with Decoupled Weight Decay. Implement all three bias-correction terms. Verify against torch.optim.AdamW by running both on the same initialization for 100 steps and comparing parameter values.
6. **Regularization**
   * Learn how to force the model to learn robust features rather than memorizing noise.
   * Implement MyDropout: Implement "Inverted Dropout" (scale activations by $\frac{1}{1-p}$during training so no scaling is needed during inference).
7. **Normalization & Residuals**
   * Learn how to stabilize deep networks by controlling the mean and variance of activations (Internal Covariate Shift).
   * Implement MyLayerNorm: Subtract mean, divide by standard deviation, apply learned *γ*,*β*.
   * Implement MyRMSNorm: The Llama standard. Skip mean subtraction and only normalize by Root Mean Square.
   * Implement a MyResidualBlock: Demonstrate that a 20-layer network trains successfully with residual connections but fails without them (plot both loss curves).
8. **Integration Test — MNIST Classifier:**
   * Build a simple MLP using *only your custom components* (MyLinear, MyReLU, MyDropout, MyLayerNorm, MyCrossEntropyLoss, MyAdamW).
   * Train on MNIST. Achieve ≥97% test accuracy.
   * *This validates that all your building blocks work together before moving to more complex architectures.*

### File reference

* **PyTorch library** — Custom autograd engine, activations, optimizers, layers, normalization. [autograd.py](autograd.py), [linear.py](linear.py), [activations.py](activations.py), [loss.py](loss.py), [pt_optimizers.py](pt_optimizers.py), [dropout.py](dropout.py), [normalization.py](normalization.py)
* **Tests** — Unit comparison scripts verifying each custom component against PyTorch equivalents. [part_2/](../../tests/phase_1/part_2/)
* **Plots:** Vanishing gradient demo (Sigmoid vs. ReLU), 50-layer initialization variance, residual vs. non-residual training, MNIST training curves. [vanishing_gradient_demo.py](vanishing_gradient_demo.py), [init_variance_demo.py](init_variance_demo.py), [residual_demo.py](residual_demo.py), [vanishing_gradient_demo.png](artifacts/vanishing_gradient_demo.png), [init_variance_demo.png](artifacts/init_variance_demo.png), [residual_demo.png](artifacts/residual_demo.png)
* **MNIST:** ≥97% test accuracy using only custom components. [mnist_model.py](mnist_model.py), [test_mnist_integration.py](../../tests/phase_1/part_2/test_mnist_integration.py)
