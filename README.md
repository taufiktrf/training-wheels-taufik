# TherapML training

| Phase guide                                                                    | What you'll find                                                                           |
| ------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------ |
| [1 · Mathematical foundations & PyTorch internals](therapml/phase_1/README.md) | PCA and SVD, optimization, custom neural-network layers and an MNIST classifier            |
| [2 · Tokenization & transformer architecture](therapml/phase_2/README.md)      | A byte-pair tokenizer, attention, Mini-Llama training, benchmarks and an ablation study    |
| [3 · The LLM lifecycle & inference](therapml/phase_3/README.md)                | Decoding, quantization, serving benchmarks and a lifecycle diagram                         |
| [4 · Modern LLM evaluation](therapml/phase_4/README.md)                        | MMLU, text-generation metrics, model judging and bias probes                               |
| [5 · Advanced RAG & context engineering](therapml/phase_5/README.md)           | Embedding benchmarks and vector search. Chunking and advanced retrieval are still pending. |

Each phase folder contains its implementation, experiments, and saved results.

## Getting started

### 1. Clone the repository

```sh
git clone https://github.com/taufiktrf/training-wheels-taufik.git
cd training-wheels-taufik
```

### 2. Create and activate the environment

The sync command creates a Python 3.11 virtual environment in `.venv/` and installs the locked dependencies, including pytest. [Install uv](https://docs.astral.sh/uv/getting-started/installation/) if needed.

```sh
uv sync --locked
source .venv/bin/activate
```

### 3. Run tests

Run these commands from the repository root with the environment active. The full suite includes unfinished assignments. CUDA-only tests skip on CPU-only machines. Add `-k "not Performance"` to skip timing benchmarks during development.

```sh
# Run one test file
pytest tests/phase_1/part_1/test_numerical_stability.py

# Run a full phase
pytest tests/phase_1

# Run the full test suite
pytest
```
