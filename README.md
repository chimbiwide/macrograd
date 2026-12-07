# macrograd

A scalar-valued autograd engine and neural network library inspired by Andrej Karpathy's [micrograd](https://github.com/karpathy/micrograd), extended with additional operations, loss functions, training utilities, and a 2D classification benchmark suite

## What's included

- **Autograd engine (`macrograd/engine.py`)**: Reverse-mode automatic differentiation over scalar `Value` nodes using only the Python standard library.
  - Operations: `+`, `-`, `*`, `/`, `**`, `exp`, `log`, `tanh`, `relu`
  - Iterative topological sort in `backward()` to avoid Python recursion limits on deeper graphs
- **Neural network primitives (`macrograd/nn.py`)**:
  - PyTorch-style `Module`, `Neuron`, `Layer`, and `MLP` with configurable per-layer or uniform activations (`tanh`, `relu`)
  - `softmax`, numerically stable `cross_entropy` (log-sum-exp), and `batch_cross_entropy`
  - Cosine learning-rate decay (`cos_decay`)
- **Training & visualization (`train/`, `run.py`)**:
  - Mini-batch SGD training loop with decision boundary plotting
  - 12 synthetic 2D binary classification datasets ranging from easy to hard: `blobs`, `moons`, `circles`, `quantiles`, `noisy_linear`, `xor`, `checkerboard`, `spirals`, `hard_spirals`, `checkerboard_4x4`, `bullseye_4`, and `pinwheel_8`

## Setup

Requires Python 3.13+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

## Quick example

```python
from macrograd.engine import Value
from macrograd.nn import MLP, cross_entropy

model = MLP(nin=2, nouts=[16, 16, 2], acts="tanh")
x = [Value(0.5), Value(-1.2)]

logits = model(x)
loss = cross_entropy(logits, target=1)

model.zero_grad()
loss.backward()
```

## Running the experiments

```bash
uv run run.py
```

Dataset plots and learned decision boundaries are saved to `./runs/`.

## Project structure

```text
macrograd/
├── engine.py       # Scalar Value autograd engine
└── nn.py           # MLP layers, losses, and LR schedule
train/
├── dataset.py      # 12 synthetic 2D classification datasets
├── model.py        # Model helper, batch loss, and SGD training loop
└── plot.py         # Dataset and decision boundary plots
run.py              # Entry point for running training experiments
```
