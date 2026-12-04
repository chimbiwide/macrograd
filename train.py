import random

import matplotlib.pyplot as plt
import numpy as np

from macrograd.engine import Value
from macrograd.nn import *

np.random.seed(717)
random.seed(717)

from sklearn.datasets import make_circles, make_moons

X, y = make_circles(n_samples=250, noise=0.1, factor=0.5)

plt.figure(figsize=(5, 5))
plt.scatter(X[:, 0], X[:, 1], c=y, s=20, cmap="jet")
plt.savefig("dataset.png", dpi=150, bbox_inches="tight")

# init the model
model = MLP(2, [32, 32, 32, 32, 2], "relu")
print(model)
print("Number of Parameters: ", len(model.parameters()))


def loss(batch_size=None) -> tuple[Value, float]:
    if batch_size is None:
        Xb, yb = X, y
    else:
        ri = np.random.permutation(X.shape[0])[:batch_size]
        Xb, yb = X[ri], y[ri]
    inputs = [list(map(Value, xrow)) for xrow in Xb]

    # forward the scores
    scores = list(map(model, inputs))

    ce_loss = batch_cross_entropy(scores, yb)

    logits = np.array([[v.data for v in s] for s in scores])
    preds = logits.argmax(axis=1)
    accuracy = (preds == yb).mean()

    return ce_loss, accuracy


# now train
STEPS = 2000

for i in range(STEPS):
    # forward
    ce_loss, accuracy = loss(batch_size=128)

    # backward
    model.zero_grad()
    ce_loss.backward()

    lr = cos_decay(i, STEPS)
    for p in model.parameters():
        p.data -= lr * p.grad

    print(
        f"Step {i} | Learning Rate: {lr} | loss: {ce_loss.data} | accuracy: {accuracy * 100}%"
    )

# plot it
h = 0.05
x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))
Xmesh = np.c_[xx.ravel(), yy.ravel()]

logits = np.array([[v.data for v in model(list(map(Value, row)))] for row in Xmesh])
gap = logits[:, 1] - logits[:, 0]
p1 = 0.5 * (1 + np.tanh(gap / 2))  # sigmoid(gap), overflow-safe
P = p1.reshape(xx.shape)

fig, ax = plt.subplots(figsize=(6, 5))
cs = ax.contourf(xx, yy, P, levels=np.linspace(0, 1, 21), cmap="Spectral", alpha=0.8)
ax.contour(xx, yy, P, levels=[0.5], colors="k", linewidths=1.5)
fig.colorbar(cs, ax=ax, label="P(class 1)")
ax.scatter(X[:, 0], X[:, 1], c=y, s=40, cmap="Spectral", vmin=0, vmax=1, edgecolors="k")
ax.set_xlim(xx.min(), xx.max())
ax.set_ylim(yy.min(), yy.max())
fig.savefig("decision_boundary.png", dpi=150, bbox_inches="tight")
plt.close(fig)
