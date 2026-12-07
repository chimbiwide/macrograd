import numpy as np
from numpy.core.multiarray import ndarray

from macrograd.engine import Value
from macrograd.nn import *


def create_model(
    nin: int, nlayer: int, nneurons: int, nout: int, act: Activation
) -> MLP:
    architecture: list[int] = [nneurons] * nlayer + [nout]
    return MLP(nin, architecture, act)


def loss(X, y, model, batch_size=None) -> tuple[Value, float]:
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


def train(
    X: ndarray, y: ndarray, model: MLP, steps: int, dataset: str, batch_size: int = 32
) -> None:
    for i in range(steps):
        # forward
        ce_loss, accuracy = loss(X, y, model, batch_size=batch_size)

        # backward
        model.zero_grad()
        ce_loss.backward()

        lr = cos_decay(i, steps)
        for p in model.parameters():
            p.data -= lr * p.grad

        print(
            f"Training {dataset} | Step {i} | Loss: {ce_loss} | Learning Rate: {lr} | Accuracy: {accuracy}"
        )
