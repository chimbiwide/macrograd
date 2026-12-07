import matplotlib.pyplot as plt
import numpy as np
from numpy.core.multiarray import ndarray

from macrograd.engine import Value
from macrograd.nn import MLP


def plot_dataset(X: ndarray, y: ndarray, title: str) -> None:
    plt.figure(figsize=(5, 5))
    plt.scatter(X[:, 0], X[:, 1], c=y, s=20, cmap="jet")
    plt.savefig(f"./runs/{title}.png", dpi=150, bbox_inches="tight")
    plt.close()


def plot_decision(
    X: np.ndarray,
    y: np.ndarray,
    model: MLP,
    save_path: str = "./runs/decision_boundary.png",
    title: str | None = None,
    grid_size: int = 80,
) -> None:
    pad = 0.5
    x_min, x_max = X[:, 0].min() - pad, X[:, 0].max() + pad
    y_min, y_max = X[:, 1].min() - pad, X[:, 1].max() + pad
    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, grid_size),
        np.linspace(y_min, y_max, grid_size),
    )
    Xmesh = np.c_[xx.ravel(), yy.ravel()]

    logits = np.array([[v.data for v in model(list(map(Value, row)))] for row in Xmesh])
    gap = logits[:, 1] - logits[:, 0]
    p1 = 0.5 * (1 + np.tanh(gap / 2))
    P = p1.reshape(xx.shape)

    fig, ax = plt.subplots(figsize=(6, 5))
    cs = ax.contourf(
        xx, yy, P, levels=np.linspace(0, 1, 21), cmap="Spectral", alpha=0.8
    )
    if P.min() <= 0.5 <= P.max():
        ax.contour(xx, yy, P, levels=[0.5], colors="k", linewidths=1.5)
    fig.colorbar(cs, ax=ax, label="P(class 1)")
    ax.scatter(
        X[:, 0],
        X[:, 1],
        c=y,
        s=30,
        cmap="Spectral",
        vmin=0,
        vmax=1,
        edgecolors="k",
        linewidths=0.4,
    )
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_aspect("equal", adjustable="box")
    if title:
        ax.set_title(title)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
