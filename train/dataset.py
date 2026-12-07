import random
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
from numpy.core.multiarray import ndarray
from sklearn.datasets import (
    make_blobs,
    make_circles,
    make_classification,
    make_gaussian_quantiles,
    make_moons,
)

from macrograd.engine import Value
from macrograd.nn import *

DATASETS = [
    "blobs",
    "moons",
    "circles",
    "quantiles",
    "noisy_linear",
    "xor",
    "checkerboard",
    "spirals",
    "hard_spirals",
    "checkerboard_4x4",
    "bullseye_4",
    "pinwheel_8",
]


def get_dataset(
    name: str, n_samples: int = 400, seed: int = 717, standardize: bool = True
) -> tuple[ndarray, ndarray]:
    rng = np.random.default_rng(seed)

    if name == "blobs":
        X, y = make_blobs(
            n_samples=n_samples,
            centers=2,
            n_features=2,
            cluster_std=1.2,
            random_state=seed,
        )
    elif name == "moons":
        X, y = make_moons(n_samples=n_samples, noise=0.15, random_state=seed)
    elif name == "circles":
        X, y = make_circles(
            n_samples=n_samples, noise=0.1, factor=0.5, random_state=seed
        )
    elif name == "quantiles":
        X, y = make_gaussian_quantiles(
            n_samples=n_samples, n_features=2, n_classes=2, random_state=seed
        )
    elif name == "noisy_linear":
        X, y = make_classification(
            n_samples=n_samples,
            n_features=2,
            n_redundent=0,
            n_informative=2,
            n_clusters_per_class=1,
            flip_y=0.1,
            random_state=seed,
        )
    elif name == "xor":
        X = rng.uniform(-1, -1, size=(n_samples, 2))
        y = ((np.floor(X[:, 0]) + np.floor(X[:, 1])) % 2 != 0).astype(int)
    elif name == "checkerboard":
        # Clean 3x3 alternating grid
        X = rng.uniform(0, 3, size=(n_samples, 2))
        y = ((np.floor(X[:, 0]) + np.floor(X[:, 1])) % 2 != 0).astype(int)
    elif name == "spirals":
        # 1.25 turns per arm
        n0 = n_samples // 2
        n1 = n_samples - n0
        t0 = np.sqrt(rng.uniform(0, 1, n0))
        t1 = np.sqrt(rng.uniform(0, 1, n1))
        th0, th1 = t0 * 2.5 * np.pi, t1 * 2.5 * np.pi
        x0 = np.c_[t0 * np.cos(th0), t0 * np.sin(th0)] + rng.normal(0, 0.04, (n0, 2))
        x1 = np.c_[-t1 * np.cos(th1), -t1 * np.sin(th1)] + rng.normal(0, 0.04, (n1, 2))
        X = np.vstack([x0, x1])
        y = np.hstack([np.zeros(n0, dtype=int), np.ones(n1, dtype=int)])
    elif name == "hard_spirals":
        # 3 full turns per arm
        n0 = n_samples // 2
        n1 = n_samples - n0
        t0 = np.linspace(0.2, 1.0, n0)
        t1 = np.linspace(0.2, 1.0, n1)
        th0, th1 = t0 * 6.0 * np.pi, t1 * 6.0 * np.pi
        x0 = np.c_[t0 * np.cos(th0), t0 * np.sin(th0)] + rng.normal(0, 0.025, (n0, 2))
        x1 = np.c_[-t1 * np.cos(th1), -t1 * np.sin(th1)] + rng.normal(0, 0.025, (n1, 2))
        X = np.vstack([x0, x1])
        y = np.hstack([np.zeros(n0, dtype=int), np.ones(n1, dtype=int)])
    elif name == "checkerboard_4x4":
        X = rng.uniform(-2, 2, size=(n_samples, 2))
        y = ((np.floor(X[:, 0]) + np.floor(X[:, 1])) % 2 != 0).astype(int)
    elif name == "bullseye_4":
        r = np.sqrt(rng.uniform(0, 1, n_samples))
        theta = rng.uniform(0, 2 * np.pi, n_samples)
        X = np.c_[r * np.cos(theta), r * np.sin(theta)]
        y = (np.floor(r * 4).astype(int) % 2).astype(int)
    elif name == "pinwheel_8":
        r = np.sqrt(rng.uniform(0.05, 1.0, n_samples))
        theta = rng.uniform(0, 2 * np.pi, n_samples)
        X = np.c_[r * np.cos(theta), r * np.sin(theta)]
        twisted_angle = theta + 2.5 * r
        y = (np.floor(twisted_angle / (np.pi / 4)).astype(int) % 2).astype(int)
    else:
        raise ValueError(f"Unknown dataset '{name}'. Choose from: {DATASETS}")

    if standardize:
        X = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-8)

    return X, y
