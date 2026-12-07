import random

import matplotlib.pyplot as plt
import numpy as np

from macrograd.engine import Value
from macrograd.nn import *
from train.dataset import get_dataset
from train.model import create_model, loss, train
from train.plot import plot_dataset, plot_decision

Datasets = [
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

Hard_Datasets = [
    "bullseye_4",
    "checkerboard_4x4",
    "checkerboard",
    "hard_spirals",
    "pinwheel_8",
]

Very_Hard_Datasets = [
    "pinwheel_8",
    "hard_spirals",
]

# now train
STEPS = 600

for dataset in Very_Hard_Datasets:
    model = create_model(2, 3, 32, 2, "tanh")
    X, y = get_dataset(dataset)
    plot_dataset(X, y, dataset)
    train(X, y, model, STEPS, dataset)
    plot_decision(X, y, model, f"./runs/{dataset}_decision.png")
