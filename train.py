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
    "checkboard",
    "spirals",
    "hard_spirals",
    "checkboard_4x4",
    "bullseye_4",
    "pinwheel_8",
]


# init the model
model = create_model(2, 2, 16, 2, "tanh")
print(model)
print("Number of Parameters: ", len(model.parameters()))


# now train
STEPS = 100

for dataset in Datasets:
    model = create_model(2, 2, 16, 2, "tanh")
    X, y = get_dataset(dataset)
    plot_dataset(X, y, dataset)
    train(X, y, model, STEPS, dataset)
    plot_decision(X, y, model, f"./runs/{dataset}_decision.png")
