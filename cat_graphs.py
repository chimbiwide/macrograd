import subprocess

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

for item in Datasets:
    subprocess.run(f"icat ./runs/{item}.png")
    subprocess.run(f"icat ./runs/{item}_decision.png")
