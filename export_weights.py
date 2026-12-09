"""Export trained networks to weights.js so viewer.html can run them in the browser.

Usage:  python export_weights.py
Reads model_basic.npz, model_vision.npz and model_grid.npz (whichever exist).
"""
import json
import os

import numpy as np

models = {}
for name in ("basic", "vision", "grid"):
    path = f"model_{name}.npz"
    if os.path.exists(path):
        d = np.load(path)
        models[name] = {k: np.round(d[k], 6).tolist() for k in ("W1", "b1", "W2", "b2")}
        print(f"exported {path}: {d['W1'].shape[0]} inputs")

with open("weights.js", "w") as f:
    f.write("window.SNAKE_MODELS = " + json.dumps(models) + ";\n")
print("Saved weights.js. Open viewer.html in a browser.")
