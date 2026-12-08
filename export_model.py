"""Step 4a: shrink model.npz to 32-bit numbers and drop it into the API folder.

Usage (run inside ~/DLD, next to model.npz):
    python3 export_model.py
Output: tracker-api/model/model.npz
"""
import os

import numpy as np

m = np.load("model.npz")
os.makedirs("tracker-api/model", exist_ok=True)
np.savez(
    "tracker-api/model/model.npz",
    E=m["E"].astype(np.float32),
    W1=m["W1"].astype(np.float32),
    b1=m["b1"].astype(np.float32),
    w2=m["w2"].astype(np.float32),
    b2=m["b2"].astype(np.float32),
)
size = os.path.getsize("tracker-api/model/model.npz") / 1e6
print(f"wrote tracker-api/model/model.npz ({size:.0f} MB)")
