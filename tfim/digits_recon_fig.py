"""Visual reconstruction on a FAMILIAR image dataset (sklearn 8x8 handwritten digits) -- the
intuitive 'you can read it' version of the parity figure: original | hybrid | matched, per digit,
with MSE. This is CLASSICAL data: it illustrates that the quantum decoder buys nothing VISIBLE,
not a quantum advantage. Same encoder, same N, same shared Linear(N->D) head, param-matched
decoders -> a fair comparison; digits are picked one-per-class (not cherry-picked for quality).

    ../.venv/bin/python digits_recon_fig.py [N]      # default N=10
"""
import sys
import os
import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits

import run_experiment as R

FIGDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")
os.makedirs(FIGDIR, exist_ok=True)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 10

dig = load_digits()
imgs = dig.images.astype("float32")                    # (1797, 8, 8) in [0,16]
y = dig.target
X = (imgs / 8.0 - 1.0).reshape(len(imgs), -1)          # -> [-1,1], flattened (D=64)
R.D = X.shape[1]
Xall = torch.tensor(X)

g = torch.Generator().manual_seed(0)
perm = torch.randperm(len(Xall), generator=g).numpy()
ntr = int(0.8 * len(Xall))
tr, te = perm[:ntr], perm[ntr:]
Xtr, Xte = Xall[tr], Xall[te]
yte = y[te]


def MLPEncoder(n):
    return nn.Sequential(nn.Linear(R.D, 32), nn.ReLU(), nn.Linear(32, n), nn.Tanh())


models = {}
for name, df in (("hybrid", R.quantum_decoder), ("matched", R.matched_classical_decoder)):
    torch.manual_seed(0)
    enc, dec = MLPEncoder(N), df(N)
    mse = R.train(enc, dec, Xtr, Xte, epochs=40)
    enc.eval(); dec.eval()
    models[name] = nn.Sequential(enc, dec)
    print(f"trained {name} (N={N})  held-out MSE={mse:.4f}")

# one test digit per class 0..9 (first occurrence), not chosen for quality
pick = [np.where(yte == c)[0][0] for c in range(10) if (yte == c).any()]
sub = Xte[pick]
with torch.no_grad():
    rec = {nm: models[nm](sub).reshape(-1, 8, 8).numpy() for nm in models}
orig = sub.reshape(-1, 8, 8).numpy()

rows = [("original", orig), ("hybrid", rec["hybrid"]), ("matched", rec["matched"])]
fig, axes = plt.subplots(3, len(pick), figsize=(1.15 * len(pick), 3.9))
for ri, (rname, arr) in enumerate(rows):
    for ci in range(len(pick)):
        ax = axes[ri][ci]
        ax.imshow(arr[ci], cmap="gray_r", vmin=-1, vmax=1)
        ax.set_xticks([]); ax.set_yticks([])
        if ci == 0:
            ax.set_ylabel(rname, fontsize=10)
        if ri == 0:
            ax.set_title(str(int(yte[pick[ci]])), fontsize=10)
        if ri > 0:                                     # per-digit MSE under each recon
            m = float(((arr[ci] - orig[ci]) ** 2).mean())
            ax.set_xlabel(f"{m:.3f}", fontsize=7)

fig.suptitle(f"8x8 digits reconstruction (N={N}): hybrid vs matched are visually the same "
             f"(classical data -> no quantum advantage)", fontsize=10)
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig(os.path.join(FIGDIR, "digits_fig_reconstruction.pdf"), bbox_inches="tight")
plt.close(fig)
print("saved -> figures/digits_fig_reconstruction.pdf")
