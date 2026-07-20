"""Visual side-by-side reconstruction on the TFIM correlation maps (the honest 'look at it'
figure): original | hybrid recon | matched recon, for a few CRITICAL-band samples, both channels,
with per-sample MSE. Samples are picked at RANDOM (fixed seed), not cherry-picked, and the MSE is
printed so the visual parity is backed by numbers.

    ../.venv/bin/python tfim_recon_fig.py [cache.npz] [N] [n_show]
    defaults: tfim_corr_cache.npz  4  4
"""
import sys
import os
import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import run_experiment as R

FIGDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")
os.makedirs(FIGDIR, exist_ok=True)

CACHE = sys.argv[1] if len(sys.argv) > 1 else "tfim_corr_cache.npz"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 4
N_SHOW = int(sys.argv[3]) if len(sys.argv) > 3 else 4
W = 0.5

d = np.load(CACHE)
Xraw = d["X"].astype("float32")                        # (Nsamp, 2, L, L)
L = int(d["L"]) if "L" in d else Xraw.shape[-1]
h = d["h"].astype("float32")
X = Xraw.reshape(len(Xraw), -1).astype("float32")
R.D = X.shape[1]
Xall = torch.tensor(X)

# crossover h* (same definition as the smoke) -> critical band
hu = np.unique(h)
zz = np.array([Xraw[h == v, 0].mean() for v in hu]); xx = np.array([Xraw[h == v, 1].mean() for v in hu])
diff = zz - xx; sc = np.where(np.diff(np.sign(diff)) != 0)[0]
hstar = float(hu[sc[0]] - diff[sc[0]] * (hu[sc[0] + 1] - hu[sc[0]]) / (diff[sc[0] + 1] - diff[sc[0]])) \
    if len(sc) else float(hu[np.argmin(np.abs(diff))])

# same 80/20 split + seed as smoke seed 0
g = torch.Generator().manual_seed(0)
perm = torch.randperm(len(Xall), generator=g).numpy()
ntr = int(0.8 * len(Xall))
tr, te = perm[:ntr], perm[ntr:]
Xtr, Xte = Xall[tr], Xall[te]
hte = h[te]


def MLPEncoder(n):
    return nn.Sequential(nn.Linear(R.D, 32), nn.ReLU(), nn.Linear(32, n), nn.Tanh())


models = {}
for name, df in (("hybrid", R.quantum_decoder), ("matched", R.matched_classical_decoder)):
    torch.manual_seed(0)
    enc, dec = MLPEncoder(N), df(N)
    R.train(enc, dec, Xtr, Xte, epochs=40)
    enc.eval(); dec.eval()
    models[name] = nn.Sequential(enc, dec)
    print(f"trained {name} (N={N})")

# random critical-band test samples (not cherry-picked)
crit = np.where(np.abs(hte - hstar) <= W)[0]
pick = np.random.default_rng(0).choice(crit, size=min(N_SHOW, len(crit)), replace=False)

with torch.no_grad():
    recon = {nm: models[nm](Xte[pick]).reshape(-1, 2, L, L).numpy() for nm in models}
orig = Xte[pick].reshape(-1, 2, L, L).numpy()

# layout: rows = samples, col-groups = [original, hybrid, matched] x channels [ZZ, XX]
cols = [("original", orig), ("hybrid", recon["hybrid"]), ("matched", recon["matched"])]
fig, axes = plt.subplots(len(pick), 6, figsize=(9.5, 1.7 * len(pick)))
axes = np.atleast_2d(axes)
for r in range(len(pick)):
    hv = float(hte[pick[r]])
    mse_h = float(((recon["hybrid"][r] - orig[r]) ** 2).mean())
    mse_m = float(((recon["matched"][r] - orig[r]) ** 2).mean())
    print(f"sample h={hv:.2f}  MSE hybrid={mse_h:.4f}  matched={mse_m:.4f}")
    for gi, (gname, arr) in enumerate(cols):
        for ch in range(2):
            ax = axes[r][gi * 2 + ch]
            ax.imshow(arr[r, ch], cmap="viridis", vmin=-1, vmax=1)
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(f"{gname}\n{'ZZ' if ch == 0 else 'XX'}", fontsize=8)
            elif gi == 0 and ch == 0:
                pass
        if gi == 0:
            axes[r][0].set_ylabel(f"h={hv:.2f}", fontsize=9)
    # annotate MSE under the hybrid/matched groups of this row
    axes[r][3].set_xlabel(f"MSE {mse_h:.4f}", fontsize=8)
    axes[r][5].set_xlabel(f"MSE {mse_m:.4f}", fontsize=8)

fig.suptitle(f"TFIM {L}x{L} critical-band reconstruction (N={N}): hybrid vs matched are "
             f"visually indistinguishable", fontsize=11)
fig.tight_layout(rect=(0, 0, 1, 0.96))
out = os.path.join(FIGDIR, "tfim_fig_reconstruction.pdf")
fig.savefig(out, bbox_inches="tight"); plt.close(fig)
print(f"saved -> figures/tfim_fig_reconstruction.pdf")
