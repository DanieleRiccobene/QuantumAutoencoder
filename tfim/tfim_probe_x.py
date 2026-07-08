"""Debug probe: does the X-basis channel (the non-commuting / 'quantum' info) actually
contribute to reconstruction, or is it dead weight?

Two questions:
  1) Does the quantum-vs-classical picture change between Z-only and Z+X inputs?
  2) In the Z+X model, is the X-half reconstructed ABOVE its trivial baseline at all, or does
     it sit at the noise floor (=> no learnable structure, X carries nothing usable per-sample)?

Caveat we expect to confirm: the generator draws Z and X as INDEPENDENT shots, so within one
sample there is no Z-X correlation to exploit -- the joint (genuinely quantum) structure lives
in the ensemble, not in a single 2-channel image.
"""
import numpy as np
import torch
import torch.nn as nn

import run_experiment as R

d = np.load("tfim2d_cache.npz")
Xfull = d["X"].astype("float32")             # (600, 2, 4, 4) : channel 0 = Z, channel 1 = X
h = d["h"].astype("float32")

# one fixed split, reused across variants for a fair comparison
g = torch.Generator().manual_seed(0)
perm = torch.randperm(len(Xfull), generator=g).numpy()
ntr = int(0.8 * len(Xfull))
TR, TE = perm[:ntr], perm[ntr:]
htr, hte = h[TR], h[TE]
H_VALUES = list(np.unique(h))


def MLPEncoder(N, Din):
    return nn.Sequential(nn.Linear(Din, 32), nn.ReLU(), nn.Linear(32, N), nn.Tanh())


def train_eval(Xarr, N=4, epochs=30):
    """Train hybrid & matched on the given flattened input; return per-h test MSE for each."""
    R.D = Xarr.shape[1]
    Xall = torch.tensor(Xarr)
    Xtr, Xte = Xall[TR], Xall[TE]
    out = {}
    models = {}
    for name, df in (("hybrid", R.quantum_decoder), ("matched", R.matched_classical_decoder)):
        torch.manual_seed(0)
        enc, dec = MLPEncoder(N, R.D), df(N)
        R.train(enc, dec, Xtr, Xte, epochs=epochs)
        enc.eval(); dec.eval()
        m = nn.Sequential(enc, dec)
        models[name] = (m, Xte)
        with torch.no_grad():
            out[name] = {hv: float(((m(Xte[hte == hv]) - Xte[hte == hv]) ** 2).mean())
                         for hv in H_VALUES}
    return out, models


print("=== Q1: does the quantum-vs-classical gap change between Z-only and Z+X? (N=4) ===")
variants = {"Z-only": Xfull[:, 0].reshape(len(Xfull), -1),     # (600,16)
            "Z+X":    Xfull.reshape(len(Xfull), -1)}           # (600,32)
zx_models = None
for vname, Xarr in variants.items():
    res, models = train_eval(Xarr)
    if vname == "Z+X":
        zx_models = models
    print(f"\n[{vname}]  {'h':>5}{'hybrid':>9}{'matched':>9}{'gap q-c':>9}")
    for hv in H_VALUES:
        gap = res["hybrid"][hv] - res["matched"][hv]
        print(f"        {hv:>5.1f}{res['hybrid'][hv]:>9.4f}{res['matched'][hv]:>9.4f}{gap:>+9.4f}")

print("\n=== Q2: in the Z+X model, is the X-half reconstructed above its trivial baseline? ===")
# decompose reconstruction into Z-half (cols 0:16) and X-half (cols 16:32), per h, vs per-h mean
Xall = torch.tensor(variants["Z+X"])
Xtr_zx = Xall[TR]
mu_h = {hv: Xtr_zx[htr == hv].mean(0) for hv in H_VALUES}
m, Xte = zx_models["matched"]                         # use the classical model for this check
print(f"{'h':>5}{'half':>6}{'base(perh)':>12}{'recon MSE':>11}{'captured':>10}")
with torch.no_grad():
    pred = m(Xte)
for hv in H_VALUES:
    mask = hte == hv
    for half, sl in (("Z", slice(0, 16)), ("X", slice(16, 32))):
        base = float(((Xte[mask][:, sl] - mu_h[hv][sl]) ** 2).mean())
        rec = float(((pred[mask][:, sl] - Xte[mask][:, sl]) ** 2).mean())
        print(f"{hv:>5.1f}{half:>6}{base:>12.4f}{rec:>11.4f}{base - rec:>+10.4f}")
print("\nRead: 'captured' = baseline - recon (how much structure the AE pulled out beyond the "
      "trivial per-h mean). If the X-half captures ~0 everywhere, the X channel is dead weight.")
