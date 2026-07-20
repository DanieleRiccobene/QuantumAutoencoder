"""End-to-end TFIM test: does a quantum-vs-classical reconstruction gap appear at criticality?

Clean version of the smoke (still not a full paper run, but the analysis is pre-registered):
  * the critical band is NARROW and DATA-DRIVEN -- centred on the measured <ZZ>=<XX> crossover
    h* (not the old wide 2.0-3.6 window), half-width W;
  * MANY seeds (default 15); each seed controls BOTH the 80/20 split and the model init/training,
    but within a seed hybrid and matched share the split and seed (paired, fair gap);
  * it prints the per-seed critical gaps, mean +/- std, fraction of seeds favouring quantum, and
    an AUTOMATIC verdict against the PRE-REGISTERED criterion:
        advantage CONFIRMED iff  mean(gap) + std(gap) < 0   AND   >= 80% of seeds negative.
    Otherwise the critical gap is within seed noise -> stop and write the comparative paper.

Usage:
    ../.venv/bin/python tfim_smoke.py [cache.npz] [n_seeds] [W]
    defaults: tfim_corr_cache.npz  15  0.5
"""
import sys
import numpy as np
import torch
import torch.nn as nn

import run_experiment as R

CACHE = sys.argv[1] if len(sys.argv) > 1 else "tfim_corr_cache.npz"
N_SEEDS = int(sys.argv[2]) if len(sys.argv) > 2 else 15
W = float(sys.argv[3]) if len(sys.argv) > 3 else 0.5

d = np.load(CACHE)
Xraw = d["X"].astype("float32")                        # (Nsamp, 2, L, L)
L = int(d["L"]) if "L" in d else int(round((Xraw.shape[-1])))
X = Xraw.reshape(len(Xraw), -1).astype("float32")
h = d["h"].astype("float32")
R.D = X.shape[1]
Xall = torch.tensor(X)

# --- data-driven critical point: per-h mean of the <ZZ> (ch0) and <XX> (ch1) maps; the crossover
#     h* is where <ZZ> - <XX> changes sign. Critical band = |h - h*| <= W. ---
hu = np.unique(h)
zz = np.array([Xraw[h == hv, 0].mean() for hv in hu])
xx = np.array([Xraw[h == hv, 1].mean() for hv in hu])
diff = zz - xx
sign_change = np.where(np.diff(np.sign(diff)) != 0)[0]
if len(sign_change):
    i = sign_change[0]                                 # linear interp of the zero crossing
    hstar = float(hu[i] - diff[i] * (hu[i + 1] - hu[i]) / (diff[i + 1] - diff[i]))
else:
    hstar = float(hu[np.argmin(np.abs(diff))])

print(f"[{CACHE}]  X={X.shape}  D={R.D}  L={L}x{L}  h: {len(hu)} values in "
      f"[{h.min():g},{h.max():g}]  var={float(Xall.var()):.4f}  seeds={N_SEEDS}")
print(f"measured crossover  h* = {hstar:.3f}   critical band = [{hstar-W:.2f}, {hstar+W:.2f}]  (W={W})\n")

PHASES = [("ordered", lambda a: a < hstar - W),
          ("critical", lambda a: np.abs(a - hstar) <= W),
          ("disordered", lambda a: a > hstar + W)]


def MLPEncoder(N):
    return nn.Sequential(nn.Linear(R.D, 32), nn.ReLU(), nn.Linear(32, N), nn.Tanh())


decoders = {"hybrid": R.quantum_decoder, "matched": R.matched_classical_decoder}
acc = {N: {p: {"base": [], "hybrid": [], "matched": [], "gap": []} for p, _ in PHASES}
      for N in (2, 4)}

for seed in range(N_SEEDS):
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(Xall), generator=g).numpy()
    ntr = int(0.8 * len(Xall))
    tr, te = perm[:ntr], perm[ntr:]
    Xtr, Xte = Xall[tr], Xall[te]
    htr, hte = h[tr], h[te]
    mu_h = {hv: Xtr[htr == hv].mean(0) for hv in np.unique(htr)}
    pred_perh = torch.stack([mu_h[hv] for hv in hte])

    for N in (2, 4):
        trained = {}
        for name, df in decoders.items():
            torch.manual_seed(seed)                    # same init seed for both decoders
            enc, dec = MLPEncoder(N), df(N)
            R.train(enc, dec, Xtr, Xte, epochs=40)
            enc.eval(); dec.eval()
            trained[name] = nn.Sequential(enc, dec)
        with torch.no_grad():
            for pname, sel in PHASES:
                m = sel(hte)
                if m.sum() == 0:
                    continue
                base = float(((Xte[m] - pred_perh[m]) ** 2).mean())
                hyb = float(((trained["hybrid"](Xte[m]) - Xte[m]) ** 2).mean())
                mat = float(((trained["matched"](Xte[m]) - Xte[m]) ** 2).mean())
                a = acc[N][pname]
                a["base"].append(base); a["hybrid"].append(hyb)
                a["matched"].append(mat); a["gap"].append(hyb - mat)
    print(f"seed {seed} done", flush=True)

print()
for N in (2, 4):
    print(f"=== N={N} : test MSE by phase, mean +/- std over {N_SEEDS} seeds (lower better) ===")
    print(f"{'phase':>12}{'base':>16}{'hybrid':>16}{'matched':>16}{'q-c gap':>18}")
    for pname, _ in PHASES:
        a = acc[N][pname]
        if not a["gap"]:
            continue
        ms = lambda key: (lambda v: f"{v.mean():.4f}+/-{v.std():.4f}")(np.array(a[key]))
        gv = np.array(a["gap"])
        nneg = int((gv < 0).sum())
        print(f"{pname:>12}{ms('base'):>16}{ms('hybrid'):>16}{ms('matched'):>16}"
              f"{f'{gv.mean():+.4f}+/-{gv.std():.4f}':>18}  [neg {nneg}/{len(gv)}]")
    cg = np.array(acc[N]["critical"]["gap"])
    if len(cg):
        nneg = int((cg < 0).sum()); frac = nneg / len(cg)
        confirmed = (cg.mean() + cg.std() < 0) and (frac >= 0.8)
        print(f"  -> CRITICAL gap = {cg.mean():+.4f} +/- {cg.std():.4f}   "
              f"neg {nneg}/{len(cg)} ({frac:.0%})")
        print(f"     PRE-REGISTERED verdict (mean+std<0 AND neg>=80%): "
              f"{'*** ADVANTAGE CONFIRMED ***' if confirmed else 'within noise -> NO advantage'}")
    print()

print("If neither N confirms, the critical advantage is seed noise at this lattice/size.")

# dump per-seed/per-phase arrays so tfim_plots.py can render the result figures (#10, #11)
gap = {N: {p: np.array(acc[N][p]["gap"]) for p, _ in PHASES} for N in (2, 4)}
np.savez("tfim_smoke_results.npz", Ns=np.array([2, 4]),
         phases=np.array([p for p, _ in PHASES]), hstar=hstar, gap=gap, allow_pickle=True)
print("saved per-seed results -> tfim_smoke_results.npz  (feed to tfim_plots.py)")
