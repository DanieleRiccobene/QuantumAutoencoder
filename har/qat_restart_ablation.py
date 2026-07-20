"""Paper Fig: the QAT LR-restart transient (artifact (a) in the checklist story).

Two IDENTICAL systems (single-FC encoder + deep-FC decoder, N=8, 8-bit QAT, full HAR pool,
seed 0, 120 epochs, 50% warmup) differing in ONE scalar: the LR restart when the quantizer
switches on. restart_scale=1.0 (the historical protocol) explodes at the first quantized
epoch (test MSE 0.007 -> ~1e2) and never fully recovers (final ~0.029, i.e. "4x worse than
the conv decoder"); 0.1 (the 'gentle' schedule, paper protocol) shows no transient (final
~0.0070). The 2026-07-14 campaign's AAE numbers were entirely this artifact.

Reruns the two arms only if hist_qat_restart_ablation.json is absent (~20 s on 5 threads),
then plots from the JSON -- like every paper figure, data-driven and restylable.

    ../.venv/bin/python qat_restart_ablation.py   # -> figures/CLS_qat_restart_transient.pdf
"""
import json
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "5")
import torch

import run_experiment as R
import baseline_splitcompute as B

torch.set_num_threads(5)

_HERE = os.path.dirname(os.path.abspath(__file__))
_FIGDIR = os.path.join(_HERE, "..", "figures")
HIST = os.path.join(_HERE, "hist_qat_restart_ablation.json")
N, BITS, EPOCHS, SEED = 8, 8, 120, 0

if not os.path.exists(HIST):
    Xtr, Xte = R.load_d256()
    curves = {}
    for scale in (1.0, 0.1):
        torch.manual_seed(SEED)
        log = []
        final = R.train_qat(B.AAEEncoder(N), B.AAEDecoder(N), Xtr, Xte, EPOCHS, bits=BITS,
                            restart_scale=scale, epoch_log=log)
        curves[f"{scale:g}"] = log
        print(f"scale={scale:g}: final={final:.5f}  peak={max(log):.3f}", flush=True)
    with open(HIST, "w") as f:
        json.dump({"N": N, "bits": BITS, "epochs": EPOCHS, "seed": SEED,
                   "warmup_epochs": int(0.5 * EPOCHS), "curves": curves}, f)
    print(f"Saved -> {HIST}")

d = json.load(open(HIST))
warm = d["warmup_epochs"]
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(6.2, 3.6))
x = range(1, d["epochs"] + 1)
ax.plot(x, d["curves"]["1"], color="#d62728", lw=1.8,
        label="full LR restart (restart_scale = 1.0)")
ax.plot(x, d["curves"]["0.1"], color="#2ca02c", lw=1.8,
        label="gentle restart (0.1, paper protocol)")
ax.axvline(warm + 0.5, color="#888888", ls=(0, (2, 2)), lw=1)
ax.text(warm + 2, 20, "quantizer on", fontsize=8, color="#666666")
ax.axhline(0.01562, ls="--", color="k", lw=0.9, alpha=0.6,
           label="predict-the-mean floor")
peak = max(d["curves"]["1"])
ax.annotate(f"peak {peak:.0f}", (warm + 1, peak), fontsize=8,
            textcoords="offset points", xytext=(6, -2))
ax.set_yscale("log")
ax.set_xlabel("epoch")
ax.set_ylabel("held-out MSE at 8 bits (log)")
ax.set_title(f"One scalar inverts the ranking: QAT LR restart "
             f"(deep-FC decoder, N={d['N']}, seed {d['seed']})", fontsize=10)
ax.grid(alpha=.3, which="both")
ax.legend(fontsize=8, frameon=False)
fig.tight_layout()
os.makedirs(_FIGDIR, exist_ok=True)
out = os.path.join(_FIGDIR, "CLS_qat_restart_transient.pdf")
fig.savefig(out, bbox_inches="tight")
print(f"Saved -> {out}")
