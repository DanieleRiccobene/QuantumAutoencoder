"""Merge the full-dataset validation results (classical arm + 4 quantum jobs,
2026-07-14/15 campaign) into the final comparison: table, CSV, and a two-panel
publication figure (test MSE vs epoch, N=8 / N=10).

EEG-DCT is excluded from the figure: it keeps a sparse code of hundreds of DCT
coefficients, so it is not rate-comparable with the N-dim latent systems.

Usage: ../.venv/bin/python plot_full_validation.py   (from har/)
"""
import csv
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
FIGDIR = os.path.join(HERE, "..", "figures")

with open(os.path.join(HERE, "hist_full_classical.json")) as f:
    C = json.load(f)
Q = {}
for enc in ("cnn", "aae"):
    for N in (8, 10):
        with open(os.path.join(HERE, f"hist_full_quantum-{enc}_N{N}.json")) as f:
            Q[(enc, N)] = json.load(f)

FLOOR = C["floor"]
D = 256

# fixed series order = palette adjacency order (CVD-validated); color follows entity
SERIES = [
    ("CAAE (conv)",        "#2a78d6", lambda N: C[f"caae_N{N}"]["test_mse"]),
    ("AAE (deep FC)",      "#008300", lambda N: C[f"aae_N{N}"]["test_mse"]),
    ("quantum (CNN enc.)", "#e87ba4", lambda N: Q[("cnn", N)]["test_mse"]),
    ("quantum (AAE enc.)", "#eda100", lambda N: Q[("aae", N)]["test_mse"]),
]

INK, MUTED, GRID, AXIS = "#52514e", "#898781", "#e1e0d9", "#c3c2b7"

fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0), sharey=True)
for ax, N in zip(axes, (8, 10)):
    for label, color, get in SERIES:
        curve = get(N)
        ax.plot(range(1, len(curve) + 1), curve, color=color, lw=1.8, label=label)
    ax.axvline(60, color=AXIS, lw=0.8, ls=(0, (2, 3)))
    ax.text(58, 0.155, "8-bit QAT", color=MUTED, fontsize=7, ha="right", va="top")
    ax.set_yscale("log")
    # clip the AAE quantization transient (peaks ~1e2, visibly off-scale);
    # the comparison band is what the figure is for
    ax.set_ylim(5e-3, 0.2)
    ax.set_title(f"N = {N}  ({D // N}$\\times$ compression)", fontsize=9, color=INK)
    ax.set_xlabel("epoch", fontsize=8, color=INK)
    ax.grid(True, which="major", color=GRID, lw=0.5)
    ax.tick_params(labelsize=7, colors=MUTED)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
axes[0].set_ylabel("test MSE", fontsize=8, color=INK)

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8,
           frameon=False, bbox_to_anchor=(0.5, -0.06))
fig.tight_layout()

os.makedirs(FIGDIR, exist_ok=True)
for ext in ("pdf", "png"):
    out = os.path.join(FIGDIR, f"har_fig_full_validation.{ext}")
    fig.savefig(out, bbox_inches="tight", dpi=200)
    print(f"Saved -> {out}")

rows = [("system", "N", "final_test_mse")]
for label, _, get in SERIES:
    for N in (8, 10):
        rows.append((label, N, f"{get(N)[-1]:.5f}"))
rows.append(("EEG-DCT (not rate-comparable)", "-", f"{C['eegdct']['final_mse']:.5f}"))
rows.append(("mean-floor", "-", f"{FLOOR:.5f}"))
with open(os.path.join(HERE, "results_full_validation.csv"), "w", newline="") as f:
    csv.writer(f).writerows(rows)
print("Saved -> results_full_validation.csv\n")

print(f"{'system':<32}{'N=8':>10}{'N=10':>10}")
print("-" * 52)
for label, _, get in SERIES:
    print(f"{label:<32}{get(8)[-1]:>10.5f}{get(10)[-1]:>10.5f}")
print(f"{'mean-floor':<32}{FLOOR:>10.5f}{FLOOR:>10.5f}")
