"""Frozen-encoder swap: SAME encoder for every decoder, so the comparison isolates the
DECODER alone. The main sweep (run_experiment.py) is a SYSTEM-level comparison: each decoder
gets its own co-trained encoder (same architecture, different weights), which answers "which
system do I deploy?" but leaves open the sharper question "at IDENTICAL latent input, does the
quantum decoder add anything?" -- flagged as future work in PAPER_OUTLINE.md (Threats to
validity). This script answers it.

Protocol, per seed and per bottleneck N:
  1. DONOR   train a full system end-to-end at full precision (R.train), exactly as in the
             sweep. The donor decoder determines WHOSE latent geometry the encoder learned,
             so we run BOTH directions (donor='matched' and donor='hybrid') -- declaring the
             asymmetry instead of hiding it.
  2. FREEZE  encoder.eval(); precompute the latents z for the train pool and the test set.
  3. SWAP    train each decoder (hybrid = VQC, matched = classical N->N; both FRESH inits,
             identical init seed across donors) ALONE on the frozen (z, x) pairs, same
             optimizer/schedule/epochs as R.train.
  4. EVAL    held-out MSE at full precision AND under PTQ of the frozen latent at BITS
             levels -- same uniform quantizer and bit grid as results_quant_table.csv, so
             the numbers are directly comparable to the co-trained PTQ curves.

The donor system's own end-to-end MSE is recorded too (decoder='donor_cotrained') as the
reference: a swapped-in decoder can at best match it at full precision.

Usage:
  ../.venv/bin/python frozen_encoder_swap.py --quick        # smoke test (~minutes)
  ../.venv/bin/python frozen_encoder_swap.py                # full grid (paper protocol)
  ../.venv/bin/python frozen_encoder_swap.py --seeds 0 1 2 --epochs 120 --donors matched

Outputs: results_frozen_swap.csv, figures/CLS_results_frozen_swap.pdf
"""

import argparse
import csv
import os
import warnings
from collections import defaultdict

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "8")        # cap threads BEFORE numpy/torch import
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
torch.set_num_threads(8)

import run_experiment as R

warnings.filterwarnings("ignore")

_HERE = os.path.dirname(os.path.abspath(__file__))
_FIGDIR = os.path.join(_HERE, "..", "figures")

# donor decoders (co-trained with the encoder) and swapped-in decoders (trained on the
# frozen latent). Same two families in both roles: the fair hybrid-vs-matched comparison.
DONORS = {"matched": R.matched_classical_decoder, "hybrid": R.quantum_decoder}
SWAPPED = {"hybrid": R.quantum_decoder, "matched": R.matched_classical_decoder}


def _quantize_ptq(z, bits):
    """Uniform b-bit quantizer on [-1,1] -- identical to quantize_eval's PTQ grid."""
    lv = 2 ** bits
    return torch.round((torch.clamp(z, -1, 1) + 1) / 2 * (lv - 1)) / (lv - 1) * 2 - 1


def train_decoder_frozen(decoder, Ztr, Xtr, epochs):
    """Train ONLY the decoder on precomputed (z, x) pairs -- the encoder is frozen and not
    even in the graph. Mirrors R.train (Adam + cosine, MSE, same LR/BATCH) so the swapped
    decoders get the same optimization budget as their co-trained counterparts."""
    opt = torch.optim.Adam(decoder.parameters(), lr=R.LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.MSELoss()
    n = len(Ztr)
    for _ in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, R.BATCH):
            idx = perm[i:i + R.BATCH]
            opt.zero_grad()
            loss = loss_fn(decoder(Ztr[idx]), Xtr[idx])
            loss.backward()
            opt.step()
        sched.step()


def _export_csv(rows, fname="results_frozen_swap.csv"):
    path = os.path.join(_HERE, fname)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["donor", "decoder", "N", "bits", "mse_mean", "mse_std"])
        for (donor, dec, N, bits), vals in sorted(rows.items(), key=lambda kv: (
                kv[0][0], kv[0][1], kv[0][2], str(kv[0][3]))):
            a = np.array(vals)
            w.writerow([donor, dec, N, bits, f"{a.mean():.5f}", f"{a.std():.5f}"])
    print(f"Saved -> {path}")


# figure naming: `matched` is labelled "classical" everywhere a reader sees it
_LABELS = {"hybrid": ("hybrid (VQC, frozen encoder)", "#1f77b4", "d"),
           "matched": ("classical (frozen encoder)", "#ff7f0e", "o")}
_DONOR_NAME = {"matched": "classical", "hybrid": "hybrid"}


def _plot(csv_name="results_frozen_swap.csv", fname="CLS_results_frozen_swap.pdf"):
    """Figure rebuilt from results_frozen_swap.csv (`--plot-only` restyles without
    retraining). One row of panels per donor, one panel per N; ONE curve per decoder over
    the bit levels actually tested (the full-precision values stay in the CSV -- plotting
    them at a fake x position joined two regimes into one unreadable curve). The donor
    system's co-trained full-precision MSE is the dotted reference line. Legend BELOW the
    panels, never on the axes."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        os.makedirs(_FIGDIR, exist_ok=True)
        rows = list(csv.DictReader(open(os.path.join(_HERE, csv_name))))
        for r in rows:
            r["N"] = int(r["N"])
            r["mse_mean"], r["mse_std"] = float(r["mse_mean"]), float(r["mse_std"])
        donors = sorted({r["donor"] for r in rows})
        N_VALUES = sorted({r["N"] for r in rows})
        BITS = sorted({int(r["bits"]) for r in rows if r["bits"] != "fp"})
        fig, axes = plt.subplots(len(donors), len(N_VALUES),
                                 figsize=(3.4 * len(N_VALUES), 3.5 * len(donors)),
                                 sharey=True, squeeze=False)
        for r_i, donor in enumerate(donors):
            for c_i, N in enumerate(N_VALUES):
                ax = axes[r_i][c_i]
                for dec, (label, color, marker) in _LABELS.items():
                    pts = sorted([r for r in rows
                                  if r["donor"] == donor and r["decoder"] == dec
                                  and r["N"] == N and r["bits"] != "fp"],
                                 key=lambda r: -int(r["bits"]))
                    if not pts:
                        continue
                    ax.errorbar([int(p["bits"]) for p in pts], [p["mse_mean"] for p in pts],
                                yerr=[p["mse_std"] for p in pts], marker=marker, capsize=3,
                                color=color, label=label)
                ref = [r for r in rows if r["donor"] == donor and r["N"] == N
                       and r["decoder"] == "donor_cotrained"]
                if ref:
                    ax.axhline(ref[0]["mse_mean"], ls=":", color="#2ca02c", lw=1.4,
                               label="donor system (co-trained, full precision)")
                ax.set_yscale("log")
                ax.set_xticks(BITS)
                ax.invert_xaxis()
                ax.set_title(f"encoder from {_DONOR_NAME.get(donor, donor)} | "
                             f"N={N} ({R.D // N}×)")
                ax.grid(alpha=.3, which="both")
                if r_i == len(donors) - 1:
                    ax.set_xlabel("bits / latent")
            axes[r_i][0].set_ylabel("reconstruction MSE (log)")
        seen = {}                                    # one legend entry per label, figure-level
        for ax in fig.axes:
            for h, l in zip(*ax.get_legend_handles_labels()):
                seen.setdefault(l, h)
        fig.legend(seen.values(), seen.keys(), loc="lower center",
                   ncol=min(3, len(seen)), frameon=False)
        fig.suptitle("Frozen-encoder swap: same latent, different decoders")
        fig.tight_layout(rect=(0, 0.08, 1, 0.95))
        out = os.path.join(_FIGDIR, fname)
        fig.savefig(out, bbox_inches="tight")
        print(f"Saved -> {out}")
    except Exception as e:
        print(f"(plot skipped: {e})")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", type=int, nargs="+")
    p.add_argument("--epochs", type=int)
    p.add_argument("--donors", nargs="+", choices=list(DONORS), default=list(DONORS))
    p.add_argument("--bits", type=int, nargs="+")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--plot-only", action="store_true",
                    help="regenerate the figure from results_frozen_swap.csv, no training")
    a = p.parse_args()

    if a.plot_only:
        _plot()
        return

    N_VALUES = [4, 8] if a.quick else R.N_VALUES
    SEEDS = a.seeds or ([0] if a.quick else [0, 1, 2, 3, 4])
    EPOCHS = a.epochs or (10 if a.quick else R.EPOCHS)
    BITS = a.bits or ([4, 1] if a.quick else [8, 4, 3, 2, 1])

    Xtr_pool, Xte = R.load_d256()
    floor = float(((Xte - Xtr_pool.mean(0, keepdim=True)) ** 2).mean())
    print(f"[frozen_encoder_swap] N={N_VALUES} donors={a.donors} seeds={SEEDS} "
          f"epochs={EPOCHS} bits={BITS} mean-floor={floor:.5f}\n")

    rows = defaultdict(list)   # (donor, decoder, N, bits) -> [mse per seed]
    for seed in SEEDS:
        Xtr = Xtr_pool          # full pool, as in the sweep (per-seed variation = init + shuffle)
        for N in N_VALUES:
            for donor in a.donors:
                torch.manual_seed(seed)              # identical encoder init across donors
                enc = R.EdgeEncoder(N)
                donor_mse = R.train(enc, DONORS[donor](N), Xtr, Xte, EPOCHS)
                rows[(donor, "donor_cotrained", N, "fp")].append(donor_mse)
                enc.eval()
                with torch.no_grad():                # freeze: latents computed once
                    Ztr, Zte = enc(Xtr), enc(Xte)
                for dec_name, dfn in SWAPPED.items():
                    torch.manual_seed(seed)          # identical decoder init across donors
                    dec = dfn(N)
                    train_decoder_frozen(dec, Ztr, Xtr, EPOCHS)
                    dec.eval()
                    with torch.no_grad():
                        rows[(donor, dec_name, N, "fp")].append(
                            float(F.mse_loss(dec(Zte), Xte)))
                        for b in BITS:
                            rows[(donor, dec_name, N, b)].append(
                                float(F.mse_loss(dec(_quantize_ptq(Zte, b)), Xte)))
                swapped = ", ".join(f"{d}={rows[(donor, d, N, 'fp')][-1]:.4f}"
                                    for d in SWAPPED)
                print(f"[seed {seed} N={N:>2} donor={donor:>7}] "
                      f"cotrained={donor_mse:.4f} | swapped FP: {swapped}", flush=True)

    # compact summary: FP and lowest bit level, hybrid vs classical on the SAME latent
    # (`matched` internally, displayed as "classical" like everywhere reader-facing)
    lo = min(BITS)
    print(f"\n{'donor':>8}{'N':>4} | {'hybrid FP':>10}{'classic FP':>11} | "
          f"{f'hybrid {lo}b':>10}{f'classic {lo}b':>12}")
    print("-" * 62)
    for donor in a.donors:
        for N in N_VALUES:
            cells = [np.mean(rows[(donor, d, N, b)])
                     for b in ("fp", lo) for d in ("hybrid", "matched")]
            print(f"{donor:>8}{N:>4} | {cells[0]:>10.4f}{cells[1]:>11.4f} | "
                  f"{cells[2]:>10.4f}{cells[3]:>11.4f}")

    _export_csv(rows)
    _plot()                                  # figure is rebuilt from the CSV just written


if __name__ == "__main__":
    main()
