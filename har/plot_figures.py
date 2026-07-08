"""Publication figures for the HAR study, generated from the run CSVs (no hardcoded data).

  ../.venv/bin/python plot_figures.py     # -> ../figures/CLS_har_fig_ptq_vs_qat.pdf

Figures:
  CLS_har_fig_ptq_vs_qat.pdf   PTQ vs fair QAT at N=4/8 -- the low-bit "quantum robustness"
                               is a PTQ artifact erased (and reversed) by QAT. Paper Fig 2.

Reads the CSVs produced by quantize_eval.py (`quant` at 5 seeds, and `quant --qat`), so
regenerate those first. Draws the predict-the-mean floor (transmit-nothing baseline).
The rate-distortion-frontier figure was dropped from the paper set (fixed-payload numbers
are quoted in the README text instead).

NOTE: the earlier hardcoded single-seed plots (payload_vs_mse, qubit_scaling,
parameter_efficiency) were removed on purpose: their numbers came from a 1-seed quick run and
their "quantum advantage" narrative did not survive the QAT / trivial-baseline / total-param
checks (see README, Results 2-4).
"""

import os
import csv
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUTPUT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "figures"))
HERE = os.path.dirname(os.path.abspath(__file__))
os.makedirs(OUTPUT_DIR, exist_ok=True)

plt.rcParams.update({
    "font.size": 12,
    "axes.labelsize": 13,
    "axes.titlesize": 14,
    "legend.fontsize": 11,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "lines.linewidth": 2.5,
    "lines.markersize": 8
})


def _mean_floor():
    """Predict-the-train-mean MSE on the fixed test set (the transmit-NOTHING baseline)."""
    import run_experiment as R
    Xtr_pool, Xte = R.load_d256()
    return float(((Xte - Xtr_pool.mean(0, keepdim=True)) ** 2).mean())


def _load_quant_csv(path):
    rows = list(csv.DictReader(open(os.path.join(HERE, path))))
    for r in rows:
        for k in ("N", "bits", "payload_bits"):
            r[k] = int(r[k])
        for k in ("mse_mean", "mse_std"):
            r[k] = float(r[k])
    return rows


def _series(rows, decoder, N):
    s = sorted((r for r in rows if r["decoder"] == decoder and r["N"] == N), key=lambda r: r["bits"])
    return (np.array([r["bits"] for r in s]), np.array([r["mse_mean"] for r in s]),
            np.array([r["mse_std"] for r in s]))


def _load_sweep(tag=""):
    """Full-precision reconstruction MSE per N (hybrid/matched/pure), from the sweep table."""
    path = os.path.join(HERE, f"results_sweep_table{tag}.csv")
    out = {}
    for r in csv.DictReader(open(path)):
        N = int(r["N"])
        out[N] = {d: (float(r[f"{d}_mean"]), float(r[f"{d}_std"]))
                  for d in ("hybrid", "matched", "pure")}
    return out


def _load_baselines_fullprec(tag=""):
    """Per-N highest-rate (≈ full precision) MSE for each literature baseline, from
    results_baselines.csv: BottleFit-style = 8-bit QAT; FrankenSplit-style = its highest
    measured bits/latent point per N; physio-VAE-style = its single (collapsed) point.
    Returns {label: {N: (mse_mean, mse_std)}}. Empty if the CSV is absent."""
    path = os.path.join(HERE, f"results_baselines{tag}.csv")
    if not os.path.exists(path):
        return {}
    rows = list(csv.DictReader(open(path)))
    def best(key):                       # per N, keep the highest-rate (lowest-distortion) point
        d = {}
        for r in rows:
            if r["baseline"] != key:
                continue
            N, bpl = int(r["N"]), float(r["bits_per_latent"])
            if N not in d or bpl > d[N][2]:
                d[N] = (float(r["mse_mean"]), float(r["mse_std"]), bpl)
        return {N: (m, s) for N, (m, s, _) in d.items()}
    return {
        "BottleFit-style (classical, QAT)":   best("bottlefit_style_matched_qat"),
        "FrankenSplit-style (variational)":   best("frankensplit_style"),
        "physio-VAE-style (λ=0.1, collapsed)": best("physio_vae_style"),
    }


def plot_fullprec_parity(tag=""):
    """Full-precision reconstruction MSE vs compression ratio: this repo's hybrid/classical/
    pure decoders alongside the three split-computing baselines at their highest tested rate.
    Legend below the axes; `matched` shown as 'classical'; no mean-floor line (the collapsed
    physio-VAE curve already marks that level). `tag` selects the dataset's CSVs/figure."""
    import run_experiment as R
    sweep, baselines = _load_sweep(tag), _load_baselines_fullprec(tag)
    Ns = sorted(sweep)
    comp = {N: R.D // N for N in Ns}
    series = [
        ("hybrid (quantum decoder)", "#1f77b4", "o", {N: sweep[N]["hybrid"] for N in Ns}),
        ("classical (this repo)",    "#ff7f0e", "s", {N: sweep[N]["matched"] for N in Ns}),
        ("pure (no middle block)",   "#7f8c8d", "^", {N: sweep[N]["pure"] for N in Ns}),
    ]
    for label, (color, marker) in {
            "BottleFit-style (classical, QAT)":   ("#2ca02c", "D"),
            "FrankenSplit-style (variational)":   ("#9467bd", "v"),
            "physio-VAE-style (λ=0.1, collapsed)": ("#8c564b", "P")}.items():
        if baselines.get(label):
            series.append((label, color, marker, baselines[label]))
    fig, ax = plt.subplots(figsize=(8, 5.2))
    for label, color, marker, data in series:
        xs = [comp[N] for N in Ns if N in data]
        ys = [data[N][0] for N in Ns if N in data]
        es = [data[N][1] for N in Ns if N in data]
        ax.errorbar(xs, ys, yerr=es, fmt=marker + "-", color=color, capsize=3, label=label)
    ax.set_xscale("log", base=2)
    ax.set_xticks([comp[N] for N in Ns])
    ax.get_xaxis().set_major_formatter(plt.FuncFormatter(lambda v, _: f"{int(v)}×"))
    ax.set_yscale("log")
    ax.set_xlabel("compression ratio (D / N)")
    ax.set_ylabel("reconstruction MSE, log scale (lower is better)")
    ax.set_title("Full-precision reconstruction: this repo vs. split-computing baselines")
    ax.grid(alpha=0.3, which="both")
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    out = os.path.join(OUTPUT_DIR, f"CLS_results_hybrid{tag}.pdf")
    plt.savefig(out, format="pdf", bbox_inches="tight"); plt.close()
    print(f"Generated -> {out}")


def _load_quant_table(tag="", qat=False):
    """Rate-distortion points: {(decoder, N): [(bits, mse_mean, mse_std), ...]}. `qat=True`
    reads the quantization-aware table (results_quant_table<tag>_qat.csv) instead of PTQ."""
    out = defaultdict(list)
    suffix = "_qat" if qat else ""
    for r in csv.DictReader(open(os.path.join(HERE, f"results_quant_table{tag}{suffix}.csv"))):
        out[(r["decoder"], int(r["N"]))].append(
            (float(r["bits"]), float(r["mse_mean"]), float(r["mse_std"])))
    return out


def _load_baselines_rd(tag=""):
    """Literature-baseline rate-distortion points: {(baseline, N): [(bpl, mse, std), ...]}.
    Skips eegdct_style (no bottleneck N -- not comparable in per-N panels). Empty if absent."""
    out = defaultdict(list)
    p = os.path.join(HERE, f"results_baselines{tag}.csv")
    if not os.path.exists(p):
        return out
    for r in csv.DictReader(open(p)):
        if r["baseline"] == "eegdct_style":
            continue
        out[(r["baseline"], int(r["N"]))].append(
            (float(r["bits_per_latent"]), float(r["mse_mean"]), float(r["mse_std"])))
    return out


def plot_rd_allN_with_baselines(tag=""):
    """Rate-distortion across N (paper Fig 1) with the literature baselines overlaid: this
    repo's hybrid, classical and bounded control (PTQ, results_quant_table.csv) plus
    BottleFit-/FrankenSplit-/physio-VAE-style (results_baselines.csv). Legend below the
    panels; `matched` shown as 'classical'; x ticks at the integer bit levels tested; no
    mean-floor line (the physio-VAE point at 0 bits already marks that level). `tag` selects
    the dataset's CSVs/figure."""
    import run_experiment as R
    quant, base = _load_quant_table(tag), _load_baselines_rd(tag)
    # (label, color, marker, store, key)
    series = [
        ("hybrid (this repo)",                 "#1f77b4", "o", quant, "hybrid"),
        ("classical (this repo)",              "#ff7f0e", "s", quant, "matched"),
        ("bounded control (this repo)",        "#7f8c8d", "X", quant, "bounded"),
        ("BottleFit-style (classical, QAT)",   "#2ca02c", "D", base,  "bottlefit_style_matched_qat"),
        ("FrankenSplit-style (variational)",   "#9467bd", "v", base,  "frankensplit_style"),
        ("physio-VAE-style (λ=0.1)",           "#8c564b", "P", base,  "physio_vae_style"),
    ]
    N_VALUES = sorted({N for (_, N) in quant})
    tick_bits = sorted({int(b) for store in (quant, base) for pts in store.values()
                        for b, _, _ in pts if float(b).is_integer()})
    n = len(N_VALUES)
    fig, axes = plt.subplots(1, n, figsize=(3.3 * n, 4.2), sharey=True, squeeze=False)
    axes = list(axes[0])
    for ax, N in zip(axes, N_VALUES):
        for label, color, marker, store, key in series:
            pts = sorted(store.get((key, N), []), key=lambda t: -t[0])
            if not pts:
                continue
            ax.errorbar([p[0] for p in pts], [p[1] for p in pts], yerr=[p[2] for p in pts],
                        marker=marker, capsize=3, color=color, label=label,
                        linestyle="none" if len(pts) == 1 else "-")
        ax.set_yscale("log")
        ax.set_xticks(tick_bits)
        ax.invert_xaxis()
        ax.set_title(f"N={N} ({R.D // N}×)")
        ax.set_xlabel("bits / latent")
        ax.grid(alpha=.3, which="both")
    axes[0].set_ylabel("reconstruction MSE, log scale (lower is better)")
    seen = {}                                    # one legend entry per label, figure-level
    for ax in axes:
        for h, l in zip(*ax.get_legend_handles_labels()):
            seen.setdefault(l, h)
    fig.legend(seen.values(), seen.keys(), loc="lower center",
               ncol=min(3, len(seen)), frameon=False)
    fig.suptitle("Rate-distortion across N: this repo's decoders and split-computing baselines")
    fig.tight_layout(rect=(0, 0.1, 1, 0.96))
    out = os.path.join(OUTPUT_DIR, f"CLS_results_quantization_allN{tag}.pdf")
    plt.savefig(out, format="pdf", bbox_inches="tight"); plt.close()
    print(f"Generated -> {out}")


def plot_rd_allN_qat(tag=""):
    """QAT rate-distortion across N: the autoencoder trained AT each bit-width (not quantized
    post-hoc), classical (matched) vs hybrid (quantum) decoder. One panel per N, MSE vs
    bits/latent over all tested bits; legend below the panels; `matched` shown as 'classical';
    x ticks at the bit levels tested. Reads results_quant_table<tag>_qat.csv."""
    import run_experiment as R
    quant = _load_quant_table(tag, qat=True)
    series = [("hybrid (quantum decoder, QAT)", "#1f77b4", "o", "hybrid"),
              ("classical (matched decoder, QAT)", "#ff7f0e", "s", "matched")]
    N_VALUES = sorted({N for (_, N) in quant})
    tick_bits = sorted({int(b) for pts in quant.values() for b, _, _ in pts})
    n = len(N_VALUES)
    fig, axes = plt.subplots(1, n, figsize=(3.3 * n, 4.2), sharey=True, squeeze=False)
    axes = list(axes[0])
    for ax, N in zip(axes, N_VALUES):
        for label, color, marker, key in series:
            pts = sorted(quant.get((key, N), []), key=lambda t: -t[0])
            if not pts:
                continue
            ax.errorbar([p[0] for p in pts], [p[1] for p in pts], yerr=[p[2] for p in pts],
                        marker=marker, capsize=3, color=color, label=label)
        ax.set_yscale("log")
        ax.set_xticks(tick_bits)
        ax.invert_xaxis()
        ax.set_title(f"N={N} ({R.D // N}×)")
        ax.set_xlabel("bits / latent")
        ax.grid(alpha=.3, which="both")
    axes[0].set_ylabel("reconstruction MSE, log scale (lower is better)")
    seen = {}
    for ax in axes:
        for h, l in zip(*ax.get_legend_handles_labels()):
            seen.setdefault(l, h)
    fig.legend(seen.values(), seen.keys(), loc="lower center",
               ncol=min(2, len(seen)), frameon=False)
    fig.suptitle("Quantization-aware training: classical vs hybrid decoder across N")
    fig.tight_layout(rect=(0, 0.09, 1, 0.96))
    out = os.path.join(OUTPUT_DIR, f"CLS_results_quantization_allN{tag}_qat.pdf")
    plt.savefig(out, format="pdf", bbox_inches="tight"); plt.close()
    print(f"Generated -> {out}")


def plot_ptq_vs_qat_reveal(floor):
    """PTQ vs fair QAT (the low-bit 'quantum robustness' is a PTQ artifact erased by QAT)."""
    ptq, qat = _load_quant_csv("results_quant_table.csv"), _load_quant_csv("results_quant_table_qat.csv")
    col = {"hybrid": "#2c6fbb", "matched": "#c0392b", "bounded": "#7f8c8d"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    for ax, N in zip(axes, (4, 8)):
        for dec in ("hybrid", "matched", "bounded"):
            b, m, sd = _series(ptq, dec, N)
            if len(b):
                ax.errorbar(b, m, yerr=sd, fmt="o-", color=col[dec], capsize=3, label=f"{dec} (PTQ)")
        for dec in ("hybrid", "matched"):
            b, m, sd = _series(qat, dec, N)
            if len(b):
                ax.errorbar(b, m, yerr=sd, fmt="s--", color=col[dec], mfc="white", capsize=3,
                            label=f"{dec} (QAT+warmup)")
        ax.axhline(floor, ls=":", color="#333333", lw=1.5, label="predict-the-mean (0 bits)")
        ax.set_yscale("log"); ax.set_xlabel("bits per latent"); ax.set_title(f"N={N}")
        ax.grid(alpha=0.3, which="both"); ax.invert_xaxis()
    axes[0].set_ylabel("held-out MSE (log)"); axes[0].legend(fontsize=8)
    fig.suptitle("HAR: low-bit 'quantum robustness' is a PTQ artifact -- fair QAT erases it", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = os.path.join(OUTPUT_DIR, "CLS_har_fig_ptq_vs_qat.pdf")
    plt.savefig(out, format="pdf", bbox_inches="tight"); plt.close()
    print(f"Generated -> {out}")


if __name__ == "__main__":
    print("Generating publication plots from the run CSVs...")
    plot_fullprec_parity()
    plot_rd_allN_with_baselines()
    floor = _mean_floor()
    plot_ptq_vs_qat_reveal(floor)
    print("Done. PDFs saved to the 'figures' directory.")
