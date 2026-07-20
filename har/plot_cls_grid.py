"""Paper-A figures and tables, driven ENTIRELY by results_cls_grid.csv (rerun any time;
`--dataset mitbih` picks the tagged CSV/figure names).

  plot_rd(protocol)     rate-distortion panels, one per N: the six grid systems at that
                        protocol + the FrankenSplit-style variational curve, with the
                        predict-the-mean floor (dashed) and the per-N PCA floor (dotted).
                        -> figures/CLS_grid_rd_<protocol>[tag].pdf
  plot_frontier(proto)  the engineer's map: for every payload budget N*b, the best MSE each
                        system reaches with (N, b) chosen freely at that budget.
                        -> figures/CLS_grid_frontier_<protocol>[tag].pdf
                           + results_frontier_<protocol>[tag].csv (winner per budget)
  failsoft_table()      unannounced degradation: systems trained at full precision forced to
                        2/1 bits at runtime (PTQ rows) vs the same systems RETRAINED at that
                        width (QAT rows) vs the detect-and-fallback control (mean floor).
                        -> results_failsoft[tag].csv + .tex (booktabs, N=8) + stdout

Usage (from har/):  ../.venv/bin/python plot_cls_grid.py [--dataset mitbih]
"""

import argparse
import csv
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import run_experiment as R

_HERE = os.path.dirname(os.path.abspath(__file__))
_FIGDIR = os.path.join(_HERE, "..", "figures")

# system -> (reader-facing label, color, marker). Color follows the DECODER family,
# fill follows the ENCODER (FC = filled, CNN = open) so both axes read at a glance.
SERIES = {
    "fc_matched":  ("shallow dec (FC enc)",  "#ff7f0e", "o", True),
    "cnn_matched": ("shallow dec (CNN enc)", "#ff7f0e", "s", False),
    "fc_deepfc":   ("deep-FC dec (FC enc)",  "#2ca02c", "o", True),
    "cnn_deepfc":  ("deep-FC dec (CNN enc)", "#2ca02c", "s", False),
    "fc_conv":     ("conv dec (FC enc)",     "#1f77b4", "o", True),
    "cnn_conv":    ("conv dec (CNN enc)",    "#1f77b4", "s", False),
}
VAR_STYLE = ("FrankenSplit-style (variational)", "#9467bd", "^")


def _load(tag=""):
    """Aggregate rows split into: grid (system x N x bits x protocol), variational,
    and the two floors. Skips eegdct (not rate-comparable, CSV-only)."""
    path = os.path.join(_HERE, f"results_cls_grid{tag}.csv")
    grid, var, pca, floor = [], [], {}, None
    for r in csv.DictReader(open(path)):
        if r["system"] == "mean_floor":
            floor = float(r["mse_mean"])
        elif r["system"] == "pca_floor":
            pca[int(r["N"])] = float(r["mse_mean"])
        elif r["system"] == "fs_variational":
            var.append(dict(N=int(r["N"]), bits=float(r["bits"]),
                            mse=float(r["mse_mean"]), std=float(r["mse_std"])))
        elif r["system"] in SERIES and r["bits"] != "fp":
            grid.append(dict(system=r["system"], N=int(r["N"]), bits=int(r["bits"]),
                             protocol=r["protocol"], mse=float(r["mse_mean"]),
                             std=float(r["mse_std"])))
        elif r["system"] in SERIES and r["bits"] == "fp":
            grid.append(dict(system=r["system"], N=int(r["N"]), bits="fp",
                             protocol="fp", mse=float(r["mse_mean"]),
                             std=float(r["mse_std"])))
    return grid, var, pca, floor


def _style(sy):
    label, color, marker, filled = SERIES[sy]
    return dict(label=label, color=color, marker=marker,
                mfc=color if filled else "white")


def plot_rd(tag="", protocol="qat"):
    """Rate-distortion panels, one per N — redesigned for legibility: THREE decoder
    families (FC-encoder variants; FC/CNN parity is a text finding), bits as ordered
    categories, shaded 'below the linear wall' band, floors labelled inline on the last
    panel. The variational baseline is NOT drawn (its rate axis is measured bits from the
    KL, not the uniform-quantizer grid — it lives in the CSV and the text)."""
    grid, _, pca, floor = _load(tag)
    rows = [r for r in grid if r["protocol"] == protocol]
    if not rows:
        print(f"(rd {protocol}: no rows yet)")
        return
    Ns = sorted({r["N"] for r in rows})
    bits_order = sorted({r["bits"] for r in rows}, reverse=True)
    xpos = {b: i for i, b in enumerate(bits_order)}
    fam_sys = {f[0] for f in _FAMILIES}
    lo = 0.85 * min(min(r["mse"] for r in rows if r["system"] in fam_sys),
                    min(pca[N] for N in Ns))
    hi = 1.3 * floor
    fig, axes = plt.subplots(1, len(Ns), figsize=(2.4 * len(Ns) + 1.0, 3.0),
                             sharey=True, squeeze=False)
    axes = list(axes[0])
    for k, (ax, N) in enumerate(zip(axes, Ns)):
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(_AXIS)
        ax.tick_params(colors=_MUTED, labelsize=8)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=_GRID, lw=0.6)
        data = {(r["system"], r["bits"]): r for r in rows if r["N"] == N}
        ax.axhspan(lo, pca[N], color=_GRID, alpha=0.45, lw=0)
        ax.axhline(pca[N], ls=(0, (1, 1.5)), color=_INK2, lw=1.1)
        ax.axhline(floor, ls=(0, (4, 2)), color=_MUTED, lw=1.0)
        for sy, label, color in _FAMILIES:
            pts = [data[(sy, b)] for b in bits_order if (sy, b) in data]
            if pts:
                ax.errorbar([xpos[r["bits"]] for r in pts], [r["mse"] for r in pts],
                            yerr=[r["std"] for r in pts], color=color, lw=2.0,
                            marker="o", ms=4, capsize=2, elinewidth=0.8, label=label)
        ax.set_yscale("log")
        ax.set_ylim(lo, hi)
        last = k == len(axes) - 1
        ax.set_xlim(-0.3, len(bits_order) - 1 + (1.9 if last else 0.45))
        ax.set_xticks(list(xpos.values()))
        ax.set_xticklabels([str(b) for b in bits_order])
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(plt.NullFormatter())
        ax.set_title(f"N={N}  ({R.D // N}×)", fontsize=9, color=_INK, loc="left")
        ax.set_xlabel("bits / latent", fontsize=8, color=_INK2)
        if last:                                   # inline reference labels, once
            x_lab = len(bits_order) - 0.75
            ax.text(x_lab, pca[N], " linear wall\n (PCA floor)", fontsize=6.5,
                    color=_INK2, va="center")
            ax.text(x_lab, floor, " transmit\n nothing", fontsize=6.5,
                    color=_MUTED, va="center")
    axes[0].set_ylabel("reconstruction MSE (log)", fontsize=8, color=_INK2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    os.makedirs(_FIGDIR, exist_ok=True)
    out = os.path.join(_FIGDIR, f"CLS_grid_rd_{protocol}{tag}.pdf")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved -> {out}")


def plot_frontier(tag="", protocol="qat"):
    """Fixed-payload frontier: at each total budget B = N*b the engineer picks (N, b)
    freely -- plot min MSE per system per budget, and record the per-budget winner."""
    grid, var, pca, floor = _load(tag)
    rows = [r for r in grid if r["protocol"] == protocol]
    if not rows:
        print(f"(frontier {protocol}: no rows yet)")
        return
    budgets = sorted({r["N"] * r["bits"] for r in rows})
    best = defaultdict(dict)     # system -> {budget: (mse, N, bits)}  (drives the CSV)
    for r in rows:
        b = r["N"] * r["bits"]
        cur = best[r["system"]].get(b)
        if cur is None or r["mse"] < cur[0]:
            best[r["system"]][b] = (r["mse"], r["N"], r["bits"])
    # figure: one envelope per DECODER FAMILY (min over both encoders and all (N,b) at
    # that budget) -- 3 readable lines instead of 6 near-duplicates
    fam_of = {"fc_matched": 0, "cnn_matched": 0, "fc_deepfc": 1, "cnn_deepfc": 1,
              "fc_conv": 2, "cnn_conv": 2}
    env = [dict() for _ in _FAMILIES]
    for r in rows:
        b, fam = r["N"] * r["bits"], fam_of[r["system"]]
        if b not in env[fam] or r["mse"] < env[fam][b]:
            env[fam][b] = r["mse"]
    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(_AXIS)
    ax.tick_params(colors=_MUTED, labelsize=8)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=_GRID, lw=0.6)
    for (sy, label, color), e in zip(_FAMILIES, env):
        pts = sorted(e.items())
        run = []                                   # operational frontier: an engineer with
        for b, m in pts:                           # budget B may use ANY payload <= B, so
            run.append((b, min(m, run[-1][1]) if run else m))   # take the running minimum
        ax.plot([p[0] for p in run], [p[1] for p in run], color=color, lw=2.0,
                marker="o", ms=4, label=label)
    ax.axhline(floor, ls=(0, (4, 2)), color=_MUTED, lw=1.0)
    ax.text(budgets[-1] * 1.12, floor, "transmit\nnothing", fontsize=6.5,
            color=_MUTED, va="center")
    ax.set_xscale("log", base=2)
    ax.set_xticks(budgets)
    ax.get_xaxis().set_major_formatter(plt.FuncFormatter(
        lambda v, _: f"{int(v)}\n({int(v) // 8} B)" if v % 8 == 0 and v >= 8
        else f"{int(v)}"))
    ax.get_xaxis().set_minor_formatter(plt.NullFormatter())
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_xlabel("payload budget N×b — bits (bytes) per window", fontsize=8, color=_INK2)
    ax.set_ylabel("best MSE at that budget (log)", fontsize=8, color=_INK2)
    ax.set_title(f"Fixed-payload frontier ({protocol.upper()}): pick (N, b) freely",
                 fontsize=9, color=_INK, loc="left")
    ax.legend(fontsize=8, frameon=False, loc="upper right")
    fig.tight_layout()
    os.makedirs(_FIGDIR, exist_ok=True)
    out = os.path.join(_FIGDIR, f"CLS_grid_frontier_{protocol}{tag}.pdf")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved -> {out}")
    # winner per budget -> CSV + stdout
    path = os.path.join(_HERE, f"results_frontier_{protocol}{tag}.csv")
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["payload_bits", "winner", "N", "bits", "mse", "below_mean_floor"])
        print(f"\n  frontier {protocol.upper()}: payload -> winner (N, b)  MSE")
        for b in budgets:
            cands = [(v[b][0], sy, v[b][1], v[b][2]) for sy, v in best.items() if b in v]
            if not cands:
                continue
            mse, sy, N, bits = min(cands)
            w.writerow([b, sy, N, bits, f"{mse:.5f}",
                        int(floor is not None and mse < floor)])
            print(f"    {b:>4} b -> {sy:<12} (N={N}, {bits}b)  {mse:.5f}")
    print(f"Saved -> {path}")


def failsoft_table(tag="", N_show=8):
    """Unannounced-degradation table: FP-trained systems forced to 2/1 bits at runtime
    (= the PTQ rows) vs the same systems retrained at that width (QAT rows) vs the
    detect-and-fallback control (predict-the-mean)."""
    grid, _, _, floor = _load(tag)
    get = lambda sy, N, b, proto: next((r["mse"] for r in grid if r["system"] == sy
                                        and r["N"] == N and r["bits"] == b
                                        and r["protocol"] == proto), None)
    Ns = sorted({r["N"] for r in grid if r["protocol"] == "qat"})
    path = os.path.join(_HERE, f"results_failsoft{tag}.csv")
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["system", "N", "fp", "ptq_2b_unannounced", "ptq_1b_unannounced",
                    "qat_2b_retrained", "qat_1b_retrained"])
        for N in Ns:
            for sy in SERIES:
                vals = [get(sy, N, "fp", "fp"), get(sy, N, 2, "ptq"), get(sy, N, 1, "ptq"),
                        get(sy, N, 2, "qat"), get(sy, N, 1, "qat")]
                w.writerow([sy, N] + [f"{v:.5f}" if v is not None else "" for v in vals])
        w.writerow(["mean_fallback_(detect)", "any", "", f"{floor:.5f}", f"{floor:.5f}",
                    f"{floor:.5f}", f"{floor:.5f}"])
    print(f"Saved -> {path}")
    # booktabs for the paper (N = N_show), plus a readable stdout table
    tex = os.path.join(_HERE, f"results_failsoft{tag}.tex")
    with open(tex, "w") as f:
        f.write("\\begin{tabular}{lrrrrr}\n\\toprule\n"
                "system & FP & 2b forced & 1b forced & 2b QAT & 1b QAT \\\\\n\\midrule\n")
        for sy in SERIES:
            vals = [get(sy, N_show, "fp", "fp"), get(sy, N_show, 2, "ptq"),
                    get(sy, N_show, 1, "ptq"), get(sy, N_show, 2, "qat"),
                    get(sy, N_show, 1, "qat")]
            cells = " & ".join(f"{v:.4f}" if v is not None else "--" for v in vals)
            f.write(f"{SERIES[sy][0]} & {cells} \\\\\n")
        f.write(f"\\midrule\ndetect + mean fallback & \\multicolumn{{5}}{{c}}{{{floor:.4f}}}"
                " \\\\\n\\bottomrule\n\\end{tabular}\n")
    print(f"Saved -> {tex}")
    print(f"\n  fail-soft @ N={N_show} (FP-trained, forced low-bit at runtime; "
          f"mean fallback {floor:.4f}):")
    print(f"    {'system':<14}{'FP':>9}{'2b forced':>11}{'1b forced':>11}"
          f"{'2b QAT':>9}{'1b QAT':>9}")
    for sy in SERIES:
        vals = [get(sy, N_show, "fp", "fp"), get(sy, N_show, 2, "ptq"),
                get(sy, N_show, 1, "ptq"), get(sy, N_show, 2, "qat"),
                get(sy, N_show, 1, "qat")]
        cells = "".join(f"{v:>11.4f}" if v is not None else f"{'--':>11}" for v in vals[1:3])
        cells2 = "".join(f"{v:>9.4f}" if v is not None else f"{'--':>9}"
                         for v in (vals[0], *vals[3:]))
        print(f"    {sy:<14}{cells2[:9]}{cells}{cells2[9:]}")


def plot_encoder_cost(tag=""):
    """Objective-B view on the grid: full-precision MSE vs encoder FLOPs (log-log), one
    point per (system, N), N annotated. FLOPs/params via baseline_splitcompute's
    _encoder_cost (Gilbert et al.'s convention), so the axis matches the AAE paper's.
    -> figures/CLS_grid_encoder_cost[tag].pdf + results_encoder_cost_grid[tag].csv"""
    import baseline_splitcompute as B
    grid, _, _, floor = _load(tag)
    enc_of = {"fc": B.AAEEncoder, "cnn": R.CNNEncoder}
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    out_rows = []
    for sy in SERIES:
        pts = sorted((r for r in grid if r["system"] == sy and r["protocol"] == "fp"),
                     key=lambda r: r["N"])
        if not pts:
            continue
        xs, ys, es = [], [], []
        for r in pts:
            params, fl = B._encoder_cost(enc_of[sy.split("_")[0]](r["N"]))
            xs.append(fl); ys.append(r["mse"]); es.append(r["std"])
            out_rows.append([sy, r["N"], params, fl, f"{r['mse']:.5f}", f"{r['std']:.5f}"])
        ax.errorbar(xs, ys, yerr=es, capsize=3, lw=1.4, **_style(sy))
        for x_, y_, r in zip(xs, ys, pts):
            ax.annotate(f"N={r['N']}", (x_, y_), fontsize=6,
                        textcoords="offset points", xytext=(3, 3))
    if floor:
        ax.axhline(floor, ls="--", color="k", lw=0.9, alpha=0.6,
                   label="predict-the-mean (0 bits)")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("encoder FLOPs per compression (log, lower is cheaper)")
    ax.set_ylabel("full-precision MSE (log, lower is better)")
    ax.set_title("Fidelity vs encoder cost (grid systems, 5 seeds)")
    ax.grid(alpha=.3, which="both")
    ax.legend(fontsize=8, frameon=False, ncol=2)
    fig.tight_layout()
    os.makedirs(_FIGDIR, exist_ok=True)
    out = os.path.join(_FIGDIR, f"CLS_grid_encoder_cost{tag}.pdf")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved -> {out}")
    path = os.path.join(_HERE, f"results_encoder_cost_grid{tag}.csv")
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["system", "N", "enc_params", "enc_flops", "mse_mean", "mse_std"])
        w.writerows(out_rows)
    print(f"Saved -> {path}")


# --- paper Fig 1 design tokens (dataviz reference palette, light mode, fixed slot order) ---
_INK, _INK2, _MUTED = "#0b0b0b", "#52514e", "#898781"
_GRID, _AXIS = "#e1e0d9", "#c3c2b7"
_FAMILIES = [  # 3 decoder families, FC-encoder variant (the stable one); slots 1-3
    ("fc_matched", "shallow (linear)", "#2a78d6"),
    ("fc_deepfc",  "deep FC",          "#1baf7a"),
    ("fc_conv",    "conv",             "#eda100"),
]


def plot_boundary(N_show=8):
    """PAPER Fig 1 -- the thesis in one glance, redesigned for legibility: THREE decoder
    families (FC-encoder variants only; FC vs CNN parity is a text finding, not 6 lines),
    bits as evenly-spaced ordered categories, direct labels at line ends, inline-labelled
    reference lines, shaded 'below the linear wall' band. Left: HAR (deep decoders enter
    the band). Right: MIT-BIH ECG (nobody does). -> figures/CLS_boundary_har_vs_mitbih.pdf"""
    panels = []
    for tag, title in (("", "UCI HAR (inertial)"), ("_mitbih", "MIT-BIH (ECG)")):
        try:
            grid, _, pca, floor = _load(tag)
        except FileNotFoundError:
            print(f"(boundary figure skipped: results_cls_grid{tag}.csv missing)")
            return
        panels.append((title, grid, pca[N_show], floor))
    bits_order = [8, 2, 1]
    xpos = {b: i for i, b in enumerate(bits_order)}
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0))
    for ax, (title, grid, pca_f, mean_f) in zip(axes, panels):
        ax.set_facecolor("white")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(_AXIS)
        ax.tick_params(colors=_MUTED, labelsize=8)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=_GRID, lw=0.6)
        rows = {(r["system"], r["bits"]): r for r in grid
                if r["protocol"] == "qat" and r["N"] == N_show}
        lo = min(r["mse"] for r in rows.values()) * 0.82
        hi = mean_f * 1.25
        ax.axhspan(lo, pca_f, color=_GRID, alpha=0.45, lw=0)   # "below the linear wall"
        ax.axhline(pca_f, ls=(0, (1, 1.5)), color=_INK2, lw=1.2)
        ax.axhline(mean_f, ls=(0, (4, 2)), color=_MUTED, lw=1.0)
        ax.text(2.42, pca_f, "linear wall\n(PCA floor)", fontsize=6.5, color=_INK2,
                va="center")
        ax.text(2.42, mean_f, "transmit\nnothing", fontsize=6.5, color=_MUTED,
                va="center")
        for sy, label, color in _FAMILIES:
            pts = [rows[(sy, b)] for b in bits_order if (sy, b) in rows]
            xs = [xpos[r["bits"]] for r in pts]
            ax.errorbar(xs, [r["mse"] for r in pts], yerr=[r["std"] for r in pts],
                        color=color, lw=2.0, marker="o", ms=4.5, capsize=2,
                        elinewidth=0.8, label=label)
        ax.set_yscale("log")
        ax.set_xlim(-0.25, 3.15)
        ax.set_ylim(lo, hi)
        ax.set_xticks(list(xpos.values()))
        ax.set_xticklabels([f"{b}" for b in bits_order])
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(plt.NullFormatter())
        ax.set_title(f"{title} — N={N_show} ({R.D // N_show}× compression)",
                     fontsize=9, color=_INK, loc="left")
        ax.set_xlabel("bits per latent value  (payload shrinks →)",
                      fontsize=8, color=_INK2)
    # takeaway annotations, in ink (not series color)
    axes[0].text(0.04, 0.10, "deep decoders reconstruct\nbetter than ANY linear method",
                 transform=axes[0].transAxes, fontsize=7.5, color=_INK2, style="italic")
    axes[1].text(0.04, 0.10, "quasi-linear signal:\nno decoder beats the wall",
                 transform=axes[1].transAxes, fontsize=7.5, color=_INK2, style="italic")
    axes[0].set_ylabel("reconstruction MSE (log)", fontsize=8, color=_INK2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.10, 1, 1))
    os.makedirs(_FIGDIR, exist_ok=True)
    out = os.path.join(_FIGDIR, "CLS_boundary_har_vs_mitbih.pdf")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved -> {out}")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default=None, choices=["har", "mitbih"])
    a = p.parse_args()
    if a.dataset:
        R.DATASET = a.dataset
    tag = R.dataset_tag()
    for proto in ("qat", "ptq"):
        plot_rd(tag, proto)
        plot_frontier(tag, proto)
    failsoft_table(tag)
    plot_encoder_cost(tag)
    if not tag:                       # paper Fig 1 needs BOTH datasets' CSVs
        plot_boundary()


if __name__ == "__main__":
    main()
