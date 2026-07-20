"""Latent quantization on the 8x8 digits image case: PTQ vs fair QAT+warmup, hybrid vs matched.
Now reports BOTH metrics:
  * reconstruction MSE (pixel fidelity), and
  * DOWNSTREAM ACCURACY -- a reference classifier trained on the CLEAN original digits, then
    evaluated (frozen) on each decoder's RECONSTRUCTION at each bit-width. This is the
    application-relevant 'compression for machines' metric: does the task survive the
    compress->transmit->reconstruct pipeline, not just how pretty the pixels are.

Mirrors har/quantize_eval.py::quant() but on images with a flatten-MLP encoder. The honest test
is PTQ *and* QAT side by side (on HAR the low-bit 'quantum robustness' was a PTQ artifact erased
by fair QAT).

    ../.venv/bin/python digits_quantize.py            # paper run (N=4,6,8 ; 3 seeds ; 40 ep)
    ../.venv/bin/python digits_quantize.py --quick    # smoke (N=4,8 ; 1 seed ; 12 ep ; bits 2,1)

UAN framing: the latent (N values x b bits = N*b bits/sample) is what crosses the acoustic link;
the surface station ultimately wants to CLASSIFY, so downstream accuracy is what matters there.
"""
import sys
import os
from collections import defaultdict
import numpy as np
import torch
import torch.nn as nn
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression

import run_experiment as R

FIGDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")
os.makedirs(FIGDIR, exist_ok=True)
QUICK = "--quick" in sys.argv


def _intlist(flag, default):
    if flag in sys.argv:
        i = sys.argv.index(flag) + 1
        vals = []
        while i < len(sys.argv) and not sys.argv[i].startswith("--"):
            vals.append(int(sys.argv[i])); i += 1
        return vals or default
    return default


N_VALUES = _intlist("--N", [4, 8] if QUICK else [4, 6, 8])     # e.g. --N 6 8 10 12 14
PTQ_BITS = [4, 2, 1] if QUICK else [8, 4, 3, 2, 1]
QAT_BITS = [2, 1]
SEEDS = list(range(_intlist("--nseeds", [1] if QUICK else [3])[0]))
EPOCHS = 12 if QUICK else 40

dig = load_digits()
X = (dig.images.astype("float32") / 8.0 - 1.0).reshape(len(dig.images), -1)   # [-1,1], D=64
y = dig.target
R.D = X.shape[1]
Xall = torch.tensor(X)
DEC = {"hybrid": R.quantum_decoder, "matched": R.matched_classical_decoder}
print(f"[digits-quant] D={R.D} N={N_VALUES} PTQ_bits={PTQ_BITS} QAT_bits={QAT_BITS} "
      f"seeds={SEEDS} epochs={EPOCHS}  (+ downstream accuracy)\n")


def MLPEncoder(n):
    return nn.Sequential(nn.Linear(R.D, 32), nn.ReLU(), nn.Linear(32, n), nn.Tanh())


def quantize(z, bits):
    lv = 2 ** bits
    return torch.round((torch.clamp(z, -1, 1) + 1) / 2 * (lv - 1)) / (lv - 1) * 2 - 1


def evaluate(enc, dec, Xte, yte, bits, clf):
    """MSE and downstream accuracy of dec(quantize(enc(Xte))) at `bits` (None = full precision)."""
    with torch.no_grad():
        z = enc(Xte)
        zq = quantize(z, bits) if bits is not None else z
        rec = dec(zq)
        mse = float(((rec - Xte) ** 2).mean())
        acc = float((clf.predict(rec.numpy()) == yte).mean())
    return mse, acc


mse_r, acc_r = defaultdict(list), defaultdict(list)
ref_acc = []                                            # classifier accuracy on CLEAN test digits
for s in SEEDS:
    g = torch.Generator().manual_seed(s)
    perm = torch.randperm(len(Xall), generator=g).numpy()
    ntr = int(0.8 * len(Xall))
    tr, te = perm[:ntr], perm[ntr:]
    Xtr, Xte = Xall[tr], Xall[te]
    ytr, yte = y[tr], y[te]
    # frozen reference classifier: trained on CLEAN originals (train split), reused for all decoders
    clf = LogisticRegression(max_iter=2000).fit(Xtr.numpy(), ytr)
    ref_acc.append(float((clf.predict(Xte.numpy()) == yte).mean()))

    for N in N_VALUES:
        for dn, df in DEC.items():
            # PTQ: train once at full precision, sweep bits at eval
            torch.manual_seed(s)
            enc, dec = MLPEncoder(N), df(N)
            R.train(enc, dec, Xtr, Xte, EPOCHS)
            enc.eval(); dec.eval()
            for b in PTQ_BITS:
                m, ac = evaluate(enc, dec, Xte, yte, b, clf)
                mse_r[("ptq", dn, N, b)].append(m); acc_r[("ptq", dn, N, b)].append(ac)
            # QAT: fresh model trained AT each bit-width (with warmup), scored there
            for b in QAT_BITS:
                torch.manual_seed(s)
                enc, dec = MLPEncoder(N), df(N)
                R.train_qat(enc, dec, Xtr, Xte, EPOCHS, bits=b)   # trains in place
                enc.eval(); dec.eval()
                m, ac = evaluate(enc, dec, Xte, yte, b, clf)
                mse_r[("qat", dn, N, b)].append(m); acc_r[("qat", dn, N, b)].append(ac)
            print(f"  [seed {s} N={N} {dn}] done", flush=True)

REF = float(np.mean(ref_acc))


def ms(d, key):
    a = np.array(d[key]); return a.mean(), a.std()


# ---- table ----
print(f"\nreference classifier on CLEAN test digits: acc = {REF:.3f}\n")
print(f"{'mode':<5}{'dec':<8}{'N':>3}{'bits':>5}{'payload':>9}{'MSE':>9}{'acc':>8}")
for mode in ("ptq", "qat"):
    for dn in DEC:
        for N in N_VALUES:
            for b in (PTQ_BITS if mode == "ptq" else QAT_BITS):
                m = ms(mse_r, (mode, dn, N, b))[0]; ac = ms(acc_r, (mode, dn, N, b))[0]
                print(f"{mode:<5}{dn:<8}{N:>3}{b:>5}{N*b:>7} b{m:>9.4f}{ac:>8.3f}")

# ---- CSV (both metrics) ----
tag = "_quick" if QUICK else ""
import csv
with open(f"digits_quant_table{tag}.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["mode", "decoder", "N", "bits", "payload_bits",
                "mse_mean", "mse_std", "acc_mean", "acc_std", "ref_acc"])
    for mode in ("ptq", "qat"):
        for dn in DEC:
            for N in N_VALUES:
                for b in (PTQ_BITS if mode == "ptq" else QAT_BITS):
                    mm, msd = ms(mse_r, (mode, dn, N, b))
                    am, asd = ms(acc_r, (mode, dn, N, b))
                    w.writerow([mode, dn, N, b, N * b, f"{mm:.5f}", f"{msd:.5f}",
                                f"{am:.5f}", f"{asd:.5f}", f"{REF:.5f}"])
print(f"Saved -> digits_quant_table{tag}.csv")

# ---- figures: MSE and ACCURACY, each PTQ (solid) vs QAT (dashed), hybrid vs matched, panel per N
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
COL = {"hybrid": "#2c6fbb", "matched": "#c0392b"}


def panel_fig(metric, ylabel, title, fname, logy, refline=None):
    fig, axes = plt.subplots(1, len(N_VALUES), figsize=(3.6 * len(N_VALUES), 4.2), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, N in zip(axes, N_VALUES):
        for dn in DEC:
            yp = [ms(metric, ("ptq", dn, N, b))[0] for b in PTQ_BITS]
            ep = [ms(metric, ("ptq", dn, N, b))[1] for b in PTQ_BITS]
            ax.errorbar(PTQ_BITS, yp, yerr=ep, fmt="o-", color=COL[dn], capsize=3, label=f"{dn} (PTQ)")
            yq = [ms(metric, ("qat", dn, N, b))[0] for b in QAT_BITS]
            eq = [ms(metric, ("qat", dn, N, b))[1] for b in QAT_BITS]
            ax.errorbar(QAT_BITS, yq, yerr=eq, fmt="s--", color=COL[dn], mfc="white", capsize=3,
                        label=f"{dn} (QAT+warmup)")
        if refline is not None:
            ax.axhline(refline, ls=":", color="gray", lw=1, label="clean-input ref")
        if logy:
            ax.set_yscale("log")
        ax.set_xlabel("bits per latent"); ax.set_title(f"N={N}"); ax.invert_xaxis()
        ax.grid(alpha=0.3, which="both")
    axes[0].set_ylabel(ylabel); axes[0].legend(fontsize=8)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(os.path.join(FIGDIR, fname), bbox_inches="tight"); plt.close(fig)
    print(f"saved -> figures/{fname}")


panel_fig(mse_r, "held-out MSE (log)",
          "8x8 digits: latent quantization, PTQ vs fair QAT (reconstruction MSE)",
          f"digits_fig_ptq_vs_qat{tag}.pdf", logy=True)
panel_fig(acc_r, "downstream accuracy",
          f"8x8 digits: downstream classification accuracy on reconstructions (ref={REF:.2f})",
          f"digits_fig_accuracy{tag}.pdf", logy=False, refline=REF)


# ---- gap-vs-N at a fixed (low) bit-depth: the "does the 1-bit gap grow with N?" figure ----
def gap_vs_N_fig(bit=1):
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    a_mse, a_acc, a_gap = axes
    for dn in DEC:
        for mode, ls, mk in (("ptq", "-", "o"), ("qat", "--", "s")):
            ym = [ms(mse_r, (mode, dn, N, bit))[0] for N in N_VALUES]
            ya = [ms(acc_r, (mode, dn, N, bit))[0] for N in N_VALUES]
            ea = [ms(acc_r, (mode, dn, N, bit))[1] for N in N_VALUES]
            a_mse.plot(N_VALUES, ym, ls, marker=mk, color=COL[dn], mfc="white" if mode == "qat" else COL[dn],
                       label=f"{dn} ({mode.upper()})")
            a_acc.errorbar(N_VALUES, ya, yerr=ea, fmt=mk + ls, color=COL[dn],
                           mfc="white" if mode == "qat" else COL[dn], capsize=3, label=f"{dn} ({mode.upper()})")
    # accuracy gap (matched - hybrid): >0 means classical wins; does it grow with N?
    for mode, ls, mk in (("ptq", "-", "o"), ("qat", "--", "s")):
        gap = [ms(acc_r, (mode, "matched", N, bit))[0] - ms(acc_r, (mode, "hybrid", N, bit))[0] for N in N_VALUES]
        a_gap.plot(N_VALUES, gap, ls, marker=mk, color="#444", mfc="white" if mode == "qat" else "#444",
                   label=f"{mode.upper()}")
    a_acc.axhline(REF, ls=":", color="gray", lw=1, label="clean ref")
    a_acc.axhline(0.1, ls="-", color="k", lw=0.6, alpha=0.4)            # 10-class chance
    a_gap.axhline(0, color="k", lw=0.8)
    a_mse.set_title(f"MSE at {bit}-bit"); a_mse.set_ylabel("MSE")
    a_acc.set_title(f"accuracy at {bit}-bit"); a_acc.set_ylabel("downstream accuracy"); a_acc.set_ylim(0, 1)
    a_gap.set_title(f"accuracy gap (matched - hybrid) at {bit}-bit\n>0 = classical wins")
    a_gap.set_ylabel("accuracy gap")
    for ax in axes:
        ax.set_xlabel("N (qubits / latent size)"); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.suptitle(f"8x8 digits: {bit}-bit/latent vs N  (does the quantum gap grow with N?)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(os.path.join(FIGDIR, f"digits_fig_gap_vs_N_{bit}bit{tag}.pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"saved -> figures/digits_fig_gap_vs_N_{bit}bit{tag}.pdf")


if len(N_VALUES) >= 2 and 1 in QAT_BITS:
    gap_vs_N_fig(bit=1)
