"""Evaluation experiments for the hybrid quantum-classical autoencoder.

This single eval script covers all evaluation experiments. Models/training/data are imported from
run_experiment.py (the shared core); every figure is written to ../figures/ as vector PDF.

  python quantize_eval.py quant      # latent quantization / rate-distortion (PTQ; --qat for QAT)
  python quantize_eval.py noise      # channel-noise robustness (additive latent noise)
  python quantize_eval.py parameff   # parameter-efficiency Pareto at N=8
  python quantize_eval.py hardware   # HARDWARE-FAITHFUL comparison: analytic vs finite-shot read-out,
                                     #   N-sweep, multi-seed, + param-matched controls -> results_hardware.csv

Flags:  --encoder cnn|gru   --quick   --epochs E   --seeds S [S ...]   --shots S [S ...] (hardware)
"""

import argparse
import os
import time
import warnings
from collections import defaultdict
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "8")        # cap threads BEFORE numpy/torch import
import numpy as np
import torch
import torch.nn as nn
torch.set_num_threads(8)

import run_experiment as R

warnings.filterwarnings("ignore")

# all figures go to OurFramework/figures/ as vector PDF (keeps the repo PNG-free)
_FIGDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")


def _figpdf(name):
    """Map a (possibly .png) figure name to figures/<stem>.pdf."""
    os.makedirs(_FIGDIR, exist_ok=True)
    return os.path.join(_FIGDIR, os.path.splitext(os.path.basename(str(name)))[0] + ".pdf")


def _ms(d, k):
    a = np.array(d[k])
    return a.mean(), a.std()


# -------------------- quant: latent quantization / rate-distortion --------------------
def quant(a):
    N_VALUES = a.N or ([4, 8] if a.quick else [2, 4, 6, 8, 10])   # --N to scope (e.g. 4 8 12 16)
    BITS = a.bits or ([4, 1] if a.quick else [8, 4, 3, 2, 1])   # --bits to scope (e.g. QAT at [2 1])
    SEEDS = a.seeds or ([0] if a.quick else [0, 1, 2])
    EPOCHS = a.epochs or (5 if a.quick else 50)
    decoders = {"hybrid": R.quantum_decoder, "matched": R.matched_classical_decoder}
    if getattr(a, "control", False):
        decoders["bounded"] = R.bounded_classical_decoder   # F4 bounded-gain control (cos/sin map)
    Xtr_pool, Xte = R.load_d256()
    # transmit-NOTHING baseline: the cloud predicts the train mean. Any (N, b) point above this
    # line is worse than silence -- every rate-distortion figure must show it.
    floor = float(((Xte - Xtr_pool.mean(0, keepdim=True)) ** 2).mean())
    print(f"[quant] encoder={R.ENCODER_KIND} N={N_VALUES} bits={BITS} seeds={SEEDS} "
          f"mean-floor={floor:.5f}\n")

    def quantize(z, bits):
        lv = 2 ** bits
        return torch.round((torch.clamp(z, -1, 1) + 1) / 2 * (lv - 1)) / (lv - 1) * 2 - 1

    res = defaultdict(list)
    for s in SEEDS:
        rng = np.random.default_rng(s)
        Xtr = Xtr_pool[rng.integers(0, len(Xtr_pool), R.N_TRAIN)]
        for N in N_VALUES:
            for dn, df in decoders.items():
                if a.qat:
                    # quantization-AWARE: a fresh model trained AT each bit-width, scored there
                    for b in BITS:
                        torch.manual_seed(s)
                        enc, dec = R.EdgeEncoder(N), df(N)
                        res[(dn, N, b)].append(R.train_qat(enc, dec, Xtr, Xte, EPOCHS, bits=b))
                else:
                    # post-training quantization: train once at full precision, sweep bits at eval
                    torch.manual_seed(s)
                    enc, dec = R.EdgeEncoder(N), df(N)
                    R.train(enc, dec, Xtr, Xte, EPOCHS)
                    enc.eval(); dec.eval()
                    with torch.no_grad():
                        z = enc(Xte)
                        for b in BITS:
                            res[(dn, N, b)].append(float(((dec(quantize(z, b)) - Xte) ** 2).mean()))
                print(f"  [seed {s} N={N} {dn}{' QAT' if a.qat else ''}] done", flush=True)

    print(f"\n{'dec':<8}{'N':>3}{'bits':>5}{'payload':>9}{'MSE':>10}")
    for dn in decoders:
        for N in N_VALUES:
            for b in BITS:
                print(f"{dn:<8}{N:>3}{b:>5}{N * b:>7} b{_ms(res, (dn, N, b))[0]:>10.4f}")
    qtag = "_qat" if a.qat else ""             # PTQ vs QAT suffix; R.dataset_tag() isolates the dataset
    # paper artifacts: the full CSV always; the all-N rate-distortion figure only for PTQ
    # (it is paper Fig 1 -- the QAT comparison figure is plot_figures.py's ptq_vs_qat, from
    # the CSVs; per-N/gap-vs-N/QAT-tagged figures were dropped from the paper set on purpose)
    _export_quant_csv(res, decoders, N_VALUES, BITS,
                      f"results_quant_table{R.dataset_tag()}{qtag}.csv")
    # rate-distortion figure over all N and bits, CSV-driven (delegated to plot_figures):
    #   PTQ -> hybrid/classical/bounded + literature baselines (paper Fig 1)
    #   QAT -> classical vs hybrid, both trained AT each bit-width (the autoencoder learns to
    #          operate at b bits, not quantized post-hoc)
    try:
        if a.qat:
            from plot_figures import plot_rd_allN_qat
            plot_rd_allN_qat(R.dataset_tag())
        else:
            from plot_figures import plot_rd_allN_with_baselines
            plot_rd_allN_with_baselines(R.dataset_tag())
    except Exception as e:
        print(f"(rate-distortion all-N plot skipped: {e})")


# -------------------- noise: channel-noise robustness --------------------
def noise(a):
    N_VALUES = [4, 8] if a.quick else [4, 6, 8, 10]
    SIGMAS = [0.0, 0.2] if a.quick else [0.0, 0.05, 0.1, 0.2, 0.4]
    SEEDS = a.seeds or ([0] if a.quick else [0, 1, 2])
    EPOCHS = a.epochs or (5 if a.quick else 50)
    decoders = {"hybrid": R.quantum_decoder, "matched": R.matched_classical_decoder}
    if getattr(a, "control", False):
        decoders["bounded"] = R.bounded_classical_decoder   # F4 bounded-gain control (cos/sin map)
    Xtr_pool, Xte = R.load_d256()
    floor = float(((Xte - Xtr_pool.mean(0, keepdim=True)) ** 2).mean())   # transmit-nothing baseline
    print(f"[noise] encoder={R.ENCODER_KIND} N={N_VALUES} sigmas={SIGMAS} seeds={SEEDS} "
          f"mean-floor={floor:.5f}\n")

    res = defaultdict(list)
    for s in SEEDS:
        rng = np.random.default_rng(s)
        g = torch.Generator().manual_seed(s)
        Xtr = Xtr_pool[rng.integers(0, len(Xtr_pool), R.N_TRAIN)]
        for N in N_VALUES:
            for dn, df in decoders.items():
                torch.manual_seed(s)
                enc, dec = R.EdgeEncoder(N), df(N)
                R.train(enc, dec, Xtr, Xte, EPOCHS)
                enc.eval(); dec.eval()
                with torch.no_grad():
                    z = enc(Xte)
                    for sig in SIGMAS:
                        zc = z + sig * torch.randn(z.shape, generator=g)
                        res[(dn, N, sig)].append(float(((dec(zc) - Xte) ** 2).mean()))
                print(f"  [seed {s} N={N} {dn}] done", flush=True)

    # stdout table only: the noise figure was dropped from the paper set (results live in
    # the printed table / run log; the pattern mirrors the quantization story)
    print(f"\n{'dec':<8}{'N':>3}{'sigma':>7}{'MSE':>10}   (mean-floor {floor:.5f})")
    for dn in decoders:
        for N in N_VALUES:
            for sig in SIGMAS:
                print(f"{dn:<8}{N:>3}{sig:>7.2f}{_ms(res, (dn, N, sig))[0]:>10.4f}")


# -------------------- parameff: parameter-efficiency Pareto at N=8 --------------------
def parameff(a):
    N = 8
    SEEDS = a.seeds or ([0] if a.quick else [0, 1, 2])
    EPOCHS = a.epochs or (5 if a.quick else 60)
    decs = {"amplitude (q)": lambda: R.amplitude_decoder(N), "low-rank cls": lambda: R.lowrank_classical_decoder(N),
            "hybrid": lambda: R.quantum_decoder(N), "pure": lambda: R.pure_classical_decoder(N),
            "matched": lambda: R.matched_classical_decoder(N)}
    Xtr_pool, Xte = R.load_d256()
    print(f"[parameff] N={N} seeds={SEEDS} epochs={EPOCHS}\n")
    mse, params = defaultdict(list), {}
    for s in SEEDS:
        rng = np.random.default_rng(s)
        Xtr = Xtr_pool[rng.integers(0, len(Xtr_pool), R.N_TRAIN)]
        for name, df in decs.items():
            torch.manual_seed(s)
            enc, dec = R.EdgeEncoder(N), df()
            mse[name].append(R.train(enc, dec, Xtr, Xte, EPOCHS))
            params[name] = sum(p.numel() for p in dec.parameters())
            print(f"  [seed {s}] {name:<14} mse={mse[name][-1]:.4f} params={params[name]}", flush=True)
    # stdout table only (figure dropped from the paper set; params speak for themselves)
    print(f"\n{'decoder':<14}{'params':>10}{'MSE':>10}")
    for name in decs:
        print(f"{name:<14}{params[name]:>10}{_ms(mse, name)[0]:>10.4f}")


# -------------------- paper artifacts: CSV + all-N figures --------------------
def _export_quant_csv(res, decoders, N_VALUES, BITS, fname="results_quant_table.csv"):
    """Full rate-distortion table -> CSV (every decoder x N x bit, mean+std). Feeds Fig 2/3."""
    import csv
    with open(fname, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["decoder", "N", "bits", "payload_bits", "mse_mean", "mse_std"])
        for dn in decoders:
            for N in N_VALUES:
                for b in BITS:
                    m, s = _ms(res, (dn, N, b))
                    w.writerow([dn, N, b, N * b, f"{m:.5f}", f"{s:.5f}"])
    print(f"Saved -> {fname}")


# -------------------- hardware: hardware-faithful comparison (finite shots), N-sweep --------------------
def hardware(a):
    """N-sweep hardware-faithful comparison. Train each decoder at full precision (multi-seed), then
    evaluate analytically AND at finite shots (the read-out shot noise a real QPU returns). amplitude
    and its parameter-matched control mlp_classical exist ONLY where 2**N == D (N=8 for D=256);
    hybrid/hilbert/classical run at every N. To bound cost the FULL shot-sweep is done at N=8; other N
    get a single realistic shot count (1024).
    -> results_hardware.csv (CSV only; the hardware figures were dropped from the paper set)"""
    NS = a.N or ([4, 8] if a.quick else [4, 6, 8, 10, 12])
    SEEDS = a.seeds or ([0] if a.quick else [0, 1, 2, 3, 4, 5, 6, 7])
    EPOCHS = a.epochs or (8 if a.quick else 80)
    SHOTS8 = a.shots or ([1024] if a.quick else [256, 1024, 4096])    # full shot-sweep at N=8
    REALISTIC, PASSES, SUB = 1024, 3, 500                             # single shot count at N != 8
    Xtr_pool, Xte = R.load_d256()
    Xe = Xte[:SUB]
    print(f"[hardware] NS={NS} seeds={SEEDS} epochs={EPOCHS} shots@N=8={SHOTS8}\n", flush=True)

    def emse(model, X, passes=1):
        with torch.no_grad():
            return float(np.mean([((model(X) - X) ** 2).mean().item() for _ in range(passes)]))

    def decoders_for(N):
        d = {"matched": ("classical", R.matched_classical_decoder),
             "pure":    ("classical", R.pure_classical_decoder),
             "lowrank": ("classical", R.lowrank_classical_decoder),
             "hybrid":  ("hybrid",    R.quantum_decoder),
             "hilbert": ("hilbert",   R.quantum_decoder_corr)}
        if 2 ** N == R.D:                                  # amplitude + its param control need 2**N==D
            d["amplitude"] = ("amplitude", R.amplitude_decoder)
            d["mlp_classical"] = ("classical",
                                  lambda n: nn.Sequential(nn.Linear(n, R.D), nn.Tanh(),
                                                          nn.Linear(R.D, R.D)))
        return d

    res, params, kinds = defaultdict(list), {}, {}
    for s in SEEDS:
        rng = np.random.default_rng(s)
        Xtr = Xtr_pool[rng.integers(0, len(Xtr_pool), R.N_TRAIN)]
        for N in NS:
            shots_here = SHOTS8 if N == 8 else [REALISTIC]
            for name, (kind, build) in decoders_for(N).items():
                t = time.time()
                torch.manual_seed(s)
                enc, dec = R.EdgeEncoder(N), build(N)
                R.train(enc, dec, Xtr, Xte, EPOCHS)
                enc.eval(); dec.eval()
                params[(N, name)] = sum(p.numel() for p in dec.parameters()); kinds[(N, name)] = kind
                # analytic MSE on the SAME subset Xe used for the finite-shot rows: otherwise the
                # analytic-vs-shots comparison confounds test-set choice with shot noise
                res[(N, name, "analytic")].append(emse(nn.Sequential(enc, dec), Xe))
                if kind != "classical":
                    for S in shots_here:
                        hw = nn.Sequential(enc, R.to_hardware(dec, kind, N, shots=S))
                        res[(N, name, f"shots{S}")].append(emse(hw, Xe, passes=PASSES))
                print(f"  [seed {s} N={N:>2} {name:>13}] analytic={_ms(res, (N, name, 'analytic'))[0]:.4f} "
                      f"params={params[(N, name)]} ({time.time() - t:.0f}s)", flush=True)
        print(f"[seed {s} done]\n", flush=True)

    # ---- CSV (one row per N x decoder x mode) ----
    import csv
    with open("results_hardware.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["decoder", "N", "kind", "params", "mode", "shots", "mse_mean", "mse_std"])
        for (N, name, mode) in sorted(res):
            mm, sd = _ms(res, (N, name, mode))
            w.writerow([name, N, kinds[(N, name)], params[(N, name)], mode,
                        0 if mode == "analytic" else int(mode[5:]), f"{mm:.5f}", f"{sd:.5f}"])
    print("Saved -> results_hardware.csv", flush=True)
    # CSV only: the hardware figures (mse-vs-N, shot-sweep) were dropped from the paper set;
    # the table carries the finding (analytic <= shots everywhere, classical decoders on top)


def main():
    p = argparse.ArgumentParser(description="Evaluation experiments (quant / noise / parameff / hardware)")
    sub = p.add_subparsers(dest="mode", required=True)
    for m in ("quant", "noise", "parameff", "hardware"):
        sp = sub.add_parser(m)
        sp.add_argument("--encoder", default="cnn", choices=["cnn", "gru"])
        sp.add_argument("--quick", action="store_true")
        sp.add_argument("--epochs", type=int, default=None)
        sp.add_argument("--seeds", type=int, nargs="+", default=None)
        sp.add_argument("--control", action="store_true")   # F4: add bounded-gain classical decoder
        sp.add_argument("--qat", action="store_true")       # quantization-aware training (train at bit-width)
        sp.add_argument("--bits", type=int, nargs="+", default=None)  # scope bit-widths, e.g. --bits 2 1
        sp.add_argument("--shots", type=int, nargs="+", default=None)  # hardware: read-out shot counts
        sp.add_argument("--N", type=int, nargs="+", default=None)      # hardware: latent sizes to sweep
    a = p.parse_args()
    R.ENCODER_KIND = a.encoder
    {"quant": quant, "noise": noise, "parameff": parameff, "hardware": hardware}[a.mode](a)


if __name__ == "__main__":
    main()
