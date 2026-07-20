"""Paper-A main experiment: the unified classical split-computing grid.

One protocol for every system (FULL train pool, same epochs/optimizer/schedule), so the
paper's rate-distortion figures compare like with like -- unlike the historical CSVs, where
quantize_eval/baseline_splitcompute trained on a 1200-sample bootstrap while the 2026-07-14
full-data campaign (the headline CAAE number) trained on the full pool.

Systems (encoder x decoder), PTQ + QAT:
    fc_matched   AAEEncoder (single FC)   + matched   Linear(N,N)+Tanh+Linear(N->D)
    fc_deepfc    AAEEncoder               + AAEDecoder  (deep FC; Gilbert et al. AAE-style)
    fc_conv      AAEEncoder               + CAAEDecoder (conv;    Gilbert et al. CAAE-style)
    cnn_matched  CNNEncoder (this repo)   + matched
    cnn_deepfc   CNNEncoder               + AAEDecoder
    cnn_conv     CNNEncoder               + CAAEDecoder
Rate axes of their own (literature baselines, same data/protocol):
    fs_variational  VariationalEdgeEncoder + matched, beta sweep (FrankenSplit-style;
                    bits/latent measured from the held-out KL)
    eegdct          DCT sparsifier + adaptive-filter decoder, eps sweep (EEG-DCT-style;
                    bits per retained coefficient, no bottleneck N)

Protocols per (system, N, seed):
    fp   held-out MSE of the full-precision PTQ training (bits column = 'fp')
    ptq  train once at full precision, quantize the latent at eval across --bits
    qat  train AT each --qat-bits with train_qat(restart_scale), default 0.1 -- the
         'gentle' LR restart validated 2026-07-16 (it removes the switch-on transient that
         blew up the deep-FC decoder: peak 112 -> none, final 0.029 -> 0.0070, while leaving
         the conv decoder's result unchanged). Same schedule for every system (fairness).

Resume: per-seed rows are APPENDED to results_cls_grid_raw.csv as each training finishes;
on restart, work whose rows are already present is skipped. The aggregate CSV
(results_cls_grid.csv: mean/std over seeds, plus mean-floor and per-N PCA-floor reference
rows) is rebuilt from the raw file at the end of every invocation. The raw file assumes ONE
training protocol (epochs, restart_scale): if you change those, move the old file away.
--quick writes to *_quick.csv files so smoke rows never pollute the paper grid.

Usage (from har/):
    ../.venv/bin/python cls_grid.py --quick                       # pipeline smoke (~1 min)
    ../.venv/bin/python cls_grid.py --seeds 0 --N 8 --qat-N 8 \
        --skip-variational --skip-eegdct                          # N=8 sliver (~15 min)
    ../.venv/bin/python cls_grid.py --seeds 0 1 2                 # paper grid (hours)
    QIC_DATASET=mitbih ../.venv/bin/python cls_grid.py --dataset mitbih --N 4 8 --qat-N 8
"""

import argparse
import csv
import os
import time
from collections import defaultdict

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "5")        # 5-core budget (shared box); set BEFORE numpy/torch
import numpy as np
import torch

import run_experiment as R
import baseline_splitcompute as B

torch.set_num_threads(5)                  # R and B set 8 at import; re-cap to 5

_HERE = os.path.dirname(os.path.abspath(__file__))

# system -> (encoder label, decoder label, encoder factory, decoder factory)
SYSTEMS = {
    "fc_matched":  ("FC",  "matched", B.AAEEncoder, R.matched_classical_decoder),
    "fc_deepfc":   ("FC",  "deepFC",  B.AAEEncoder, B.AAEDecoder),
    "fc_conv":     ("FC",  "conv",    B.AAEEncoder, B.CAAEDecoder),
    "cnn_matched": ("CNN", "matched", R.CNNEncoder, R.matched_classical_decoder),
    "cnn_deepfc":  ("CNN", "deepFC",  R.CNNEncoder, B.AAEDecoder),
    "cnn_conv":    ("CNN", "conv",    R.CNNEncoder, B.CAAEDecoder),
}

RAW_HEADER = ["system", "encoder", "decoder", "N", "bits", "protocol", "seed", "knob",
              "secs", "mse"]


def _quantize(z, bits):
    """Uniform b-bit quantizer on [-1,1] -- identical to the PTQ grid used everywhere."""
    lv = 2 ** bits
    return torch.round((torch.clamp(z, -1, 1) + 1) / 2 * (lv - 1)) / (lv - 1) * 2 - 1


def _paths(suffix):
    raw = os.path.join(_HERE, R.tagged(f"results_cls_grid_raw{suffix}.csv"))
    agg = os.path.join(_HERE, R.tagged(f"results_cls_grid{suffix}.csv"))
    return raw, agg


def _key(r):
    """Resume identity of a raw row (dict or list in RAW_HEADER order). Rows produced by a
    knob sweep (variational/eegdct) key on the knob -- their bits column is MEASURED, hence
    not stable across reruns; grid rows key on the nominal bits."""
    if isinstance(r, dict):
        sy, N, bits, proto, seed, knob = (r["system"], r["N"], r["bits"], r["protocol"],
                                          r["seed"], r["knob"])
    else:
        sy, N, bits, proto, seed, knob = r[0], r[3], r[4], r[5], r[6], r[7]
    if knob:
        return (sy, str(N), proto, str(seed), knob)
    return (sy, str(N), str(bits), proto, str(seed))


def _load_done(raw_path):
    if not os.path.exists(raw_path):
        return set()
    return {_key(r) for r in csv.DictReader(open(raw_path))}


def _open_raw(raw_path):
    new = not os.path.exists(raw_path)
    f = open(raw_path, "a", newline="")
    w = csv.writer(f)
    if new:
        w.writerow(RAW_HEADER)
        f.flush()
    return f, w


def _emit(f, w, done, row):
    w.writerow(row)
    f.flush()
    done.add(_key(row))


# -------------------- the grid: PTQ (+fp) and QAT --------------------
def run_ptq(a, systems, Xtr, Xte, done, f, w):
    for seed in a.seeds:
        for N in a.N:
            for name, (ek, dk, enc_fn, dec_fn) in systems.items():
                need = [(name, str(N), "fp", "fp", str(seed))] + \
                       [(name, str(N), str(b), "ptq", str(seed)) for b in a.bits]
                if all(k in done for k in need):
                    continue
                t0 = time.time()
                torch.manual_seed(seed)
                enc, dec = enc_fn(N), dec_fn(N)
                R.train(enc, dec, Xtr, Xte, a.epochs)
                enc.eval(); dec.eval()
                secs = f"{time.time() - t0:.0f}"
                with torch.no_grad():
                    z = enc(Xte)
                    mse_fp = float(((dec(z) - Xte) ** 2).mean())
                    _emit(f, w, done, [name, ek, dk, N, "fp", "fp", seed, "", secs,
                                       f"{mse_fp:.5f}"])
                    for b in a.bits:
                        m = float(((dec(_quantize(z, b)) - Xte) ** 2).mean())
                        _emit(f, w, done, [name, ek, dk, N, b, "ptq", seed, "", secs,
                                           f"{m:.5f}"])
                print(f"  [ptq seed {seed} N={N:>2} {name:<12}] fp={mse_fp:.4f} ({secs}s)",
                      flush=True)


def run_qat(a, systems, Xtr, Xte, done, f, w):
    for seed in a.seeds:
        for N in a.qat_N:
            for name, (ek, dk, enc_fn, dec_fn) in systems.items():
                for b in a.qat_bits:
                    if (name, str(N), str(b), "qat", str(seed)) in done:
                        continue
                    t0 = time.time()
                    torch.manual_seed(seed)
                    mse = R.train_qat(enc_fn(N), dec_fn(N), Xtr, Xte, a.epochs, bits=b,
                                      restart_scale=a.restart_scale)
                    secs = f"{time.time() - t0:.0f}"
                    _emit(f, w, done, [name, ek, dk, N, b, "qat", seed, "", secs,
                                       f"{mse:.5f}"])
                    print(f"  [qat seed {seed} N={N:>2} {name:<12} {b}b] mse={mse:.4f} "
                          f"({secs}s)", flush=True)


# -------------------- literature rate axes: variational & EEG-DCT --------------------
def run_variational(a, Xtr, Xte, done, f, w):
    for seed in a.seeds:
        for N in a.N:
            for beta in a.betas:
                knob = f"{beta:g}"
                if ("fs_variational", str(N), "variational", str(seed), knob) in done:
                    continue
                t0 = time.time()
                torch.manual_seed(seed)
                enc = B.VariationalEdgeEncoder(N)
                dec = R.matched_classical_decoder(N)
                mse, bpl = B.train_variational(enc, dec, Xtr, Xte, beta, a.epochs)
                secs = f"{time.time() - t0:.0f}"
                _emit(f, w, done, ["fs_variational", "CNN-var", "matched", N, f"{bpl:.3f}",
                                   "variational", seed, knob, secs, f"{mse:.5f}"])
                print(f"  [var seed {seed} N={N:>2} beta={beta:g}] mse={mse:.4f} "
                      f"bpl={bpl:.2f} ({secs}s)", flush=True)


def run_eegdct(a, Xtr, Xte, done, f, w):
    C, L = R.CHANNELS, R.D // R.CHANNELS
    for seed in a.seeds:
        for eps in a.eegdct_eps:
            knob = f"{eps:g}"
            if ("eegdct", "na", "eegdct", str(seed), knob) in done:
                continue
            t0 = time.time()
            torch.manual_seed(seed)
            enc = B.DCTEdgeCompressor(L, C)
            dec = B.AdaptiveFilterDecoder(L, C, R.D)
            mse, bpl = B.train_eegdct(enc, dec, Xtr, Xte, eps, 1e-3, a.epochs)
            secs = f"{time.time() - t0:.0f}"
            _emit(f, w, done, ["eegdct", "DCT", "adaptive", "na", f"{bpl:.3f}", "eegdct",
                               seed, knob, secs, f"{mse:.5f}"])
            print(f"  [dct seed {seed} eps={eps:g}] mse={mse:.4f} bits/coeff={bpl:.2f} "
                  f"({secs}s)", flush=True)


# -------------------- aggregation (+ floors) --------------------
def aggregate(raw_path, agg_path, Xtr, Xte, N_list):
    """Rebuild the mean/std CSV from the raw per-seed rows (last write wins on duplicate
    keys, so partially-rerun PTQ blocks do not double-count) and append the two reference
    floors: predict-the-mean (0 bits) and the per-N PCA floor (best linear rebuild)."""
    if not os.path.exists(raw_path):
        return
    last = {}
    for r in csv.DictReader(open(raw_path)):
        last[_key(r)] = r
    groups, meta = defaultdict(list), {}
    for r in last.values():
        if r["knob"]:
            g = (r["system"], r["N"], r["protocol"], r["knob"])
            groups[g].append((float(r["mse"]), float(r["bits"])))
        else:
            g = (r["system"], r["N"], r["protocol"], r["bits"])
            groups[g].append((float(r["mse"]), None))
        meta[g] = (r["encoder"], r["decoder"])
    with open(agg_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["system", "encoder", "decoder", "N", "bits", "protocol", "knob",
                    "mse_mean", "mse_std", "nseeds"])
        for g in sorted(groups):
            sy, N, proto, k4 = g
            vals = groups[g]
            mses = np.array([v[0] for v in vals])
            if vals[0][1] is not None:                     # knob sweep: bits = measured mean
                bits, knob = f"{np.mean([v[1] for v in vals]):.3f}", k4
            else:
                bits, knob = k4, ""
            ek, dk = meta[g]
            w.writerow([sy, ek, dk, N, bits, proto, knob,
                        f"{mses.mean():.5f}", f"{mses.std():.5f}", len(mses)])
        # reference floors, from the SAME data every system saw
        floor = float(((Xte - Xtr.mean(0, keepdim=True)) ** 2).mean())
        w.writerow(["mean_floor", "", "", "na", 0, "floor", "", f"{floor:.5f}", "0.00000", 0])
        Xtr_np, Xte_np = Xtr.numpy(), Xte.numpy()
        mu = Xtr_np.mean(0)
        _, _, Vt = np.linalg.svd(Xtr_np - mu, full_matrices=False)
        for N in N_list:
            P = Vt[:N]
            rec = (Xte_np - mu) @ P.T @ P + mu
            pca = float(((rec - Xte_np) ** 2).mean())
            w.writerow(["pca_floor", "", "", N, "fp", "floor", "", f"{pca:.5f}",
                        "0.00000", 0])
    print(f"Saved -> {agg_path}")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--dataset", default=None, choices=["har", "mitbih"])
    p.add_argument("--seeds", type=int, nargs="+", default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--N", type=int, nargs="+", default=None)
    p.add_argument("--bits", type=int, nargs="+", default=None)
    p.add_argument("--qat-N", dest="qat_N", type=int, nargs="+", default=None)
    p.add_argument("--qat-bits", dest="qat_bits", type=int, nargs="+", default=None)
    p.add_argument("--restart-scale", dest="restart_scale", type=float, default=0.1)
    p.add_argument("--only", nargs="+", choices=list(SYSTEMS), default=None,
                   help="run only these systems (reruns/debug)")
    p.add_argument("--skip-variational", action="store_true")
    p.add_argument("--skip-eegdct", action="store_true")
    p.add_argument("--betas", type=float, nargs="+", default=None)
    p.add_argument("--eegdct-eps", dest="eegdct_eps", type=float, nargs="+", default=None)
    a = p.parse_args()

    if a.dataset:
        R.DATASET = a.dataset
    q = a.quick
    a.seeds = a.seeds or ([0] if q else [0, 1, 2])
    a.epochs = a.epochs or (8 if q else 120)
    a.N = a.N or ([8] if q else [2, 4, 6, 8, 10])
    a.bits = a.bits or ([8, 1] if q else [8, 4, 3, 2, 1])
    a.qat_N = a.qat_N or ([8] if q else [4, 8, 10])
    a.qat_bits = a.qat_bits or ([8, 1] if q else [8, 2, 1])
    a.betas = a.betas or ([1e-4] if q else [1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2])
    a.eegdct_eps = a.eegdct_eps or ([1e-4] if q else [1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3])
    systems = {k: SYSTEMS[k] for k in (a.only or SYSTEMS)}

    suffix = "_quick" if q else ""
    raw_path, agg_path = _paths(suffix)
    Xtr, Xte = R.load_d256()                              # FULL pool -- the paper protocol
    floor = float(((Xte - Xtr.mean(0, keepdim=True)) ** 2).mean())
    print(f"[cls_grid] dataset={R.DATASET} train {tuple(Xtr.shape)} test {tuple(Xte.shape)} "
          f"mean-floor={floor:.5f}")
    print(f"  systems={list(systems)}\n  seeds={a.seeds} epochs={a.epochs} "
          f"PTQ N={a.N} bits={a.bits} | QAT N={a.qat_N} bits={a.qat_bits} "
          f"restart_scale={a.restart_scale}\n  raw -> {raw_path}\n", flush=True)

    done = _load_done(raw_path)
    if done:
        print(f"  resume: {len(done)} rows already present, will be skipped\n", flush=True)
    f, w = _open_raw(raw_path)
    try:
        run_ptq(a, systems, Xtr, Xte, done, f, w)
        run_qat(a, systems, Xtr, Xte, done, f, w)
        if not a.skip_variational:
            run_variational(a, Xtr, Xte, done, f, w)
        if not a.skip_eegdct:
            run_eegdct(a, Xtr, Xte, done, f, w)
    finally:
        f.close()
        aggregate(raw_path, agg_path, Xtr, Xte, a.N)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
