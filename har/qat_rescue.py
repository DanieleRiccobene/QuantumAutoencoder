"""QAT rescue study: is the hybrid's 1-bit QAT collapse an OPTIMIZATION artifact or a wall?

Motivating finding: under the current train_qat (50% warmup + full LR restart), the hybrid
lands EXACTLY on the predict-the-train-mean floor at 1 bit (MSE 0.01562, identical at N=4
and N=8, std ~1e-5) -- i.e. the decoder ignores the latent entirely. The classical matched
decoder stays slightly below the floor (~0.0141 at N=8). Since the SAME circuit reaches
0.0336 under mere PTQ, the collapse is not an expressivity limit -- so a better schedule
might fix it. This script tests that.

Every variant is applied to BOTH hybrid and matched: any trick offered to the quantum
decoder must be offered to the classical control, or the comparison is unfair.

Variants (phases = list of (epoch_fraction, bits|None, lr_scale, freeze_encoder)):
  current   50% FP warmup, then 1-bit STE at fully restarted LR   (= train_qat today)
  gentle    50% FP warmup, then 1-bit STE at 0.1x LR              (no violent restart)
  longwarm  75% FP warmup, then 1-bit STE at 0.1x LR
  anneal    40% FP, then STE bits 4 -> 2 -> 1 (15%/15%/30% of epochs) at 0.3x LR
  frozen    50% FP warmup, then FREEZE the encoder and adapt the decoder alone at 1 bit
            (isolates whether the joint STE gradient into the encoder is the destabilizer)

Diagnostics per run (they tell us WHY, not just how much):
  n_codes  distinct 1-bit codes the encoder emits on the test set (2**N possible; 1 = collapse)
  H_code   empirical entropy of the code distribution in bits (usable payload information)
  out_std  std of the decoder output across test samples (0 = constant = mean predictor)

References at N=8: mean-predictor floor 0.01562 | QAT matched (old run) 0.0141 |
PTQ hybrid 1-bit 0.0336 | full-precision ~0.009.
Success bar: hybrid clearly below the matched under the same variant, both below the floor.

Run:  ../.venv/bin/python -u qat_rescue.py [--quick] [--seeds 0 1 2] [--epochs 80] [--N 8]
"""

import argparse
import os
import time
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "5")        # 5-core budget (other simulations share this box)
import numpy as np
import torch
import torch.nn as nn

import run_experiment as R

torch.set_num_threads(5)                  # run_experiment sets 8 at import; re-cap to 5

# phases: (fraction of epochs, quantizer bits (None = full precision), lr scale, freeze encoder)
VARIANTS = {
    "current":  [(0.50, None, 1.0, False), (0.50, 1, 1.0, False)],
    "gentle":   [(0.50, None, 1.0, False), (0.50, 1, 0.1, False)],
    "longwarm": [(0.75, None, 1.0, False), (0.25, 1, 0.1, False)],
    "anneal":   [(0.40, None, 1.0, False), (0.15, 4, 0.3, False),
                 (0.15, 2, 0.3, False), (0.30, 1, 0.3, False)],
    "frozen":   [(0.50, None, 1.0, False), (0.50, 1, 0.3, True)],
}

DECODERS = {"hybrid": R.quantum_decoder, "matched": R.matched_classical_decoder}


def train_variant(encoder, decoder, Xtr, Xte, epochs, phases, target_bits):
    """Phased QAT: each phase gets its own LR (LR * lr_scale) and cosine decay over its
    epochs; `bits=None` phases train at full precision, otherwise the STE quantizer is in
    the loop. `freeze_encoder` phases update only the decoder. Eval is ALWAYS at target_bits."""
    loss_fn = nn.MSELoss()
    n = len(Xtr)
    for frac, bits, lr_scale, freeze in phases:
        ep = max(1, round(frac * epochs))
        for p in encoder.parameters():
            p.requires_grad_(not freeze)
        params = ([] if freeze else list(encoder.parameters())) + list(decoder.parameters())
        opt = torch.optim.Adam(params, lr=R.LR * lr_scale)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=ep)
        for _ in range(ep):
            perm = torch.randperm(n)
            for i in range(0, n, R.BATCH):
                xb = Xtr[perm[i:i + R.BATCH]]
                opt.zero_grad()
                z = encoder(xb)
                zq = R._QuantizeSTE.apply(z, bits) if bits is not None else z
                loss = loss_fn(decoder(zq), xb)
                loss.backward()
                opt.step()
            sched.step()
    for p in encoder.parameters():
        p.requires_grad_(True)
    encoder.eval(); decoder.eval()
    with torch.no_grad():
        zq = R._QuantizeSTE.apply(encoder(Xte), target_bits)
        return float(loss_fn(decoder(zq), Xte)), zq


def diagnostics(decoder, zq, target_bits):
    """How much of the 1-bit codebook is actually used, and is the decoder non-constant?"""
    with torch.no_grad():
        codes, counts = torch.unique(zq, dim=0, return_counts=True)
        pr = counts.float() / counts.sum()
        H = float(-(pr * torch.log2(pr)).sum())            # empirical code entropy (bits)
        out_std = float(decoder(zq).std(dim=0).mean())     # 0 -> constant (mean) predictor
    return len(codes), H, out_std


def main():
    p = argparse.ArgumentParser(description="QAT rescue variants at extreme bit-width")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--seeds", type=int, nargs="+", default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--N", type=int, default=8)
    p.add_argument("--bits", type=int, default=1)
    a = p.parse_args()
    SEEDS = a.seeds or ([0] if a.quick else [0, 1, 2])
    EPOCHS = a.epochs or (4 if a.quick else 80)
    N, BITS = a.N, a.bits

    Xtr_pool, Xte = R.load_d256()
    mean_floor = float(((Xte - Xtr_pool.mean(0, keepdim=True)) ** 2).mean())
    print(f"[qat_rescue] N={N} bits={BITS} epochs={EPOCHS} seeds={SEEDS} "
          f"encoder={R.ENCODER_KIND} threads=5", flush=True)
    print(f"predict-the-mean floor (transmit NOTHING): {mean_floor:.5f}\n", flush=True)

    import csv
    from collections import defaultdict
    res = defaultdict(list)
    fname = "results_qat_rescue.csv"
    with open(fname, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["variant", "decoder", "seed", "N", "bits", "mse",
                    "n_codes", "codebook", "H_code_bits", "out_std"])
        for s in SEEDS:
            rng = np.random.default_rng(s)
            Xtr = Xtr_pool[rng.integers(0, len(Xtr_pool), R.N_TRAIN)]   # same protocol as quantize_eval
            for vname, phases in VARIANTS.items():
                for dn, dfn in DECODERS.items():
                    t = time.time()
                    torch.manual_seed(s)                    # identical inits across variants/decoders
                    enc, dec = R.EdgeEncoder(N), dfn(N)
                    mse, zq = train_variant(enc, dec, Xtr, Xte, EPOCHS, phases, BITS)
                    nc, H, ostd = diagnostics(dec, zq, BITS)
                    res[(vname, dn)].append(mse)
                    w.writerow([vname, dn, s, N, BITS, f"{mse:.5f}",
                                nc, 2 ** (N * BITS), f"{H:.3f}", f"{ostd:.4f}"])
                    f.flush()
                    print(f"  [seed {s} {vname:>8} {dn:>7}] mse={mse:.5f} "
                          f"codes={nc}/{2 ** (N * BITS)} H={H:.2f}b out_std={ostd:.4f} "
                          f"({time.time() - t:.0f}s)", flush=True)

    print(f"\nSaved -> {fname}")
    print(f"\n{'variant':<10}{'decoder':<9}{'MSE mean+/-std':>18}   vs floor {mean_floor:.5f}")
    print("-" * 55)
    for vname in VARIANTS:
        for dn in DECODERS:
            arr = np.array(res[(vname, dn)])
            flag = "  << below floor" if arr.mean() < mean_floor else "  (>= floor: useless)"
            print(f"{vname:<10}{dn:<9}{arr.mean():>10.5f}+/-{arr.std():.5f}{flag}")


if __name__ == "__main__":
    main()
