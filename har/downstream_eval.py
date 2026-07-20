"""Downstream utility: does the compressed telemetry still support the TASK?

MSE is an abstract target; the operational question is whether the reconstructed signal
still carries the information the application needs. For HAR that task is ACTIVITY
CLASSIFICATION (6 classes). This study translates every (N, bits) operating point into
task accuracy, giving the paper's MSE numbers an application-level meaning and grounding
the admissibility criterion (any point should also beat the constant-input baseline here).

Protocol
--------
- A small 1D-CNN classifier C is trained ONCE on the ORIGINAL (scaled) train windows with
  their activity labels, then FROZEN. Reference: C's accuracy on the original test windows.
- For each system (hybrid / matched decoder), seed and N: train the autoencoder at full
  precision (same protocol as `quantize_eval.py quant`), then evaluate C on the RECONSTRUCTED
  test windows with the latent PTQ-quantized to b bits.
- Trivial baselines: C on the mean-reconstruction (a constant input -> C predicts one class
  for everything) and the majority-class frequency.

Data alignment: this script reproduces run_experiment.load_d256's scaling and test subsample
EXACTLY (same rng) so the labels line up -- and asserts equality with load_d256's tensors.

Run:  ../.venv/bin/python -u downstream_eval.py [--quick] [--seeds 0 1 2] [--epochs 80]
      [--N 4 8 10] [--bits 8 4 3 2 1]
Outputs: results_downstream.csv + printed table. No figure (the paper figure set is fixed);
the result is a paper TABLE.
"""

import argparse
import os
import time
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "5")        # 5-core budget (shared box)
import numpy as np
import torch
import torch.nn as nn

import run_experiment as R
import baseline_splitcompute as B
from data import load_dataset

torch.set_num_threads(5)

# systems shared with cls_grid.py: name -> (encoder factory, decoder factory). The downstream
# question ("does the TASK survive compress->reconstruct?") is asked of the SAME classical grid,
# not just the historical hybrid/matched pair. --legacy restores the old {hybrid, matched} set.
GRID_SYSTEMS = {
    "fc_matched":  (B.AAEEncoder, R.matched_classical_decoder),
    "fc_deepfc":   (B.AAEEncoder, B.AAEDecoder),
    "fc_conv":     (B.AAEEncoder, B.CAAEDecoder),
    "cnn_matched": (R.CNNEncoder, R.matched_classical_decoder),
    "cnn_deepfc":  (R.CNNEncoder, B.AAEDecoder),
    "cnn_conv":    (R.CNNEncoder, B.CAAEDecoder),
}

CLS_EPOCHS = 15                # classifier training epochs (cheap, classical)
CLS_LR = 1e-3


def load_d256_with_labels():
    """Mirror R.load_d256 exactly (same scaling, same rng-0 test subsample), but keep the
    activity labels aligned. Asserts bit-identity with R.load_d256's tensors."""
    Xtr, ytr, Xte, yte = load_dataset("har")
    prep = lambda X: np.concatenate([X[:, 0, :], X[:, 1, :]], axis=1)
    Xtr, Xte = prep(Xtr), prep(Xte)
    L = R.D // R.CHANNELS
    tr3 = Xtr.reshape(len(Xtr), R.CHANNELS, L)
    mn = tr3.min(axis=(0, 2), keepdims=True)
    mx = tr3.max(axis=(0, 2), keepdims=True)
    span = np.where(mx - mn == 0, 1.0, mx - mn)
    sc = lambda A: (2 * (A.reshape(len(A), R.CHANNELS, L) - mn) / span - 1
                    ).reshape(len(A), R.D).astype(np.float32)
    Xtr, Xte = sc(Xtr), sc(Xte)
    r = np.random.default_rng(0)
    idx = r.choice(len(Xte), R.N_TEST, replace=False)
    Xtr_t, Xte_t = torch.tensor(Xtr), torch.tensor(Xte[idx])
    ref_tr, ref_te = R.load_d256()
    assert torch.equal(Xtr_t, ref_tr) and torch.equal(Xte_t, ref_te), \
        "label alignment broken: local prep no longer mirrors load_d256"
    return Xtr_t, torch.tensor(ytr), Xte_t, torch.tensor(yte[idx])


class ActivityClassifier(nn.Module):
    """Small 1D-CNN on the (2 x 128) window -> 6 HAR activity classes. Deliberately modest:
    it must be a plausible cloud-side consumer of the telemetry, not a SOTA classifier."""
    def __init__(self, n_classes=6):
        super().__init__()
        L = R.D // R.CHANNELS
        self.features = nn.Sequential(
            nn.Conv1d(R.CHANNELS, 16, kernel_size=7, stride=2, padding=3), nn.ReLU(),
            nn.Conv1d(16, 32, kernel_size=5, stride=2, padding=2), nn.ReLU(),
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(32 * (L // 4), n_classes))

    def forward(self, x):
        x = x.view(x.size(0), R.CHANNELS, -1)
        return self.head(self.features(x))


def train_classifier(Xtr, ytr, epochs=CLS_EPOCHS, seed=0):
    torch.manual_seed(seed)
    clf = ActivityClassifier()
    opt = torch.optim.Adam(clf.parameters(), lr=CLS_LR)
    loss_fn = nn.CrossEntropyLoss()
    n = len(Xtr)
    for _ in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, R.BATCH):
            xb, yb = Xtr[perm[i:i + R.BATCH]], ytr[perm[i:i + R.BATCH]]
            opt.zero_grad()
            loss_fn(clf(xb), yb).backward()
            opt.step()
    clf.eval()
    return clf


def accuracy(clf, X, y):
    with torch.no_grad():
        return float((clf(X).argmax(1) == y).float().mean())


def quantize(z, bits):
    lv = 2 ** bits
    return torch.round((torch.clamp(z, -1, 1) + 1) / 2 * (lv - 1)) / (lv - 1) * 2 - 1


def main():
    p = argparse.ArgumentParser(description="Downstream task accuracy on reconstructed telemetry")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--seeds", type=int, nargs="+", default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--N", type=int, nargs="+", default=None)
    p.add_argument("--bits", type=int, nargs="+", default=None)
    p.add_argument("--dataset", default=None, choices=["har", "mitbih"])
    p.add_argument("--legacy", action="store_true",
                   help="score the historical {hybrid, matched} pair (CNN enc) instead of "
                        "the classical grid systems")
    p.add_argument("--only", nargs="+", choices=list(GRID_SYSTEMS), default=None)
    p.add_argument("--epochs-full", dest="epochs", type=int, default=None)
    a = p.parse_args()
    if a.dataset:
        R.DATASET = a.dataset
    SEEDS = a.seeds or ([0] if a.quick else [0, 1, 2])
    EPOCHS = a.epochs or (8 if a.quick else 120)     # match cls_grid's protocol (full pool)
    N_VALUES = a.N or ([8] if a.quick else [4, 8, 10])
    BITS = a.bits or ([8, 1] if a.quick else [8, 4, 3, 2, 1])
    # systems: (encoder factory, decoder factory) per name. --legacy = the old hybrid/matched
    # pair (both on the CNN encoder); --quick trims to the two cheapest classical systems.
    if a.legacy:
        systems = {"hybrid": (R.EdgeEncoder, R.quantum_decoder),
                   "matched": (R.EdgeEncoder, R.matched_classical_decoder)}
    else:
        systems = {k: GRID_SYSTEMS[k] for k in (a.only or GRID_SYSTEMS)}
        if a.quick:
            systems = {k: systems[k] for k in list(systems)[:2]}

    Xtr_pool, ytr, Xte, yte = load_d256_with_labels()
    print(f"[downstream] N={N_VALUES} bits={BITS} seeds={SEEDS} epochs={EPOCHS} "
          f"systems={list(systems)} threads=5", flush=True)

    clf = train_classifier(Xtr_pool, ytr, epochs=(4 if a.quick else CLS_EPOCHS))
    acc_orig = accuracy(clf, Xte, yte)
    mean_rec = Xtr_pool.mean(0, keepdim=True).expand(len(Xte), -1)
    acc_mean = accuracy(clf, mean_rec, yte)
    counts = torch.bincount(yte, minlength=6).float()
    acc_major = float(counts.max() / counts.sum())
    print(f"reference: original={acc_orig:.4f}  mean-reconstruction={acc_mean:.4f}  "
          f"majority-class={acc_major:.4f}\n", flush=True)

    import csv
    from collections import defaultdict
    res = defaultdict(list)
    with open("results_downstream.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["system", "N", "bits", "seed", "accuracy"])
        w.writerow(["original", "", "", "", f"{acc_orig:.5f}"])
        w.writerow(["mean_reconstruction", "", "", "", f"{acc_mean:.5f}"])
        w.writerow(["majority_class", "", "", "", f"{acc_major:.5f}"])
        for s in SEEDS:
            Xtr = Xtr_pool                                    # FULL pool -- matches cls_grid
            for N in N_VALUES:
                for dn, (enc_fn, dec_fn) in systems.items():
                    t = time.time()
                    torch.manual_seed(s)
                    enc, dec = enc_fn(N), dec_fn(N)
                    R.train(enc, dec, Xtr, Xte, EPOCHS)
                    enc.eval(); dec.eval()
                    with torch.no_grad():
                        z = enc(Xte)
                        for b in BITS:
                            acc = accuracy(clf, dec(quantize(z, b)), yte)
                            res[(dn, N, b)].append(acc)
                            w.writerow([dn, N, b, s, f"{acc:.5f}"])
                    f.flush()
                    print(f"  [seed {s} N={N} {dn:<12}] " +
                          " ".join(f"{b}b={np.mean(res[(dn, N, b)][-1]):.3f}" for b in BITS) +
                          f" ({time.time() - t:.0f}s)", flush=True)

    print(f"\nSaved -> results_downstream.csv")
    print(f"\n{'system':<9}{'N':>3}{'bits':>5}{'accuracy mean+/-std':>22}   "
          f"(orig {acc_orig:.3f} | mean-rec {acc_mean:.3f})")
    print("-" * 62)
    for dn in systems:
        for N in N_VALUES:
            for b in BITS:
                arr = np.array(res[(dn, N, b)])
                print(f"{dn:<12}{N:>3}{b:>5}{arr.mean():>14.4f}+/-{arr.std():.4f}")


if __name__ == "__main__":
    main()
