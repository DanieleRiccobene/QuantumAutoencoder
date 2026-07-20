"""Full-dataset validation, classical arm (all cheap):
  - AAE-style  (AAEEncoder + AAEDecoder)   at N=8, 10 -- 8-bit QAT, 120 ep, seed 0
  - CAAE-style (AAEEncoder + CAAEDecoder)  at N=8, 10 -- 8-bit QAT, 120 ep, seed 0
  - EEG-DCT-style (DCT sparsifier + adaptive-filter decoder) -- ITS OWN variational
    protocol (eps ramp, warmup 0.3, lam=1e-3 as calibrated in baseline_splitcompute.py);
    no N and no latent bits, reported as a rate-distortion reference point.
FULL HAR data (7352 train / 1000 test). Histories -> hist_full_*.json here.
"""
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/home/fabio/Quantum/OurFramework/har")
import run_experiment as R
import baseline_splitcompute as B

torch.set_num_threads(5)
BITS, EPOCHS, SEED = 8, 120, 0
OUTDIR = os.path.dirname(os.path.abspath(__file__))


class _QuantizeSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z, bits):
        lv = 2 ** bits
        return torch.round((torch.clamp(z, -1, 1) + 1) / 2 * (lv - 1)) / (lv - 1) * 2 - 1

    @staticmethod
    def backward(ctx, grad):
        return grad, None


def train_qat(encoder, decoder, Xtr, Xte, epochs, bits, warmup=0.5, lr=R.LR, batch=R.BATCH, tag=""):
    opt = torch.optim.Adam(list(encoder.parameters()) + list(decoder.parameters()), lr=lr)
    loss_fn = nn.MSELoss()
    n = len(Xtr)
    warmup_epochs = int(warmup * epochs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, warmup_epochs))
    train_loss_hist, test_mse_hist = [], []
    for ep in range(epochs):
        if ep == warmup_epochs:
            for g in opt.param_groups:
                g["lr"] = lr
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs - warmup_epochs))
        quantizing = ep >= warmup_epochs
        perm = torch.randperm(n)
        batch_losses = []
        for i in range(0, n, batch):
            xb = Xtr[perm[i:i + batch]]
            opt.zero_grad()
            z = encoder(xb)
            zq = _QuantizeSTE.apply(z, bits) if quantizing else z
            loss = loss_fn(decoder(zq), xb)
            loss.backward()
            opt.step()
            batch_losses.append(loss.item())
        sched.step()
        with torch.no_grad():
            zq_eval = _QuantizeSTE.apply(encoder(Xte), bits)
            test_mse = float(loss_fn(decoder(zq_eval), Xte))
        train_loss_hist.append(sum(batch_losses) / len(batch_losses))
        test_mse_hist.append(test_mse)
    print(f"[{tag}] done, final test_MSE={test_mse_hist[-1]:.5f}", flush=True)
    return train_loss_hist, test_mse_hist


def train_eegdct_instrumented(encoder, decoder, Xtr, Xte, eps, lam, epochs, warmup=0.3):
    """baseline_splitcompute.train_eegdct with per-epoch history recording. Train loss
    logged is the RECON MSE term only (comparable across systems); the KL rate penalty
    is part of the optimized objective but reported separately at the end."""
    params = list(encoder.parameters()) + list(decoder.parameters())
    opt = torch.optim.Adam(params, lr=R.LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    n = len(Xtr)
    warmup_epochs = int(warmup * epochs)
    ramp_epochs = max(1, epochs - warmup_epochs)
    C, L = R.CHANNELS, R.D // R.CHANNELS
    train_loss_hist, test_mse_hist = [], []
    for ep in range(epochs):
        eps_ep = 0.0 if ep < warmup_epochs else eps * min(1.0, (ep - warmup_epochs + 1) / ramp_epochs)
        perm = torch.randperm(n)
        batch_mses = []
        for i in range(0, n, R.BATCH):
            xb = Xtr[perm[i:i + R.BATCH]]
            opt.zero_grad()
            xc = xb.view(-1, C, L)
            y = encoder(xc)
            mse = F.mse_loss(decoder(y), xb)
            kl = B._laplacian_kl(y, lam).mean()
            (mse + eps_ep * kl).backward()
            opt.step()
            batch_mses.append(mse.item())
        sched.step()
        with torch.no_grad():
            xc = Xte.view(-1, C, L)
            test_mse = float(F.mse_loss(decoder(encoder(xc)), Xte))
        train_loss_hist.append(sum(batch_mses) / len(batch_mses))
        test_mse_hist.append(test_mse)
    with torch.no_grad():
        xc = Xte.view(-1, C, L)
        y = encoder(xc)
        kl_nats = float(B._laplacian_kl(y, lam).mean())
        n_eff = float((y.abs() > 1e-6).float().sum(-1).sum(-1).mean().clamp_min(1.0))
        bpl = kl_nats / np.log(2) / n_eff
    return train_loss_hist, test_mse_hist, bpl


torch.manual_seed(SEED)
Xtr, Xte = R.load_d256()   # FULL pool
floor = float(((Xte - Xtr.mean(0, keepdim=True)) ** 2).mean())
print(f"full data: train {tuple(Xtr.shape)}, test {tuple(Xte.shape)}, mean-floor={floor:.5f}", flush=True)

results = {"floor": floor}

for N in (8, 10):
    for name, dec_fn in (("aae", B.AAEDecoder), ("caae", B.CAAEDecoder)):
        torch.manual_seed(SEED)
        enc, dec = B.AAEEncoder(N), dec_fn(N)
        tl, tm = train_qat(enc, dec, Xtr, Xte, EPOCHS, BITS, tag=f"{name}_N{N}")
        results[f"{name}_N{N}"] = {"system": f"{name.upper()}-style", "N": N,
                                   "train_loss": tl, "test_mse": tm, "final_mse": tm[-1]}

# EEG-DCT: its own protocol; small eps sweep around the script's calibrated range
C, L = R.CHANNELS, R.D // R.CHANNELS
best = None
for eps in (1e-6, 1e-5, 1e-4):
    torch.manual_seed(SEED)
    enc = B.DCTEdgeCompressor(L, C)
    dec = B.AdaptiveFilterDecoder(L, C, R.D)
    t0 = time.time()
    tl, tm, bpl = train_eegdct_instrumented(enc, dec, Xtr, Xte, eps, 1e-3, EPOCHS)
    print(f"[eegdct eps={eps}] final MSE={tm[-1]:.5f} bits/retained-coeff={bpl:.2f} "
          f"({time.time() - t0:.0f}s)", flush=True)
    if best is None or tm[-1] < best["final_mse"]:
        best = {"system": "EEG-DCT-style", "eps": eps, "bpl": bpl,
                "train_loss": tl, "test_mse": tm, "final_mse": tm[-1]}
results["eegdct"] = best

out = os.path.join(OUTDIR, "hist_full_classical.json")
with open(out, "w") as f:
    json.dump(results, f)
print(f"DONE classical arm -> {out}", flush=True)
print({k: (v["final_mse"] if isinstance(v, dict) else v) for k, v in results.items()}, flush=True)
