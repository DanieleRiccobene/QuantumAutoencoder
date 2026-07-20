"""Full-dataset validation, quantum arm. Usage: full_quantum_job.py <N> <cnn|aae>

New Pauli-observable quantum decoder (experiment_newDecoder.py, affine ON, layers=3),
8-bit QAT (0.5 warmup + LR restart, the session protocol), 120 epochs, seed 0,
FULL HAR data (7352 train / 1000 test), 5 torch threads (launcher also caps BLAS env).
Saves per-epoch history to hist_full_quantum-<enc>_N<N>.json in this directory.
"""
import json
import os
import sys
import time

import torch
import torch.nn as nn

sys.path.insert(0, "/home/fabio/Quantum/OurFramework/har")
import experiment_newDecoder as m
import baseline_splitcompute as B

torch.set_num_threads(5)

N = int(sys.argv[1])
ENC_KIND = sys.argv[2]          # "cnn" | "aae"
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


def train_qat(encoder, decoder, Xtr, Xte, epochs, bits, warmup=0.5, lr=m.LR, batch=m.BATCH, tag=""):
    opt = torch.optim.Adam(list(encoder.parameters()) + list(decoder.parameters()), lr=lr)
    loss_fn = nn.MSELoss()
    n = len(Xtr)
    warmup_epochs = int(warmup * epochs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, warmup_epochs))
    train_loss_hist, test_mse_hist = [], []
    t0 = time.time()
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
        phase = "warmup" if not quantizing else f"quant{bits}b"
        print(f"[{tag}] epoch {ep + 1:>3}/{epochs} {phase:<8} "
              f"train={train_loss_hist[-1]:.5f} test_MSE={test_mse:.5f} "
              f"({(time.time() - t0) / 60:.0f}min)", flush=True)
    return train_loss_hist, test_mse_hist


torch.manual_seed(SEED)
Xtr, Xte = m.load_d256()     # FULL pool, no slicing
print(f"quantum-{ENC_KIND} N={N}: train {tuple(Xtr.shape)}, test {tuple(Xte.shape)}", flush=True)

torch.manual_seed(SEED)
encoder = B.AAEEncoder(N) if ENC_KIND == "aae" else m.EdgeEncoder(N)
decoder = m.quantum_decoder_observables(N, m.D, layers=3, readout_affine=True)
tag = f"quantum-{ENC_KIND}_N{N}"
train_loss, test_mse = train_qat(encoder, decoder, Xtr, Xte, EPOCHS, BITS, tag=tag)

out = os.path.join(OUTDIR, f"hist_full_quantum-{ENC_KIND}_N{N}.json")
with open(out, "w") as f:
    json.dump({"system": f"quantum ({ENC_KIND} enc)", "N": N, "bits": BITS, "epochs": EPOCHS,
               "train_loss": train_loss, "test_mse": test_mse, "final_mse": test_mse[-1]}, f)
print(f"DONE {tag}: final MSE={test_mse[-1]:.5f} -> {out}", flush=True)
