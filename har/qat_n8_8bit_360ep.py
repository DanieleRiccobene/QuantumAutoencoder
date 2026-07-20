"""N=8, 8-bit QAT, affine readout ON, 360 epochs, on a larger (768 train / 200 test)
slice of the HAR dataset -- epochs sized to a ~2-hour budget on 5 CPU cores
(~19.6 s/epoch benchmarked beforehand: bench_one_epoch.py / bench_candidate.py).
Capped to 5 cores per user instruction (shared box).
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "5"

import time
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import experiment_newDecoder as m

torch.set_num_threads(5)   # override the module's own torch.set_num_threads(8)

# --- palette (dataviz skill reference palette, light mode) ---
SURFACE = "#fcfcfb"
INK_PRIMARY = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRIDLINE = "#e1e0d9"
BASELINE = "#c3c2b7"
COLOR_QUANTUM = "#2a78d6"
COLOR_CLASSICAL = "#1baf7a"
COLOR_FLOOR = "#898781"


class _QuantizeSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z, bits):
        lv = 2 ** bits
        return torch.round((torch.clamp(z, -1, 1) + 1) / 2 * (lv - 1)) / (lv - 1) * 2 - 1

    @staticmethod
    def backward(ctx, grad):
        return grad, None


def matched_classical_decoder(N, D):
    return nn.Sequential(nn.Linear(N, N), nn.Tanh(), nn.Linear(N, D))


def train_qat(encoder, decoder, Xtr, Xte, epochs, bits, warmup=0.5, lr=m.LR, batch=m.BATCH, tag=""):
    opt = torch.optim.Adam(list(encoder.parameters()) + list(decoder.parameters()), lr=lr)
    loss_fn = nn.MSELoss()
    n = len(Xtr)
    warmup_epochs = int(warmup * epochs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, warmup_epochs))
    train_loss_hist, test_mse_hist = [], []
    t_start = time.time()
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
        epoch_train_loss = sum(batch_losses) / len(batch_losses)
        with torch.no_grad():
            zq_eval = _QuantizeSTE.apply(encoder(Xte), bits)
            test_mse = float(loss_fn(decoder(zq_eval), Xte))
        train_loss_hist.append(epoch_train_loss)
        test_mse_hist.append(test_mse)
        if (ep + 1) % 25 == 0 or ep == 0:
            phase = "warmup(fp)" if not quantizing else f"quant({bits}b)"
            elapsed = time.time() - t_start
            print(f"  [{tag}] epoch {ep + 1:>3}/{epochs}  {phase:<11} "
                  f"train_loss={epoch_train_loss:.5f}  test_MSE={test_mse:.5f}  elapsed={elapsed/60:.1f}min")
    return train_loss_hist, test_mse_hist


N, D, BITS, EPOCHS = 8, 256, 8, 360
N_TRAIN, N_TEST = 768, 200

torch.manual_seed(0)
Xtr_pool, Xte_full = m.load_d256()
Xtr = Xtr_pool[:N_TRAIN]
Xte = Xte_full[:N_TEST]
slice_floor = float(((Xte - Xtr.mean(0, keepdim=True)) ** 2).mean())

print(f"QAT run: N={N} bits={BITS} epochs={EPOCHS} seed=0 warmup=0.5, WITH affine")
print(f"N_TRAIN={N_TRAIN}  N_TEST={N_TEST}  threads capped at 5")
print(f"slice-specific mean-floor: {slice_floor:.5f}\n")

t0 = time.time()
torch.manual_seed(0)
q_encoder = m.EdgeEncoder(N)
q_decoder = m.quantum_decoder_observables(N, D, layers=3, readout_affine=True)
q_train_loss, q_test_mse = train_qat(q_encoder, q_decoder, Xtr, Xte, epochs=EPOCHS, bits=BITS, tag="quantum")
q_time = time.time() - t0
print(f"quantum final test MSE: {q_test_mse[-1]:.5f}  (elapsed {q_time/60:.1f}min)\n")

t0 = time.time()
torch.manual_seed(0)
c_encoder = m.EdgeEncoder(N)
c_decoder = matched_classical_decoder(N, D)
c_train_loss, c_test_mse = train_qat(c_encoder, c_decoder, Xtr, Xte, epochs=EPOCHS, bits=BITS, tag="classical")
c_time = time.time() - t0
print(f"classical final test MSE: {c_test_mse[-1]:.5f}  (elapsed {c_time:.1f}s)\n")

print("=" * 60)
print(f"SUMMARY  N={N}  bits={BITS}  epochs={EPOCHS}  N_TRAIN={N_TRAIN}  N_TEST={N_TEST}  (affine ON)")
print(f"  quantum decoder    : {q_test_mse[-1]:.5f}")
print(f"  matched classical  : {c_test_mse[-1]:.5f}")
print(f"  slice mean-floor   : {slice_floor:.5f}")
print("=" * 60)

# ---- plots ----------------------------------------------------------------
epochs_x = list(range(1, EPOCHS + 1))
WARMUP_EPOCHS = int(0.5 * EPOCHS)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 12,
    "text.color": INK_PRIMARY,
    "axes.edgecolor": BASELINE,
    "axes.labelcolor": INK_SECONDARY,
    "xtick.color": INK_MUTED,
    "ytick.color": INK_MUTED,
    "axes.grid": True,
    "grid.color": GRIDLINE,
    "grid.linewidth": 0.8,
    "axes.axisbelow": True,
})

fig, (ax_loss, ax_mse) = plt.subplots(1, 2, figsize=(12, 4.8), facecolor=SURFACE)

for ax in (ax_loss, ax_mse):
    ax.set_facecolor(SURFACE)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.axvline(WARMUP_EPOCHS + 0.5, color=INK_MUTED, lw=1, ls=(0, (2, 2)), alpha=0.7)

ax_loss.plot(epochs_x, q_train_loss, color=COLOR_QUANTUM, lw=2, label="quantum")
ax_loss.plot(epochs_x, c_train_loss, color=COLOR_CLASSICAL, lw=2, label="classical")
ax_loss.set_title("Training loss per epoch", color=INK_PRIMARY, fontsize=13, loc="left")
ax_loss.set_xlabel("epoch")
ax_loss.set_ylabel("MSE (train batches)")
ax_loss.legend(frameon=False, loc="upper right")

ax_mse.plot(epochs_x, q_test_mse, color=COLOR_QUANTUM, lw=2, label="quantum")
ax_mse.plot(epochs_x, c_test_mse, color=COLOR_CLASSICAL, lw=2, label="classical")
ax_mse.axhline(slice_floor, color=COLOR_FLOOR, lw=1.2, ls=(0, (4, 2)), label=f"mean-floor ({slice_floor:.5f})")
ax_mse.set_title("Held-out test MSE per epoch", color=INK_PRIMARY, fontsize=13, loc="left")
ax_mse.set_xlabel("epoch")
ax_mse.set_ylabel("MSE (test set)")
ax_mse.legend(frameon=False, loc="upper right")

fig.suptitle(f"N={N} qubits, {BITS}-bit QAT, affine ON  ({N_TRAIN} train / {N_TEST} test, seed 0, 5-core cap)",
             color=INK_PRIMARY, fontsize=12, y=1.03)
fig.tight_layout()

out_path = "/home/fabio/Quantum/OurFramework/figures/qat_n8_8bit_360ep.png"
fig.savefig(out_path, dpi=180, facecolor=SURFACE, bbox_inches="tight")
print(f"\nsaved plot: {out_path}")
