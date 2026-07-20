"""Classical split-computing baselines from the literature, evaluated on the SAME
rate-distortion axes (MSE vs bits-per-latent, per bottleneck N) as this repo's `matched` and
`hybrid` decoders -- so the paper can show where its compression (classical AND hybrid) sits
relative to prior split-computing work, not only against its own internal baselines.

These are NOT ports of the original authors' code (both target CNN vision backbones and
ImageNet-scale classification/detection) -- they are faithful reimplementations of each
paper's core rate-distortion MECHANISM, adapted to the EdgeEncoder(N) -> Linear(N->D)
family used throughout this repo, trained/evaluated on the identical data/split as
everything else here.

  bottlefit-style   BottleFit's contribution is a *training strategy*: a lightweight
                     bottleneck trained END-TO-END AT a target bit-width (compression-aware
                     training), not quantized after the fact. This repo already has EXACTLY
                     that mechanism -- the `matched` classical decoder trained with
                     `train_qat` (run_experiment.py / qat_rescue.py). We reuse those numbers
                     here (from results_quant_table_qat.csv) rather than reimplement them.
                     Ref: Matsubara, Callegaro, Singh, Levorato, Restuccia, "BottleFit:
                     Learning Compressed Representations in Deep Neural Networks for
                     Effective and Efficient Split Computing," IEEE WoWMoM 2022.

  frankensplit-style FrankenSplit's contribution is a *shallow variational bottleneck*: the
                     encoder emits a stochastic code (mean + scale) trained with a
                     rate-distortion loss (reconstruction + KL against a learned factorized
                     prior) -- the standard variational-compression mechanism. This part IS
                     new code: VariationalEdgeEncoder + train_variational() below, using a
                     learned-scale factorized Gaussian prior as a tractable proxy for
                     FrankenSplit's learned entropy model. Ref: Furutanpey, Raith, Dustdar,
                     "FrankenSplit: Efficient Neural Feature Compression with Shallow
                     Variational Bottleneck Injection for Mobile Edge Computing," IEEE
                     Transactions on Mobile Computing 23(12), 2024.

Domain-matched additions (2026-07-06): BottleFit/FrankenSplit come from vision/classification
split-computing -- a fair comparison needs baselines actually used for SENSOR TELEMETRY
RECONSTRUCTION on edge hardware, so two more are added, read from the FULL papers (not just
abstracts) for a faithful reimplementation:

  physio_vae-style   Vora, Hajighasemi, Reynolds et al., "Real-Time Diagnostic Integrity Meets
                      Efficiency: A Novel Platform-Agnostic Architecture for Physiological
                      Signal Compression," arXiv:2312.12587 (2024). A beta-VAE (ResNet18
                      encoder/decoder in the original, on EEG/EMG/EOG/ECG spectrograms) with
                      loss = Recon + lambda*KL, lambda=0.1 fixed (NOT swept -- they sweep the
                      LATENT DIMENSION instead, same knob our own N-sweep already uses).
                      Deployed and power-measured on Jetson Nano AND Raspberry Pi 4 -- the
                      SAME hardware target as this project. Reuses VariationalEdgeEncoder +
                      train_variational (same general mechanism as FrankenSplit-style) at
                      their literal lambda=0.1, across our N_VALUES. NOTE: at our much smaller
                      model/data scale, lambda=0.1 is far above the ~1e-2 posterior-collapse
                      threshold calibrated for train_variational -- so this is trained BOTH as
                      literally specified (no warmup) and with warmup, and the collapse (if it
                      happens) is reported honestly rather than hidden.

  aae-style /        Gilbert, de Campos, Campista, "Asymmetric Autoencoders: An NN alternative
  caae-style          for resource-constrained devices in IoT networks," Ad Hoc Networks 156
                      (2024) 103412. The CLASSICAL archetype of this repo's own thesis: a MINIMAL
                      single-fully-connected-layer encoder on the sensor + all depth/features in
                      the cloud/server DECODER (deep FC = aae-style; depthwise-separable + HDC
                      conv = caae-style, their best). Their headline is the encoder-COST axis
                      (equal MSE at 5-7x fewer encoder FLOPs) -- exactly objective (B) here, so it
                      is drawn both on the bits/latent panels AND on a dedicated MSE-vs-encoder-
                      FLOPs figure (CLS_encoder_cost.pdf) that also carries this repo's CNN-encoder
                      systems and a VQC-on-the-cheap-encoder point (the direct objective-B test).
                      See AAEEncoder / AAEDecoder / CAAEDecoder / train_aae_variant_ptq below.

  eegdct-style       Zhu, Pan, Cetin, "Edge-Fog Computing-Enabled EEG Data Compression via
                      Asymmetrical Variational DCT Network," IEEE IoT Journal 2025
                      (arXiv:2503.09961). EDGE: per-channel DCT-III, split into subbands, a
                      LEARNABLE hard-threshold + scale per subband (the rate-controlling
                      sparsifying nonlinearity) -- see DCTEdgeCompressor. FOG: a cross-channel
                      adaptive filter (paper's formula, naturally suited to exactly 2 channels)
                      + inverse DCT -- see AdaptiveFilterDecoder. Loss: reconstruction MSE +
                      eps * a closed-form Laplacian-prior KL (sparsity-inducing), see
                      _laplacian_kl / train_eegdct. DECLARED SIMPLIFICATION: the paper's
                      fog-side multi-head attention mixes across C=64 EEG channels -- with our
                      C=2 HAR channels that degenerates (4 heads over 2 tokens), so it is
                      replaced by a plain linear reconstruction head.

Also included: two "give the hybrid decoder its best fair shot" variants, PTQ, same protocol
as results_quant_table.csv's `hybrid` curve, so they are directly comparable to it:

  hybrid_corr  reads N single-qubit <Z_i> AND the N(N-1)/2 two-qubit correlators <Z_i Z_j>
               (run_experiment.quantum_decoder_corr) instead of only the marginals -- exposes
               the entanglement the circuit creates but the standard readout discards.
  hybrid_deep  the standard readout, but a deeper VQC (Q_LAYERS doubled from the paper's
               default of 3) for more entangling capacity.

These do NOT change the comparison's rules (same encoder, same data, same PTQ protocol as
`hybrid`) -- they test whether the "no quantum advantage" finding is an artifact of an
under-powered decoder rather than tuning the result to a desired outcome.

Usage:
  ../.venv/bin/python baseline_splitcompute.py                    # full run (paper protocol)
  ../.venv/bin/python baseline_splitcompute.py --quick             # fast smoke test
  ../.venv/bin/python baseline_splitcompute.py --seeds 0 1 2 --epochs 60 --betas .01 .1 1 3
  ../.venv/bin/python baseline_splitcompute.py --deep-layers 8     # even deeper VQC variant

Requires results_quant_table_qat.csv (from `quantize_eval.py quant --qat`) for the
BottleFit-style curve; skips that curve with a warning if the file is missing.
Outputs: results_baselines.csv, figures/CLS_results_baselines.pdf
"""

import argparse
import csv
import os
import warnings
from collections import defaultdict

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "8")        # cap threads BEFORE numpy/torch import
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
torch.set_num_threads(8)

import run_experiment as R

warnings.filterwarnings("ignore")

_FIGDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")
_HERE = os.path.dirname(os.path.abspath(__file__))


# -------------------- FrankenSplit-style: shallow variational bottleneck --------------------
class VariationalEdgeEncoder(nn.Module):
    """Same CNN trunk as run_experiment.CNNEncoder, but emits (mu, logsigma) for a
    STOCHASTIC N-dim code instead of a single deterministic Tanh output -- the 'shallow
    variational bottleneck injection' FrankenSplit trains split-computing systems with."""
    def __init__(self, N):
        super().__init__()
        L = R.D // R.CHANNELS
        self.features = nn.Sequential(
            nn.Conv1d(R.CHANNELS, 8, kernel_size=7, stride=2, padding=3), nn.ReLU(),
            nn.Conv1d(8, 16, kernel_size=5, stride=2, padding=2), nn.ReLU(),
        )
        feat_dim = 16 * (L // 4)
        self.mu = nn.Sequential(nn.Flatten(), nn.Linear(feat_dim, N), nn.Tanh())
        self.logsigma = nn.Sequential(nn.Flatten(), nn.Linear(feat_dim, N))
        self.logsigma[-1].bias.data.fill_(-2.0)   # start near-deterministic (small sigma)

    def forward(self, x):
        x = x.view(x.size(0), R.CHANNELS, -1)
        f = self.features(x)
        mu = self.mu(f)
        logsigma = self.logsigma(f).clamp(-6, 2)
        return mu, logsigma


def _kl_to_factorized_gaussian(mu, logsigma, log_s):
    """KL(N(mu, sigma^2) || N(0, s^2)) per sample, summed over the N latent dims. `log_s` is
    a single learned scalar (factorized prior, shared across dims and samples) -- a tractable
    stand-in for FrankenSplit's learned per-channel entropy model."""
    sigma2 = (2 * logsigma).exp()
    s2 = (2 * log_s).exp()
    per_dim = log_s - logsigma + (sigma2 + mu ** 2) / (2 * s2) - 0.5
    return per_dim.sum(-1)   # (B,) nats, total over all N dims


def train_variational(encoder, decoder, Xtr, Xte, beta, epochs, warmup=0.3):
    """Rate-distortion training: L = MSE + beta * KL(q(z|x) || N(0, s^2)). Sweeping beta
    traces the rate-distortion curve (paper axis: MSE vs bits/latent) -- this IS the
    FrankenSplit mechanism (shallow variational bottleneck, entropy-model-driven rate loss).

    `warmup` (fraction of epochs) trains at beta=0 first, then LINEARLY ramps beta up to its
    target over the rest of training. Without this, even a tiny beta causes POSTERIOR
    COLLAPSE (mu/sigma settle to the prior, latent unused, MSE stuck at the mean-floor) --
    a well-known VAE failure mode; the same warmup philosophy `train_qat` uses for
    quantization (reach a working reconstruction first, then turn the constraint on).

    Returns (held-out MSE at z=mu, bits-per-latent implied by the held-out KL)."""
    log_s = nn.Parameter(torch.zeros(1))
    params = list(encoder.parameters()) + list(decoder.parameters()) + [log_s]
    opt = torch.optim.Adam(params, lr=R.LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    n = len(Xtr)
    N = None
    warmup_epochs = int(warmup * epochs)
    ramp_epochs = max(1, epochs - warmup_epochs)
    for ep in range(epochs):
        beta_ep = 0.0 if ep < warmup_epochs else beta * min(1.0, (ep - warmup_epochs + 1) / ramp_epochs)
        perm = torch.randperm(n)
        for i in range(0, n, R.BATCH):
            xb = Xtr[perm[i:i + R.BATCH]]
            opt.zero_grad()
            mu, logsigma = encoder(xb)
            N = mu.shape[1]
            z = mu + logsigma.exp() * torch.randn_like(mu)     # reparameterization
            mse = F.mse_loss(decoder(z), xb)
            kl = _kl_to_factorized_gaussian(mu, logsigma, log_s).mean()
            (mse + beta_ep * kl).backward()
            opt.step()
        sched.step()
    with torch.no_grad():
        mu, logsigma = encoder(Xte)
        mse = float(F.mse_loss(decoder(mu), Xte))               # deployment reads the mean (no sampling noise)
        kl_nats = float(_kl_to_factorized_gaussian(mu, logsigma, log_s).mean())
        bits_per_latent = kl_nats / np.log(2) / N
    return mse, bits_per_latent


# -------------------- physio-VAE-style: same mechanism as FrankenSplit-style, paper's own knobs --------------------
def train_physio_vae(N_VALUES, Xtr_pool, Xte, SEEDS, EPOCHS, lam=0.1, warmup=0.0):
    """Vora et al. 2024's beta-VAE recipe: loss = Recon + lambda*KL, lambda FIXED at 0.1 (their
    reported value), latent DIMENSION swept instead of lambda (mirrors our own N-sweep). Reuses
    VariationalEdgeEncoder/train_variational -- same mechanism as FrankenSplit-style, different
    (paper-specified) hyperparameters. `warmup=0.0` reproduces their protocol literally (they
    don't report a warmup); pass warmup>0 for the 'rescued' variant if lambda=0.1 collapses."""
    rows_by_key = defaultdict(list)
    for s in SEEDS:
        rng = np.random.default_rng(s)
        Xtr = Xtr_pool[rng.integers(0, len(Xtr_pool), R.N_TRAIN)]
        for N in N_VALUES:
            torch.manual_seed(s)
            enc = VariationalEdgeEncoder(N)
            dec = R.matched_classical_decoder(N)
            mse, bpl = train_variational(enc, dec, Xtr, Xte, lam, EPOCHS, warmup=warmup)
            rows_by_key[N].append((mse, bpl))
            print(f"  [seed {s} N={N} lambda={lam} warmup={warmup}] mse={mse:.4f} "
                  f"bits/latent={bpl:.2f}", flush=True)
    rows = []
    for N, vals in rows_by_key.items():
        mses = [v[0] for v in vals]
        bpls = [v[1] for v in vals]
        rows.append((N, float(np.mean(bpls)), float(np.mean(mses)), float(np.std(mses))))
    return rows


# -------------------- EEG-DCT-style: DCT compressor + adaptive filter + Laplacian rate-distortion ---
def _dct_matrix(L):
    """Orthogonal DCT-III basis (LxL): forward X = x @ B.T; inverse x = X @ B (B orthogonal)."""
    i = torch.arange(L).float().unsqueeze(1)
    l = torch.arange(L).float().unsqueeze(0)
    B = np.sqrt(2.0 / L) * torch.cos(np.pi / L * (i + 0.5) * l)
    B[:, 0] = np.sqrt(1.0 / L)
    return B


class DCTEdgeCompressor(nn.Module):
    """Edge side: per-channel DCT-III, split into N_SUB contiguous subbands, LEARNABLE
    per-(channel, subband) hard-threshold + scale -- the rate-controlling sparsifying
    nonlinearity (Zhu, Pan, Cetin 2025, Eq. 8-11). Hard-threshold via soft-threshold + add
    back t*sign(R): when |x|>t this recovers x exactly; when |x|<=t it is exactly 0."""
    def __init__(self, L, channels, n_sub=3):
        super().__init__()
        self.register_buffer("B", _dct_matrix(L))
        self.n_sub = n_sub
        self.bounds = [i * L // n_sub for i in range(n_sub + 1)]
        self.log_t = nn.Parameter(torch.full((channels, n_sub), -2.0))   # softplus'd threshold
        self.scale = nn.Parameter(torch.ones(channels, n_sub))

    def forward(self, x):   # x: (B, channels, L)
        X = x @ self.B.T
        out = torch.zeros_like(X)
        for n in range(self.n_sub):
            a, b = self.bounds[n], self.bounds[n + 1]
            t = F.softplus(self.log_t[:, n]).view(1, -1, 1)
            v = self.scale[:, n].view(1, -1, 1)
            xc = X[:, :, a:b]
            resid = torch.sign(xc) * F.relu(xc.abs() - t)      # soft-threshold
            hard = resid + t * torch.sign(resid)                # -> exact hard-threshold
            out[:, :, a:b] = hard * v
        return out   # sparse DCT code, same shape as input (B, channels, L)


class AdaptiveFilterDecoder(nn.Module):
    """Fog side: cross-channel adaptive filter (paper's formula; naturally suited to exactly
    C=2 channels) + inverse DCT. The paper's multi-head channel-attention (built for C=64 EEG
    electrodes) is replaced by a plain linear head -- attention over C=2 tokens degenerates."""
    def __init__(self, L, channels, D_out):
        super().__init__()
        self.register_buffer("B", _dct_matrix(L))
        self.channels = channels
        self.f = nn.Parameter(torch.zeros(channels - 1, L))
        self.g = nn.Parameter(torch.zeros(channels - 1, L))
        self.head = nn.Linear(channels * L, D_out)

    def forward(self, y):   # y: (B, channels, L) sparse DCT code
        u = [y[:, 0]]
        for c in range(1, self.channels):
            u.append(y[:, c] + y[:, c - 1] * self.f[c - 1])
        u = torch.stack(u, dim=1)
        s = []
        for c in range(self.channels - 1):
            s.append(u[:, c] + u[:, c + 1] * self.g[c])
        s.append(u[:, -1])
        s = torch.stack(s, dim=1)
        x_rec = s @ self.B                    # inverse DCT (B orthogonal)
        return self.head(x_rec.flatten(1))


def _laplacian_kl(y, lam):
    """Closed-form KL(Laplace(y; scale from data) || Laplace(0, lam)) per channel, summed over
    channels (Zhu, Pan, Cetin 2025, Eq. after 'BCI2'). Minimal when sum|y_l| = lam*L --
    sparsity-inducing on the SUM of the code, not on individual coefficients."""
    L = y.shape[-1]
    abs_sum = y.abs().sum(-1)                       # (B, C)
    mean_abs = (abs_sum / L).clamp_min(1e-8)
    kl = abs_sum / lam + L * np.log(lam) - L * torch.log(mean_abs) - L
    return kl.sum(-1)   # (B,) nats, total over channels


def train_eegdct(encoder, decoder, Xtr, Xte, eps, lam, epochs, warmup=0.3):
    """AVDCT-Net-style training: L = MSE + eps * Laplacian-KL(y; lam). `eps` sweeps the
    rate-distortion trade-off (paper's rate-distortion knob, analogous to beta in
    train_variational). `warmup` is NOT in the original paper -- added for the same
    posterior/threshold-collapse reason train_variational needs it at our much smaller
    model/data scale (declared, not hidden)."""
    params = list(encoder.parameters()) + list(decoder.parameters())
    opt = torch.optim.Adam(params, lr=R.LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    n = len(Xtr)
    warmup_epochs = int(warmup * epochs)
    ramp_epochs = max(1, epochs - warmup_epochs)
    C, L = R.CHANNELS, R.D // R.CHANNELS
    for ep in range(epochs):
        eps_ep = 0.0 if ep < warmup_epochs else eps * min(1.0, (ep - warmup_epochs + 1) / ramp_epochs)
        perm = torch.randperm(n)
        for i in range(0, n, R.BATCH):
            xb = Xtr[perm[i:i + R.BATCH]]
            opt.zero_grad()
            xc = xb.view(-1, C, L)
            y = encoder(xc)
            mse = F.mse_loss(decoder(y), xb)
            kl = _laplacian_kl(y, lam).mean()
            (mse + eps_ep * kl).backward()
            opt.step()
        sched.step()
    with torch.no_grad():
        xc = Xte.view(-1, C, L)
        y = encoder(xc)
        mse = float(F.mse_loss(decoder(y), Xte))
        kl_nats = float(_laplacian_kl(y, lam).mean())
        n_eff = float((y.abs() > 1e-6).float().sum(-1).sum(-1).mean().clamp_min(1.0))
        bits_per_latent = kl_nats / np.log(2) / n_eff   # bits per RETAINED (nonzero) coefficient
    return mse, bits_per_latent


def train_eegdct_sweep(N_VALUES, Xtr_pool, Xte, SEEDS, EPOCHS, EPS_LIST, lam=1e-5):
    """Rate-distortion sweep over `eps` (paper's rate knob). N_VALUES is unused for the
    architecture itself (this method doesn't reduce dimensionality via a bottleneck N -- it
    keeps the full D-dim signal and compresses via SPARSITY, unlike every other curve here) but
    is kept as an argument for interface symmetry; results are reported once, not per N."""
    rows = defaultdict(list)   # eps -> [(mse, bits_per_latent), ...]
    C, L = R.CHANNELS, R.D // R.CHANNELS
    for s in SEEDS:
        rng = np.random.default_rng(s)
        Xtr = Xtr_pool[rng.integers(0, len(Xtr_pool), R.N_TRAIN)]
        for eps in EPS_LIST:
            torch.manual_seed(s)
            enc = DCTEdgeCompressor(L, C)
            dec = AdaptiveFilterDecoder(L, C, R.D)
            mse, bpl = train_eegdct(enc, dec, Xtr, Xte, eps, lam, EPOCHS)
            rows[eps].append((mse, bpl))
            print(f"  [seed {s} eps={eps}] mse={mse:.4f} bits/retained-coeff={bpl:.2f}", flush=True)
    return [(float(np.mean([v[1] for v in vals])), float(np.mean([v[0] for v in vals])),
             float(np.std([v[0] for v in vals]))) for eps, vals in rows.items()]


# -------------------- Asymmetric-AE-style: Gilbert et al. (Ad Hoc Networks 2024) --------------------
# The canonical CLASSICAL version of THIS repo's thesis: a MINIMAL encoder on the sensor node
# (a single fully-connected layer -- weight matrix + bias + activation, the cheapest possible)
# and ALL the depth/features pushed into the cloud/server-side DECODER. Gilbert et al.'s headline
# result is on the encoder-COST axis: a deep (or convolutional) decoder lets the single-layer
# encoder match/beat deep SYMMETRIC AEs while executing 5-7x fewer encoder FLOPs. That axis is
# exactly objective (B) here -- "at equal MSE, a cheaper encoder" -- so this baseline is placed
# both on the usual bits/latent rate-distortion panels AND on a dedicated MSE-vs-encoder-FLOPs
# figure. Ref: M.S. Gilbert, M.L.R. de Campos, M.E.M. Campista, "Asymmetric Autoencoders: An NN
# alternative for resource-constrained devices in IoT networks," Ad Hoc Networks 156 (2024) 103412.
#
# Faithful-mechanism adaptations to this repo's setting (declared, not hidden):
#   - latent: their sigmoid-coded [0,1] code + per-batch min/max side-info is replaced by a Tanh
#     [-1,1] code, to match this repo's per-channel [-1,1] scaling and its PTQ quantizer (so the
#     AAE lands on the SAME bits/latent axis as `matched`/`hybrid`);
#   - output: their sigmoid reconstruction head is replaced by a plain linear expansion, this
#     repo's convention for every decoder (targets are unsquashed [-1,1], MSE on the raw output);
#   - CAAE: the paper's C=64-channel cross-channel attention degenerates at our CHANNELS=2, so the
#     conv decoder reconstructs the 2x128 waveform directly (depthwise-separable convs + an HDC
#     block with parallel dilations 1/2/3 + linear upsampling), as their CAAE-3.x/4.x do.
class AAEEncoder(nn.Module):
    """Gilbert et al.'s asymmetric-AE encoder: a SINGLE fully-connected layer D->N. This is the
    whole point -- the encoder stored on the sensor node is one weight matrix + bias + activation,
    the minimal-FLOPs compressor the decoder's depth is designed to compensate for."""
    def __init__(self, N):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(R.D, N), nn.Tanh())   # Tanh -> [-1,1] latent (see note)

    def forward(self, x):
        return self.enc(x)


def _aae_widths(N, depth):
    """Hidden-layer widths that grow smoothly from N up to D over `depth` layers (Gilbert et al.
    Table 2's AAE-k family, e.g. 25->40->55->70->85->100 scaled here from N to D=256)."""
    return [int(round(w)) for w in np.linspace(N, R.D, depth + 2)][1:-1]


class AAEDecoder(nn.Module):
    """Deep fully-connected decoder (SeLU hidden activations, Gilbert et al.'s choice), widths
    growing N -> ... -> D. All the model's depth lives HERE, away from the sensor node; the
    encoder stays a single FC layer. `depth`=4 mirrors their deepest fully-connected AAE-4."""
    def __init__(self, N, depth=4):
        super().__init__()
        widths = [N] + _aae_widths(N, depth) + [R.D]
        layers = []
        for i in range(len(widths) - 1):
            layers.append(nn.Linear(widths[i], widths[i + 1]))
            if i < len(widths) - 2:
                layers.append(nn.SELU())        # hidden activation; output layer stays linear
        self.dec = nn.Sequential(*layers)

    def forward(self, z):
        return self.dec(z)


class _DWSepConv1d(nn.Module):
    """Depthwise-separable Conv1d (Gilbert et al. use these in the CAAE): a depthwise conv (one
    filter per channel) followed by a pointwise 1x1 conv that mixes channels -- richer features
    with fewer parameters than a full conv."""
    def __init__(self, cin, cout, k=3):
        super().__init__()
        self.dw = nn.Conv1d(cin, cin, k, padding=k // 2, groups=cin)
        self.pw = nn.Conv1d(cin, cout, 1)

    def forward(self, x):
        return self.pw(self.dw(x))


class _HDCBlock(nn.Module):
    """Hybrid Dilated Convolution block: parallel kernels with dilations 1/2/3 (different
    receptive fields, complementary features), summed -- Gilbert et al.'s best CAAEs use it."""
    def __init__(self, c):
        super().__init__()
        self.branches = nn.ModuleList(
            [nn.Conv1d(c, c, 3, padding=d, dilation=d) for d in (1, 2, 3)])

    def forward(self, x):
        return sum(b(x) for b in self.branches)


class CAAEDecoder(nn.Module):
    """Convolutional asymmetric decoder (Gilbert et al.'s best-performing model family). Projects
    the N-dim latent to a small (C0, L0) feature map, then linearly upsamples x2 three times
    (16->128) with depthwise-separable conv blocks and one HDC block, and a final 1x1 conv fuses
    to the CHANNELS-channel waveform. Exploits the telemetry's temporal correlations that the
    single-FC encoder cannot -- the paper's point that decoder-side features beat encoder depth."""
    def __init__(self, N, C0=16, L0=16):
        super().__init__()
        L = R.D // R.CHANNELS
        assert L0 * 8 == L, f"CAAE upsampling reaches {L0*8}, need L={L}"   # 16 -> 128
        self.C0, self.L0 = C0, L0
        self.fc = nn.Linear(N, C0 * L0)
        self.up = nn.Upsample(scale_factor=2, mode="linear", align_corners=False)
        self.block1 = _DWSepConv1d(C0, 16)
        self.hdc = _HDCBlock(16)
        self.block2 = _DWSepConv1d(16, 8)
        self.block3 = _DWSepConv1d(8, 8)
        self.act = nn.SELU()
        self.out = nn.Conv1d(8, R.CHANNELS, 1)   # fuse to CHANNELS; linear output (see note)

    def forward(self, z):
        h = self.fc(z).view(z.size(0), self.C0, self.L0)         # (B, C0, 16)
        h = self.act(self.block1(self.up(h)))                    # -> (B, 16, 32)
        h = self.act(self.hdc(h))                                # HDC at L=32
        h = self.act(self.block2(self.up(h)))                    # -> (B, 8, 64)
        h = self.act(self.block3(self.up(h)))                    # -> (B, 8, 128)
        return self.out(h).flatten(1)                            # (B, CHANNELS*128) = (B, D)


def train_aae_variant_ptq(decoder_fn, Xtr_pool, Xte, N_VALUES, BITS, SEEDS, EPOCHS, q_layers=None):
    """PTQ rate-distortion for an asymmetric-AE variant: the MINIMAL single-FC AAEEncoder plus
    `decoder_fn(N)` (AAEDecoder / CAAEDecoder, or R.quantum_decoder / R.quantum_decoder_corr to
    test objective B -- a quantum decoder on the cheapest encoder). Same protocol as
    train_hybrid_variant_ptq (train full precision, quantize the latent across BITS at eval), so
    the curve is directly comparable to `matched`/`hybrid`. `q_layers`, if given, temporarily
    overrides R.Q_LAYERS (a deeper VQC) for the duration of this call -- used for the 'best-shot'
    powered hybrid-FC variant. Returns rows (N, bits, mse_mean, mse_std)."""
    orig_q_layers = R.Q_LAYERS
    if q_layers is not None:
        R.Q_LAYERS = q_layers
    rows_by_key = defaultdict(list)
    try:
        for s in SEEDS:
            rng = np.random.default_rng(s)
            Xtr = Xtr_pool[rng.integers(0, len(Xtr_pool), R.N_TRAIN)]
            for N in N_VALUES:
                torch.manual_seed(s)
                enc, dec = AAEEncoder(N), decoder_fn(N)
                R.train(enc, dec, Xtr, Xte, EPOCHS)
                enc.eval(); dec.eval()
                with torch.no_grad():
                    z = enc(Xte)
                    for b in BITS:
                        mse = float(((dec(_quantize_ptq(z, b)) - Xte) ** 2).mean())
                        rows_by_key[(N, b)].append(mse)
                print(f"  [seed {s} N={N} q_layers={R.Q_LAYERS}] done", flush=True)
    finally:
        R.Q_LAYERS = orig_q_layers
    return [(N, b, float(np.mean(v)), float(np.std(v))) for (N, b), v in rows_by_key.items()]


def train_aae_qat(decoder_fn, Xtr_pool, Xte, N_VALUES, SEEDS, EPOCHS, bits=1, q_layers=None):
    """QAT (train AT the target bit-width, warmup then straight-through quantizer) for an
    AAEEncoder + decoder_fn system -- the FAIR low-bit protocol, since PTQ can unfairly penalize
    a decoder at 1 bit. Used to compare 1-bit robustness on the CHEAP FC encoder apples-to-apples
    across classical (AAEDecoder/CAAEDecoder) and the powered VQC decoders. Reuses R.train_qat
    (same warmup + LR-restart schedule both decoders get). Returns rows (N, bits, mean, std)."""
    orig_q_layers = R.Q_LAYERS
    if q_layers is not None:
        R.Q_LAYERS = q_layers
    rows = defaultdict(list)
    try:
        for s in SEEDS:
            rng = np.random.default_rng(s)
            Xtr = Xtr_pool[rng.integers(0, len(Xtr_pool), R.N_TRAIN)]
            for N in N_VALUES:
                torch.manual_seed(s)
                mse = R.train_qat(AAEEncoder(N), decoder_fn(N), Xtr, Xte, EPOCHS, bits=bits)
                rows[N].append(mse)
                print(f"  [QAT {bits}b seed {s} N={N} q_layers={R.Q_LAYERS}] mse={mse:.4f}", flush=True)
    finally:
        R.Q_LAYERS = orig_q_layers
    return [(N, bits, float(np.mean(v)), float(np.std(v))) for N, v in rows.items()]


# -------------------- encoder-cost accounting (objective B: cheaper encoder at equal MSE) --------
def _encoder_cost(encoder):
    """(params, FLOPs) of an encoder. FLOPs use Gilbert et al.'s convention (multiplications +
    additions ~= 2 x MACs), reproduced exactly for Linear so an AE-0-style Linear(100->25) gives
    their Table 4 numbers (2525 params, ~5025 FLOPs). Conv1d/GRU counted from the shapes seen in a
    dummy forward pass. Lets every system (single-FC AAE encoder vs this repo's CNN encoder) be
    placed on one MSE-vs-encoder-FLOPs plane -- the axis objective (B) is read on."""
    params = sum(p.numel() for p in encoder.parameters())
    flops = [0]
    hooks = []

    def lin_hook(m, inp, out):
        flops[0] += 2 * m.in_features * m.out_features

    def conv_hook(m, inp, out):
        Lout = out.shape[-1]
        flops[0] += 2 * m.out_channels * Lout * (m.in_channels // m.groups) * m.kernel_size[0]

    def gru_hook(m, inp, out):
        L = inp[0].shape[1] if inp[0].dim() == 3 else 1
        g = 3 * m.hidden_size * (m.input_size + m.hidden_size)   # 3 gates, input+recurrent
        flops[0] += 2 * g * L

    for mod in encoder.modules():
        if isinstance(mod, nn.Linear):
            hooks.append(mod.register_forward_hook(lin_hook))
        elif isinstance(mod, nn.Conv1d):
            hooks.append(mod.register_forward_hook(conv_hook))
        elif isinstance(mod, nn.GRU):
            hooks.append(mod.register_forward_hook(gru_hook))
    encoder.eval()
    with torch.no_grad():
        encoder(torch.zeros(1, R.D))
    for h in hooks:
        h.remove()
    return params, flops[0]


def _fullprec_mse(rows):
    """Extract full-precision (highest-bit) MSE per N from a rows list [(N, bits, mean, std), ...]."""
    best = {}
    for N, b, m, s in rows:
        if N not in best or b > best[N][0]:
            best[N] = (b, m, s)
    return {N: (m, s) for N, (b, m, s) in best.items()}


def _export_encoder_cost_csv(series, fname="results_encoder_cost.csv"):
    """series: label -> (encoder_factory, rows). Writes one row per (label, N) with the encoder's
    params/FLOPs and the full-precision MSE -- drives CLS_encoder_cost.pdf (the objective-B view)."""
    path = os.path.join(_HERE, R.tagged(fname))
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["system", "N", "enc_params", "enc_flops", "mse_mean", "mse_std"])
        for label, (enc_factory, rows) in series.items():
            mse_by_N = _fullprec_mse(rows)
            for N in sorted(mse_by_N):
                p, fl = _encoder_cost(enc_factory(N))
                m, s = mse_by_N[N]
                w.writerow([label, N, p, fl, f"{m:.5f}", f"{s:.5f}"])
    print(f"Saved -> {path}")


def _export_qat1_csv(qat1, fname="results_encoder_cost_qat1.csv"):
    """qat1: label -> rows [(N, bits, mse_mean, mse_std), ...]. Writes the fair 1-bit QAT
    shootout on the cheap FC encoder and prints a per-N table with the winning decoder, so the
    objective-B question at 1 bit ('does the best-shot VQC beat the classical decoders?') is
    answered explicitly rather than left to the reader."""
    path = os.path.join(_HERE, R.tagged(fname))
    labels = list(qat1)
    by_N = defaultdict(dict)
    for label, rows in qat1.items():
        for N, b, m, s in rows:
            by_N[N][label] = (m, s)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["system", "N", "bits", "mse_mean", "mse_std"])
        for label, rows in qat1.items():
            for N, b, m, s in rows:
                w.writerow([label, N, b, f"{m:.5f}", f"{s:.5f}"])
    print(f"Saved -> {path}")
    short = lambda l: l.split("enc,")[-1].strip(" )")   # 'deep dec' / 'conv dec' / 'VQC dec' / 'deep+corr VQC'
    print("\n  QAT @1 bit on the CHEAP FC encoder (lower MSE = better; winner in [] ):")
    print("    N  | " + " | ".join(f"{short(l):>16}" for l in labels))
    for N in sorted(by_N):
        best = min(by_N[N], key=lambda l: by_N[N][l][0])
        cells = []
        for l in labels:
            m, s = by_N[N][l]
            cells.append(f"{('['+format(m,'.4f')+']') if l == best else format(m, '.4f'):>16}")
        print(f"    {N:>2} | " + " | ".join(cells))


# systems on the encoder-cost plane: label -> (color, marker). Lower-left (low MSE, cheap encoder)
# is better; a system whose frontier sits to the LEFT reaches a given MSE with a cheaper encoder.
_COST_SERIES = {
    "classical (CNN enc, matched dec)":   ("#ff7f0e", "o"),
    "hybrid (CNN enc, VQC dec)":          ("#1f77b4", "d"),
    "AAE (FC enc, deep dec)":             ("#2ca02c", "s"),
    "CAAE (FC enc, conv dec)":            ("#17becf", "v"),
    "hybrid (FC enc, VQC dec)":           ("#d62728", "*"),
    "hybrid (FC enc, deep+corr VQC)":     ("#9467bd", "X"),   # objective-B best shot
}


def _plot_encoder_cost(csv_name="results_encoder_cost.csv", fname="CLS_encoder_cost.pdf"):
    """Objective-B figure: full-precision reconstruction MSE vs encoder FLOPs (log-log). Each
    system's points (one per N) trace an encoder-cost/fidelity frontier; the leftmost frontier at
    a given MSE is the one that reconstructs equally well with the cheapest sensor-side encoder."""
    csv_name, fname = R.tagged(csv_name), R.tagged(fname)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        path = os.path.join(_HERE, csv_name)
        if not os.path.exists(path):
            print(f"(encoder-cost plot skipped: {path} not found)")
            return
        rows = list(csv.DictReader(open(path)))
        fig, ax = plt.subplots(figsize=(6.4, 4.6))
        for label, (color, marker) in _COST_SERIES.items():
            s = sorted([r for r in rows if r["system"] == label], key=lambda r: float(r["enc_flops"]))
            if not s:
                continue
            ax.errorbar([float(r["enc_flops"]) for r in s], [float(r["mse_mean"]) for r in s],
                        yerr=[float(r["mse_std"]) for r in s], marker=marker, capsize=3,
                        color=color, label=label, linestyle="-" if len(s) > 1 else "none")
            for r in s:                                   # annotate each point with its N
                ax.annotate(f"N={r['N']}", (float(r["enc_flops"]), float(r["mse_mean"])),
                            fontsize=6, textcoords="offset points", xytext=(3, 3))
        ax.axhline(0.01562, ls="--", color="k", lw=0.8, alpha=0.6)   # predict-the-mean floor
        ax.annotate("predict-the-mean (0 bits)", (ax.get_xlim()[0], 0.01562),
                    fontsize=7, va="bottom")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel("encoder FLOPs per compression (log, lower is cheaper)")
        ax.set_ylabel("reconstruction MSE (log, lower is better)")
        ax.set_title("Objective B: reconstruction fidelity vs encoder cost")
        ax.grid(alpha=.3, which="both")
        ax.legend(fontsize=8, frameon=False)
        os.makedirs(_FIGDIR, exist_ok=True)
        out = os.path.join(_FIGDIR, fname)
        fig.tight_layout(); fig.savefig(out, bbox_inches="tight")
        print(f"Saved -> {out}")
    except Exception as e:
        print(f"(encoder-cost plot skipped: {e})")


# -------------------- hybrid variants: give the quantum decoder its best fair shot --------------------
def _quantize_ptq(z, bits):
    lv = 2 ** bits
    return torch.round((torch.clamp(z, -1, 1) + 1) / 2 * (lv - 1)) / (lv - 1) * 2 - 1


def train_hybrid_variant_ptq(decoder_fn, Xtr_pool, Xte, N_VALUES, BITS, SEEDS, EPOCHS, q_layers=None):
    """PTQ rate-distortion (train once at full precision, quantize the latent at eval across
    BITS) for a hybrid decoder variant -- the SAME protocol quantize_eval.py's `quant` PTQ
    branch uses for the `hybrid` curve in results_quant_table.csv, so results are directly
    comparable. `q_layers`, if given, temporarily overrides R.Q_LAYERS (deeper/shallower VQC)
    for the duration of this call only."""
    orig_q_layers = R.Q_LAYERS
    if q_layers is not None:
        R.Q_LAYERS = q_layers
    rows_by_key = defaultdict(list)
    try:
        for s in SEEDS:
            rng = np.random.default_rng(s)
            Xtr = Xtr_pool[rng.integers(0, len(Xtr_pool), R.N_TRAIN)]
            for N in N_VALUES:
                torch.manual_seed(s)
                enc, dec = R.EdgeEncoder(N), decoder_fn(N)
                R.train(enc, dec, Xtr, Xte, EPOCHS)
                enc.eval(); dec.eval()
                with torch.no_grad():
                    z = enc(Xte)
                    for b in BITS:
                        mse = float(((dec(_quantize_ptq(z, b)) - Xte) ** 2).mean())
                        rows_by_key[(N, b)].append(mse)
                print(f"  [seed {s} N={N} q_layers={R.Q_LAYERS}] done", flush=True)
    finally:
        R.Q_LAYERS = orig_q_layers
    return [(N, b, float(np.mean(vals)), float(np.std(vals))) for (N, b), vals in rows_by_key.items()]


# -------------------- BottleFit-style: reuse the existing QAT'd matched decoder --------------------
def _load_bottlefit_curve():
    """BottleFit-style points = the `matched` decoder trained with `train_qat` (already the
    end-to-end, compression-aware-training mechanism BottleFit proposes) -- read straight
    from results_quant_table_qat.csv, no retraining."""
    path = os.path.join(_HERE, f"results_quant_table{R.dataset_tag()}_qat.csv")
    if not os.path.exists(path):
        print(f"(bottlefit-style curve skipped: {path} not found -- run "
              f"`quantize_eval.py quant --qat` first)")
        return []
    rows = []
    with open(path) as f:
        for row in csv.DictReader(f):
            if row["decoder"] == "matched":
                rows.append((int(row["N"]), int(row["bits"]),
                             float(row["mse_mean"]), float(row["mse_std"])))
    return rows


def _load_ptq_curve(decoder_name, purpose):
    """This repo's own PTQ results for `decoder_name` (results_quant_table.csv), plotted
    for reference alongside the two literature baselines."""
    path = os.path.join(_HERE, f"results_quant_table{R.dataset_tag()}.csv")
    if not os.path.exists(path):
        print(f"({purpose} curve skipped: {path} not found -- run "
              f"`quantize_eval.py quant --control` first)")
        return []
    rows = []
    with open(path) as f:
        for row in csv.DictReader(f):
            if row["decoder"] == decoder_name:
                rows.append((int(row["N"]), int(row["bits"]),
                             float(row["mse_mean"]), float(row["mse_std"])))
    return rows


# -------------------- CSV export + figure --------------------
def _export_csv(fs_res, N_VALUES, BETAS, bottlefit_rows, matched_rows, hybrid_rows,
                 hybrid_corr_rows, hybrid_deep_rows, physio_rows, eegdct_rows,
                 aae_rows=(), caae_rows=(), fname="results_baselines.csv"):
    path = os.path.join(_HERE, R.tagged(fname))
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["baseline", "N", "bits_per_latent", "mse_mean", "mse_std"])
        for N, b, m, s in aae_rows:
            w.writerow(["aae_style", N, b, f"{m:.5f}", f"{s:.5f}"])
        for N, b, m, s in caae_rows:
            w.writerow(["caae_style", N, b, f"{m:.5f}", f"{s:.5f}"])
        for N, b, m, s in matched_rows:
            w.writerow(["this_repo_matched_ptq", N, b, f"{m:.5f}", f"{s:.5f}"])
        for N, b, m, s in hybrid_rows:
            w.writerow(["this_repo_hybrid_ptq", N, b, f"{m:.5f}", f"{s:.5f}"])
        for N, b, m, s in hybrid_corr_rows:
            w.writerow(["this_repo_hybrid_corr_ptq", N, b, f"{m:.5f}", f"{s:.5f}"])
        for N, b, m, s in hybrid_deep_rows:
            w.writerow(["this_repo_hybrid_deepvqc_ptq", N, b, f"{m:.5f}", f"{s:.5f}"])
        for N, b, m, s in bottlefit_rows:
            w.writerow(["bottlefit_style_matched_qat", N, b, f"{m:.5f}", f"{s:.5f}"])
        for (N, beta), vals in fs_res.items():
            arr = np.array([v[0] for v in vals])
            bpl = np.mean([v[1] for v in vals])
            w.writerow(["frankensplit_style", N, f"{bpl:.3f}", f"{arr.mean():.5f}", f"{arr.std():.5f}"])
        for N, bpl, m, s in physio_rows:
            w.writerow(["physio_vae_style", N, f"{bpl:.3f}", f"{m:.5f}", f"{s:.5f}"])
        for bpl, m, s in eegdct_rows:
            w.writerow(["eegdct_style", "n/a (no bottleneck N)", f"{bpl:.3f}", f"{m:.5f}", f"{s:.5f}"])
    print(f"Saved -> {path}")


# series drawn in CLS_results_baselines.pdf: CSV key -> (label, color, marker).
# Deliberately EXCLUDED from the figure (still in the CSV): eegdct_style (no bottleneck N,
# not comparable panel-by-panel), this_repo_hybrid_ptq and this_repo_hybrid_corr_ptq (the
# figure shows ONLY the deep-VQC hybrid -- the variant that gives the quantum decoder its
# best shot). `matched` is labelled "classical" in every figure.
_PLOT_SERIES = {
    "this_repo_matched_ptq":        ("classical (this repo, PTQ)",        "#ff7f0e", "o"),
    "this_repo_hybrid_deepvqc_ptq": ("hybrid (deep VQC, PTQ)",            "#1f77b4", "d"),
    "bottlefit_style_matched_qat":  ("BottleFit-style (classical, QAT)",  "#2ca02c", "s"),
    "frankensplit_style":           ("FrankenSplit-style (variational)",  "#9467bd", "^"),
    "physio_vae_style":             ("physio-VAE-style (λ=0.1)",          "#8c564b", "P"),
    "aae_style":                    ("AAE-style (FC enc, deep dec)",      "#7f7f7f", "s"),
    "caae_style":                   ("CAAE-style (FC enc, conv dec)",     "#17becf", "v"),
}


def _plot_comparison(csv_name="results_baselines.csv", fname="CLS_results_baselines.pdf"):
    """Comparison figure, driven ENTIRELY by results_baselines.csv (so `--plot-only`
    restyles without retraining). One panel per N, only the _PLOT_SERIES curves, x ticks at
    the bit levels actually tested, legend BELOW the panels (never on the axes). Dataset-tagged
    (e.g. results_baselines_mitbih.csv -> CLS_results_baselines_mitbih.pdf)."""
    csv_name, fname = R.tagged(csv_name), R.tagged(fname)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        os.makedirs(_FIGDIR, exist_ok=True)
        rows = [r for r in csv.DictReader(open(os.path.join(_HERE, csv_name)))
                if r["baseline"] in _PLOT_SERIES]
        for r in rows:
            r["N"] = int(r["N"])
            r["bits_per_latent"] = float(r["bits_per_latent"])
            r["mse_mean"], r["mse_std"] = float(r["mse_mean"]), float(r["mse_std"])
        N_VALUES = sorted({r["N"] for r in rows})
        tick_bits = sorted({r["bits_per_latent"] for r in rows
                            if r["bits_per_latent"].is_integer()})
        n = len(N_VALUES)
        fig, axes = plt.subplots(1, n, figsize=(3.4 * n, 4.1), sharey=True, squeeze=False)
        axes = list(axes[0])
        for ax, N in zip(axes, N_VALUES):
            for key, (label, color, marker) in _PLOT_SERIES.items():
                s = sorted([r for r in rows if r["baseline"] == key and r["N"] == N],
                           key=lambda r: -r["bits_per_latent"])
                if not s:
                    continue
                ax.errorbar([r["bits_per_latent"] for r in s], [r["mse_mean"] for r in s],
                            yerr=[r["mse_std"] for r in s], marker=marker, capsize=3,
                            color=color, label=label,
                            linestyle="none" if len(s) == 1 else "-")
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
        fig.suptitle("Classical split-computing baselines vs. this repo's compression")
        fig.tight_layout(rect=(0, 0.09, 1, 0.96))
        out = os.path.join(_FIGDIR, fname)
        fig.savefig(out, bbox_inches="tight")
        print(f"Saved -> {out}")
    except Exception as e:
        print(f"(comparison plot skipped: {e})")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", type=int, nargs="+")
    p.add_argument("--epochs", type=int)
    p.add_argument("--betas", type=float, nargs="+")
    p.add_argument("--deep-layers", type=int, default=6,
                    help="Q_LAYERS for the 'hybrid_deep' variant (paper default is 3)")
    p.add_argument("--physio-warmup", type=float, default=0.0,
                    help="warmup fraction for physio-VAE-style (0.0 = paper's literal protocol)")
    p.add_argument("--eegdct-eps", type=float, nargs="+",
                    help="rate sweep for EEG-DCT-style (default calibrated empirically)")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--plot-only", action="store_true",
                    help="regenerate the figure from results_baselines.csv, no training")
    a = p.parse_args()

    if a.plot_only:
        _plot_comparison()
        _plot_encoder_cost()
        return

    N_VALUES = [4, 8] if a.quick else R.N_VALUES
    SEEDS = a.seeds or ([0] if a.quick else [0, 1, 2])
    EPOCHS = a.epochs or (5 if a.quick else 60)
    BITS = [4, 1] if a.quick else [8, 4, 3, 2, 1]   # same bit levels as results_quant_table.csv
    # log-spaced to cover ~0.3 to ~6 bits/latent (matches the PTQ study's 1-8 bit range);
    # calibrated empirically -- posterior collapse to 0 bits happens above ~1e-2 (see
    # train_variational's warmup docstring), so the sweep stays below that.
    BETAS = a.betas or ([1e-4] if a.quick else [1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2])

    Xtr_pool, Xte = R.load_d256()
    floor = float(((Xte - Xtr_pool.mean(0, keepdim=True)) ** 2).mean())
    print(f"[baseline_splitcompute] N={N_VALUES} betas={BETAS} seeds={SEEDS} epochs={EPOCHS} "
          f"mean-floor={floor:.5f}\n")

    fs_res = defaultdict(list)   # (N, beta) -> [(mse, bits_per_latent), ...] across seeds
    for s in SEEDS:
        rng = np.random.default_rng(s)
        Xtr = Xtr_pool[rng.integers(0, len(Xtr_pool), R.N_TRAIN)]
        for N in N_VALUES:
            for beta in BETAS:
                torch.manual_seed(s)
                enc = VariationalEdgeEncoder(N)
                dec = R.matched_classical_decoder(N)   # same middle-block capacity as `matched`
                mse, bpl = train_variational(enc, dec, Xtr, Xte, beta, EPOCHS)
                fs_res[(N, beta)].append((mse, bpl))
                print(f"  [seed {s} N={N} beta={beta}] mse={mse:.4f} bits/latent={bpl:.2f}", flush=True)

    print("\n[hybrid, corr readout] -- exposes two-qubit correlators to the classical expansion")
    hybrid_corr_rows = train_hybrid_variant_ptq(R.quantum_decoder_corr, Xtr_pool, Xte,
                                                 N_VALUES, BITS, SEEDS, EPOCHS)

    print(f"\n[hybrid, deeper VQC] -- Q_LAYERS={a.deep_layers} (paper default 3)")
    hybrid_deep_rows = train_hybrid_variant_ptq(R.quantum_decoder, Xtr_pool, Xte,
                                                 N_VALUES, BITS, SEEDS, EPOCHS, q_layers=a.deep_layers)

    print(f"\n[physio-VAE-style] -- lambda=0.1 (paper's literal value), warmup={a.physio_warmup}")
    physio_rows = train_physio_vae(N_VALUES, Xtr_pool, Xte, SEEDS, EPOCHS,
                                    lam=0.1, warmup=a.physio_warmup)

    # calibrated empirically: below ~1e-8 the code is barely thresholded (near-lossless, but
    # the KL-based bits estimate is then astronomically large and not physically meaningful);
    # above ~1e-4 the achievable sparsity saturates (~8 bits/retained-coeff, MSE~0.011) and
    # stops moving even at eps=100 -- this ceiling is itself worth reporting, not hidden.
    EPS_LIST = a.eegdct_eps or ([1e-4] if a.quick else [1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3])
    print(f"\n[EEG-DCT-style] -- eps={EPS_LIST} lam=1e-3 (calibrated together, see train_eegdct_sweep)")
    eegdct_rows = train_eegdct_sweep(N_VALUES, Xtr_pool, Xte, SEEDS, EPOCHS, EPS_LIST, lam=1e-3)

    print("\n[AAE-style] Gilbert et al. asymmetric AE -- single-FC encoder + deep FC decoder")
    aae_rows = train_aae_variant_ptq(AAEDecoder, Xtr_pool, Xte, N_VALUES, BITS, SEEDS, EPOCHS)
    print("\n[CAAE-style] Gilbert et al. -- single-FC encoder + convolutional decoder (their best)")
    caae_rows = train_aae_variant_ptq(CAAEDecoder, Xtr_pool, Xte, N_VALUES, BITS, SEEDS, EPOCHS)
    print("\n[hybrid on AAE encoder] objective B -- does the VQC decoder keep the CHEAP encoder viable?")
    hybrid_aae_rows = train_aae_variant_ptq(R.quantum_decoder, Xtr_pool, Xte, N_VALUES, BITS, SEEDS, EPOCHS)
    print(f"\n[hybrid on AAE encoder, BEST SHOT] objective B -- deep VQC (Q_LAYERS={a.deep_layers}) + "
          f"correlator readout <Z_iZ_j> on the cheap FC encoder")
    hybrid_aae_pow_rows = train_aae_variant_ptq(R.quantum_decoder_corr, Xtr_pool, Xte,
                                                N_VALUES, BITS, SEEDS, EPOCHS, q_layers=a.deep_layers)

    # Fair 1-bit comparison on the CHEAP FC encoder: QAT (train AT 1 bit) for the classical
    # decoders AND the powered VQC, so PTQ does not unfairly penalize the quantum decoder at 1 bit.
    # If the best-shot VQC still does not beat AAE/CAAE here, the objective-B negative is decisive.
    print("\n[QAT @1 bit on AAE encoder] fair low-bit shootout: AAE / CAAE / plain-VQC / deep+corr-VQC")
    qat1 = {
        "AAE (FC enc, deep dec)":         train_aae_qat(AAEDecoder, Xtr_pool, Xte, N_VALUES, SEEDS, EPOCHS, bits=1),
        "CAAE (FC enc, conv dec)":        train_aae_qat(CAAEDecoder, Xtr_pool, Xte, N_VALUES, SEEDS, EPOCHS, bits=1),
        "hybrid (FC enc, VQC dec)":       train_aae_qat(R.quantum_decoder, Xtr_pool, Xte, N_VALUES, SEEDS, EPOCHS, bits=1),
        "hybrid (FC enc, deep+corr VQC)": train_aae_qat(R.quantum_decoder_corr, Xtr_pool, Xte,
                                                        N_VALUES, SEEDS, EPOCHS, bits=1, q_layers=a.deep_layers),
    }
    _export_qat1_csv(qat1)

    bottlefit_rows = _load_bottlefit_curve()
    matched_rows = _load_ptq_curve("matched", "matched PTQ")
    hybrid_rows = _load_ptq_curve("hybrid", "hybrid (quantum) PTQ")
    _export_csv(fs_res, N_VALUES, BETAS, bottlefit_rows, matched_rows, hybrid_rows,
                hybrid_corr_rows, hybrid_deep_rows, physio_rows, eegdct_rows,
                aae_rows=aae_rows, caae_rows=caae_rows)
    _plot_comparison()                       # figure is rebuilt from the CSV just written

    # objective-B plane: full-precision MSE vs encoder FLOPs. matched/hybrid use this repo's CNN
    # encoder (R.EdgeEncoder); AAE/CAAE and the B-test hybrid use the minimal single-FC AAEEncoder.
    _export_encoder_cost_csv({
        "classical (CNN enc, matched dec)": (R.EdgeEncoder, matched_rows),
        "hybrid (CNN enc, VQC dec)":        (R.EdgeEncoder, hybrid_rows),
        "AAE (FC enc, deep dec)":           (AAEEncoder, aae_rows),
        "CAAE (FC enc, conv dec)":          (AAEEncoder, caae_rows),
        "hybrid (FC enc, VQC dec)":         (AAEEncoder, hybrid_aae_rows),
        "hybrid (FC enc, deep+corr VQC)":   (AAEEncoder, hybrid_aae_pow_rows),
    })
    _plot_encoder_cost()


if __name__ == "__main__":
    main()
