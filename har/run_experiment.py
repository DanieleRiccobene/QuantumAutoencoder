"""Experiment: Hybrid Quantum-Classical Asymmetric Autoencoder for extreme IoT compression.

GOAL
----
Compress high-dimensional IoT telemetry on a constrained device with a *tiny* classical
encoder, and reconstruct it in the cloud with an expressive *quantum* decoder. We measure
reconstruction fidelity (MSE) vs. compression ratio, and check whether the quantum decoder
actually helps by comparing it against two classical decoders of matched/lower capacity.

ARCHITECTURE (four phases; see the PHASE comments next to each function)
-----------------------------------------------------------------------
  Phase 1  EdgeEncoder (classical, runs on the *dummy* device):  x in R^D -> z in [-1,1]^N
                                  -> ships z (no quantum-specific scaling on the device)
  Phase 2  CloudDecoder (cloud): qml.AngleEmbedding(z) FIRST (embeds encoder output directly)
                                  -> N-qubit VQC -> N expectation values
                                  -> classical Linear(N -> D) expansion -> x_hat in R^D
  Phase 3  end-to-end training: one optimizer trains encoder + decoder jointly (MSE)
  Phase 4  severance: export ONLY the encoder to ONNX (the artifact the device ships)

WHY THIS IS SIMULATABLE AT LARGE D
----------------------------------
The number of simulated qubits equals the *bottleneck* N (e.g. 2/4/8), NOT the data
dimension D (=256). The classical Linear(N -> D) layer does the expansion. So D can be
large while we still only simulate a few qubits.

BASELINES (to attribute any gain to the quantum layer)
------------------------------------------------------
  hybrid   : encoder + [N-qubit VQC] + Linear(N->D)          (the proposed model)
  matched  : encoder + [Linear(N,N)+Tanh] + Linear(N->D)     (FAIR baseline: classical N->N)
  pure     : encoder + [Linear(N->D)]                        (no middle block; weak baseline)
The fair comparison is hybrid vs. matched (identical except the middle N->N transform).

STATISTICS
----------
Each configuration is trained over several SEEDS; we report mean +/- std. Per seed we
bootstrap-resample the training set and reseed weight init; the test set is fixed. Within a
seed the encoder init is identical across the three decoders (a controlled comparison).

RUN
---
  cd OurFramework/qic
  ../.venv/bin/python run_experiment.py        # ~50 s on CPU; prints table, exports ONNX, saves plot
"""

import os
import sys
import warnings
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "8")        # cap threads BEFORE numpy/torch import (32-core shared box)
import numpy as np
import torch
import torch.nn as nn
import pennylane as qml

from data import load_dataset

torch.set_num_threads(8)
warnings.filterwarnings("ignore")   # silence benign torch/pennylane deprecation chatter

# ---- hyperparameters (tweak these) ------------------------------------------
D = 256                          # telemetry dimension: 2 HAR channels x 128 samples
N_VALUES = [2, 4, 6, 8, 10]      # bottleneck = qubit count -> compression D/N = 128x ... 26x
HIDDEN = 32                      # encoder hidden width (kept tiny for a TinyML footprint)
Q_LAYERS = 3                     # depth of the variational quantum circuit
EPOCHS = 120                     # training epochs (mini-batch Adam + cosine LR decay)
LR = 0.01                        # initial learning rate (cosine-decayed to ~0 over training)
BATCH = 128                      # mini-batch size -> many gradient updates per epoch (vs 1 for full-batch)
N_TRAIN, N_TEST = 1200, 1000     # N_TRAIN: legacy bootstrap size (the sweep now trains on the full pool)
SEEDS = [0, 1, 2, 3, 4, 5, 6, 7] # repeats -> error bars (more seeds = tighter bars)
ENCODER_KIND = os.environ.get("QIC_ENCODER", "cnn").lower()  # "cnn" | "gru" | "fft" (env or --encoder)
RNN_HIDDEN = 32                  # GRU hidden size; ~14.5 KB encoder (< 66 KB edge budget)
DECODER_HEAD = os.environ.get("QIC_HEAD", "linear").lower()  # "linear" | "mlp": cloud expansion z->D
HEAD_HIDDEN = 256                # hidden width of the nonlinear (mlp) decoder head
# HARDWARE FAITHFULNESS: real QPUs estimate <Z> from a FINITE number of measurements (shots),
# not analytically. SHOTS=None -> analytic/infinite-shot (only valid in simulation, used for fast
# TRAINING). A finite SHOTS makes the read-out stochastic (~1/sqrt(S) noise per expectation),
# i.e. what hardware actually returns -- use it for the realistic EVALUATION via to_hardware().
QIC_SHOTS = os.environ.get("QIC_SHOTS", "1024")
SHOTS = None if QIC_SHOTS.lower() in ("0", "none", "inf", "analytic") else int(QIC_SHOTS)


# which dataset load_d256 builds: "har" (default) or "mitbih" (ECG). Both provide >=2 channels
# of 128 samples, so the D=256 two-channel layout below is identical -- switch via env or --dataset.
DATASET = os.environ.get("QIC_DATASET", "har").lower()
# cap the train pool (0 = no cap). Default 8000 keeps MIT-BIH's ~51k beats to a HAR-comparable
# scale, so training cost AND budget match across datasets; HAR (~7k) is below the cap -> untouched.
TRAIN_CAP = int(os.environ.get("QIC_TRAIN_CAP", "8000"))


def dataset_tag():
    """Filename suffix that isolates this dataset's output artifacts: '' for the default HAR
    (so its existing CSVs/figures/ONNX keep their names), '_<dataset>' otherwise (e.g. '_mitbih')."""
    return "" if DATASET == "har" else f"_{DATASET}"


def tagged(name):
    """Insert dataset_tag() before a filename's extension:
    tagged('results_quant_table.csv') -> 'results_quant_table_mitbih.csv' on MIT-BIH, unchanged on HAR."""
    stem, ext = os.path.splitext(name)
    return f"{stem}{dataset_tag()}{ext}"


# ---- data: real telemetry turned into a D=256 two-channel vector ---------------
def load_d256():
    """Build the dataset once. Returns:
      Xtr_pool : full scaled training tensor (each seed bootstraps from this)
      Xte      : a FIXED test subsample (same across seeds, for fair comparison)
    Each sample is two sensor channels (128 each) concatenated -> 256 dims (HAR inertial or
    MIT-BIH ECG leads, per DATASET), min-max scaled to [-1, 1] (so it matches the decoder's
    tanh / <Z> output range). Scaling is PER CHANNEL (one min/max shared across that channel's
    128 time samples), NOT per time-step: a per-instant min/max would apply a different affine
    to each of the 128 positions and warp the within-window waveform. One scalar per channel
    preserves the signal's temporal shape while still bringing every channel into [-1, 1]."""
    Xtr, _, Xte, _ = load_dataset(DATASET)                # windows: (num, C, 128), C>=2
    prep = lambda X: np.concatenate([X[:, 0, :], X[:, 1, :]], axis=1)   # 2 channels -> 256
    Xtr, Xte = prep(Xtr), prep(Xte)
    if TRAIN_CAP and len(Xtr) > TRAIN_CAP:                # cap large pools (MIT-BIH) to HAR scale
        Xtr = Xtr[np.random.default_rng(0).choice(len(Xtr), TRAIN_CAP, replace=False)]
    L = D // CHANNELS                                      # samples per channel (128)
    tr3 = Xtr.reshape(len(Xtr), CHANNELS, L)              # (num, 2, 128): expose the channel axis
    mn = tr3.min(axis=(0, 2), keepdims=True)             # per-channel min over TRAIN samples & time
    mx = tr3.max(axis=(0, 2), keepdims=True)             # -> shape (1, CHANNELS, 1), broadcasts over time
    span = np.where(mx - mn == 0, 1.0, mx - mn)
    sc = lambda A: (2 * (A.reshape(len(A), CHANNELS, L) - mn) / span - 1
                    ).reshape(len(A), D).astype(np.float32)
    Xtr, Xte = sc(Xtr), sc(Xte)
    r = np.random.default_rng(0)
    Xte_fixed = torch.tensor(Xte[r.choice(len(Xte), N_TEST, replace=False)])
    return torch.tensor(Xtr), Xte_fixed


# ---- models -----------------------------------------------------------------
CHANNELS = 2                      # raw input is 2 HAR channels (body_acc_x, body_acc_y); D = CHANNELS * 128

# PHASE 1: classical edge encoder (the deployed TinyML artifact). A *dummy* device: it only
# produces data, compresses it, and ships the result. It uses a 1D-CONVOLUTIONAL front-end --
# the idiomatic design for raw inertial signals: the flat input is reshaped back to its true
# (2 channels x 128 samples) layout and small filters slide along the TIME axis with weights
# shared across time, capturing local temporal structure (the transient spikes a flat dense
# layer smears). Output: compressed latent z in [-1,1]^N (Tanh-bounded), transmitted as-is.
# The device does NOT know the cloud is quantum -- angle embedding is the cloud's job (Phase 2).
class CNNEncoder(nn.Module):
    """1D-CNN encoder: convolutions over the (2 x 128) inertial signals (weights shared over time)."""
    def __init__(self, N):
        super().__init__()
        L = D // CHANNELS                                  # samples per channel (128)
        self.features = nn.Sequential(
            nn.Conv1d(CHANNELS, 8, kernel_size=7, stride=2, padding=3), nn.ReLU(),  # (2,128) -> (8, 64)
            nn.Conv1d(8, 16, kernel_size=5, stride=2, padding=2), nn.ReLU(),        # (8, 64) -> (16, 32)
        )
        # flatten keeps WHERE features occur in time (vs. global pooling, which discards it) --
        # important because the cloud must reconstruct the full waveform, not just classify it.
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(16 * (L // 4), N), nn.Tanh())

    def forward(self, x):
        x = x.view(x.size(0), CHANNELS, -1)    # (B, 256) -> (B, 2, 128): restore channel/time layout
        return self.head(self.features(x))     # latent z in [-1, 1]; no quantum-specific scaling


class GRUEncoder(nn.Module):
    """Recurrent encoder: a GRU reads the window as a length-128 sequence of 2-channel samples
    and compresses its final hidden state to the latent. Captures temporal correlations; still
    tiny (~14.5 KB at H=32, well under the 66 KB edge budget)."""
    def __init__(self, N, hidden=None):
        super().__init__()
        H = hidden or RNN_HIDDEN
        self.rnn = nn.GRU(input_size=CHANNELS, hidden_size=H, batch_first=True)
        self.head = nn.Sequential(nn.Linear(H, N), nn.Tanh())

    def forward(self, x):
        x = x.view(x.size(0), CHANNELS, -1).transpose(1, 2)   # (B,256)->(B,2,128)->(B,128,2): 128 steps x 2 feats
        _, h = self.rnn(x)                                     # h: (1, B, H) final hidden state
        return self.head(h[-1])                                # latent z in [-1, 1]^N


class FFTEncoder(nn.Module):
    """Frequency-domain encoder. Takes the real FFT of each channel and keeps BOTH the real and
    imaginary parts (i.e. magnitude AND phase) -- phase is what encodes *where* a transient sits
    in time, so we must not drop it. A small MLP then LEARNS which spectral components matter
    (not a naive top-k truncation), letting the device allocate the N latents across low/high
    frequencies. Motivation: sharp peaks are broadband in frequency; an explicit spectral view
    may help the encoder preserve them better than a time-domain CNN. Output: z in [-1,1]^N."""
    def __init__(self, N, hidden=None):
        super().__init__()
        L = D // CHANNELS                          # samples per channel (128)
        bins = L // 2 + 1                          # rfft output length (65)
        feat = CHANNELS * bins * 2                 # real + imag, both channels (260)
        H = hidden or HIDDEN
        self.head = nn.Sequential(nn.Linear(feat, H), nn.ReLU(), nn.Linear(H, N), nn.Tanh())

    def forward(self, x):
        x = x.view(x.size(0), CHANNELS, -1)        # (B, 256) -> (B, 2, 128): restore channel/time
        Xf = torch.fft.rfft(x, dim=-1)             # (B, 2, 65) complex spectrum per channel
        feats = torch.cat([Xf.real, Xf.imag], dim=-1).flatten(1)  # keep phase; -> (B, 260)
        return self.head(feats)                    # latent z in [-1, 1]; no quantum-specific scaling


def EdgeEncoder(N):
    """Encoder factory: returns the selected edge encoder. Choose CNN, GRU or FFT via the
    QIC_ENCODER env var ('cnn'/'gru'/'fft') or run_experiment's --encoder flag; every script
    that imports EdgeEncoder respects the choice."""
    if ENCODER_KIND == "gru":
        return GRUEncoder(N)
    if ENCODER_KIND == "fft":
        return FFTEncoder(N)
    return CNNEncoder(N)


def _expansion_in(in_dim):
    """Cloud-side expansion: maps `in_dim` decoder features back up to the full D telemetry.
    'linear' (default) = Linear(in_dim -> D), an essentially LINEAR reconstruction that cannot
    beat the PCA floor. 'mlp' = a nonlinear head (Linear -> ReLU -> Linear); the cloud is
    unconstrained, so this can exploit nonlinear manifold structure and lower MSE at the SAME
    bottleneck N (no extra qubits, no extra transmitted data). Set via QIC_HEAD."""
    if DECODER_HEAD == "mlp":
        return nn.Sequential(nn.Linear(in_dim, HEAD_HIDDEN), nn.ReLU(), nn.Linear(HEAD_HIDDEN, D))
    return nn.Linear(in_dim, D)


def _expansion(N):
    """Expansion from the standard N-feature read-out (back-compat wrapper for _expansion_in)."""
    return _expansion_in(N)


# PHASE 2: quantum cloud decoder. The cloud receives the raw latent z (the N-dim output of
# the classical encoder) from the (dummy) device and does the angle embedding ITSELF as its
# FIRST step: qml.AngleEmbedding consumes the encoder output as qubit rotation angles. The
# device still ships raw z in [-1,1] (no quantum-specific scaling on-device); the CLOUD maps
# that to the RX range by multiplying by pi/2, so the data-dependent rotations span [-pi/2, pi/2].
# (pi/2, NOT pi: at pi the two 1-bit latent levels +/-1 map to RX(+pi) and RX(-pi), which differ
# only by a global phase -> physically the SAME state -> the decoder cannot tell +1 from -1 at
# 1 bit. pi/2 keeps them distinguishable.) BasicEntanglerLayers then mixes the qubits; we read N
# Pauli-Z expectation values; a classical Linear(N -> D) expands back to telemetry.
#
# `shots`: None = analytic (infinite-shot) expectation values -- ONLY physical in simulation, used
# for fast training. A finite `shots` makes <Z> a finite-sample estimate (shot noise ~1/sqrt(S)),
# i.e. what a real QPU returns; adjoint diff is incompatible with shots so we switch to
# parameter-shift (the hardware-native gradient rule) when shots are on.
def quantum_decoder(N, shots=None):
    dev = qml.device("lightning.qubit", wires=N, shots=shots)
    diff = "adjoint" if shots is None else "parameter-shift"

    @qml.qnode(dev, interface="torch", diff_method=diff)
    def circ(inputs, weights):
        qml.AngleEmbedding(inputs * (np.pi / 2), wires=range(N))  # [-1,1] -> [-pi/2, pi/2] RX range
        qml.BasicEntanglerLayers(weights, wires=range(N))  # parameterized entangling layers
        return [qml.expval(qml.PauliZ(i)) for i in range(N)]

    # TorchLayer makes the quantum circuit a normal PyTorch layer (trainable weights inside).
    qlayer = qml.qnn.TorchLayer(circ, {"weights": (Q_LAYERS, N)})
    return nn.Sequential(qlayer, _expansion(N))            # VQC + classical expansion (linear|mlp)


# READ-OUT THAT ACTUALLY USES THE HILBERT SPACE: besides the N single-qubit <Z_i> marginals, also
# read the N(N-1)/2 two-qubit correlators <Z_i Z_j>. These are where the entanglement created by
# the entangling layers lives (single-qubit marginals discard it), and they are directly
# measurable on hardware. Gives F = N + C(N,2) features (e.g. N=8 -> 36) instead of just N, so the
# quantum circuit feeds the classical expansion far more structure than a plain N->N reparametrize.
def quantum_decoder_corr(N, shots=None):
    dev = qml.device("lightning.qubit", wires=N, shots=shots)
    diff = "adjoint" if shots is None else "parameter-shift"
    obs = [qml.PauliZ(i) for i in range(N)] + \
          [qml.PauliZ(i) @ qml.PauliZ(j) for i in range(N) for j in range(i + 1, N)]

    @qml.qnode(dev, interface="torch", diff_method=diff)
    def circ(inputs, weights):
        qml.AngleEmbedding(inputs * (np.pi / 2), wires=range(N))
        qml.BasicEntanglerLayers(weights, wires=range(N))
        return [qml.expval(o) for o in obs]

    qlayer = qml.qnn.TorchLayer(circ, {"weights": (Q_LAYERS, N)})
    F = N + N * (N - 1) // 2
    return nn.Sequential(qlayer, _expansion_in(F))


def matched_classical_decoder(N):
    # FAIR baseline: replace the quantum N->N map with a classical N->N map (Linear+Tanh).
    return nn.Sequential(nn.Linear(N, N), nn.Tanh(), _expansion(N))


def pure_classical_decoder(N):
    # Weak baseline: no middle block -- just the cloud expansion (linear|mlp) straight from z.
    return _expansion(N)


class _CosSinFeatures(nn.Module):
    """Classical analogue of the quantum decoder's response: map z -> [cos(pi/2 z), sin(pi/2 z)].
    Smooth and Lipschitz-bounded (|d/dz| <= pi/2), like the <Z>-style outputs of the VQC, so it
    cannot amplify quantization noise. We use HALF frequency (pi/2, not pi) on purpose: at pi the
    map is degenerate at z=+/-1 (cos(+/-pi)=-1, sin(+/-pi)=0 -> both 1-bit levels collapse to the
    same feature, losing the sign). pi/2 keeps z=+1 -> (0,+1), z=-1 -> (0,-1): bounded AND
    injective at the 1-bit levels, so it's a fair bounded-gain baseline. No trainable params."""
    def forward(self, z):
        return torch.cat([torch.cos(0.5 * np.pi * z), torch.sin(0.5 * np.pi * z)], dim=-1)


def bounded_classical_decoder(N):
    """F4 control: a BOUNDED-GAIN classical decoder. If this matches the hybrid's low-bit
    robustness, the advantage is 'bounded/smooth decoder', not 'quantum'. If it does NOT, the
    quantum circuit is doing something a cheap classical bounded map can't -- a stronger claim."""
    return nn.Sequential(_CosSinFeatures(), nn.Linear(2 * N, D))


class _AffineReadout(nn.Module):
    """Elementwise affine + tanh on the 2**N measured probabilities (no mixing across
    outputs) -> the quantum circuit must carry the reconstruction; this only rescales.
    Probabilities are ~1/dim, so we pre-scale by `dim` to give the affine usable range."""
    def __init__(self, dim):
        super().__init__()
        self.scale = float(dim)
        self.w = nn.Parameter(torch.ones(dim))
        self.b = nn.Parameter(torch.zeros(dim))

    def forward(self, p):
        return torch.tanh(p * self.scale * self.w + self.b)


def amplitude_decoder(N, layers=Q_LAYERS, readout="linear", shots=None):
    """Low-parameter quantum decoder: the VQC's 2**N output probabilities ARE the D
    reconstruction values (requires 2**N == D, e.g. N=8, D=256). The dominant classical
    Linear(N->D) is removed, so the quantum circuit does the decoding -> far fewer params.

    `readout` fixes the structural underfit of the old element-wise affine: `probs` are a
    PROBABILITY SIMPLEX (non-negative, sum to 1, ~1/D each) but the targets are SIGNED telemetry
    in [-1,1] -- an element-wise affine cannot mix simplex coordinates into arbitrary signed
    signals, so it underfits. 'linear' = a single Linear(D->D) mixing layer (still far fewer params
    than the N->D-per-feature heads, and it lets the probs be remapped). 'affine' = the old
    element-wise control. `shots`=finite -> hardware-realistic sampled probabilities."""
    assert 2 ** N == D, f"amplitude readout needs 2**N == D (got 2**{N}={2 ** N}, D={D})"
    dev = qml.device("default.qubit", wires=N, shots=shots)
    diff = "backprop" if shots is None else "parameter-shift"

    @qml.qnode(dev, interface="torch", diff_method=diff)
    def circ(inputs, weights):
        qml.AngleEmbedding(inputs * (np.pi / 2), wires=range(N))  # [-1,1] -> [-pi/2, pi/2] RX range
        qml.StronglyEntanglingLayers(weights, wires=range(N))
        return qml.probs(wires=range(N))                 # 2**N = D outputs

    qlayer = qml.qnn.TorchLayer(circ, {"weights": qml.StronglyEntanglingLayers.shape(layers, N)})
    head = nn.Linear(D, D) if readout == "linear" else _AffineReadout(D)
    return nn.Sequential(qlayer, head)


def lowrank_classical_decoder(N, rank=2):
    """Fair LOW-parameter classical baseline (N -> rank -> D) so its parameter count can be
    matched against the amplitude decoder's."""
    return nn.Sequential(nn.Linear(N, rank), nn.Tanh(), nn.Linear(rank, D))


DECODERS = {"hybrid": quantum_decoder,
            "matched": matched_classical_decoder,
            "pure": pure_classical_decoder}

# which decoders are quantum (their read-out runs on the QPU and so is subject to shot noise)
_QUANTUM_BUILDERS = {"hybrid": quantum_decoder, "hilbert": quantum_decoder_corr,
                     "amplitude": amplitude_decoder}


def to_hardware(decoder, name, N, shots=SHOTS):
    """Return a HARDWARE-REALISTIC copy of a trained quantum `decoder`: same trained weights, but
    the VQC read-out runs with finite `shots` (sampled expectations / probabilities, with shot
    noise ~1/sqrt(shots)) instead of analytic infinite-shot values. Classical decoders are returned
    unchanged (they have no quantum read-out). Use this for the realistic EVALUATION after analytic
    training. The forward pass is stochastic -> average a few passes for a stable MSE."""
    if name not in _QUANTUM_BUILDERS or shots is None:
        return decoder
    hw = _QUANTUM_BUILDERS[name](N, shots=shots)
    hw.load_state_dict(decoder.state_dict())
    hw.eval()
    return hw


# PHASE 3: end-to-end training. A single Adam optimizer updates encoder + decoder together;
# for the hybrid model the gradients flow through the quantum circuit into the encoder.
# Returns the held-out reconstruction MSE.
def train(encoder, decoder, Xtr, Xte, epochs=EPOCHS):
    model = nn.Sequential(encoder, decoder)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)  # LR: LR -> ~0 (settle into the minimum)
    loss_fn = nn.MSELoss()
    n = len(Xtr)
    for _ in range(epochs):
        perm = torch.randperm(n)               # shuffle each epoch
        for i in range(0, n, BATCH):           # mini-batches: ~n/BATCH gradient updates per epoch
            xb = Xtr[perm[i:i + BATCH]]
            opt.zero_grad()
            loss = loss_fn(model(xb), xb)      # autoencoder: target == input
            loss.backward()
            opt.step()
        sched.step()
    with torch.no_grad():
        return float(loss_fn(model(Xte), Xte))


class _QuantizeSTE(torch.autograd.Function):
    """Straight-through b-bit quantizer: forward rounds the latent to 2**b levels in [-1,1];
    backward passes the gradient through unchanged. This lets gradients flow through the
    (non-differentiable) quantizer so encoder+decoder can be trained AT a target bit-width."""
    @staticmethod
    def forward(ctx, z, bits):
        lv = 2 ** bits
        return torch.round((torch.clamp(z, -1, 1) + 1) / 2 * (lv - 1)) / (lv - 1) * 2 - 1

    @staticmethod
    def backward(ctx, grad):
        return grad, None        # straight-through estimator: identity gradient w.r.t. z


def train_qat(encoder, decoder, Xtr, Xte, epochs=EPOCHS, bits=1, warmup=0.5,
              restart_scale=1.0, epoch_log=None):
    """Quantization-AWARE training: insert the straight-through b-bit quantizer between encoder
    and decoder during training, so the whole system learns to operate at b bits/latent (vs
    post-training quantization, which trains at full precision then quantizes at eval). Returns
    the held-out MSE evaluated at the same bit-width.

    `warmup` (fraction of epochs) trains at FULL precision first so the model reaches a real
    reconstruction before the quantizer is switched on; without it, straight-through training
    from scratch at 1-2 bits collapses to the predict-the-mean baseline. The comparison we care
    about (which decoder *retains* fidelity under quantization) requires both decoders to start
    from a working reconstruction, so warmup is on by default.

    `restart_scale` scales the LR restart when the quantizer switches on. 1.0 (default) is the
    historical full restart -- it destabilizes deep decoders at the switch (the AAE blew up
    0.007 -> 0.049 in the 2026-07-14 full-data campaign). 0.1 reproduces qat_rescue's 'gentle'
    schedule and is the paper-grid protocol; whatever value is chosen, every decoder must get
    the same one (fair-comparison discipline).

    `epoch_log`, if a list, receives the held-out MSE after every epoch (always evaluated at
    the target bit-width) -- for convergence figures, without duplicating this loop."""
    opt = torch.optim.Adam(list(encoder.parameters()) + list(decoder.parameters()), lr=LR)
    loss_fn = nn.MSELoss()
    n = len(Xtr)
    warmup_epochs = int(warmup * epochs)
    # one cosine decay over the warmup (full-precision) phase, then RESTART the decay over the
    # quantized phase -- so the model has a real LR to adapt to the quantizer (else QAT->PTQ).
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, warmup_epochs))
    for ep in range(epochs):
        if ep == warmup_epochs:                # switch on the quantizer; fresh cosine for adaptation
            for g in opt.param_groups:
                g["lr"] = LR * restart_scale
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs - warmup_epochs))
        quantizing = ep >= warmup_epochs       # full precision during warmup, then quantize in-loop
        perm = torch.randperm(n)
        for i in range(0, n, BATCH):
            xb = Xtr[perm[i:i + BATCH]]
            opt.zero_grad()
            z = encoder(xb)
            zq = _QuantizeSTE.apply(z, bits) if quantizing else z
            loss = loss_fn(decoder(zq), xb)
            loss.backward()
            opt.step()
        sched.step()
        if epoch_log is not None:              # per-epoch held-out MSE at the TARGET bit-width
            with torch.no_grad():
                zl = _QuantizeSTE.apply(encoder(Xte), bits)
                epoch_log.append(float(loss_fn(decoder(zl), Xte)))
    with torch.no_grad():
        zq = _QuantizeSTE.apply(encoder(Xte), bits)     # eval is ALWAYS at the target bit-width
        return float(loss_fn(decoder(zq), Xte))


# PHASE 4: severance. Export ONLY the classical encoder to ONNX (the file the device ships,
# convertible to TFLite-Micro for an MCU) and report its size in KB. The decoder stays in the cloud.
def encoder_onnx_kb(encoder, N):
    path = tagged(f"edge_encoder_N{N}.onnx")
    encoder.eval()
    try:
        torch.onnx.export(encoder, torch.randn(1, D), path,
                          input_names=["raw_sensor"], output_names=["latent_z"])
        side = path + ".data"
        if os.path.exists(side):       # newer exporters externalize weights to a sidecar:
            import onnx                # fold it back in, so the file IS the whole artifact
            onnx.save(onnx.load(path), path)   # (and the reported KB stops undercounting)
            os.remove(side)
        return os.path.getsize(path) / 1024
    except Exception:
        return float("nan")    # some ops (e.g. FFT) may not export to ONNX cleanly; skip sizing


def _export_sweep_tables(mse, kb, stem="results_sweep_table"):
    """Paper Table 1 (full-precision reconstruction parity) + Table 2 (encoder footprint), as CSV
    AND LaTeX booktabs -- so the tables come straight out of a run, no copy-paste from stdout."""
    import csv
    stem = tagged(stem)                        # dataset-isolated output (e.g. *_mitbih)
    def ms(N, d):
        a = np.array(mse[(N, d)]); return a.mean(), a.std()
    decs = list(DECODERS)
    with open(f"{stem}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["N", "compression", *[f"{d}_mean" for d in decs],
                    *[f"{d}_std" for d in decs], "enc_kb"])
        for N in N_VALUES:
            w.writerow([N, f"{D // N}x", *[f"{ms(N, d)[0]:.5f}" for d in decs],
                        *[f"{ms(N, d)[1]:.5f}" for d in decs], f"{kb[N]:.1f}"])
    with open(f"{stem}.tex", "w") as f:
        f.write("\\begin{tabular}{rr" + "r" * len(decs) + "r}\n\\toprule\n")
        f.write("$N$ & comp. & " + " & ".join(decs) + " & enc.\\,KB \\\\\n\\midrule\n")
        for N in N_VALUES:
            cells = " & ".join(f"{ms(N, d)[0]:.4f}$\\pm${ms(N, d)[1]:.4f}" for d in decs)
            f.write(f"{N} & {D // N}$\\times$ & {cells} & {kb[N]:.1f} \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")
    print(f"Saved -> {stem}.csv, {stem}.tex")



# ---- run the experiment -----------------------------------------------------
def main():
    global N_VALUES, SEEDS, EPOCHS, BATCH, ENCODER_KIND, DATASET
    if "--dataset" in sys.argv:                    # pick har|mitbih at the start
        DATASET = sys.argv[sys.argv.index("--dataset") + 1].lower()
    if "--encoder" in sys.argv:                    # pick CNN/GRU/FFT at the start
        ENCODER_KIND = sys.argv[sys.argv.index("--encoder") + 1].lower()
    if "--quick" in sys.argv:                      # fast smoke test before a heavy run
        N_VALUES, SEEDS, EPOCHS = [4, 8], [0], 15
    if "--epochs" in sys.argv:                      # override training length
        EPOCHS = int(sys.argv[sys.argv.index("--epochs") + 1])
    if "--nseeds" in sys.argv:                      # use seeds 0..n-1 (fewer = faster validation)
        SEEDS = list(range(int(sys.argv[sys.argv.index("--nseeds") + 1])))
    if "--batch" in sys.argv:
        BATCH = int(sys.argv[sys.argv.index("--batch") + 1])
    Xtr_pool, Xte = load_d256()
    print(f"encoder={ENCODER_KIND} | D={D} (2 HAR channels), train pool {tuple(Xtr_pool.shape)}, "
          f"test {tuple(Xte.shape)}, seeds {SEEDS}, epochs {EPOCHS}\n")

    # mse[(N, decoder_name)] -> list of test MSEs, one per seed
    mse = {(N, d): [] for N in N_VALUES for d in DECODERS}
    for si, seed in enumerate(SEEDS):
        Xtr = Xtr_pool                                            # full training set (per-seed variation = init + shuffle)
        for N in N_VALUES:
            for dname, dfn in DECODERS.items():
                torch.manual_seed(seed)                           # identical encoder init per seed
                mse[(N, dname)].append(train(EdgeEncoder(N), dfn(N), Xtr, Xte))
            # progress line so the run is observable in the log / tmux pane
            done = ", ".join(f"{d}={mse[(N, d)][-1]:.4f}" for d in DECODERS)
            print(f"[seed {si+1}/{len(SEEDS)}  N={N:>2} ({D//N}x)]  {done}", flush=True)

    kb = {N: encoder_onnx_kb(EdgeEncoder(N), N) for N in N_VALUES}   # edge model size per N

    def ms(N, d):                                  # mean, std over seeds
        a = np.array(mse[(N, d)])
        return a.mean(), a.std()

    # ---- results table (mean +/- std) ----
    print(f"{'N':>3}{'comp':>7}{'hybrid (mean+/-std)':>22}{'matched':>20}{'pure':>20}{'enc KB':>9}")
    print("-" * 81)
    for N in N_VALUES:
        cells = "".join(f"{f'{ms(N, d)[0]:.4f}+/-{ms(N, d)[1]:.4f}':>20}" for d in DECODERS)
        print(f"{N:>3}{D // N:>6}x{cells}{kb[N]:>9.1f}")
    _export_sweep_tables(mse, kb)    # Table 1 (parity) + Table 2 (footprint) -> CSV + LaTeX

    # ---- payload / link context (honest: this is the compression ratio, not a true PAoI) ----
    R = 1200.0  # acoustic bitrate ~1.2 kbps (bits/s)
    print(f"\nlink @ {R/1000:.1f} kbps:  raw {D*4} B -> {D*4*8/R:.2f}s; "
          f"N=4 -> {4*4} B -> {4*4*8/R:.3f}s  ({D/4:.0f}x smaller payload)")

    # ---- plot: full-precision MSE vs compression (with literature baselines overlaid) ----
    # Delegated to plot_figures.plot_fullprec_parity (CSV-driven: reads the sweep table just
    # written plus results_baselines.csv), so this figure carries the same baselines and
    # conventions as the standalone `python plot_figures.py`, and a sweep rerun regenerates
    # the SAME figure instead of an older baseline-free version.
    try:
        from plot_figures import plot_fullprec_parity
        plot_fullprec_parity(dataset_tag())
    except Exception as e:
        print(f"\n(plot skipped: {e})")


if __name__ == "__main__":
    main()
