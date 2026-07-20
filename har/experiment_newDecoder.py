"""
Esperimento Integrato: Autoencoder Ibrido con Decoder a Osservabili di Pauli.
Combina l'encoder di run_experiment.py con il quantum_decoder_observables.
"""

import os
import sys
import warnings
import itertools

# Ottimizzazione thread prima di importare numpy/torch
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "8")

import numpy as np
import torch
import torch.nn as nn
import pennylane as qml

# Richiede il modulo locale data.py fornito nel tuo framework
from data import load_dataset

torch.set_num_threads(8)
warnings.filterwarnings("ignore")

# ---- IPERPARAMETRI ----------------------------------------------------------
D = 256                          # Dimensione telemetria: 2 canali HAR x 128 campioni
N_VALUES = [2, 4, 6, 8, 10]      # Numero di qubit (bottleneck)
HIDDEN = 32                      # Dimensione hidden per l'encoder
Q_LAYERS = 3                     # Profondità del circuito quantistico
EPOCHS = 120                     # Epoche di addestramento
LR = 0.01                        # Learning rate iniziale
BATCH = 128                      # Dimensione mini-batch
N_TRAIN, N_TEST = 1200, 1000     
SEEDS = [0, 1, 2]                # Seed per riproducibilità (ridotti per test rapido)
ENCODER_KIND = os.environ.get("QIC_ENCODER", "cnn").lower()
RNN_HIDDEN = 32                  
CHANNELS = 2                     

QIC_SHOTS = os.environ.get("QIC_SHOTS", "analytic")
SHOTS = None if QIC_SHOTS.lower() in ("0", "none", "inf", "analytic") else int(QIC_SHOTS)

QIC_READOUT_AFFINE = os.environ.get("QIC_READOUT_AFFINE", "1").lower() not in ("0", "false", "off")


# ---- CARICAMENTO DATI (HAR) -------------------------------------------------
def load_d256():
    """Carica e pre-processa il dataset HAR (2 canali x 128 campioni = 256)."""
    Xtr, _, Xte, _ = load_dataset("har")
    prep = lambda X: np.concatenate([X[:, 0, :], X[:, 1, :]], axis=1)
    Xtr, Xte = prep(Xtr), prep(Xte)
    
    L = D // CHANNELS
    tr3 = Xtr.reshape(len(Xtr), CHANNELS, L)
    mn = tr3.min(axis=(0, 2), keepdims=True)
    mx = tr3.max(axis=(0, 2), keepdims=True)
    span = np.where(mx - mn == 0, 1.0, mx - mn)
    
    sc = lambda A: (2 * (A.reshape(len(A), CHANNELS, L) - mn) / span - 1
                    ).reshape(len(A), D).astype(np.float32)
    Xtr, Xte = sc(Xtr), sc(Xte)
    
    r = np.random.default_rng(0)
    Xte_fixed = torch.tensor(Xte[r.choice(len(Xte), N_TEST, replace=False)])
    return torch.tensor(Xtr), Xte_fixed


# ---- ENCODER CLASSICI (EDGE) ------------------------------------------------
class CNNEncoder(nn.Module):
    def __init__(self, N):
        super().__init__()
        L = D // CHANNELS
        self.features = nn.Sequential(
            nn.Conv1d(CHANNELS, 8, kernel_size=7, stride=2, padding=3), nn.ReLU(),
            nn.Conv1d(8, 16, kernel_size=5, stride=2, padding=2), nn.ReLU(),
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(16 * (L // 4), N), nn.Tanh())

    def forward(self, x):
        x = x.view(x.size(0), CHANNELS, -1)
        return self.head(self.features(x))

class GRUEncoder(nn.Module):
    def __init__(self, N, hidden=None):
        super().__init__()
        H = hidden or RNN_HIDDEN
        self.rnn = nn.GRU(input_size=CHANNELS, hidden_size=H, batch_first=True)
        self.head = nn.Sequential(nn.Linear(H, N), nn.Tanh())

    def forward(self, x):
        x = x.view(x.size(0), CHANNELS, -1).transpose(1, 2)
        _, h = self.rnn(x)
        return self.head(h[-1])

class FFTEncoder(nn.Module):
    def __init__(self, N, hidden=None):
        super().__init__()
        L = D // CHANNELS
        bins = L // 2 + 1
        feat = CHANNELS * bins * 2
        H = hidden or HIDDEN
        self.head = nn.Sequential(nn.Linear(feat, H), nn.ReLU(), nn.Linear(H, N), nn.Tanh())

    def forward(self, x):
        x = x.view(x.size(0), CHANNELS, -1)
        Xf = torch.fft.rfft(x, dim=-1)
        feats = torch.cat([Xf.real, Xf.imag], dim=-1).flatten(1)
        return self.head(feats)

def EdgeEncoder(N):
    if ENCODER_KIND == "gru":
        return GRUEncoder(N)
    if ENCODER_KIND == "fft":
        return FFTEncoder(N)
    return CNNEncoder(N)


# ---- DECODER QUANTISTICO (OSSERVABILI DI PAULI) -----------------------------
def _pauli_observables(N, D_target):
    single = {"X": qml.PauliX, "Y": qml.PauliY, "Z": qml.PauliZ}
    obs = []
    for weight in range(1, N + 1):
        for qubits in itertools.combinations(range(N), weight):
            for letters in itertools.product("XYZ", repeat=weight):
                op = single[letters[0]](qubits[0])
                for q, ltr in zip(qubits[1:], letters[1:]):
                    op = op @ single[ltr](q)
                obs.append(op)
                if len(obs) >= D_target:
                    return obs
    return obs

def _spread_freq_init(t):
    # t: (layers, N). Ogni re-upload parte con una base di frequenza distinta,
    # così le somme pesate coprono uno spettro denso invece di collassare
    # sulle armoniche intere (come accade con tutti-uni).
    with torch.no_grad():
        layers_ = t.shape[0]
        bases = torch.tensor([2.0 ** l for l in range(layers_)])  # [1, 2, 4, ...]
        t.copy_(bases.unsqueeze(1).expand_as(t).contiguous())
        t.add_(0.05 * torch.randn_like(t))  # jitter per rompere la simmetria residua
    return t

class _ElementwiseAffine(nn.Module):
    def __init__(self, F):
        super().__init__()
        self.w = nn.Parameter(torch.ones(F))
        self.b = nn.Parameter(torch.zeros(F))

    def forward(self, o):
        return torch.tanh(self.w * o + self.b)

def quantum_decoder_observables(N, D_target, layers=Q_LAYERS, reupload=True, readout_affine=QIC_READOUT_AFFINE, shots=SHOTS):
    obs = _pauli_observables(N, D_target)
    F = len(obs)
    dev = qml.device("lightning.qubit", wires=N, shots=shots)
    diff = "adjoint" if shots is None else "parameter-shift"

    if reupload:
        @qml.qnode(dev, interface="torch", diff_method=diff)
        def circ(inputs, w_enc, b_enc, weights):
            for l in range(layers):
                angles = w_enc[l] * inputs * (np.pi / 2) + b_enc[l]
                qml.AngleEmbedding(angles, wires=range(N))
                qml.StronglyEntanglingLayers(weights[l:l + 1], wires=range(N))
            return [qml.expval(o) for o in obs]

        shape = qml.StronglyEntanglingLayers.shape(layers, N)
        weight_shapes = {"w_enc": (layers, N), "b_enc": (layers, N), "weights": shape}
        init = {"w_enc": _spread_freq_init,
                "b_enc": nn.init.zeros_,
                "weights": lambda t: nn.init.uniform_(t, 0.0, 2 * np.pi)}
    else:
        @qml.qnode(dev, interface="torch", diff_method=diff)
        def circ(inputs, weights):
            qml.AngleEmbedding(inputs * (np.pi / 2), wires=range(N))
            qml.StronglyEntanglingLayers(weights, wires=range(N))
            return [qml.expval(o) for o in obs]

        weight_shapes = {"weights": qml.StronglyEntanglingLayers.shape(layers, N)}
        init = {"weights": lambda t: nn.init.uniform_(t, 0.0, 2 * np.pi)}

    qlayer = qml.qnn.TorchLayer(circ, weight_shapes, init_method=init)

    stages = [qlayer]
    if readout_affine:
        stages.append(_ElementwiseAffine(F))
    if F < D_target:
        print(f"  [Warning] N={N}: solo F={F} osservabili Pauli (< D={D_target}); aggiungo Linear({F}->{D_target}).")
        stages.append(nn.Linear(F, D_target))
        
    return nn.Sequential(*stages)


# ---- ADDESTRAMENTO ----------------------------------------------------------
def train(encoder, decoder, Xtr, Xte, epochs=EPOCHS):
    model = nn.Sequential(encoder, decoder)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.MSELoss()
    n = len(Xtr)
    
    for _ in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, BATCH):
            xb = Xtr[perm[i:i + BATCH]]
            opt.zero_grad()
            loss = loss_fn(model(xb), xb)
            loss.backward()
            opt.step()
        sched.step()
        
    with torch.no_grad():
        return float(loss_fn(model(Xte), Xte))


# ---- ESECUZIONE -------------------------------------------------------------
def main():
    global N_VALUES, SEEDS, EPOCHS, BATCH, ENCODER_KIND
    if "--quick" in sys.argv:
        N_VALUES, SEEDS, EPOCHS = [5], [0], 10
        print("Modalità --quick attivata: run veloce su subset.")

    Xtr_pool, Xte = load_d256()
    print(f"Dataset caricato: Encoder={ENCODER_KIND} | D={D}")
    print(f"Train pool: {tuple(Xtr_pool.shape)}, Test: {tuple(Xte.shape)}, Epoche: {EPOCHS}\n")

    # Dizionario per memorizzare i risultati per ogni N
    results = {N: [] for N in N_VALUES}

    for si, seed in enumerate(SEEDS):
        print(f"--- Inizio Seed {si+1}/{len(SEEDS)} (Seed={seed}) ---")
        Xtr = Xtr_pool
        
        for N in N_VALUES:
            torch.manual_seed(seed)
            
            # Inizializza Modelli
            encoder = EdgeEncoder(N)
            decoder = quantum_decoder_observables(N, D)
            
            # Addestra e calcola MSE
            mse_val = train(encoder, decoder, Xtr, Xte)
            results[N].append(mse_val)
            
            print(f"  N={N:>2} ({D//N}x comp.) -> Test MSE: {mse_val:.5f}")

    # Report Finale
    print("\n" + "="*45)
    print("RISULTATI FINALI (Media +/- Std. Dev.)")
    print("="*45)
    print(f"{'N':>3} {'Compressione':>15} {'Test MSE':>20}")
    print("-" * 45)
    for N in N_VALUES:
        arr = np.array(results[N])
        mean, std = arr.mean(), arr.std()
        print(f"{N:>3} {D//N:>14}x {mean:.5f} +/- {std:.5f}")
    print("="*45)

if __name__ == "__main__":
    main()