"""Data loader for the Hybrid Quantum-Classical Asymmetric Autoencoder experiment.

The experiment (run_experiment.py) calls `load_dataset("har")`, which returns the real
UCI HAR inertial signals as windows of shape (num, 9 channels, 128 samples), with labels
in {0..5}. A synthetic fallback (`make_synthetic` + `train_test_split`) is kept so
`load_dataset("synthetic")` works without the dataset on disk; run_experiment.py uses HAR.

Functions:
  make_synthetic     -> toy sinusoid windows (single channel), for a quick smoke test
  load_uci_har       -> real UCI HAR inertial signals, cached to .npz after first load
  load_dataset(name) -> dispatch: "har" or "synthetic"; returns (Xtr, ytr, Xte, yte)
"""

import numpy as np


def make_synthetic(n_per_class=300, N=128, n_classes=4, noise=0.4, seed=0):
    """Each window is a noisy sinusoid; the class sets the base frequency.
    Returns X (num, N) float, y (num,) int."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, N, endpoint=False)
    X, y = [], []
    for c in range(n_classes):
        freq = 2 * (c + 1)
        for _ in range(n_per_class):
            phase = rng.uniform(-0.4, 0.4)  # limited jitter -> learnable in time domain
            amp = rng.uniform(0.7, 1.3)
            sig = amp * np.sin(2 * np.pi * freq * t + phase) + noise * rng.standard_normal(N)
            X.append(sig)
            y.append(c)
    X = np.asarray(X)
    y = np.asarray(y)
    perm = rng.permutation(len(y))
    return X[perm], y[perm]


def train_test_split(X, y, test_frac=0.25, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    n_test = int(len(y) * test_frac)
    te, tr = idx[:n_test], idx[n_test:]
    return X[tr], y[tr], X[te], y[te]


HAR_CHANNELS = [
    "body_acc_x", "body_acc_y", "body_acc_z",
    "body_gyro_x", "body_gyro_y", "body_gyro_z",
    "total_acc_x", "total_acc_y", "total_acc_z",
]


def load_uci_har(base="datasets/UCI HAR Dataset", cache="datasets/har_cache.npz"):
    """UCI HAR raw 'Inertial Signals': 9 channels x 128 samples (128 = 2**7), 6 classes.
    Returns Xtr, ytr, Xte, yte with X shape (num, C=9, N=128) and y in {0..5}.
    Caches to .npz on first load (loadtxt is slow)."""
    import os

    if os.path.exists(cache):
        d = np.load(cache)
        return d["Xtr"], d["ytr"], d["Xte"], d["yte"]

    def load_split(split):
        sigs = [np.loadtxt(f"{base}/{split}/Inertial Signals/{ch}_{split}.txt")
                for ch in HAR_CHANNELS]
        X = np.stack(sigs, axis=1)  # (num, C, N)
        y = np.loadtxt(f"{base}/{split}/y_{split}.txt").astype(int) - 1  # 0-indexed
        return X, y

    Xtr, ytr = load_split("train")
    Xte, yte = load_split("test")
    np.savez_compressed(cache, Xtr=Xtr, ytr=ytr, Xte=Xte, yte=yte)
    return Xtr, ytr, Xte, yte


# ---- MIT-BIH Arrhythmia (PhysioNet 'mitdb'): a SECOND telemetry modality -------------------
# ECG instead of inertial signals, so the paper's "no quantum advantage" result is tested on a
# DIFFERENT signal character (quasi-periodic biopotential with sharp QRS transients). Two leads
# -> exactly the (C=2, N=128) layout the rest of the pipeline already uses (D=256, 0.36 s window
# at 360 Hz, one heartbeat centered on the annotated R-peak).
#
# AAMI 5-superclass mapping of the MIT-BIH beat symbols (for the downstream task; the
# reconstruction experiment ignores the labels). Q folds together unknown/paced beats.
_AAMI = {**{s: 0 for s in "NLRej"},   # N  normal / bundle-branch / nodal / atrial escape
         **{s: 1 for s in "AaJS"},     # S  supraventricular ectopic
         **{s: 2 for s in "VE"},       # V  ventricular ectopic
         "F": 3,                        # F  fusion of ventricular and normal
         **{s: 4 for s in "/fQ"}}      # Q  paced / fusion-of-paced / unclassifiable

# INTER-PATIENT split (de Chazal et al. 2004 DS1/DS2): train and test share NO record, so no
# subject leakage -- the same discipline as HAR's official subject-wise split. The 4 paced
# records (102, 104, 107, 217) are excluded per the AAMI recommended practice.
_MITBIH_DS1 = [101, 106, 108, 109, 112, 114, 115, 116, 118, 119, 122, 124,
               201, 203, 205, 207, 208, 209, 215, 220, 223, 230]
_MITBIH_DS2 = [100, 103, 105, 111, 113, 117, 121, 123, 200, 202, 210, 212,
               213, 214, 219, 221, 222, 228, 231, 232, 233, 234]


def load_mitbih(win=128, cache="datasets/mitbih_cache.npz", pn_dir="mitdb"):
    """Real MIT-BIH ECG as beat-centered windows: X shape (num, C=2, N=128), y in {0..4} (AAMI).
    Each annotated non-paced beat with a valid AAMI class becomes a window of `win` samples
    centered on its R-peak, both leads kept. Downloads from PhysioNet on first call (wfdb) and
    caches to .npz. Inter-patient DS1/DS2 split (no record shared across train/test)."""
    import os
    if os.path.exists(cache):
        d = np.load(cache)
        return d["Xtr"], d["ytr"], d["Xte"], d["yte"]

    import wfdb
    half = win // 2

    def build(records):
        X, y = [], []
        for rec in records:
            r = wfdb.rdrecord(str(rec), pn_dir=pn_dir)
            ann = wfdb.rdann(str(rec), "atr", pn_dir=pn_dir)
            sig = r.p_signal.astype(np.float32)          # (L, 2) millivolts, both leads
            L = sig.shape[0]
            for pos, sym in zip(ann.sample, ann.symbol):
                cls = _AAMI.get(sym)
                if cls is None or pos - half < 0 or pos + half > L:
                    continue
                X.append(sig[pos - half:pos + half, :2].T)   # (2, win)
                y.append(cls)
        return np.asarray(X, dtype=np.float32), np.asarray(y, dtype=int)

    Xtr, ytr = build(_MITBIH_DS1)
    Xte, yte = build(_MITBIH_DS2)
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    np.savez_compressed(cache, Xtr=Xtr, ytr=ytr, Xte=Xte, yte=yte)
    return Xtr, ytr, Xte, yte


def load_dataset(name):
    """Returns Xtr, ytr, Xte, yte. X is (num, N) [synthetic] or (num, C, N) [har|mitbih]."""
    if name == "har":
        return load_uci_har()
    if name == "mitbih":
        return load_mitbih()
    X, y = make_synthetic(n_per_class=250, N=128, n_classes=6, noise=1.4, seed=0)
    return train_test_split(X, y, test_frac=0.25, seed=1)
