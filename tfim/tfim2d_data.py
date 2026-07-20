"""2D transverse-field Ising model (TFIM) data generator.

Produces *measurement snapshots* of the ground state of the 2D square-lattice TFIM as
image-like samples, to replace the classical HAR data for the quantum-advantage study.

    H = -J * sum_<ij> Z_i Z_j  -  h * sum_i X_i           (open boundaries, J = 1)

The transverse field h is the "quantumness knob": h << h_c -> ferromagnetic/ordered (easy,
classical baseline should win/tie), h ~ h_c -> critical (long-range, non-Gaussian correlations
-> where a quantum decoder may help), h >> h_c -> paramagnetic/disordered. For the 2D square
lattice the quantum critical point is h_c/J ~ 3.04.

CRUCIAL for genuine quantumness: a Z-basis snapshot alone is a classical sample from |psi|^2
(classically reproducible). We therefore emit each sample as a 2-channel image -- one Z-basis
snapshot and one X-basis snapshot -- so the data carries non-commuting (genuinely quantum)
structure that a classical model cannot trivially reproduce.

The ground state is found by sparse Lanczos (exact for the small lattices we simulate). The
generator lattice size (e.g. 4x4 = 16 spins) is independent of the decoder's qubit count N.

Run standalone to generate a small dataset + a visual sanity montage:
    ../.venv/bin/python tfim2d_data.py
"""

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh

_I2 = sp.identity(2, format="csr")
_Z = sp.csr_matrix(np.array([[1.0, 0.0], [0.0, -1.0]]))
_X = sp.csr_matrix(np.array([[0.0, 1.0], [1.0, 0.0]]))
_H1 = (1.0 / np.sqrt(2.0)) * np.array([[1.0, 1.0], [1.0, -1.0]])   # single-qubit Hadamard


def _op_at(op, i, n):
    """Embed single-site operator `op` at qubit i of n (qubit 0 = most-significant index)."""
    left = sp.identity(2 ** i, format="csr")
    right = sp.identity(2 ** (n - i - 1), format="csr")
    return sp.kron(sp.kron(left, op, format="csr"), right, format="csr")


def _bonds(L):
    """Nearest-neighbour bonds of an L x L open square lattice; site s = r*L + c."""
    b = []
    for r in range(L):
        for c in range(L):
            s = r * L + c
            if c + 1 < L:
                b.append((s, s + 1))        # horizontal
            if r + 1 < L:
                b.append((s, s + L))        # vertical
    return b


def build_tfim_hamiltonian(L, h, J=1.0):
    """Sparse Hamiltonian of the 2D square-lattice TFIM (n = L*L spins)."""
    n = L * L
    Zs = [_op_at(_Z, i, n) for i in range(n)]
    H = sp.csr_matrix((2 ** n, 2 ** n))
    for (i, j) in _bonds(L):
        H = H - J * (Zs[i] @ Zs[j])          # ferromagnetic ZZ coupling
    for i in range(n):
        H = H - h * _op_at(_X, i, n)          # transverse field
    return H.tocsr()


def ground_state(L, h, J=1.0):
    """Lowest-energy eigenvector of the TFIM (real, normalised)."""
    H = build_tfim_hamiltonian(L, h, J)
    _, vecs = eigsh(H, k=1, which="SA")
    psi = vecs[:, 0].real
    return psi / np.linalg.norm(psi)


def _apply_hadamard_all(psi, n):
    """Rotate every qubit to the X basis: |psi> -> H^{\\otimes n} |psi>."""
    t = psi.reshape([2] * n)
    for ax in range(n):
        t = np.tensordot(_H1, t, axes=([1], [ax]))
        t = np.moveaxis(t, 0, ax)
    return t.reshape(-1)


def _sample_computational(psi, n, nshots, rng):
    """Sample bitstrings from |psi|^2 and return +-1 spins, shape (nshots, n)."""
    p = np.abs(psi) ** 2
    p = p / p.sum()
    idx = rng.choice(p.shape[0], size=nshots, p=p)
    shifts = np.arange(n - 1, -1, -1)                 # qubit 0 = MSB
    bits = (idx[:, None] >> shifts) & 1
    return 1 - 2 * bits                               # 0 -> +1, 1 -> -1


def snapshots(L, h, nshots, rng, J=1.0):
    """Two-channel snapshot images of the TFIM ground state: (nshots, 2, L, L).

    channel 0 = Z-basis snapshot, channel 1 = X-basis snapshot (independent shots)."""
    n = L * L
    psi = ground_state(L, h, J)
    z = _sample_computational(psi, n, nshots, rng).reshape(nshots, L, L)
    x = _sample_computational(_apply_hadamard_all(psi, n), n, nshots, rng).reshape(nshots, L, L)
    return np.stack([z, x], axis=1).astype(np.float32)


def generate_dataset(L=4, h_values=(1.0, 3.0, 6.0), n_per_h=200, seed=0, J=1.0):
    """Balanced dataset of 2-channel snapshots across the quantumness knob h.

    Returns X (N, 2, L, L) float32 in {-1,+1}, and h_label (N,) the field per sample."""
    rng = np.random.default_rng(seed)
    Xs, hs = [], []
    for h in h_values:
        Xs.append(snapshots(L, h, n_per_h, rng, J))
        hs.append(np.full(n_per_h, h, dtype=np.float32))
    return np.concatenate(Xs), np.concatenate(hs)


# ---- standalone: generate a small set + physics sanity check + visual montage ----
def _sanity(L, h_values, J=1.0):
    """Per-h diagnostics: |magnetization| and mean NN ZZ correlation should fall as h grows."""
    rng = np.random.default_rng(123)
    print(f"\n{'h':>6}{'|m_z|':>9}{'<ZZ>_nn':>10}   (ordered at low h -> disordered at high h)")
    for h in h_values:
        s = snapshots(L, h, 400, rng, J)
        z = s[:, 0]                                   # (n, L, L) Z-basis spins
        m = np.abs(z.reshape(len(z), -1).mean(1)).mean()
        corr = np.mean([z[:, i // L, i % L] * z[:, j // L, j % L]
                        for (i, j) in _bonds(L)])
        print(f"{h:>6.2f}{m:>9.3f}{corr:>10.3f}")


def _montage(L, h_values, fname="tfim2d_snapshots.png", J=1.0):
    import os
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(7)
    ncol = 6
    fig, axes = plt.subplots(len(h_values), ncol, figsize=(1.5 * ncol, 1.6 * len(h_values)))
    for r, h in enumerate(h_values):
        s = snapshots(L, h, ncol, rng, J)
        for c in range(ncol):
            ax = axes[r][c] if len(h_values) > 1 else axes[c]
            ax.imshow(s[c, 0], cmap="coolwarm", vmin=-1, vmax=1)   # Z-basis channel
            ax.set_xticks([]); ax.set_yticks([])
            if c == 0:
                ax.set_ylabel(f"h={h:g}", fontsize=10)
    fig.suptitle(f"TFIM 2D Z-basis snapshots ({L}x{L}), quantumness knob h  (h_c~3.04)")
    fig.tight_layout()
    figdir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")
    os.makedirs(figdir, exist_ok=True)
    out = os.path.join(figdir, os.path.splitext(os.path.basename(str(fname)))[0] + ".pdf")
    fig.savefig(out)
    print(f"Saved -> {out}")


if __name__ == "__main__":
    L = 4
    h_values = (1.0, 3.0, 6.0)
    print(f"[tfim2d] generating L={L}x{L} ({L*L} spins) at h={h_values}")
    X, hlab = generate_dataset(L=L, h_values=h_values, n_per_h=200)
    print(f"dataset: X={X.shape} dtype={X.dtype} values={np.unique(X)}  labels={np.unique(hlab)}")
    np.savez_compressed("tfim2d_cache.npz", X=X, h=hlab, L=L)
    print("Saved -> tfim2d_cache.npz")
    _sanity(L, h_values)
    _montage(L, h_values)
