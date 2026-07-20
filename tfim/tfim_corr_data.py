"""Correlation-map TFIM dataset (fixes the dead-X / shot-noise problem of single snapshots).

Each sample is a 2-channel image of TWO-POINT correlations of the ground state, estimated from
a window of W shots: channel 0 = <Z_ref Z_i> map, channel 1 = <X_ref X_i> map (ref = centre
site). These are smooth (averaged -> high SNR, no irreducible per-shot noise) and the X-channel
carries genuine non-commuting structure that is NOT derivable from Z snapshots.

Crucially we sweep MANY h values (not 3 classes), so the data is a real continuum of distinct
maps to compress, not a 3-image lookup. h is the quantumness knob; h_c/J ~ 3.04 for the 2D
square lattice (smeared by finite size at 4x4).

    ../.venv/bin/python tfim_corr_data.py     # generate cache + physics sanity + montage
"""
import numpy as np

from tfim2d_data import ground_state, _sample_computational, _apply_hadamard_all


def corr_maps(L, h, n_samples, window, rng, J=1.0, gs_fn=ground_state):
    """n_samples 2-channel correlation-map images (n_samples, 2, L, L) for field h.

    `gs_fn(L, h, J)` returns the ground state; default = explicit Hamiltonian (tfim2d_data),
    pass tfim_fast.ground_state for large L (>= ~22 spins) where the explicit build won't fit."""
    n = L * L
    psi = gs_fn(L, h, J)
    psi_x = _apply_hadamard_all(psi, n)
    ref = (L // 2) * L + (L // 2)                       # centre reference site
    cz = np.empty((n_samples, L, L), np.float32)
    cx = np.empty((n_samples, L, L), np.float32)
    for s in range(n_samples):
        z = _sample_computational(psi, n, window, rng)     # (window, n) +-1, Z basis
        x = _sample_computational(psi_x, n, window, rng)    # (window, n) +-1, X basis
        cz[s] = (z[:, ref:ref + 1] * z).mean(0).reshape(L, L)   # <Z_ref Z_i>
        cx[s] = (x[:, ref:ref + 1] * x).mean(0).reshape(L, L)   # <X_ref X_i>
    return np.stack([cz, cx], axis=1)


def generate_corr_dataset(L=4, h_values=None, n_per_h=30, window=32, seed=0, J=1.0,
                          gs_fn=ground_state):
    """Correlation-map dataset across a sweep of h. Returns X (N,2,L,L) float32, h_label (N,)."""
    if h_values is None:
        h_values = np.round(np.linspace(0.5, 6.0, 24), 3)
    rng = np.random.default_rng(seed)
    Xs, hs = [], []
    for k, h in enumerate(h_values):
        Xs.append(corr_maps(L, h, n_per_h, window, rng, J, gs_fn=gs_fn))
        hs.append(np.full(n_per_h, h, dtype=np.float32))
        print(f"  h[{k+1}/{len(h_values)}]={h:g} done", flush=True)
    return np.concatenate(Xs), np.concatenate(hs)


def _sanity(L, X, hlab):
    print(f"\n{'h':>6}{'mean<ZZ>':>10}{'mean<XX>':>10}   (ZZ falls, XX rises as h grows)")
    for h in np.unique(hlab)[::4]:
        m = hlab == h
        print(f"{h:>6.2f}{X[m, 0].mean():>10.3f}{X[m, 1].mean():>10.3f}")


def _montage(L, X, hlab, fname="tfim_corr_maps.png"):
    import os
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    hs = np.unique(hlab)[::3]
    fig, axes = plt.subplots(2, len(hs), figsize=(1.5 * len(hs), 3.4))
    for c, h in enumerate(hs):
        i = np.where(hlab == h)[0][0]
        for r, (ch, name) in enumerate(((0, "<ZZ>"), (1, "<XX>"))):
            ax = axes[r][c]
            ax.imshow(X[i, ch], cmap="viridis", vmin=-1, vmax=1)
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(f"h={h:g}", fontsize=9)
            if c == 0:
                ax.set_ylabel(name, fontsize=10)
    fig.suptitle(f"TFIM 2D correlation maps ({L}x{L}), reference=centre  (h_c~3.04)")
    fig.tight_layout()
    if os.path.isabs(str(fname)):                      # explicit path (e.g. from tfim_plots): honour it
        out = fname
    else:                                              # bare name -> figures/<stem>.pdf (PNG-free repo)
        figdir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")
        os.makedirs(figdir, exist_ok=True)
        out = os.path.join(figdir, os.path.splitext(os.path.basename(str(fname)))[0] + ".pdf")
    fig.savefig(out)
    print(f"Saved -> {out}")


if __name__ == "__main__":
    import sys
    # Usage: tfim_corr_data.py [L] [n_per_h]   (default L=4, n_per_h=30)
    L = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    n_per_h = int(sys.argv[2]) if len(sys.argv) > 2 else 30
    # For >= ~22 spins the explicit kron Hamiltonian won't fit -> matrix-free ground state.
    if L * L >= 22:
        from tfim_fast import ground_state as gs_fn
        print(f"[tfim_corr] L={L} ({L*L} spins): using matrix-free ground state.")
    else:
        gs_fn = ground_state
    out = f"tfim_corr_cache_{L}x{L}.npz" if L != 4 else "tfim_corr_cache.npz"
    X, hlab = generate_corr_dataset(L=L, n_per_h=n_per_h, gs_fn=gs_fn)
    print(f"[tfim_corr] dataset X={X.shape} dtype={X.dtype}  h: {len(np.unique(hlab))} values "
          f"in [{hlab.min():g}, {hlab.max():g}]  range of values [{X.min():.3f},{X.max():.3f}]")
    np.savez_compressed(out, X=X, h=hlab, L=L)
    print(f"Saved -> {out}")
    _sanity(L, X, hlab)
    _montage(L, X, hlab, fname=f"tfim_corr_maps_{L}x{L}.png" if L != 4 else "tfim_corr_maps.png")
