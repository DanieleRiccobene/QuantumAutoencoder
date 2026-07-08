"""Matrix-free TFIM ground state, so we can scale the lattice past what the explicit kron-built
Hamiltonian can hold (4x4=16 spins is fine explicitly; 5x5=25 spins -> 2**25 ~ 33.5M states, the
explicit sparse H with n*2**n nonzeros would be ~10s of GB).

We never build H. We apply it: H v = D*v - h * sum_i flip_i(v), where
  * D is the diagonal ZZ energy, a length-2**n vector: D[k] = -J sum_<ij> s_i s_j  (s=+-1),
  * flip_i(v) flips qubit i; on the reshaped [2]*n tensor that is just np.flip along axis i
    (a length-2 axis reversed == its two amplitudes swapped) -- the transverse-field term.
scipy eigsh runs Lanczos on this LinearOperator. Validated against the explicit ground_state at
4x4 (see __main__).

Qubit ordering matches tfim2d_data: qubit 0 = most-significant bit (shifts = arange(n-1,-1,-1)).
"""
import numpy as np
from scipy.sparse.linalg import LinearOperator, eigsh

from tfim2d_data import _bonds


def _zz_diagonal(L, J=1.0):
    """Diagonal of -J sum_<ij> Z_i Z_j over all 2**n computational states (float32)."""
    n = L * L
    idx = np.arange(2 ** n, dtype=np.int64)
    shifts = np.arange(n - 1, -1, -1)                  # qubit 0 = MSB
    # bit b -> spin s = 1 - 2b  (b=0 -> +1, b=1 -> -1)
    diag = np.zeros(2 ** n, dtype=np.float32)
    for (i, j) in _bonds(L):
        si = 1 - 2 * ((idx >> shifts[i]) & 1)
        sj = 1 - 2 * ((idx >> shifts[j]) & 1)
        diag -= J * (si * sj).astype(np.float32)
    return diag


def ground_state(L, h, J=1.0, tol=1e-9):
    """Lowest-energy eigenvector of the 2D TFIM via matrix-free Lanczos. Real, normalised.

    Drop-in replacement for tfim2d_data.ground_state, but scales to larger L."""
    n = L * L
    dim = 2 ** n
    diag = _zz_diagonal(L, J)
    shape = [2] * n

    def matvec(v):
        out = diag * v
        t = v.reshape(shape)
        acc = np.zeros_like(t)
        for ax in range(n):
            acc += np.flip(t, axis=ax)                 # flip qubit ax (X_ax term)
        out -= h * acc.reshape(-1)
        return out

    H = LinearOperator((dim, dim), matvec=matvec, dtype=np.float64)
    # shift-invert-free: SA (smallest algebraic) finds the ground state of this bounded operator.
    _, vecs = eigsh(H, k=1, which="SA", tol=tol)
    psi = vecs[:, 0].real
    return psi / np.linalg.norm(psi)


if __name__ == "__main__":
    # Validate against the explicit Hamiltonian at 4x4 (cheap). We compare PHYSICAL quantities,
    # not the raw eigenvector: at low h the ground state is near-degenerate (ferromagnetic
    # doublet), so the two solvers pick different combinations and the bare overlap is
    # meaningless -- but the energy and the <Z_ref Z_i>/<X_ref X_i> maps (what the dataset uses)
    # are identical across the degenerate subspace.
    from tfim2d_data import build_tfim_hamiltonian, ground_state as gs_explicit, _apply_hadamard_all
    L = 4
    n = L * L
    ref = (L // 2) * L + (L // 2)
    idx = np.arange(2 ** n)
    shifts = np.arange(n - 1, -1, -1)

    def _zzmap(psi):                                   # analytic <Z_ref Z_i> map (no shot noise)
        p = psi ** 2
        sref = 1 - 2 * ((idx >> shifts[ref]) & 1)
        return np.array([np.sum(p * sref * (1 - 2 * ((idx >> shifts[i]) & 1))) for i in range(n)])

    print(f"Validating matrix-free GS vs explicit at {L}x{L} ({n} spins):")
    print(f"{'h':>6}{'|dE|':>12}{'ZZ maxdiff':>14}{'XX maxdiff':>14}")
    ok = True
    for h in (0.5, 2.4, 3.04, 6.0):
        H = build_tfim_hamiltonian(L, h)
        pf, pe = ground_state(L, h), gs_explicit(L, h)
        dE = abs(float(pf @ (H @ pf)) - float(pe @ (H @ pe)))
        zd = np.abs(_zzmap(pf) - _zzmap(pe)).max()
        xd = np.abs(_zzmap(_apply_hadamard_all(pf, n)) - _zzmap(_apply_hadamard_all(pe, n))).max()
        ok = ok and dE < 1e-6 and zd < 1e-6 and xd < 1e-6
        print(f"{h:>6.2f}{dE:>12.2e}{zd:>14.2e}{xd:>14.2e}")
    print("OK -- matrix-free matches explicit." if ok
          else "MISMATCH -- do NOT use for the big run.")
