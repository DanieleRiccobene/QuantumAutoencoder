"""Figures for the TFIM comparative-paper story.

  physics(cache)        -> #7 phase diagram (<ZZ>,<XX> vs h + crossover h*)
                           #8 reconstruction difficulty (predict-the-mean MSE vs h)
                         (both come straight from the cache -- NO training)
  results(results_npz)  -> #10 critical-band gap by phase (mean+/-std, per N)
                           #11 per-seed critical-gap scatter (shows the 47% sign-coin -> noise)
                         (needs the array dump written by tfim_smoke.py)

    ../.venv/bin/python tfim_plots.py [cache.npz] [results.npz]
    defaults: tfim_corr_cache.npz   tfim_smoke_results.npz (plotted only if present)
"""
import sys
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# all figures go to OurFramework/figures/ as vector PDF (paper-ready), parallel to har/ and tfim/
FIGDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")
os.makedirs(FIGDIR, exist_ok=True)


def _save(fig, name):
    path = os.path.join(FIGDIR, name + ".pdf")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"saved -> figures/{name}.pdf")


def _crossover(hu, zz, xx):
    diff = zz - xx
    sc = np.where(np.diff(np.sign(diff)) != 0)[0]
    if len(sc):
        i = sc[0]
        return float(hu[i] - diff[i] * (hu[i + 1] - hu[i]) / (diff[i + 1] - diff[i]))
    return float(hu[np.argmin(np.abs(diff))])


def physics(cache="tfim_corr_cache.npz", W=0.5):
    d = np.load(cache)
    X = d["X"].astype("float32")                       # (Nsamp, 2, L, L)
    h = d["h"].astype("float32")
    L = int(d["L"]) if "L" in d else X.shape[-1]
    hu = np.unique(h)
    zz = np.array([X[h == v, 0].mean() for v in hu])   # mean <Z_ref Z_i> over the map
    xx = np.array([X[h == v, 1].mean() for v in hu])   # mean <X_ref X_i> over the map
    hstar = _crossover(hu, zz, xx)

    # #8 predict-the-mean difficulty per h (within-h variance of the maps)
    base = np.array([((X[h == v] - X[h == v].mean(0)) ** 2).mean() for v in hu])

    fig, (a0, a1) = plt.subplots(1, 2, figsize=(11, 4.2))

    a0.plot(hu, zz, "o-", color="#2c6fbb", label=r"$\langle Z_{\rm ref} Z_i\rangle$ (order)")
    a0.plot(hu, xx, "s-", color="#c0392b", label=r"$\langle X_{\rm ref} X_i\rangle$ (transverse)")
    a0.axvline(hstar, ls="--", color="gray")
    a0.axvspan(hstar - W, hstar + W, color="gray", alpha=0.15, label="critical band")
    a0.annotate(f"$h^*$ = {hstar:.2f}", (hstar, a0.get_ylim()[1]),
                xytext=(4, -12), textcoords="offset points", fontsize=10)
    a0.set_xlabel("transverse field $h$"); a0.set_ylabel("mean correlation")
    a0.set_title(f"(a) TFIM {L}x{L}: quantumness knob")
    a0.legend(fontsize=9); a0.grid(alpha=0.3)

    a1.plot(hu, base, "o-", color="#444")
    a1.axvline(hstar, ls="--", color="gray")
    a1.axvspan(hstar - W, hstar + W, color="gray", alpha=0.15)
    a1.set_xlabel("transverse field $h$"); a1.set_ylabel("predict-the-mean MSE")
    a1.set_title("(b) reconstruction difficulty peaks near $h^*$")
    a1.grid(alpha=0.3)

    fig.tight_layout()
    print(f"crossover h* = {hstar:.3f}")
    _save(fig, "tfim_fig_physics")


def results(results_npz="tfim_smoke_results.npz"):
    if not os.path.exists(results_npz):
        print(f"[skip results figs] {results_npz} not found -- run tfim_smoke.py first.")
        return
    r = np.load(results_npz, allow_pickle=True)
    Ns = list(r["Ns"]); phases = list(r["phases"]); hstar = float(r["hstar"])
    gap = r["gap"].item()                              # gap[N][phase] = array over seeds

    # #10 gap by phase, mean +/- std, grouped bars per N
    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = np.arange(len(phases)); w = 0.8 / len(Ns)
    for k, N in enumerate(Ns):
        means = [np.mean(gap[N][p]) for p in phases]
        stds = [np.std(gap[N][p]) for p in phases]
        ax.bar(x + k * w, means, w, yerr=stds, capsize=4, label=f"N={N}")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(x + w * (len(Ns) - 1) / 2); ax.set_xticklabels(phases)
    ax.set_ylabel("q-c gap  (hybrid - matched MSE)\n<0 = quantum better")
    ax.set_title("TFIM: no advantage at criticality (quantum worse if anything)")
    ax.legend(); ax.grid(alpha=0.3, axis="y")
    fig.tight_layout(); _save(fig, "tfim_fig_gap_by_phase")

    # #11 per-seed critical-gap scatter
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for k, N in enumerate(Ns):
        cg = np.array(gap[N]["critical"])
        jit = (np.random.default_rng(0).random(len(cg)) - 0.5) * 0.12
        ax.scatter(np.full(len(cg), k) + jit, cg, s=36, alpha=0.8,
                   color="#2c6fbb" if k == 0 else "#c0392b")
        frac = (cg < 0).mean()
        ax.text(k, ax.get_ylim()[1] if k == 0 else cg.max(),
                f"{frac:.0%} neg", ha="center", fontsize=9)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(range(len(Ns))); ax.set_xticklabels([f"N={N}" for N in Ns])
    ax.set_ylabel("critical-band gap per seed")
    ax.set_title(f"Critical gap is sign-random across seeds (noise), $h^*$={hstar:.2f}")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout(); _save(fig, "tfim_fig_gap_scatter")


def montage(cache="tfim_corr_cache.npz"):
    """Regenerate the correlation-map montage as PDF (physics sanity), from the cache."""
    from tfim_corr_data import _montage
    d = np.load(cache)
    X = d["X"].astype("float32"); h = d["h"].astype("float32")
    L = int(d["L"]) if "L" in d else X.shape[-1]
    _montage(L, X, h, fname=os.path.join(FIGDIR, "tfim_fig_corr_maps.pdf"))
    print("saved -> figures/tfim_fig_corr_maps.pdf")


if __name__ == "__main__":
    cache = sys.argv[1] if len(sys.argv) > 1 else "tfim_corr_cache.npz"
    res = sys.argv[2] if len(sys.argv) > 2 else "tfim_smoke_results.npz"
    physics(cache)
    montage(cache)
    results(res)
