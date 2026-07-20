# Asymmetric Split Computing for Extreme IoT Telemetry Compression (AIoT 2026)

Extreme compression of IoT telemetry for constrained links (UAN / LoRa): a tiny
**classical edge encoder** ships a few latent values; an expressive **cloud decoder**
reconstructs the full signal. Trained end-to-end; only the encoder is deployed.

## STATUS 2026-07-16 — paper re-scoped (READ THIS FIRST)

The paper for AIoT 2026 (deadline **2026-08-31**) is now a **classical split-computing
benchmark study**; the quantum decoder survives as a case-study subsection. Current plan,
numbers and pending items: **`PAPER_OUTLINE.md`** (rewritten 2026-07-16). What changed:

- **`cls_grid.py` is the new paper entry point**: unified grid {FC, CNN encoder} ×
  {shallow, deep-FC, conv decoder} + FrankenSplit-style variational + EEG-DCT, ONE protocol
  (FULL train pool, 120 epochs, PTQ + gentle-restart QAT), 5 seeds, incremental/resumable
  raw CSV → `results_cls_grid{,_raw}.csv`. Figures/tables: `plot_cls_grid.py`
  (rate-distortion per N, payload frontier, fail-soft table).
- **`train_qat` gained `restart_scale`** (and `epoch_log`): the historical full LR restart
  at quantizer switch-on EXPLODES deep decoders (AAE: test MSE 0.0072 → 111.8 at epoch 61,
  final 0.029; with `restart_scale=0.1` → no transient, final 0.0070). The 2026-07-14
  campaign's AAE numbers were this artifact. Paper protocol: 0.1 for every system.
- **Key 5-seed results (HAR)**: linear decoders sit ON the PCA floor (0.00834 vs 0.00835 at
  N=8); deep cloud decoders break it (fc_deepfc 0.00678±0.00005); the single-FC encoder
  matches the CNN encoder AND is the stable choice (cnn_conv: 0.0082±0.0037 across seeds —
  the seed-0 "winner" was a lottery ticket); FC-encoder systems win the QAT payload frontier
  at EVERY budget (`results_frontier_qat.csv`); at 1 byte/window all systems still beat the
  zero-rate floor (≈0.010 vs 0.0156).
- **ONNX footprint honesty**: newer torch exporters write weights to a `.onnx.data` sidecar;
  the old "~11 KB encoder" claim undercounted. Real self-contained artifacts: CNN N=8 =
  30.5 KB, single-FC N=8 = 11.3 KB (fixed in `encoder_onnx_kb` and `edge_benchmark.py`).
- **`edge_benchmark.py`**: `export` (dev box) + `bench` (runs on Jetson Nano / Raspberry Pi
  with only numpy+onnxruntime) → `results_edge_hw.csv`. Devices are in the lab; measurement
  pending (days). `downstream_eval.py` now scores the six grid systems (`--legacy` for the
  old hybrid/matched pair).
- Running 2026-07-16 (tmux `simulations`): 5-seed `downstream_eval` + MIT-BIH reduced grid
  (`cls_grid.py --dataset mitbih`; the mitbih cache regenerates from PhysioNet on first run).
- Old CSVs (`results_quant_table*.csv`, `results_sweep_table.csv`, ...) come from the
  PREVIOUS protocol (1200-sample bootstrap, full-restart QAT) — do not mix them with
  `results_cls_grid*.csv` in figures.

Everything below this line describes the original hybrid quantum-classical study and
remains valid as reference for the quantum case study and the older scripts.

---

```
DEVICE (dummy):  x in R^D --[Phase1: classical edge encoder, TinyML]--> z in [-1,1]^N  (N << D)
                 --> transmit z   (no quantum-specific scaling on the device)
CLOUD:           z --[qml.AngleEmbedding(pi*z): cloud scales [-1,1] -> [-pi,pi]]--> [VQC on N qubits]
                 --> <Z_i> (N values) --[classical Linear N->D]--> x_hat in R^D
```

The classical expansion `Linear(N -> D)` means **only N (= bottleneck) qubits are
simulated**, so large D (here 256) is fully simulatable.

## Workflow

```mermaid
flowchart LR
    X["raw telemetry x in R^256<br/>(2 HAR channels x 128)"] --> ENC["CNN EdgeEncoder<br/>Phase 1 (TinyML, on device)"]
    ENC --> Z["latent z in [-1,1]^N<br/>N = 2..10"]
    Z --> Q["quantize to b bits<br/>(optional)"]
    Q -->|"transmit N*b bits<br/>UAN / LoRa link"| AE
    subgraph CLOUD["Cloud decoder - Phase 2"]
      AE["AngleEmbedding(z)"] --> VQC["VQC<br/>BasicEntanglerLayers"]
      VQC --> MZ["measure Pauli-Z<br/>(N values)"]
      MZ --> EXP["classical Linear<br/>N -> 256"]
    end
    EXP --> XR["reconstruction<br/>x_hat in R^256"]
```

End-to-end training (MSE) couples encoder + decoder (Phase 3); deployment exports **only the
encoder** to ONNX (Phase 4). Two classical decoders (`matched`, `pure`) are trained the same
way as fair baselines, and the latent can be quantized to `b` bits to study rate-distortion.

## How it works

The system is an **asymmetric** autoencoder: the compressor that runs on the device is
classical and tiny; the decompressor that runs in the cloud is an expressive quantum circuit.

1. **Sense & encode (device, Phase 1).** A window of multi-channel inertial telemetry
   (2 HAR channels × 128 = 256 values) is compressed by a small encoder (self-contained ONNX:
   1D-CNN ≈ 30 KB, single-FC ≈ 11 KB at N=8) to a latent `z in [-1,1]^N` (N = 2..10). Only
   this encoder is deployed on the device.
2. **Quantize & transmit.** `z` is optionally quantized to `b` bits, so the packet is
   `N × b` bits — small enough for a bandwidth-starved acoustic / LoRa link.
3. **Decode (cloud, Phase 2).** A variational quantum circuit angle-embeds `z` onto N qubits,
   entangles them, measures N expectation values, and a classical `Linear(N→256)` expands
   them back to the full signal. Only N qubits are simulated, so it scales with the data dim.
4. **Train then split (Phases 3–4).** Encoder + decoder are trained jointly on reconstruction
   MSE (gradients flow through the quantum circuit into the encoder); the encoder is then
   exported to ONNX for the device, while the quantum decoder stays in the cloud.

Research question: does the quantum decoder let the device compress more aggressively (smaller
N or fewer bits) at equal fidelity than a classical decoder? Every hybrid run is compared
against `matched`/`pure` classical baselines, and the quantization study maps the
bits-vs-reconstruction-error trade-off.

## Files

| File | Role |
|------|------|
| `cls_grid.py` | **PAPER-A MAIN EXPERIMENT (2026-07-16)**: unified encoder×decoder grid, one protocol, PTQ+QAT, resumable raw CSV. See STATUS above. |
| `plot_cls_grid.py` | Paper-A figures/tables from `results_cls_grid.csv`: rate-distortion per N, fixed-payload frontier (+winner CSV), fail-soft table (CSV+LaTeX). |
| `edge_benchmark.py` | Deployment: `export` writes self-contained encoder ONNX (CNN + single-FC); `bench` runs on the device (numpy+onnxruntime only) → latency/footprint/RSS CSV. |
| `run.sh` | **Reproduce-the-paper entry point (rewritten 2026-07-16)** — drives cls_grid (HAR + MIT-BIH), downstream, the restart-transient figure, ONNX export and plot_cls_grid; one switch per block, timings in the header. Smoke writes only `*_quick.csv`. Legacy quantum blocks: git history (644f3f2). |
| `qat_restart_ablation.py` | Artifact-(a) figure: the QAT LR-restart transient (0.007→112 at epoch 61 vs no transient at restart_scale=0.1), 2 arms, JSON-cached → `figures/CLS_qat_restart_transient.pdf`. |
| `run_experiment.py` | Main multi-seed sweep: CNN/GRU/FFT encoder + quantum/matched/pure decoders across N. Trains end-to-end, exports the edge encoder to ONNX, saves `figures/CLS_results_hybrid.pdf`. Defines the models (incl. the bounded-gain control) reused by `quantize_eval.py`. |
| `quantize_eval.py` | Evaluation studies with 3 modes: `quant` (rate-distortion), `noise` (channel robustness), `parameff` (parameter-efficiency). `--control` adds the bounded-gain classical decoder. |
| `_floor_probe.py` | Diagnostic: PCA reconstruction floor vs linear vs MLP decoder head per N (shows how much MSE is achievable). |
| `qat_rescue.py` | 1-bit QAT trainability study: 5 training schedules × {hybrid, matched} with code-entropy diagnostics (`results_qat_rescue.csv`). Verdict: the hybrid's QAT collapse is NOT a scheduling artifact. |
| `downstream_eval.py` | Downstream utility: HAR activity-classification accuracy on RECONSTRUCTED test windows per (N, bits) — translates MSE into task-level meaning (`results_downstream.csv`). Reproduces `load_d256`'s split exactly (asserted) so labels align. |
| `PAPER_OUTLINE.md` | Working paper skeleton: abstract, section plan, figure captions, the evaluation-checklist table, operating-band criteria, verified references. |
| `../figures/paper/` | Ready-for-Overleaf LaTeX project (IEEEtran): `main.tex` + `references.bib` + the paper figures. `\pending{}` marks numbers awaiting the current runs. NOT under version control (recoverable from commit 7e8c413). |
| `plot_figures.py` | Paper figures rebuilt from the run CSVs (PTQ-vs-QAT reveal), mean floor included. Run AFTER regenerating the CSVs. |
| `plot_reconstruction.py` | Qualitative time-domain reconstruction at 1 bit (original vs hybrid vs matched), single window. |
| `baseline_splitcompute.py` | Literature positioning: reimplements the core rate-distortion mechanism of two published classical split-computing baselines (BottleFit, FrankenSplit — see the module docstring for citations) on this repo's own data/encoder, and plots them against the `matched` decoder (`results_baselines.csv`, `figures/CLS_results_baselines.pdf`). |
| `data.py` | Loads real UCI HAR (`load_dataset("har")`); synthetic fallback. |
| `datasets/` | UCI HAR data — **not in git**, downloaded per the Setup section below (cached to `har_cache.npz` on first run). |
| `edge_encoder_N*.onnx` | Deployment artifact: the TinyML edge encoder exported to ONNX (produced by `run_experiment.py`; `edge_encoder_{cnn,fc}_N*.onnx` from `edge_benchmark.py export` are the self-contained benchmark set — beware: older files kept weights in a `.onnx.data` sidecar, so their .onnx size alone undercounts the artifact). |
| `../figures/*.pdf` | The PAPER figures only (vector PDF): `CLS_results_quantization_allN` (Fig 1), `CLS_har_fig_ptq_vs_qat` (Fig 2), `CLS_results_baselines` (literature comparison), plus the sweep visual `CLS_results_hybrid`. Supporting results (noise, hardware, gap-vs-N, param-efficiency) live in the CSVs / run logs — their plots were deliberately dropped. |
| `results_*.csv` | Result tables: sweep, quant (PTQ/QAT), QAT rescue, hardware-faithful, baselines (literature comparison). |

The device-side encoder is a single CNN (`EdgeEncoder`, defined in `run_experiment.py`), the
one exported to `edge_encoder_N*.onnx` for the Jetson Nano / Raspberry Pi target.
`quantize_eval.py`, `qat_rescue.py` and `baseline_splitcompute.py` import it and its training
loop from `run_experiment.py` (as module `R`) rather than redefining it — `run_experiment.py`
is the only place it is actually trained from scratch.

**Model knobs (env vars / flags):** `QIC_ENCODER` or `--encoder` (`cnn`/`gru`/`fft`); `QIC_HEAD`
(`linear` default, or `mlp` for a nonlinear cloud decoder head); `--control` (add the bounded-gain
classical decoder to the eval). The angle embedding is π-scaled cloud-side and the input is
min-max normalized **per channel** (preserves waveform shape).

Environment: a Python venv with `torch`, `pennylane`, `pennylane-lightning`,
`onnx`, `onnxscript`, `scikit-learn`.

## Setup (the venv and dataset are not in git)

```bash
# 1) environment
python3 -m venv .venv
./.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
./.venv/bin/pip install pennylane pennylane-lightning onnx onnxscript scikit-learn matplotlib

# 2) UCI HAR dataset -> ./datasets/
mkdir -p datasets && cd datasets
curl -sSL -o har.zip "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip"
unzip -q har.zip && unzip -q "UCI HAR Dataset.zip"   # yields ./datasets/UCI HAR Dataset/
cd ..
```

First run caches the dataset to `datasets/har_cache.npz`.

## Run everything

**Easiest:** edit the switches at the top of `run.sh` (`ENCODER`, `SMOKE`, `RUN_*`) and launch
it — ideally inside the `simulations` tmux session for long runs:

```bash
cd /home/fabio/Quantum/OurFramework/har
bash run.sh
```

**Why some switches are saved OFF** (state of 2026-07-02): `RUN_QUANT` and `RUN_HARDWARE`
were already regenerated that day by the post-fix chain (quant: 5 seeds with the bounded
control and the mean-floor line; hardware: 8 seeds with the analytic/shots same-subset fix),
and `SMOKE` overwrites the result CSVs with quick data — so those three are 0 and
`bash run.sh` completes only the REMAINING paper blocks (sweep, full-grid QAT, noise,
QAT rescue at 5 seeds, figures; ~15 h at 5 threads). For a full from-scratch
reproduction of every artifact, set all switches (and `SMOKE`) back to 1 (~26 h at 8 threads).

**Or run pieces by hand** (from `har/`, with the venv interpreter; `--encoder cnn|gru`, `--quick`):

```bash
# main sweep: hybrid vs classical decoders across compression ratios (multi-seed)
../.venv/bin/python run_experiment.py --encoder cnn        # -> figures/CLS_results_hybrid.pdf, edge_encoder_N*.onnx

# evaluation studies (one mode at a time)
../.venv/bin/python quantize_eval.py quant --encoder cnn            # rate-distortion (PTQ)
../.venv/bin/python quantize_eval.py quant --encoder cnn --qat      # quantization-aware training
../.venv/bin/python quantize_eval.py quant --encoder cnn --control  # + bounded-gain control decoder
../.venv/bin/python quantize_eval.py noise --encoder cnn            # channel noise
../.venv/bin/python quantize_eval.py parameff                       # param efficiency
../.venv/bin/python quantize_eval.py hardware                       # finite-shot (hardware-faithful) eval

# follow-up studies
../.venv/bin/python qat_rescue.py                                   # 1-bit QAT trainability (5 schedules)
../.venv/bin/python downstream_eval.py                              # task accuracy on reconstructed telemetry

# literature positioning
../.venv/bin/python baseline_splitcompute.py                        # vs. BottleFit/FrankenSplit-style baselines

# diagnostics & paper figures
../.venv/bin/python _floor_probe.py                                 # PCA floor vs linear vs MLP head per N
../.venv/bin/python plot_figures.py                                 # figures from the CSVs (run quant + quant --qat first)
../.venv/bin/python plot_reconstruction.py                          # qualitative 1-bit reconstruction plot
```

Follow-up script flags — `qat_rescue.py`: `--quick`, `--seeds S...`, `--epochs E`, `--N n`,
`--bits b` (default N=8, 1 bit, 80 epochs, seeds 0-2). `baseline_splitcompute.py`: `--quick`,
`--seeds S...`, `--epochs E`, `--betas b...` (KL weight sweep for the FrankenSplit-style
variational bottleneck; requires `quantize_eval.py quant --qat` and `quant --control` to have
run first, for the BottleFit-style and this-repo-matched curves it overlays).
`_floor_probe.py` and `plot_reconstruction.py` take no flags (knobs at the top of each file).

Multi-seed paper runs add `--seeds 0 1 2 3 4 --epochs 80`. Set `QIC_HEAD=mlp` to swap the linear
cloud decoder for a nonlinear MLP head (lowers reconstruction MSE; see `_floor_probe.py`).

Add `--quick` to any run for a fast smoke test. Tunable knobs are at the top of each script.

Default is `cnn`. The GRU hidden size is `RNN_HIDDEN` (32 ≈ 14.5 KB; set 64 for ≈ 53 KB) — both
under the ~66 KB edge budget. Note: the encoder choice does **not** fix peak smoothing (that's the
N-value bottleneck); it changes how temporal features are extracted.

## Result (real HAR, D=256, 1D-CNN encoder, 5 seeds, 80 epochs)

The authoritative numbers are printed by the scripts and plotted to `results_*.png`. Summary of
where things stand:

**1. Full-precision reconstruction is a tie.** Across N, hybrid ≈ matched ≈ pure; with proper
training the classical decoders are if anything *slightly better*. The quantum decoder does **not**
improve reconstruction MSE — the bottleneck is N (the linear-head AE already sits at the PCA floor;
a nonlinear `QIC_HEAD=mlp` head recovers ~15%, but for *all* decoders).

**2. The PTQ 1-bit "graceful degradation" gap is real but does NOT survive scrutiny.**
Reconstruction MSE vs bits-per-latent (`quant`, PTQ, 5 seeds):

| N | comp | 8 bit (h / m) | 2 bit (h / m) | 1 bit hybrid | 1 bit matched | 1-bit gap |
|--:|--:|--:|--:|--:|--:|--:|
| 4 | 64× | 0.0107 / 0.0108 | 0.0215 / 0.0193 | 0.0687 | 0.1022 | 1.5× |
| 6 | 42× | 0.0099 / 0.0095 | 0.0191 / 0.0225 | 0.0677 | 0.1228 | 1.8× |
| 8 | 32× | 0.0094 / 0.0089 | 0.0207 / 0.0242 | 0.0333 | 0.1379 | 4.1× |
| 10 | 25× | 0.0094 / 0.0085 | 0.0188 / 0.0288 | **0.0241** | **0.1699** | **7.0×** |

Three checks demolish the "quantum robustness" reading of that gap:

- **Trivial baseline.** Predicting the train mean (transmitting NOTHING) scores MSE **0.01562**.
  Every ≤2-bit PTQ point above — hybrid included — is *worse than silence*. The regime where the
  hybrid "wins" is strictly dominated by a zero-bit fallback.
- **Fixed-payload frontier.** The 1-bit collapse only exists at fixed N. At a fixed payload
  budget N×b, the engineer picks (N, b) freely, and the classical frontier dominates everywhere:
  e.g. at 4 payload bits, matched N=2@2bit scores 0.0195 vs the best hybrid 0.0335 (N=2@2bit).
- **QAT reverses the gap** (`--qat`, and the `qat_rescue.py` study). Trained AT 1 bit, the
  matched decoder reaches **0.0118** (25% below the mean floor) while the hybrid collapses
  EXACTLY onto the mean floor (0.0156). Five rescue schedules (gentle LR, long warmup,
  bit-annealing, frozen-encoder adaptation) do not fix it — at best −3% below the floor. The
  code-entropy diagnostics show *why*: even when the encoder provably transmits 3–4 bits of
  entropy, the VQC+linear head cannot map the binary codes to differentiated reconstructions.
  The collapse is a trainability/expressivity limit of the quantum decoder, not a schedule bug.

**3. What survives: fail-soft under UNANNOUNCED degradation.** If a full-precision-trained
system is forced to 1 bit at runtime (channel fault) with *no retraining and no cloud-side
detection*, the hybrid degrades to 0.034 vs 0.138 classical at N=8 — and the `--control`
bounded-gain decoder collapses even harder (0.31), so the effect is genuinely tied to the VQC
response, not to mere boundedness. Honest framing: an operational fault-tolerance property.
If the cloud can *detect* the fault, falling back to the mean (0.0156) still beats the hybrid.

**4. Why no advantage is possible here (structural, not bad luck).** The rate N×b is set by the
*classical* encoder+quantizer on the device — the decoder never touches the payload. And at
simulatable N the "quantum" decoder IS a classical program (the simulator), so a classical
decoder matching it always exists. Any claim must therefore come from inductive bias, and the
QAT results show the bias points the wrong way.

**5. Literature positioning: how does the classical compression compare to published
split-computing baselines?** `baseline_splitcompute.py` reimplements the core rate-distortion
mechanism of two classical split-computing papers on this repo's own encoder/data — BottleFit
(Matsubara et al., IEEE WoWMoM 2022: compression-aware end-to-end training of a lightweight
bottleneck, already instantiated here by the `matched` decoder trained with `train_qat`) and
FrankenSplit (Furutanpey et al., IEEE TMC 2024: a shallow variational bottleneck with a
learned-entropy rate term, new code — `VariationalEdgeEncoder` + `train_variational`) — and
plots them against this repo's `matched` PTQ curve (`results_baselines.csv`,
`figures/CLS_results_baselines.pdf`). `[PENDING]` full multi-seed numbers — not yet part of
the `run.sh` paper protocol; run `baseline_splitcompute.py` (after `quantize_eval.py quant
--control` and `quant --qat`) to regenerate.

**Remaining caveats:**

- **System-level, not decoder-level** — each encoder is trained jointly with its own decoder;
  a frozen-encoder decoder-swap would isolate the decoder cleanly. Untested.
- **`hardware` eval** — the analytic-vs-shots same-subset bug is FIXED in code (both now
  evaluated on `Xe`) and `results_hardware.csv` is from a post-fix run (2026-07-02, 8 seeds);
  the mode is now CSV-only (its figures were dropped from the paper set).

## Caveats / next steps

- Re-run the full sweep (`run_experiment.py`, 5+ seeds) — `results_sweep_table.csv` is currently
  a smoke; Table 1 / `CLS_results_hybrid.pdf` need the full run.
- Optional: full-grid QAT rate-distortion (`quant --qat` at all bits × N, 5 seeds) to upgrade
  `CLS_har_fig_ptq_vs_qat.pdf`; frozen-encoder decoder swap (clean decoder isolation).
- Run `baseline_splitcompute.py` at the paper's multi-seed protocol (`--seeds 0 1 2 3 4`) to
  get final numbers for `CLS_results_baselines.pdf` / `results_baselines.csv`.
- "PAoI reduction" = payload/compression ratio only (ignores propagation); not a true PAoI.
- Older directions (quantum-inspired transform coding, symmetric QAE) are archived in
  `/home/fabio/Quantum/_ourframework_old_workflows.tgz`. The quantum-data/QSensor-4Q outlook
  (QAE compressing quantum sensor states) was dropped from this paper's scope on 2026-07-06 —
  recoverable from git history (commit `0a74fc2` and earlier) if revisited.
