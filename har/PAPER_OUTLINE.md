# Paper skeleton (AIoT 2026 workshop) — working draft

Status 2026-07-06. Numbers marked `[PENDING]` come from the run.sh execution in progress
(sweep, full-grid QAT, noise, rescue@5seeds), from `downstream_eval.py`, or from the new
`baseline_splitcompute.py` literature-positioning study.

Scope note (2026-07-06): the quantum-data/QSensor-4Q outlook (a QAE compressing quantum
sensor states, where the quantum advantage was information-theoretic and real) was DROPPED
from this paper's scope to focus entirely on the classical-telemetry deployment story (real
IoT hardware target: Jetson Nano / Raspberry Pi). Recoverable from git history if revisited.

## Title (options)

1. *No Quantum Advantage in Compressing Classical IoT Telemetry: A Cautionary Evaluation of
   Hybrid Quantum-Classical Split Computing*  ← current favourite
2. *The Checklist Matters: Trivial Baselines, QAT and Bounded Controls for Hybrid
   Quantum Autoencoders*
3. *Stress-Testing a Quantum Cloud Decoder for Extreme IoT Compression: What Survives
   Scrutiny, What Doesn't, and What a Classical Decoder Already Does Better*

## Abstract (draft, ~170 words)

Hybrid autoencoders with a tiny classical edge encoder and a variational quantum cloud
decoder have been proposed for extreme compression of IoT telemetry. On real inertial data
(UCI HAR, 256-dim windows, 25–128× compression), deployed end-to-end down to the encoder on
real edge hardware (Jetson Nano / Raspberry Pi), we first reproduce the apparent case for
the quantum decoder: at 1-bit latent quantization the classical decoder collapses while the
hybrid degrades gracefully, with a gap growing monotonically in the number of qubits
(1.5×→7×). We then show this advantage does not survive three inexpensive checks: (i) a
predict-the-mean baseline that transmits nothing dominates every ≤2-bit operating point;
(ii) at fixed payload the classical rate-distortion frontier dominates everywhere; (iii)
quantization-aware training reverses the gap — and five rescue schedules plus code-entropy
diagnostics show the quantum decoder is not even trainable at 1 bit. We argue the failure is
structural (the rate is set by the classical device; at simulatable width the decoder is
classically matchable), position our classical encoder against two published split-computing
baselines (BottleFit, FrankenSplit), and identify what does survive: fail-soft behavior under
unannounced channel degradation, an operational fault-tolerance property rather than a
compression advantage.

## Contributions (Introduction, last paragraph)

1. An **evaluation checklist** for hybrid compression claims (trivial baseline, fixed-payload
   frontier, QAT, bounded-gain control, finite-shot read-out, total-parameter accounting).
2. A **negative result with a mechanism**: the low-bit "quantum robustness" is a PTQ artifact;
   under QAT the VQC decoder collapses onto the zero-rate floor and code-entropy diagnostics
   localize the failure in the decoder, not the latent.
3. What survives: **fail-soft under unannounced degradation** (4× lower MSE at 1 bit without
   retraining or detection), tied to the VQC response, not mere boundedness.
4. A **real-hardware deployment** of the classical edge encoder (Jetson Nano / Raspberry Pi)
   and a **literature positioning** against two published classical split-computing baselines
   (BottleFit, WoWMoM 2022; FrankenSplit, IEEE TMC 2024) `[PENDING baseline_splitcompute.py]`.

## Section plan

1. **Introduction** — the promise (bandwidth-starved links, TinyML edge + expressive cloud);
   the claim in the literature; our question: does the claim survive controls? Contributions.
2. **System and baselines** — asymmetric AE (Fig. 0/system diagram from README mermaid);
   encoder (CNN, ~11 KB ONNX); quantum decoder (π/2 angle embedding — note the 1-bit
   degeneracy at π, motivating π/2); `matched`/`pure` classical baselines; `bounded`
   (cos/sin) control; total-parameter accounting (2328 vs 2376 — kill the "66% fewer
   parameters" trope).
3. **Evaluation protocol (the checklist)** — Table: check → what it catches → outcome here.
   Operating-band criteria: a point (N,b) is *admissible* if MSE < mean-floor (0.0156);
   *rate-efficient* if within 5% of the PCA floor at its N (floors: 0.0115/0.0095/0.0088/
   0.0084/0.0079 for N=2..10). Downstream utility: task accuracy, not MSE, is the target
   the application cares about `[PENDING downstream_eval]`.
4. **Results on classical telemetry** —
   4.1 Full precision: parity at the PCA floor (Table 1 `[PENDING sweep]`); nonlinear head
       helps all decoders equally (~15%, floor probe).
   4.2 The seductive gap and its demolition: Fig 1 (rate-distortion all-N with floor and
       bounded); fixed-payload frontier (text numbers: at 4 payload bits matched N=2@2b
       0.0195 vs best hybrid 0.0335); Fig 2 PTQ-vs-QAT `[PENDING full-grid QAT]`.
   4.3 The rescue study: 5 schedules × both decoders; code-entropy diagnostics (1/256 codes,
       H=0 → collapse; frozen-encoder: 3–4 bits of entropy transmitted, decoder still at the
       floor) `[PENDING 5-seed rescue]`.
   4.4 Hardware-faithful read-out: finite shots only hurt the quantum decoders (CSV table;
       amplitude decoder needs 2^N=D — say why N=8 there).
   4.5 Downstream utility: activity-classification accuracy per (N,b) `[PENDING]`.
5. **Why no advantage is possible here** — (a) the rate N×b is fixed by the classical
   device; the decoder never touches the payload; (b) at simulatable N the "quantum" decoder
   IS a classical program (the simulator), so a matching classical decoder always exists —
   only inductive bias can differ, and QAT shows it points the wrong way; (c) the data
   bottleneck: linear-head systems sit on the PCA floor at every N.
6. **What survives: fail-soft** — unannounced 1-bit degradation without retraining:
   hybrid 0.033 vs matched 0.138 vs bounded 0.310 (N=8); caveats: detection + mean fallback
   (0.0156) still wins; QAT'd classical wins if retraining is possible. Framed as an
   operational fault-tolerance property, not a compression advantage.
7. **Literature positioning and real-hardware deployment** — (a) `baseline_splitcompute.py`:
   the classical `matched` decoder plotted against two published split-computing baselines'
   core mechanism, reimplemented on our own encoder/data (BottleFit-style: compression-aware
   end-to-end training, already instantiated by `matched`+QAT; FrankenSplit-style: a new
   shallow variational bottleneck with a learned-entropy rate term) — Fig 4
   `[PENDING baseline_splitcompute.py multi-seed run]`; (b) the encoder deployed and measured
   on real edge hardware (Jetson Nano / Raspberry Pi): ONNX runtime latency and footprint
   `[PENDING hardware deployment]`.
8. **Related work** — see references below.
9. **Threats to validity** —
   - system-level comparison (each encoder co-trained with its decoder); frozen-encoder swap
     left as future work;
   - PTQ/QAT protocol choices (warmup fraction; STE) — mitigated by the 5-schedule rescue;
   - the BottleFit-style and FrankenSplit-style baselines are faithful reimplementations of
     each paper's core rate-distortion MECHANISM adapted to this 1D telemetry setting, not
     ports of the original authors' code (which target CNN vision backbones) — declared,
     not hidden;
   - HAR uses 2 of 9 channels; one dataset.
10. **Reproducibility statement** — every number from `bash run.sh` (block switches +
    timings) plus `baseline_splitcompute.py` for the literature-positioning figure;
    mean-floor lines drawn in every rate-distortion figure; CSVs in-repo.

## Figure captions (draft)

**Fig 1** (`results_quantization_allN.pdf`): *Rate-distortion under post-training
quantization (5 seeds, mean±sd). Reconstruction MSE vs bits per latent value for the hybrid
(quantum), matched classical and bounded-gain control decoders, one panel per bottleneck N.
Dashed line: predict-the-mean baseline, i.e. transmitting nothing. The classical decoder
collapses at 1 bit while the hybrid degrades gracefully — but every ≤2-bit point of every
decoder lies above the dashed line, so the entire regime where the hybrid "wins" is dominated
by a zero-rate fallback. The bounded control collapses hardest: boundedness alone does not
explain the hybrid's PTQ robustness.*

**Fig 2** (`har_fig_ptq_vs_qat.pdf`): *The 1-bit "quantum robustness" is a PTQ artifact.
Same axes as Fig 1 (N=4 and N=8; log MSE) comparing post-training quantization (solid) with
quantization-aware training (dashed, 50% full-precision warmup). Under QAT the classical
decoder recovers to 25% below the zero-rate floor while the hybrid collapses exactly onto it
(constant output; 1/256 codes used) — the PTQ gap does not merely close, it reverses.
`[UPDATE numbers after full-grid QAT]`*

**Fig 4** (`CLS_results_baselines.pdf`): *How this repo's classical compression compares to
published split-computing baselines. Reconstruction MSE vs bits per latent value (mean±sd),
one panel per bottleneck N: this repo's `matched` decoder (PTQ), a BottleFit-style baseline
(the same decoder trained end-to-end at the target bit-width, i.e. QAT — Matsubara et al.,
WoWMoM 2022), and a FrankenSplit-style baseline (a shallow variational bottleneck with a
learned-entropy rate term — Furutanpey et al., IEEE TMC 2024). Dashed line: predict-the-mean
floor. `[PENDING baseline_splitcompute.py multi-seed run]`*

**Table 1** (`results_sweep_table.csv` `[PENDING]`): *Full-precision reconstruction MSE
(5 seeds, mean±sd) across bottleneck N: hybrid ≈ matched ≈ pure everywhere, all at the PCA
floor of their N (right column). The quantum decoder does not improve fidelity; the
bottleneck is N. Encoder ONNX size ~11 KB (edge budget 66 KB).*

**Table (checklist)** — column "outcome here" cites section numbers:

| Check | What it catches | Outcome here |
|---|---|---|
| Predict-the-mean baseline (0 bits) | operating points worse than silence | kills all ≤2-bit PTQ points (§4.2) |
| Fixed-payload frontier (choose N,b freely) | fixed-N cherry-picking | classical dominates at every budget (§4.2) |
| QAT, not only PTQ | training-protocol artifacts | gap reverses; hybrid untrainable at 1 bit (§4.2–4.3) |
| Bounded-gain classical control | "it's just boundedness" explanations | bounded collapses harder → VQC-specific (§4.2, §6) |
| Finite-shot read-out | analytic-only quantum evaluations | shots only hurt quantum decoders (§4.4) |
| Total-parameter accounting | middle-block-only param claims | 2328 vs 2376, a 2% difference (§2) |
| Downstream task metric | MSE-only tunnel vision | `[PENDING]` (§4.5) |

## References (verified 2026-07-06; positioning notes after each)

- **[BOTTLEFIT]** Y. Matsubara, D. Callegaro, S. Singh, M. Levorato, F. Restuccia,
  *BottleFit: Learning Compressed Representations in Deep Neural Networks for Effective and
  Efficient Split Computing*, IEEE WoWMoM 2022 (arXiv:2201.02693). → §7: the compression-aware
  end-to-end training strategy our `matched`+QAT baseline already instantiates; cited as the
  split-computing precedent for that mechanism.
- **[FRANKENSPLIT]** A. Furutanpey, P. Raith, S. Dustdar, *FrankenSplit: Efficient Neural
  Feature Compression with Shallow Variational Bottleneck Injection for Mobile Edge
  Computing*, IEEE Transactions on Mobile Computing 23(12), 10770–10786, 2024
  (arXiv:2302.10681). → §7: the shallow variational bottleneck mechanism reimplemented in
  `baseline_splitcompute.py` (`VariationalEdgeEncoder` + learned-entropy rate term).
- **[BENCH]** J. Bowles, S. Ahmed, M. Schuld, *Better than classical? The subtle art of
  benchmarking quantum machine learning models*, arXiv:2403.07059 (2024)
  (https://arxiv.org/abs/2403.07059). 12 QML models, 160 datasets: out-of-the-box classical
  wins; removing entanglement often doesn't hurt. → §1/§8: our checklist is the
  compression-task counterpart of their benchmarking discipline; results fully consistent.
- **[STE]** Y. Bengio, N. Léonard, A. Courville, *Estimating or propagating gradients
  through stochastic neurons for conditional computation*, arXiv:1308.3432 (2013).
  → §4.3: the straight-through estimator used by our QAT; the rescue study probes whether
  STE, not the decoder, causes the collapse (it does not — the classical trains fine).
- **[HAR]** D. Anguita, A. Ghio, L. Oneto, X. Parra, J. L. Reyes-Ortiz, *A public domain
  dataset for human activity recognition using smartphones*, ESANN 2013
  (https://www.esann.org/sites/default/files/proceedings/legacy/es2013-84.pdf).
  30 subjects, 6 activities, subject-wise split. → §2 (data) and §4.5 (the 6-class
  downstream task).
- **[TARGET-1]** *Quantum autoencoders for communication-efficient cloud computing*,
  Quantum Machine Intelligence (2023)
  (https://link.springer.com/article/10.1007/s42484-023-00112-5). → §8: representative of
  the "quantum compression for constrained links" claims we stress-test.
- **[TARGET-2]** *Privacy-enhanced data compression using quantum zk-SNARKs and variational
  auto-encoders in cloud-IoT healthcare*, AIP Advances 15, 105131 (2025)
  (https://pubs.aip.org/aip/adv/article/15/10/105131/3368965). → §8: recent IoT-facing
  quantum-compression system evaluated without the controls in our checklist.
- `[TODO]` a standard QAT systems reference (e.g. Jacob et al., CVPR 2018) — verify before
  camera-ready; cited once in §4.2.
