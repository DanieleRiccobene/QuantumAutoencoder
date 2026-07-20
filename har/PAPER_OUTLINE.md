# Paper skeleton (AIoT 2026 workshop) — working draft

Status 2026-07-16. **The paper was re-scoped on 2026-07-16**: from "negative result on the
quantum decoder" to a **classical split-computing benchmark study** (the quantum decoder is
demoted to a case-study subsection). The previous quantum-focused outline is recoverable
from git (this file's history, commit 644f3f2 and earlier). Rationale: the target venue's
CFP and TPC are distributed-ML/IoT (no quantum), and the classical grid contains the
stronger, venue-fit contribution.

**Venue**: AIoT 2026 (3rd Int. Workshop on the Integration of Distributed Machine Learning
and the Internet of Things), co-located with ACM MobiHoc 2026, Tokyo. **Submission deadline
2026-08-31** (notification 09-21, camera-ready 09-30). 6 pages ACM double column,
single-blind, HotCRP (https://aiot26.hotcrp.com/). CFP topics hit: TinyML / split learning /
model compression & quantization / communication-efficient AI / deployments & benchmarking /
healthcare / fault tolerance.

Numbers below: 5 seeds, FULL HAR train pool (7352), 120 epochs, QAT = STE + 50% warmup +
gentle LR restart (`restart_scale=0.1`) — the unified protocol of `cls_grid.py`
(results_cls_grid.csv, 2026-07-16). `[PENDING]` marks runs still in flight.

## Title (options)

1. *How Low Can You Go? An Honest Rate-Distortion-Cost Map of Extreme IoT Telemetry
   Compression by Asymmetric Split Computing*  ← current favourite
2. *One Byte per Window: Benchmarking Asymmetric Split Computing for LPWAN-Scale Telemetry
   Compression*
3. *The Checklist Matters: Protocol Artifacts Invert System Rankings in Split-Computing
   Compression* (checklist-first framing)

## Abstract (draft, ~175 words)

Split computing compresses IoT telemetry with a tiny on-device encoder and an expressive
cloud decoder, but published systems are evaluated under incompatible protocols. On real
inertial (UCI HAR) and ECG (MIT-BIH) windows at LPWAN-scale payloads (1–10 bytes/window), we
place the mechanisms of four published systems (BottleFit, FrankenSplit, AAE/CAAE, an
EEG-DCT codec) plus matched controls on ONE rate-distortion-cost plane: same data, training,
quantization protocol. An evaluation checklist (zero-rate floor, PCA floor, fixed-payload
frontier, PTQ-vs-QAT, task utility, resource accounting) exposes cases where protocol
artifacts INVERT system rankings: a "4–8× worse" deep-FC decoder whose deficit was entirely
a LR-restart transient, and a quantum decoder case study whose low-bit robustness was a PTQ
artifact. What survives, and its boundary: on inertial data a single-FC encoder (11 KB,
measured on Jetson Nano / Raspberry Pi) with a deep cloud decoder beats the PCA floor at
32–40× compression and wins the payload frontier at every budget — but on the
near-linearly-compressible ECG the same advantage vanishes, so the gain is a property of the
signal, not the architecture. Throughout, MSE-admissible points can be task-useless, a
single seed crowns an unstable winner, and unannounced bit starvation defeats every system.

## Contributions (Introduction, last paragraph)

1. A **unified benchmark** of split-computing compression mechanisms on 1D telemetry at
   extreme rates (8–80 bits/window), released as protocol + CSVs (`cls_grid.py`).
2. An **evaluation checklist** with two demonstrated ranking inversions caused by protocol
   artifacts (QAT LR-restart transient; PTQ-only evaluation) — single-seed evaluation would
   also have crowned the wrong winner (cnn_conv, unstable: 0.0082±0.0037).
3. An **operational selection map**: best (system, N, b) per payload budget — the cheap
   single-FC encoder wins at every budget under fair QAT.
4. **Deployment grounding**: encoder footprint honest to the byte (ONNX sidecar pitfall) and
   latency/energy measured on Jetson Nano / Raspberry Pi `[PENDING device access]`.
5. Honest caveats with data: task utility ≠ MSE (downstream check), and fail-soft: detect &
   fallback dominates every classical system under unannounced degradation.

## Section plan

1. **Introduction** — LPWAN budgets (bytes, not kilobytes); the split-computing promise; the
   evaluation gap; contributions.
2. **Systems** — grid {FC, CNN encoder} × {shallow, deep-FC, conv decoder} + variational
   (FrankenSplit-style) + DCT-sparsity (EEG-DCT-style) + BottleFit-style (= QAT training);
   encoder cost accounting (params/FLOPs/KB: FC N=8 = 11.3 KB, CNN = 30.5 KB self-contained
   ONNX — note the exporter-sidecar undercount pitfall).
3. **Evaluation protocol (the checklist)** — table: check → what it catches → outcome here.
   Floors: mean 0.01562; PCA per N: 0.0115/0.0095/0.0088/0.0084/0.0079 (N=2..10).
4. **Results on HAR** —
   4.1 Full precision: linear systems sit ON the PCA floor (0.00834 vs 0.00835); deep cloud
       decoders break it by ~18% (fc_deepfc 0.00678±0.00005 at N=8); encoder choice is
       nearly irrelevant given a deep decoder — and the FC encoder is the STABLE one
       (cnn_conv: 0.0082±0.0037 across seeds).
   4.2 The two artifacts: (a) QAT full-LR-restart explodes deep decoders at the quantizer
       switch (0.0072 → 111.8 at epoch 61; final 0.029 vs 0.0070 with gentle restart) —
       Fig: convergence curves; (b) case study: the VQC decoder's 1-bit PTQ "robustness"
       reversed under fair QAT (from the previous study; one paragraph + pointer).
   4.3 Rate-distortion under QAT (Fig 1, `CLS_grid_rd_qat.pdf`) and the frontier (Fig,
       `CLS_grid_frontier_qat.pdf`): winner per budget is ALWAYS an FC-encoder system;
       2.5 bytes (N=10@2b) already beats the N=10 PCA floor (0.00761 < 0.00788); 1 byte
       (N=8@1b) = 0.0106–0.0111, well above the zero-rate floor.
   4.4 Downstream utility (5 seeds, done 2026-07-16): the task metric SEPARATES systems the
       MSE conflates — at N=8/8b fc_conv 0.539 > fc_deepfc 0.473 > fc_matched 0.360, though
       fc_conv and fc_deepfc tie on MSE (0.0069 vs 0.0068). So the conv decoder earns its
       keep on the task even where MSE says "tie". All systems fall to the mean-rec baseline
       (0.196) at ≤2 bits, and cnn_conv collapses to 0.196 on some seeds (instability again).
       Reference: original 0.608 (weak 2-channel classifier, declared). MSE-admissible ≠
       task-useful. (`results_downstream.csv`.)
   4.5 Fail-soft (Table, `results_failsoft.tex`): unannounced 1-bit forcing is catastrophic
       for every classical system (0.11–0.56); QAT-retrained recovers (~0.010); detect +
       mean-fallback (0.0156) dominates the unannounced column. Case-study note: the VQC's
       0.033 (old protocol) is the only decoder that degrades gracefully — an operational
       fault-tolerance remark, not a compression claim.
5. **Real-hardware deployment** — `edge_benchmark.py` on Jetson Nano + Raspberry Pi:
   batch-1 latency p50/p95, footprint, RSS, energy via tegrastats `[PENDING lab access,
   expected within days]`.
6. **Second modality (MIT-BIH ECG) — the boundary of the headline** (5 seeds, done
   2026-07-16, inter-patient DS1/DS2). On ECG the deep-decoder advantage DOES NOT replicate:
   linear systems sit at the PCA floor (fc_matched N=8 = 0.00155 vs floor 0.00152) AND deep
   decoders tie it (0.00154–0.00160), because a beat-centred ECG window is quasi-periodic /
   near-linearly compressible. This bounds the HAR claim honestly: expressive cloud decoding
   pays off only when the signal is NOT already near a low-dim linear subspace. The
   fixed-payload frontier still holds (best at each budget), and cnn_conv is unstable again
   (N=8 = 0.0042±0.0048, std > mean). Reframe the headline from "deep decoders win" to "WHEN
   they win, and why". (`results_cls_grid_mitbih.csv`, `CLS_grid_rd_qat_mitbih.pdf`.)
7. **Related work** — split computing (BottleFit, FrankenSplit), asymmetric AEs for IoT
   (Gilbert et al.), physiological compression (physio-VAE, EEG-DCT), evaluation discipline
   (Bowles et al. for QML benchmarking; our checklist is the compression counterpart).
   NOVELTY CHECK (web, 2026-07-17) — nearest neighbours found, all to be cited:
   - **SC2 Benchmark** (Matsubara et al., TMLR 2023, arXiv:2203.08875): the split-computing
     benchmark precedent — but VISION-only, task-oriented (accuracy), no telemetry, no
     PTQ-vs-QAT protocol study, no floors. We are its 1D-telemetry/reconstruction
     counterpart at LPWAN rates. Do NOT claim "first split-computing benchmark" —
     claim "first unified benchmark of split-computing compression for 1D telemetry".
   - **EdgeCodec** (arXiv:2507.06040, 2025): heavily asymmetric AE + RVQ on wind-turbine
     barometers, runs on GAP9 MCU — a SINGLE-system paper (no comparative protocol, no
     floors); strengthens the "systems exist, unified evaluation doesn't" motivation.
     Related single-system zoo: LoRa-JSCC, LoRa-DL, LiDAR-over-LoRa AE, gearbox
     asymmetric AE, EEG sparse asymmetric AE (arXiv:2309.12201), network-disjointed AAE
     for healthcare (IEEE 2025 — AAE-family follow-up).
   - **QAT scheduling literature** (Transition-Rate Scheduling, arXiv:2404.19248;
     Compute-Optimal QAT, arXiv:2509.22935): QAT's sensitivity to the LR schedule at the
     FP→quantized transition IS known (for WEIGHT quantization, classification/LLMs).
     CALIBRATE artifact-(a) claim: our novelty is (i) the LATENT-quantization setting and
     (ii) the demonstrated BENCHMARK-level ranking inversion the checklist catches — not
     the raw phenomenon. Cite these as the mechanism's prior evidence.
   - Lossless time-series compression surveys/benchmarks (arXiv:2510.07015, 2509.21002,
     IoTDataBench) are a different problem (lossless, no split/learned decoder); neural
     speech RD benchmarking (arXiv:2606.11631) is the audio counterpart. Position, don't
     compete.
8. **Threats to validity** — two datasets; small models; rate = uniform quantization (no
   entropy coding — the variational baseline provides the learned-rate comparison); QAT
   schedule choices mitigated by the 5-schedule rescue study + the restart ablation;
   reimplementations are mechanism-faithful, not code ports (declared).
9. **Reproducibility** — every number from `cls_grid.py` (+ resume) / `plot_cls_grid.py` /
   `edge_benchmark.py`; floors drawn in every figure; CSVs in-repo.

## Figures / tables (current state)

| Artifact | Content | State |
|---|---|---|
| `CLS_boundary_har_vs_mitbih.pdf` | **Fig 1 (thesis figure)**: HAR vs ECG at N=8, same systems/protocol — the gain exists on inertial data, vanishes on quasi-linear ECG; cnn_conv's error bars show the instability | done |
| `CLS_grid_rd_qat.pdf` | rate-distortion per N, QAT, floors | done (5 seeds) |
| `CLS_grid_rd_ptq.pdf` | PTQ companion (artifact contrast) | done |
| `CLS_grid_frontier_qat.pdf` + `results_frontier_qat.csv` | payload frontier + winner table | done |
| `CLS_qat_restart_transient.pdf` | artifact (a): epoch-61 explosion, 2 arms (`qat_restart_ablation.py`) | done |
| `results_failsoft.tex` | fail-soft table N=8 | done |
| downstream table | task accuracy per (system, N, b) | `[PENDING run]` |
| `CLS_grid_encoder_cost.pdf` | MSE vs encoder FLOPs (grid data, 5 seeds) | done |
| edge HW table | Jetson/RPi latency/footprint/energy | `[PENDING devices]` |
| MIT-BIH figs | reduced-grid replicas | `[PENDING — running]` |

## Checklist table (column "outcome here")

| Check | What it catches | Outcome here |
|---|---|---|
| Zero-rate floor (predict-the-mean, 0.0156) | operating points worse than silence | kills all PTQ ≤2-bit points; all QAT points survive (§4.3) |
| PCA floor per N | "nonlinear decoder" claims that are just the linear wall | linear systems sit ON it; deep decoders −18% (§4.1) |
| PTQ AND QAT | training-protocol artifacts | ranking inversions ×2 (§4.2) |
| Multi-seed | single-seed lottery | cnn_conv 0.0082±0.0037: seed-0 winner, worst stability (§4.1) |
| Fixed-payload frontier | fixed-N cherry-picking | FC-encoder systems win every budget (§4.3) |
| Downstream task metric | MSE tunnel vision | `[PENDING]` (§4.4) |
| Resource accounting | KB/params undercounts | ONNX sidecar pitfall: real footprint 2.7× the naive claim (§2, §5) |

## References (verified in-repo 2026-07-16 unless marked)

- **[BOTTLEFIT]** Matsubara et al., *BottleFit...*, IEEE WoWMoM 2022 (arXiv:2201.02693).
- **[FRANKENSPLIT]** Furutanpey, Raith, Dustdar, *FrankenSplit...*, IEEE TMC 23(12), 2024
  (arXiv:2302.10681).
- **[AAE]** M.S. Gilbert, M.L.R. de Campos, M.E.M. Campista, *Asymmetric Autoencoders: An NN
  alternative for resource-constrained devices in IoT networks*, Ad Hoc Networks 156 (2024)
  103412. → the closest prior; our grid refines it: under fair QAT their deep-FC ties their
  CAAE, and the single-FC encoder wins the frontier.
- **[PHYSIO]** Vora, Hajighasemi, Reynolds et al., arXiv:2312.12587 (2024). → same HW target
  (Jetson Nano / RPi); their λ=0.1 collapses at our scale (reported honestly).
- **[EEGDCT]** Zhu, Pan, Cetin, *Edge-Fog Computing-Enabled EEG Data Compression via
  Asymmetrical Variational DCT Network*, IEEE IoT Journal 2025 (arXiv:2503.09961).
- **[BENCH]** Bowles, Ahmed, Schuld, arXiv:2403.07059 (2024). → checklist lineage.
- **[STE]** Bengio, Léonard, Courville, arXiv:1308.3432 (2013).
- **[HAR]** Anguita et al., ESANN 2013.
- **[MITBIH]** Moody & Mark, *The impact of the MIT-BIH Arrhythmia Database*, IEEE EMB 20(3),
  2001 `[TODO verify exact citation]`; DS1/DS2 split: de Chazal et al. 2004 `[TODO verify]`.
- **[TARGET-1]** Quantum Mach. Intell. (2023), s42484-023-00112-5 → cited only in the
  quantum case-study paragraph. `[TODO]` Jacob et al. CVPR 2018 (QAT systems reference).

## Out of scope (parked, not deleted)

- The **quantum-negative paper** (previous outline, git 644f3f2) and the **QSensor-4Q
  quantum-data study** (git 950716d: 1 transmitted qubit beats 4 classical bits,
  information-theoretic separation; benchmark states versioned in datasets/qsensor4q/) —
  both aimed at a quantum venue (QCE / Quantum Machine Intelligence class), no deadline.
- TFIM correlation-map line (`../tfim/`): parked; see `../tfim/HANDOFF.md`.
