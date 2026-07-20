#!/usr/bin/env bash
# =====================================================================
# Reproduce-the-paper entry point — PAPER A (re-scoped 2026-07-16:
# classical split-computing benchmark; the quantum decoder is a case study).
# Every CSV and figure behind the paper comes out of this file.
#     bash run.sh          (long runs: inside the 'simulations' tmux session)
#
# Approx times at THREADS=5:
#   SMOKE        ~3 min    end-to-end pipeline check. Writes *_quick.csv files, so —
#                          unlike the old smoke — it CANNOT overwrite paper CSVs.
#   GRID         ~2.5 h    cls_grid.py on HAR, 5 seeds. RESUMABLE: only missing
#                          (system, N, bits, protocol, seed) rows are recomputed.
#   DOWNSTREAM   ~40 min   task accuracy on reconstructions, 6 systems, 5 seeds.
#   MITBIH       ~1.5 h    reduced grid on MIT-BIH ECG (first run downloads the
#                          PhysioNet records via wfdb and builds the cache).
#   RESTARTFIG   ~1 min    QAT LR-restart transient ablation (reuses its JSON if present).
#   EDGE_EXPORT  seconds   self-contained encoder ONNX files for the device benchmark.
#   FIGURES      ~1 min    every paper figure/table from the CSVs — runs LAST.
#
# NOT driven from here:
#   * edge_benchmark.py bench — runs ON the Jetson Nano / Raspberry Pi (see its docstring;
#     scp the ONNX files + the script, `python3 edge_benchmark.py bench --threads 1`).
#   * the LEGACY quantum-study blocks (run_experiment sweep, quantize_eval quant/noise/
#     hardware, qat_rescue, baseline_splitcompute): see this file's git history (commit
#     644f3f2) and the README. Their CSVs use the OLD protocol (1200-sample bootstrap,
#     full-restart QAT) and must NOT be mixed with results_cls_grid*.csv.
# =====================================================================
set -e
cd "$(dirname "$0")"

PY=../.venv/bin/python      # venv interpreter (torch, pennylane, onnx, onnxruntime, ...)
THREADS=5                   # box shared with other simulations; raise when free
export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS OPENBLAS_NUM_THREADS=$THREADS

SEEDS="0 1 2 3 4"           # paper protocol: 5 seeds everywhere

SMOKE=0                     # 1 = quick pipeline check first (harmless: *_quick.csv only)
RUN_GRID=1                  # cls_grid.py HAR            : results_cls_grid{,_raw}.csv
RUN_DOWNSTREAM=1            # downstream_eval.py         : results_downstream.csv
RUN_MITBIH=1                # cls_grid.py --dataset mitbih (N 4,8): *_mitbih.csv
RUN_RESTARTFIG=1            # qat_restart_ablation.py    : the artifact-(a) figure
RUN_EDGE_EXPORT=1           # edge_benchmark.py export   : edge_encoder_{cnn,fc}_N*.onnx
RUN_FIGURES=1               # plot_cls_grid.py (HAR + MIT-BIH se presente) — LAST

run () { echo; echo ">>> $*"; "$@"; }

if [ "$SMOKE" = 1 ]; then
  run $PY cls_grid.py --quick
  run $PY downstream_eval.py --quick
fi

[ "$RUN_GRID" = 1 ]        && run $PY cls_grid.py --seeds $SEEDS
[ "$RUN_DOWNSTREAM" = 1 ]  && run $PY downstream_eval.py --seeds $SEEDS
[ "$RUN_MITBIH" = 1 ]      && run $PY cls_grid.py --dataset mitbih --N 4 8 --qat-N 8 --seeds $SEEDS
[ "$RUN_RESTARTFIG" = 1 ]  && run $PY qat_restart_ablation.py
[ "$RUN_EDGE_EXPORT" = 1 ] && run $PY edge_benchmark.py export
if [ "$RUN_FIGURES" = 1 ]; then
  run $PY plot_cls_grid.py
  [ -f results_cls_grid_mitbih.csv ] && run $PY plot_cls_grid.py --dataset mitbih
fi

echo
echo "ALL DONE. CSVs in ./, figures in ../figures/."
echo "Device benchmark (manual): scp edge_encoder_*_N*.onnx edge_benchmark.py <device>:~/bench/"
echo "  then on the device:  python3 edge_benchmark.py bench --runs 2000 --threads 1"
