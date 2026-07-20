#!/bin/bash
# Full-dataset quantum validation, relaunch of the 2026-07-13 jobs killed at session close.
# 4 jobs run sequentially; each is capped at 5 threads (torch.set_num_threads(5) in the
# job script + BLAS env below) so total footprint stays at 5 cores — the rest of the box
# is reserved for another workload.
cd /home/fabio/Quantum/OurFramework/har || exit 1
export OMP_NUM_THREADS=5 MKL_NUM_THREADS=5 OPENBLAS_NUM_THREADS=5
LOG=full_quantum_0714.log

for args in "8 cnn" "8 aae" "10 cnn" "10 aae"; do
    echo "=== START job N/enc: $args  $(date '+%F %T') ===" | tee -a "$LOG"
    ../.venv/bin/python full_quantum_job.py $args 2>&1 | tee -a "$LOG"
    st=${PIPESTATUS[0]}
    echo "=== EXIT $st job: $args  $(date '+%F %T') ===" | tee -a "$LOG"
    if [ "$st" -ne 0 ]; then
        echo "ABORTING: job '$args' failed with status $st" | tee -a "$LOG"
        exit "$st"
    fi
done
echo "ALL_DONE $(date '+%F %T')" | tee -a "$LOG"
