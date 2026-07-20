"""Edge deployment benchmark for the paper's encoders (real-hardware numbers).

Two modes in one file, so the file itself is the thing you scp to the device:

  export  (dev box, needs torch)     Instantiate the edge encoders -- the repo's CNN and the
                                     single-FC AAE encoder -- across N and export them to
                                     ONNX (edge_encoder_{cnn,fc}_N<N>.onnx). Latency and
                                     footprint do NOT depend on trained weights, so fresh
                                     inits are fine for benchmarking; the deployed artifact
                                     for the paper text is whichever trained encoder the
                                     grid selects.
  bench   (device, numpy+onnxruntime ONLY -- no torch, no repo imports)
                                     For every ONNX given: batch-1 latency after warmup
                                     (mean/p50/p95/p99), model file size, peak process RSS.
                                     Appends one row per model to results_edge_hw.csv.

Typical flow:
  # dev box, from har/:
  ../.venv/bin/python edge_benchmark.py export --N 2 4 6 8 10
  scp edge_encoder_{cnn,fc}_N*.onnx edge_benchmark.py <user>@<device>:~/bench/
  # device (pip install numpy onnxruntime):
  python3 edge_benchmark.py bench --runs 2000 --threads 1
  # -> results_edge_hw.csv (one row per model), scp it back next to the other results_*.csv

Energy is deliberately NOT automated: on Jetson run `tegrastats --interval 500` alongside
`bench` (rows carry start timestamp + duration so the power trace aligns); on Raspberry Pi
use a USB power meter over the same window.
"""

import argparse
import csv
import glob
import os
import re
import socket
import sys
import time

D = 256  # telemetry dimension (2 channels x 128); matches run_experiment.D


# -------------------- export (dev box) --------------------
def _consolidate(path):
    """Fold the exporter's external-data sidecar (<path>.data) back into ONE self-contained
    .onnx -- newer torch exporters externalize the weights, and a sidecar-less file is both
    the honest footprint number and the only thing you have to scp. Returns the size in KB."""
    import onnx
    side = path + ".data"
    if os.path.exists(side):
        m = onnx.load(path)          # pulls the external data in
        onnx.save(m, path)           # re-save with initializers inline
        os.remove(side)
    return os.path.getsize(path) / 1024


def do_export(args):
    import torch
    import run_experiment as R
    import baseline_splitcompute as B

    for N in args.N:
        for kind, enc in (("cnn", R.CNNEncoder(N)), ("fc", B.AAEEncoder(N))):
            enc.eval()
            path = f"edge_encoder_{kind}_N{N}.onnx"
            torch.onnx.export(enc, torch.randn(1, D), path,
                              input_names=["raw_sensor"], output_names=["latent_z"])
            print(f"exported {path}  ({_consolidate(path):.1f} KB, self-contained)")


# -------------------- bench (device) --------------------
def _cpu_model():
    try:
        lines = open("/proc/cpuinfo").read().splitlines()
        for key in ("model name", "Model"):      # x86 first; bare 'Model' is the RPi field
            for line in lines:                   # (x86 also has 'model : <num>' -- skip it)
                if line.startswith(key):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    import platform
    return platform.processor() or platform.machine()


def do_bench(args):
    import numpy as np
    import onnxruntime as ort

    models = sorted(args.models or glob.glob("edge_encoder_*_N*.onnx"))
    if not models:
        sys.exit("no edge_encoder_*_N*.onnx found -- run `export` first / scp the files here")
    out = args.out
    new = not os.path.exists(out)
    f = open(out, "a", newline="")
    w = csv.writer(f)
    if new:
        w.writerow(["host", "cpu", "threads", "model", "kind", "N", "file_kb", "runs",
                    "lat_mean_ms", "lat_p50_ms", "lat_p95_ms", "lat_p99_ms", "rss_mb",
                    "start_unix", "duration_s"])
    host, cpu = socket.gethostname(), _cpu_model()
    print(f"[bench] host={host} cpu={cpu} threads={args.threads} "
          f"runs={args.runs} (+{args.warmup} warmup)\n")

    for path in models:
        m = re.match(r"edge_encoder_(\w+?)_N(\d+)", os.path.basename(path))
        kind, N = (m.group(1), int(m.group(2))) if m else ("?", -1)
        so = ort.SessionOptions()
        so.intra_op_num_threads = args.threads
        so.inter_op_num_threads = 1
        sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
        inp = sess.get_inputs()[0].name
        x = np.random.randn(1, D).astype(np.float32)
        for _ in range(args.warmup):
            sess.run(None, {inp: x})
        t_start = time.time()
        lats = np.empty(args.runs)
        for i in range(args.runs):
            t0 = time.perf_counter()
            sess.run(None, {inp: x})
            lats[i] = (time.perf_counter() - t0) * 1e3
        duration = time.time() - t_start
        try:
            import resource
            rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024  # Linux: KB
        except ImportError:
            rss_mb = float("nan")
        kb = os.path.getsize(path) / 1024      # + sidecar, if the file was not consolidated
        if os.path.exists(path + ".data"):
            kb += os.path.getsize(path + ".data") / 1024
        row = [host, cpu, args.threads, os.path.basename(path), kind, N, f"{kb:.1f}",
               args.runs, f"{lats.mean():.4f}", f"{np.percentile(lats, 50):.4f}",
               f"{np.percentile(lats, 95):.4f}", f"{np.percentile(lats, 99):.4f}",
               f"{rss_mb:.1f}", f"{t_start:.0f}", f"{duration:.1f}"]
        w.writerow(row)
        f.flush()
        print(f"  {os.path.basename(path):<28} {kb:>7.1f} KB  "
              f"p50={np.percentile(lats, 50):.3f} ms  p95={np.percentile(lats, 95):.3f} ms")
    f.close()
    print(f"\nSaved -> {out}")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="mode", required=True)
    pe = sub.add_parser("export", help="export encoder ONNX files (dev box, needs torch)")
    pe.add_argument("--N", type=int, nargs="+", default=[2, 4, 6, 8, 10])
    pb = sub.add_parser("bench", help="benchmark ONNX files (device, numpy+onnxruntime)")
    pb.add_argument("--models", nargs="+", default=None,
                    help="ONNX files (default: every edge_encoder_*_N*.onnx here)")
    pb.add_argument("--runs", type=int, default=2000)
    pb.add_argument("--warmup", type=int, default=200)
    pb.add_argument("--threads", type=int, default=1,
                    help="onnxruntime intra-op threads (1 = single-core edge realism)")
    pb.add_argument("--out", default="results_edge_hw.csv")
    a = p.parse_args()
    {"export": do_export, "bench": do_bench}[a.mode](a)


if __name__ == "__main__":
    main()
