"""
SOL-style GPU kernel benchmark + scorer (fixed harness — DO NOT MODIFY).

This is the ground-truth metric, analogous to prepare.py/evaluate_bpb in
autoresearch. For a given task it:
  1. checks the candidate kernel's output against a reference (correctness),
  2. times it with CUDA events,
  3. computes a Speed-Of-Light percentage = theoretical-min-time / achieved-time,
     where the theoretical min comes from the task's bytes moved (memory-bound)
     or FLOPs (compute-bound) divided by the A100 hardware peak.

A fast-but-incorrect kernel scores nothing — correctness gates the score. This is
the anti-reward-hacking guard that makes the benchmark trustworthy.

Usage:
    python bench.py --task tasks/softmax
    python bench.py --task tasks/softmax --solution /path/to/alt_solution.py
"""

import argparse
import importlib.util
import statistics
from pathlib import Path

import torch

# ---------------------------------------------------------------------------
# A100 80GB PCIe speed-of-light constants (peak hardware capability)
# ---------------------------------------------------------------------------
PEAK_BW_BYTES_PER_S = 1935e9   # HBM2e memory bandwidth (~1935 GB/s)
PEAK_BF16_FLOPS = 312e12       # bf16 tensor-core peak (~312 TFLOP/s)


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def benchmark(fn, inputs, warmup=15, iters=50):
    """Median kernel time in milliseconds, measured with CUDA events."""
    for _ in range(warmup):
        fn(*inputs)
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(iters):
        start.record()
        fn(*inputs)
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    return statistics.median(times)


def score(task_dir, solution_path=None):
    task_dir = Path(task_dir)
    ref = _load(task_dir / "reference.py", "reference")
    sol = _load(solution_path or (task_dir / "solution.py"), "solution")

    torch.manual_seed(0)
    inputs = ref.make_inputs()
    expected = ref.ref(*inputs)
    out = sol.run(*inputs)

    tol = getattr(ref, "TOL", {"rtol": 2e-2, "atol": 2e-2})
    correct = bool(
        out is not None
        and tuple(out.shape) == tuple(expected.shape)
        and torch.allclose(out.float(), expected.float(), **tol)
    )

    runtime_ms = benchmark(sol.run, inputs)
    ref_ms = benchmark(ref.ref, inputs)

    cost = ref.cost(*inputs)  # dict(kind='memory'|'compute', amount=<bytes|flops>)
    peak = PEAK_BW_BYTES_PER_S if cost["kind"] == "memory" else PEAK_BF16_FLOPS
    min_ms = cost["amount"] / peak * 1e3
    sol_pct = (100.0 * min_ms / runtime_ms) if runtime_ms > 0 else 0.0

    return dict(correct=correct, runtime_ms=runtime_ms, ref_ms=ref_ms,
                min_ms=min_ms, sol_pct=sol_pct)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="SOL-style kernel scorer")
    ap.add_argument("--task", required=True, help="task directory (e.g. tasks/softmax)")
    ap.add_argument("--solution", default=None, help="override solution.py path")
    args = ap.parse_args()

    r = score(args.task, args.solution)
    # Parseable summary block (main.py greps these)
    print("---")
    print(f"correct:     {r['correct']}")
    print(f"sol_pct:     {r['sol_pct']:.2f}")
    print(f"runtime_ms:  {r['runtime_ms']:.4f}")
    print(f"ref_ms:      {r['ref_ms']:.4f}   (torch reference)")
    print(f"min_ms:      {r['min_ms']:.4f}   (speed-of-light)")
