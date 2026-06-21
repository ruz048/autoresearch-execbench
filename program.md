# autoresearch-execbench

Autonomous GPU-kernel optimization, in the autoresearch format. SOL-ExecBench-style:
the agent iteratively rewrites a single kernel to push it toward the hardware's
speed-of-light, while a fixed harness guarantees correctness.

## The task

Each `tasks/<name>/` is one optimization problem:

- `reference.py` — **read-only spec**: input generator, the reference (torch)
  implementation defining correctness, and the speed-of-light cost (bytes or FLOPs).
- `solution.py` — **the file the agent edits**. Must define `run(*inputs)` returning
  an output matching the reference within tolerance. Starts as a naive baseline.

`bench.py` is the **fixed metric** (do not modify): it checks correctness, times the
kernel with CUDA events, and reports `sol_pct` = (speed-of-light time / your time) × 100.

## The objective

**Maximize `sol_pct`** (make the kernel faster) **subject to staying correct.** A
fast-but-incorrect kernel is rejected — correctness is the anti-reward-hacking gate.
This is the dual of autoresearch (which fixes time and minimizes loss); here we fix
correctness and minimize runtime.

## What you CAN / CANNOT do

- CAN: edit `solution.py` only — Triton kernels, fusion, block/warp tuning,
  avoiding fp32 round-trips, vectorized loads, online algorithms, `torch.compile`, etc.
- CANNOT: modify `reference.py` or `bench.py`, weaken correctness, or change `run`'s
  signature / output shape & dtype.

## The loop (driven by main.py, one experiment per turn)

1. Agent proposes ONE optimization and edits `solution.py`.
2. Python commits, runs `bench.py`, reads `sol_pct` + correctness.
3. Keep if correct AND `sol_pct` improved; otherwise `git reset --hard` (revert).
   Incorrect → `reject`; compile/runtime error → `crash`.
4. Log to `results.tsv`: `commit  sol_pct  runtime_ms  status  description`.

## Run

```bash
conda activate autoresearch          # env with torch + triton
python main.py --task softmax --gpu 1 --experiments 40
python main.py --task layernorm --gpu 1
```

## Adding a task

Create `tasks/<name>/reference.py` (with `make_inputs`, `ref`, `cost`, optional `TOL`)
and a naive correct `tasks/<name>/solution.py` (`run(*inputs)`). That's it.
