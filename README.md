# autoresearch-execbench

A sibling of [autoresearch](../autoresearch) that swaps the task from LM training to
**GPU-kernel optimization** (SOL-ExecBench style). Same idea: an AI agent edits one
file in a loop, a fixed harness scores it, better results are kept and worse ones
reverted — fully autonomous via the Claude Agent SDK.

| | autoresearch | autoresearch-execbench |
|---|---|---|
| Task | train a small LM | optimize a GPU kernel |
| Agent edits | `train.py` | `tasks/<name>/solution.py` |
| Fixed harness | `prepare.py` (`evaluate_bpb`) | `bench.py` (correctness + SOL%) |
| Objective | minimize `val_bpb` at fixed time | **maximize `sol_pct`** (faster), correctness-gated |
| Cost / experiment | minutes (a training run) | **seconds** (a kernel benchmark) |

Much lighter than LM training: each experiment is a compile + microbenchmark on a
single GPU, a few MB of tensors, no dataset download.

> Note: this is a faithful **self-contained** SOL-style harness on A100, not NVIDIA's
> proprietary 235-task ExecBench. Add your own tasks under `tasks/`.

## Quick start

```bash
conda activate autoresearch          # env with torch + triton + claude_agent_sdk
python bench.py --task tasks/softmax        # score the current solution manually
python main.py --task softmax --gpu 1        # autonomous optimization loop
```

See `program.md` for the full agent contract and how to add tasks.

## Files

```
bench.py                 fixed scorer: correctness + CUDA-event timing + SOL%  (read-only)
main.py                  Claude Agent SDK driver (agent edits solution.py; Python does the rest)
program.md               agent instructions / task contract
tasks/<name>/reference.py  read-only spec (inputs, reference impl, SOL cost)
tasks/<name>/solution.py   the editable kernel (naive baseline -> agent optimizes)
```
