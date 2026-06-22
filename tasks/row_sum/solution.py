"""EDITABLE: row sum. run(x) must match x.sum(dim=-1) within tolerance.
Baseline is naive fp32. Headroom: single-pass Triton reduction, tuned block size."""
import torch


def run(x):
    return x.float().sum(dim=-1).to(x.dtype)
