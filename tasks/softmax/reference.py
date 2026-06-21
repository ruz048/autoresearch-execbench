"""
Task: row-wise softmax over the last dimension. Memory-bound.
This file is the SPEC and is READ-ONLY. The agent optimizes solution.py only.
"""
import torch

M, N = 8192, 8192
DTYPE = torch.bfloat16
TOL = dict(rtol=2e-2, atol=2e-2)  # bf16 tolerance


def make_inputs():
    return (torch.randn(M, N, device="cuda", dtype=DTYPE),)


def ref(x):
    return torch.softmax(x, dim=-1)


def cost(x):
    # Speed-of-light: read x once + write y once.
    return dict(kind="memory", amount=2 * x.numel() * x.element_size())
