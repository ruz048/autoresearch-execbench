"""EDITABLE: elementwise add. run(a, b) must match a + b within tolerance.
Baseline upcasts to fp32. Headroom: stay in bf16, vectorized Triton kernel."""
import torch


def run(a, b):
    return (a.float() + b.float()).to(a.dtype)
