"""EDITABLE: L2 normalize rows. run(x) must match F.normalize(x, dim=-1) within tolerance.
Baseline is naive fp32 multi-pass. Headroom: single fused Triton kernel."""
import torch

EPS = 1e-12


def run(x):
    xf = x.float()
    norm = xf.norm(dim=-1, keepdim=True).clamp_min(EPS)
    return (xf / norm).to(x.dtype)
