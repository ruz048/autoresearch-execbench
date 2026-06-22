"""EDITABLE: softplus. run(x) must match F.softplus within tolerance.
Baseline is naive fp32. Headroom: single fused Triton kernel (mind numerical stability)."""
import torch


def run(x):
    xf = x.float()
    y = torch.log1p(torch.exp(xf))
    return y.to(x.dtype)
