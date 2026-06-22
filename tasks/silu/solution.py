"""EDITABLE: SiLU. run(x) must match F.silu within tolerance.
Baseline is naive fp32. Headroom: single fused Triton kernel."""
import torch


def run(x):
    xf = x.float()
    y = xf * torch.sigmoid(xf)
    return y.to(x.dtype)
