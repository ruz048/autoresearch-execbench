"""EDITABLE: RMSNorm. run(x, w) must match reference within tolerance.
Baseline is naive multi-pass fp32. Headroom: fuse into one Triton kernel."""
import torch

EPS = 1e-5


def run(x, w):
    xf = x.float()
    var = xf.pow(2).mean(dim=-1, keepdim=True)
    xn = xf * torch.rsqrt(var + EPS)
    y = xn * w.float()
    return y.to(x.dtype)
