"""
EDITABLE kernel: layer norm. Must define run(x, w, b) -> tensor matching
F.layer_norm(x, (N,), w, b, eps=1e-5) within tolerance.

Baseline is a correct but naive multi-pass eager version. Headroom: fuse the
mean/var/normalize/affine into one pass or a Triton kernel; avoid fp32 round-trip.
"""
import torch

EPS = 1e-5


def run(x, w, b):
    xf = x.float()
    mu = xf.mean(dim=-1, keepdim=True)
    var = xf.var(dim=-1, keepdim=True, unbiased=False)
    xn = (xf - mu) / torch.sqrt(var + EPS)
    y = xn * w.float() + b.float()
    return y.to(x.dtype)
