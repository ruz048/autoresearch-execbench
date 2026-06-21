"""
EDITABLE kernel: row-wise softmax. Must define run(x) -> tensor matching
torch.softmax(x, dim=-1) within tolerance.

Baseline below is a correct but deliberately naive multi-pass eager version
(fp32 upcast, several separate kernels). There is large headroom: fuse it into a
single pass, write a Triton kernel, avoid the fp32 round-trip, etc.
"""
import torch


def run(x):
    xf = x.float()
    xf = xf - xf.max(dim=-1, keepdim=True).values
    e = torch.exp(xf)
    y = e / e.sum(dim=-1, keepdim=True)
    return y.to(x.dtype)
