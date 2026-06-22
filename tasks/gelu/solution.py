"""EDITABLE: exact GELU. run(x) must match F.gelu within tolerance.
Baseline is naive fp32 multi-op. Headroom: single fused Triton kernel, no fp32 round-trip."""
import torch

INV_SQRT2 = 0.7071067811865476


def run(x):
    xf = x.float()
    y = 0.5 * xf * (1.0 + torch.erf(xf * INV_SQRT2))
    return y.to(x.dtype)
