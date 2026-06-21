"""
Task: layer normalization over the last dimension (with affine weight+bias).
Memory-bound. This file is the SPEC and is READ-ONLY.
"""
import torch

M, N = 16384, 4096
DTYPE = torch.bfloat16
EPS = 1e-5
TOL = dict(rtol=2e-2, atol=2e-2)


def make_inputs():
    x = torch.randn(M, N, device="cuda", dtype=DTYPE)
    w = torch.randn(N, device="cuda", dtype=DTYPE)
    b = torch.randn(N, device="cuda", dtype=DTYPE)
    return (x, w, b)


def ref(x, w, b):
    return torch.nn.functional.layer_norm(x, (x.shape[-1],), w, b, eps=EPS)


def cost(x, w, b):
    # Speed-of-light: dominated by reading x once + writing y once.
    return dict(kind="memory", amount=2 * x.numel() * x.element_size())
