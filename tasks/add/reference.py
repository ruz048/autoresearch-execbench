"""Task: elementwise tensor add a + b. Memory-bound (read 2, write 1). READ-ONLY."""
import torch

M, N = 16384, 8192
DTYPE = torch.bfloat16
TOL = dict(rtol=2e-2, atol=2e-2)


def make_inputs():
    a = torch.randn(M, N, device="cuda", dtype=DTYPE)
    b = torch.randn(M, N, device="cuda", dtype=DTYPE)
    return (a, b)


def ref(a, b):
    return a + b


def cost(a, b):
    # read a + read b + write out
    return dict(kind="memory", amount=3 * a.numel() * a.element_size())
