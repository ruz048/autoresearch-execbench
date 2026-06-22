"""Task: row-wise sum reduction over last dim. Memory-bound. READ-ONLY."""
import torch

M, N = 16384, 8192
DTYPE = torch.bfloat16
TOL = dict(rtol=2e-2, atol=5e-1)  # summing 8192 bf16 values -> larger abs error


def make_inputs():
    return (torch.randn(M, N, device="cuda", dtype=DTYPE),)


def ref(x):
    return x.sum(dim=-1)


def cost(x):
    # read all of x once + write M outputs
    return dict(kind="memory", amount=x.numel() * x.element_size() + x.shape[0] * x.element_size())
