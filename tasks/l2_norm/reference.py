"""Task: row-wise L2 normalization (F.normalize over last dim). Memory-bound. READ-ONLY."""
import torch

M, N = 16384, 4096
DTYPE = torch.bfloat16
EPS = 1e-12
TOL = dict(rtol=2e-2, atol=2e-2)


def make_inputs():
    return (torch.randn(M, N, device="cuda", dtype=DTYPE),)


def ref(x):
    return torch.nn.functional.normalize(x, dim=-1, eps=EPS)


def cost(x):
    return dict(kind="memory", amount=2 * x.numel() * x.element_size())
