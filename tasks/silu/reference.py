"""Task: SiLU / swish activation (elementwise): x * sigmoid(x). Memory-bound. READ-ONLY."""
import torch

M, N = 16384, 8192
DTYPE = torch.bfloat16
TOL = dict(rtol=2e-2, atol=2e-2)


def make_inputs():
    return (torch.randn(M, N, device="cuda", dtype=DTYPE),)


def ref(x):
    return torch.nn.functional.silu(x)


def cost(x):
    return dict(kind="memory", amount=2 * x.numel() * x.element_size())
