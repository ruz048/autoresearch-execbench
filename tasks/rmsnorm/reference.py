"""Task: RMSNorm over last dim (LLM-style, with weight). Memory-bound. READ-ONLY."""
import torch

M, N = 16384, 4096
DTYPE = torch.bfloat16
EPS = 1e-5
TOL = dict(rtol=2e-2, atol=2e-2)


def make_inputs():
    x = torch.randn(M, N, device="cuda", dtype=DTYPE)
    w = torch.randn(N, device="cuda", dtype=DTYPE)
    return (x, w)


def ref(x, w):
    xf = x.float()
    xn = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + EPS)
    return (xn * w.float()).to(x.dtype)


def cost(x, w):
    return dict(kind="memory", amount=2 * x.numel() * x.element_size())
