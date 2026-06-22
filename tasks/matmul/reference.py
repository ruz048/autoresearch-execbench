"""Task: square bf16 matmul A @ B. Compute-bound (tensor cores). READ-ONLY."""
import torch

M, N, K = 4096, 4096, 4096
DTYPE = torch.bfloat16
TOL = dict(rtol=2e-2, atol=2.0)  # bf16 GEMM accumulation tolerance


def make_inputs():
    a = torch.randn(M, K, device="cuda", dtype=DTYPE)
    b = torch.randn(K, N, device="cuda", dtype=DTYPE)
    return (a, b)


def ref(a, b):
    return a @ b


def cost(a, b):
    # Speed-of-light: 2*M*N*K FLOPs against bf16 tensor-core peak.
    return dict(kind="compute", amount=2 * M * N * K)
