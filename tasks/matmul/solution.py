"""EDITABLE: matmul. run(a, b) must match a @ b within tolerance.
Baseline does the matmul in fp32 (no bf16 tensor cores) — large headroom. Use bf16
tensor cores (a @ b), or a tiled Triton GEMM with good block sizes / num_stages."""
import torch


def run(a, b):
    return (a.float() @ b.float()).to(a.dtype)
