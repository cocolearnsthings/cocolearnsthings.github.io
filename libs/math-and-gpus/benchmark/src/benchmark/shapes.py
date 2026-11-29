"""The dtype, the shape sweeps and the inputs of the benchmark."""

import math

import torch

DTYPE = torch.bfloat16
BYTES_PER_ELEMENT = 2
SIZES = [1024, 2048, 4096, 8192, 16384]
GRID_M = [16, 256, 4096]
# Each sweep: the title of each group of shapes and the (m, k, n) of its shapes. In one group, k identifies the shape.
SWEEPS: dict[str, dict[str, list[tuple[int, int, int]]]] = {
    "square": {"m = k = n": [(size, size, size) for size in SIZES]},
    "grid": {f"m = {m}, k = n": [(m, size, size) for size in SIZES] for m in GRID_M},
}


def make_inputs(m: int, k: int, n: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return A (m x k), B and C (k x n) on the GPU, in DTYPE, from a fixed seed."""
    gen = torch.Generator(device="cuda").manual_seed(0)
    a = torch.randn(m, k, dtype=DTYPE, device="cuda", generator=gen)
    b = torch.randn(k, n, dtype=DTYPE, device="cuda", generator=gen) / math.sqrt(k)
    c = torch.randn(k, n, dtype=DTYPE, device="cuda", generator=gen) / math.sqrt(k)
    return a, b, c
