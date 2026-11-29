"""CUDA C++ kernels for A @ (B + C), A @ B + A @ C, and plain A @ B.

Mirrors `lib/triton_fused` for variant preparation and `lib/cuda_toolchain` for the build.
Tuning mirrors the CUDA-event and L2-flush method in `benchmark/timing.py`.
The modes share each kernel implementation. Skinny tiles use WMMA and asynchronous copies.
Other tiles use CuTe WGMMA. Sum rounds B+C to BF16 before multiplication.
Two multiplies B and C separately. All modes accumulate in FP32.

`cuda_sum` and `cuda_two` are expression variants. `ref_cuda` computes A @ B only.
`prepare_matmul` tunes each mode. `cuda_matmul` and `ref_cuda` use an explicit config.
"""

import functools
import random
import statistics
from pathlib import Path
from typing import Literal

import torch

from lib._variant import PreparedVariant, Variant, fused_cost
from lib.cuda_toolchain import CUTLASS_DIR, load_extension

__all__ = ["VARIANTS", "CONFIGS", "cuda_sum", "cuda_two", "cuda_matmul", "ref_cuda", "prepare_matmul",
           "available_configs", "config_details", "build_extension"]

cuda_sum = Variant(
    name="cuda_sum",
    expression="sum",
    prepare=lambda a, b, c: prepare_matmul(a, b, c, mode="sum"),
    kernel_costs=lambda m, k, n: [fused_cost(2 * m * k * n, m, k, n)],
)

cuda_two = Variant(
    name="cuda_two",
    expression="two",
    prepare=lambda a, b, c: prepare_matmul(a, b, c, mode="two"),
    kernel_costs=lambda m, k, n: [fused_cost(4 * m * k * n, m, k, n)],
)

VARIANTS = [cuda_sum, cuda_two]

CONFIGS = ("64x64x64", "64x128x64", "128x64x64", "128x128x64",
           "skinny_16x32x64", "skinny_16x32x128", "skinny_16x64x128", "skinny_16x128x64",
           "square_128x128x64_s2", "square_256x128x64_s3", "square_64x64x128_s2")


def cuda_matmul(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor | None, *,
                mode: Literal["single", "sum", "two"], config: str) -> torch.Tensor:
    """Return the specified expression with an explicit tile config.

    Inputs must be contiguous BF16 matrices on one Hopper GPU. K and N must be multiples of 8.
    M can have any positive size. This function supports forward execution only.
    """
    if config not in CONFIGS:
        raise ValueError(f"unknown config {config!r}; supported: {CONFIGS}")
    _check_inputs(a, b, c, mode)
    if config not in available_configs(a.shape[0], a.shape[1], b.shape[1]):
        raise ValueError(f"config {config!r} does not support M,K,N={a.shape[0], a.shape[1], b.shape[1]}")
    return _configured_extension(a.device.index).matmul(a, b, c, CONFIGS.index(config),
                                                       ("single", "sum", "two").index(mode))


def ref_cuda(a: torch.Tensor, b: torch.Tensor, *, config: str) -> torch.Tensor:
    """Return A @ B with the same CUDA C++ kernel and tile config as the fused mode."""
    return cuda_matmul(a, b, None, mode="single", config=config)


def prepare_matmul(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor | None, *,
                   mode: Literal["single", "sum", "two"]) -> PreparedVariant:
    """Tune the specified expression. Return the selected call and all tuning times."""
    _check_inputs(a, b, c, mode)
    extension = _configured_extension(a.device.index)
    configs = available_configs(a.shape[0], a.shape[1], b.shape[1])
    calls = [functools.partial(extension.matmul, a, b, c, CONFIGS.index(config), ("single", "sum", "two").index(mode))
             for config in configs]
    timings: dict[str, list[float]] = {config: [] for config in configs}
    with torch.cuda.device(a.device):
        for run in calls:
            for _ in range(5):
                run()
        torch.cuda.synchronize()
        flush = torch.empty(64 * 2**20, dtype=torch.int, device=a.device)
        rng = random.Random(0)
        for _ in range(3):
            order = list(range(len(configs)))
            rng.shuffle(order)
            for index in order:
                starts = [torch.cuda.Event(enable_timing=True) for _ in range(20)]
                ends = [torch.cuda.Event(enable_timing=True) for _ in range(20)]
                for start, end in zip(starts, ends):
                    flush.zero_()
                    flush.sum()
                    start.record()
                    calls[index]()
                    end.record()
                ends[-1].synchronize()
                timings[configs[index]].append(statistics.median(start.elapsed_time(end)
                                                               for start, end in zip(starts, ends)))
    medians = {config: statistics.median(samples) for config, samples in timings.items()}
    selected = min(medians, key=medians.__getitem__)
    return PreparedVariant(
        run=calls[configs.index(selected)],
        build_report={"cuda_config": selected, **config_details(selected),
                      "cuda_mode": mode,
                      "cuda_tune_ms": medians, "cuda_tune_ms_rounds": timings,
                      "cuda_tune_method": "3 shuffled rounds of 20 calls; CUDA events; L2 flushed before each call"},
        artifacts={".cu": Path(__file__).with_name("fused_sum.cu").read_text(),
                   **{f".{path.name}": path.read_text() for path in Path(__file__).parent.glob("*.cuh")}},
    )


def available_configs(m: int, k: int, n: int) -> tuple[str, ...]:
    """Return the tile configurations that support M, K, N."""
    supported = []
    for config in CONFIGS:
        if config.startswith("skinny_") and m > 16:
            continue
        if config.startswith("square_"):
            bm, bn, bk = config_details(config)["cuda_tile"]
            if bm == 64 and (m > 1024 or n > 1024):
                continue
            if m % bm or n % bn or k % bk or (m // bm) * (n // bn) > 2**31 - 1:
                continue
        supported.append(config)
    return tuple(supported)


def config_details(config: str) -> dict:
    """Return the tile, pipeline depth, and thread count for a configuration."""
    if config not in CONFIGS:
        raise ValueError(f"unknown config {config!r}; supported: {CONFIGS}")
    if config.startswith("square_"):
        tile, stages = config.removeprefix("square_").split("_s")
        return {"cuda_tile": [int(value) for value in tile.split("x")], "cuda_stages": int(stages),
                "cuda_threads": 128 if tile.startswith("64x") else 256, "cuda_implementation": "tma_wgmma",
                "cuda_pending_batches": 1 if stages == "3" else 0}
    skinny = config.startswith("skinny_")
    tile = [int(value) for value in config.removeprefix("skinny_").split("x")]
    return {"cuda_tile": tile, "cuda_stages": 3 if skinny else 2,
            "cuda_threads": min(tile[1] * 2, 128) if skinny else 128,
            "cuda_implementation": "cp_async_wmma" if skinny else "masked_wgmma"}


@functools.cache
def build_extension():
    """Build or load all kernel modes. Compilation does not require a GPU."""
    return load_extension("cuda_fused_sum_ext", Path(__file__).with_name("fused_sum.cu"),
                          CUTLASS_DIR / "examples" / "cute" / "tutorial" / "hopper")


@functools.cache
def _configured_extension(device: int):
    extension = build_extension()
    extension.configure(device)
    return extension


def _check_inputs(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor | None, mode: str) -> None:
    if mode not in ("single", "sum", "two"):
        raise ValueError(f"unknown mode {mode!r}; supported: single, sum, two")
    if (c is None) != (mode == "single"):
        raise ValueError(f"mode {mode!r} needs C to be {'None' if mode == 'single' else 'a tensor'}")
    tensors = {"A": a, "B": b}
    if c is not None:
        tensors["C"] = c
    for name, tensor in tensors.items():
        if tensor.ndim != 2 or any(size <= 0 or size >= 2**30 for size in tensor.shape):
            raise ValueError(f"{name} must have two dimensions in [1, 2^30); got {tuple(tensor.shape)}")
        if tensor.dtype != torch.bfloat16:
            raise TypeError(f"{name} must be BF16; got {tensor.dtype}")
        if not tensor.is_cuda or tensor.device != a.device:
            raise ValueError(f"{name} must be on the same CUDA device as A; got {tensor.device}, A={a.device}")
        if not tensor.is_contiguous() or tensor.data_ptr() % 16:
            raise ValueError(f"{name} must be contiguous and 16-byte aligned; got strides {tensor.stride()}, "
                             f"pointer {tensor.data_ptr()}")
        if tensor.requires_grad:
            raise ValueError(f"{name} requires gradients; cuda_fused supports forward execution only")
    if a.shape[1] != b.shape[0]:
        raise ValueError(f"A and B dimensions do not match: {tuple(a.shape)}, {tuple(b.shape)}")
    if c is not None and c.shape != b.shape:
        raise ValueError(f"C shape {tuple(c.shape)} must equal B shape {tuple(b.shape)}")
    if a.shape[1] % 8 or b.shape[1] % 8:
        raise ValueError(f"K and N must be multiples of 8; got K={a.shape[1]}, N={b.shape[1]}")
    if b.shape[1] > 64 * 65535:
        raise ValueError(f"N exceeds the launch limit {64 * 65535}; got {b.shape[1]}")
    capability = torch.cuda.get_device_capability(a.device)
    if capability != (9, 0):
        raise ValueError(f"cuda_fused needs an sm90 GPU; {a.device} has capability {capability}")
