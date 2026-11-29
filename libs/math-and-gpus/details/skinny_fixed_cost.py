"""Claims about the skinny sweep (m = 16):

1. The gap between eager_two and eager_sum is small at N = 4096 because of a fixed cost for each kernel, and the
   ratio increases smoothly with N.
2. The cause is not an L2 hit on B + C: a flush between the add and the GEMM of eager_sum does not change the GEMM time.
3. The cause is not the cuBLAS kernel choice: the time at 4096 is on the line of the sizes next to it.
4. The time of a memory-bound kernel fits "fixed cost + compulsory bytes / speed", with a speed near the HBM read rate.

The script prints, for each N, the GPU time of eager_sum, eager_two, ref_cublas and triton_sum, the cuBLAS kernel
of ref_cublas, and the time of the GEMM of eager_sum with and without a flush after the add.
Then it fits a line through the times of ref_cublas and of triton_sum for N >= 4096.
ref_cublas is torch A @ B: one cuBLAS GEMM, without the add.

Run from the benchmark directory: CUDA_VISIBLE_DEVICES=0 uv run python details/skinny_fixed_cost.py | tee details/skinny_fixed_cost.txt
"""
import statistics

import torch

import benchmark
from lib.torch_ops import eager_sum, eager_two
from lib.triton_fused import triton_sum

M = 16
SIZES = [2048, 3072, 4096, 5120, 6144, 8192, 12288, 16384]
CALLS = ["eager_sum", "eager_two", "ref_cublas", "triton_sum"]
SAMPLES = 200


def main() -> None:
    flush = torch.empty(64 * 2**20, dtype=torch.int, device="cuda")
    times = {name: {} for name in CALLS}
    for size in SIZES:
        a, b, c = benchmark.make_inputs(M, size, size)
        calls = {"eager_sum": eager_sum.prepare(a, b, c).run, "eager_two": eager_two.prepare(a, b, c).run,
                 "ref_cublas": lambda: a @ b, "triton_sum": triton_sum.prepare(a, b, c).run}
        for name, call in calls.items():
            call()
            times[name][size] = statistics.median(benchmark.event_ms(call, SAMPLES, flush) for _ in range(3)) * 1e3
        kernel = [k for k in benchmark.launched_kernels(calls["ref_cublas"]) if "Memset" not in k]
        gemm_warm, gemm_cold = (gemm_after_add_us(a, b, c, flush, flush_after_add) for flush_after_add in (False, True))
        print(f"N={size:5d}  " + "  ".join(f"{name} {times[name][size]:6.1f}" for name in CALLS)
              + f"  us   eager_sum / eager_two {times['eager_sum'][size] / times['eager_two'][size]:.2f}"
              + f"   GEMM of eager_sum: {gemm_warm:5.1f} us, with a flush after the add {gemm_cold:5.1f} us   cuBLAS kernel {kernel}",
              flush=True)
        del a, b, c, calls
        torch.cuda.empty_cache()

    for name, tiles in [("ref_cublas", 1), ("triton_sum", 2)]:
        sizes = [size for size in SIZES if size >= 4096]
        nbytes = [(M * size + tiles * size * size + M * size) * benchmark.BYTES_PER_ELEMENT for size in sizes]
        slope, intercept = statistics.linear_regression(nbytes, [times[name][size] for size in sizes])
        worst = max(abs(intercept + slope * x - times[name][size]) / times[name][size] for x, size in zip(nbytes, sizes))
        print(f"{name}: time = {intercept:.1f} us + bytes / {1 / slope / 1e6:.2f} TB/s for N >= 4096. Largest error of the fit {worst:.1%}")


def gemm_after_add_us(a, b, c, flush: torch.Tensor, flush_after_add: bool) -> float:
    """Return the median CUDA-event time in us of the GEMM of eager_sum, which reads the B + C that the add wrote."""
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(SAMPLES)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(SAMPLES)]
    for start, end in zip(starts, ends):
        flush.zero_()
        flush.sum()
        summed = b + c
        if flush_after_add:
            flush.zero_()
            flush.sum()
        start.record()
        a @ summed
        end.record()
    torch.cuda.synchronize()
    return statistics.median(start.elapsed_time(end) for start, end in zip(starts, ends)) * 1e3


if __name__ == "__main__":
    main()
