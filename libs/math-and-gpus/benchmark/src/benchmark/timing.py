"""The timers and the measured roofs of the benchmark.

The CUDA-event timers mirror `optimisations/202611_pairwise_distance_benchmarking/pdist_bench.py`.
"""

from collections.abc import Callable
import math
import statistics
import time

import torch
from torch.utils.benchmark import Measurement, Timer
import triton
import triton.language as tl

from benchmark.shapes import DTYPE

SETTLE_SECONDS = 1.0


def wall_time(call: Callable[[], object], min_run_time: float) -> Measurement:
    """Return repeated wall-time measurements in seconds per call, with no cache flush.

    The caller must finish compilation and check the output first. CPU submission overlaps GPU execution.
    The timer preserves the caller's PyTorch thread count. It does not set GPU clocks.
    """
    if not math.isfinite(min_run_time) or min_run_time <= 0:
        raise ValueError(f"min_run_time must be finite and positive; got {min_run_time!r}")
    return Timer(stmt="call()", globals={"call": call}, num_threads=torch.get_num_threads()).blocked_autorange(
        min_run_time=min_run_time,
    )


def event_ms(call: Callable[[], object], samples: int, flush: torch.Tensor) -> float:
    """Return median GPU elapsed time in ms with cold inputs after an L2 flush.

    The caller must finish compilation and check the output first. The call must use the current CUDA stream,
    or join any other streams before it returns. The interval can include waits for CPU submission.
    """
    if not isinstance(samples, int) or samples <= 0:
        raise ValueError(f"samples must be a positive integer; got {samples!r}")
    call()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(samples)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(samples)]
    # CUDA events allocate their resources on the first record. Keep that work outside the samples.
    for event in (*starts, *ends):
        event.record()
    torch.cuda.synchronize()
    for start, end in zip(starts, ends):
        # The flush ends with a read. A flush that ends with a write leaves dirty L2 lines, and the timed call
        # then pays for their write-back (7 us to 10 us).
        flush.zero_()
        flush.sum()
        start.record()
        call()
        end.record()
    torch.cuda.synchronize()
    return statistics.median(start.elapsed_time(end) for start, end in zip(starts, ends))


def settle(call: Callable[[], object]) -> None:
    """Run and synchronize each call for SETTLE_SECONDS for the separate detail experiments.

    This does not guarantee continuous GPU work or a stable clock. The main sweep does not use it.
    """
    end = time.perf_counter() + SETTLE_SECONDS
    while time.perf_counter() < end:
        call()
        torch.cuda.synchronize()


def measure_roofs() -> dict:
    """Return the measured roofs: HBM read, write and copy rates (TB/s) and the bf16 cuBLAS GEMM rate at 8192^3 (TFLOP/s).

    The GEMM rate has two values. Burst is the rate in the first 0.5 s after 15 s of idle time. Sustained is the
    rate under continuous load, when the GPU is at its power limit and its clock is lower.
    """
    src = torch.zeros(2**29, dtype=torch.float32, device="cuda")
    dst = torch.empty_like(src)
    block_sums = torch.empty(src.numel() // 4096, device="cuda")
    tb = src.numel() * src.element_size() / 1e12
    read = lambda: _read_kernel[(block_sums.numel(),)](src, block_sums, BLOCK=4096, num_warps=4)
    roofs = {f"hbm_{name}_tbps": sustained_rate(fn, work=work, seconds=3.0, idle_seconds=0.0)["sustained"]
             for name, fn, work in [("read", read, tb), ("write", dst.zero_, tb), ("copy", lambda: dst.copy_(src), 2 * tb)]}
    del src, dst, block_sums
    a = torch.randn(8192, 8192, dtype=DTYPE, device="cuda")
    b = torch.randn_like(a)
    gemm = sustained_rate(lambda: a @ b, work=2 * 8192**3 / 1e12, seconds=8.0, idle_seconds=15.0)
    del a, b
    torch.cuda.empty_cache()
    return {**roofs, "gemm_sustained_tflops": gemm["sustained"], "gemm_burst_tflops": gemm["burst"]}


def sustained_rate(call: Callable[[], object], work: float, seconds: float, idle_seconds: float) -> dict:
    """Return work / time of the call in burst state and in sustained state.

    The GPU is idle for idle_seconds, then the call runs back to back for about `seconds`.
    Burst is the median of the calls in the first 0.5 s. Sustained is the median of the calls in the second half.
    """
    call()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(5):
        call()
    torch.cuda.synchronize()
    estimate_seconds = (time.perf_counter() - start) / 5
    count = max(40, int(seconds / estimate_seconds))
    events = [torch.cuda.Event(enable_timing=True) for _ in range(count + 1)]
    for event in events:
        event.record()
    torch.cuda.synchronize()
    time.sleep(idle_seconds)
    events[0].record()
    for event in events[1:]:
        call()
        event.record()
    torch.cuda.synchronize()
    durations = [first.elapsed_time(second) * 1e-3 for first, second in zip(events, events[1:])]
    ends, total = [], 0.0
    for duration in durations:
        total += duration
        ends.append(total)
    rate = lambda lo, hi: work / statistics.median(dur for dur, end in zip(durations, ends) if lo < end <= hi)
    return {"burst": rate(0.0, max(0.5, ends[0])), "sustained": rate(total / 2, total)}


def launched_kernels(fn: Callable[[], object]) -> list[str]:
    """Return the names of the CUDA kernels that one call of fn launches, in launch order."""
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    events = sorted((e for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA),
                    key=lambda e: e.time_range.start)
    return [e.name[:60] for e in events]


@triton.jit
def _read_kernel(x_ptr, out_ptr, BLOCK: tl.constexpr):
    # The HBM read roof: each program reads BLOCK fp32 values and writes their sum (1 value).
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(out_ptr + tl.program_id(0), tl.sum(tl.load(x_ptr + offs), axis=0))
