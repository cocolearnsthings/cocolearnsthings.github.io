"""Claim: an L2 flush that ends with a write adds 7 us to 10 us to the timed call. A flush that ends with a read does not.

For some cells of the skinny sweep (m = 16), the script times one call with CUDA events after three kinds of flush:
  zero        256 MiB zero_() before each call. triton.testing.do_bench does this.
  zero_read   256 MiB zero_(), then a read of the buffer. benchmark.event_ms does this.
  none        No flush. The inputs do not fit in L2 at these sizes, so each call reads them from HBM also with no flush.
              With no flush, the GPU waits for the host to launch each kernel. The triton_sum cell shows that host cost.

Run from the benchmark directory: CUDA_VISIBLE_DEVICES=0 uv run python details/flush_penalty.py | tee details/flush_penalty.txt
"""
import statistics

import torch

import benchmark
from lib.torch_ops import eager_sum
from lib.triton_fused import triton_sum

# ref_cublas is torch A @ B: one cuBLAS GEMM, without the add. Each other name is a variant.
CELLS = [("ref_cublas", 16384), ("eager_sum", 16384), ("ref_cublas", 8192), ("triton_sum", 4096)]
VARIANT_OF = {"eager_sum": eager_sum, "triton_sum": triton_sum}
SAMPLES = 300
ROUNDS = 3


def main() -> None:
    flush = torch.empty(64 * 2**20, dtype=torch.int, device="cuda")
    for name, size in CELLS:
        a, b, c = benchmark.make_inputs(16, size, size)
        call = (lambda: a @ b) if name == "ref_cublas" else VARIANT_OF[name].prepare(a, b, c).run
        call()
        times = {kind: [] for kind in ["zero", "zero_read", "none"]}
        for _ in range(ROUNDS):
            for kind in times:
                times[kind].append(event_us(call, flush, kind))
        print(f"{name:11s} m=16 N={size:5d}   " + "   ".join(
            f"{kind} {statistics.median(values):6.1f} us" for kind, values in times.items())
            + f"   penalty of zero: {statistics.median(times['zero']) - statistics.median(times['zero_read']):4.1f} us", flush=True)


def event_us(call, flush: torch.Tensor, kind: str) -> float:
    """Return the median CUDA-event time in us of one call after the given kind of flush."""
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(SAMPLES)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(SAMPLES)]
    for start, end in zip(starts, ends):
        if kind != "none":
            flush.zero_()
        if kind == "zero_read":
            flush.sum()
        start.record()
        call()
        end.record()
    torch.cuda.synchronize()
    return statistics.median(start.elapsed_time(end) for start, end in zip(starts, ends)) * 1e3


if __name__ == "__main__":
    main()
