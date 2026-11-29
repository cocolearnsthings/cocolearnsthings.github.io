"""Experiment: why is the fused Triton A @ (B + C) slower than a plain Triton GEMM?

Each kernel changes one factor of the plain GEMM. All kernels use the same tile config in one comparison.

  single     A @ B                    The plain GEMM.
  sum        A @ (B + C)              The fused kernel of lib/triton_fused: a second operand load and an add on the B side.
  double_b   A @ (B + B)              An add on the B side with no second operand load. Isolates the register add
                                      and the write of the result to shared memory from the load of C.
  sum_a      (A + A2) @ B             A second operand load and an add on the A side. Tests whether the cost is
                                      specific to the B operand of wgmma.
  two        A @ B + A @ C            The second operand load with no add: two wgmma for each K-step.

For each kernel the script prints the time, the shared memory size, the wgmma facts of the Triton GPU IR, and the
wgmma instructions of the PTX (the operand form and the wait_group depth).

Run from the benchmark directory: CUDA_VISIBLE_DEVICES=0 uv run python details/fused_cause.py | tee details/fused_cause.txt
The script also writes the PTX of each kernel to details/fused_cause_<kernel>.ptx.
"""
import math
import random
import re
import statistics
import time
from pathlib import Path

import torch
import triton
import triton.language as tl

HERE = Path(__file__).parent
DTYPE = torch.bfloat16
KERNELS = {"single": 0, "sum": 1, "double_b": 2, "sum_a": 3, "two": 4}
CONFIGS = [(256, 128, 64, 3, 8), (128, 256, 64, 3, 8), (128, 128, 64, 3, 8)]  # BLOCK_M, BLOCK_N, BLOCK_K, stages, warps
SIZES = [4096, 8192]
ROUNDS = 3
SAMPLES = 40
TOLERANCE = 2e-2


def main() -> None:
    flush = torch.empty(64 * 2**20, dtype=torch.int, device="cuda")
    rng = random.Random(0)
    for size in SIZES:
        a, a2, b, c = make_inputs(size)
        expected = references(a, a2, b, c)
        out = torch.empty(size, size, dtype=DTYPE, device="cuda")
        cells, facts = {}, {}
        for cfg in CONFIGS:
            for name in KERNELS:
                call = lambda name=name, cfg=cfg: run(name, cfg, a, a2, b, c, out)
                # The output starts as NaN, so an element that the kernel does not write fails the check.
                out.fill_(math.nan)
                try:
                    kernel = call()
                except triton.runtime.errors.OutOfResources as error:
                    print(f"N={size} {name:9s} {cfg}: SKIPPED, {str(error)[:90]}")
                    continue
                err = ((out.float() - expected[name]).abs().max() / expected[name].abs().max()).item()
                if not err <= TOLERANCE:
                    raise RuntimeError(f"{name} {cfg} at N={size}: max relative error {err} is not {TOLERANCE} or less")
                cells[name, cfg] = call
                facts[name, cfg] = (kernel, err)
        times = {cell: [] for cell in cells}
        for _ in range(ROUNDS):
            order = list(cells)
            rng.shuffle(order)
            for cell in order:
                settle(cells[cell])
                times[cell].append(event_ms(cells[cell], flush) * 1e3)
        for cfg in CONFIGS:
            print(f"\n== N={size} config {cfg}: median [min..max] us over {ROUNDS} rounds")
            base = statistics.median(times["single", cfg])
            for name in KERNELS:
                if (name, cfg) not in cells:
                    continue
                kernel, err = facts[name, cfg]
                med = statistics.median(times[name, cfg])
                print(f"  {name:9s} {med:8.1f} [{min(times[name, cfg]):8.1f}..{max(times[name, cfg]):8.1f}]  "
                      f"{med / base:5.2f}x single  +{med - base:7.1f} us  err {err:.1e}  {describe(kernel)}")
        if size == SIZES[0]:
            for name in KERNELS:
                kernel, _ = facts[name, CONFIGS[0]]
                (HERE / f"fused_cause_{name}.ptx").write_text(kernel.asm["ptx"])
        del a, a2, b, c, out, expected, cells, facts
        torch.cuda.empty_cache()


def run(name: str, cfg: tuple, a, a2, b, c, out):
    """Launch one kernel with one config, with the autotuner bypassed. Write the result to out. Return the compiled kernel."""
    bm, bn, bk, stages, warps = cfg
    m, k = a.shape
    n = b.shape[1]
    return _kernel[(triton.cdiv(m, bm) * triton.cdiv(n, bn),)](
        a, a2, b, c, out, m, n, k, *a.stride(), *b.stride(), *out.stride(), MODE=KERNELS[name],
        BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, GROUP_M=8, num_warps=warps, num_stages=stages)


@triton.jit
def _kernel(a_ptr, a2_ptr, b_ptr, c_ptr, out_ptr, M, N, K,
            stride_am, stride_ak, stride_bk, stride_bn, stride_om, stride_on,
            MODE: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
            GROUP_M: tl.constexpr):
    # The tiling and the program order are a copy of the kernel of lib/triton_fused.
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    group_id = pid // (GROUP_M * num_pid_n)
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + (pid % (GROUP_M * num_pid_n)) % group_size_m
    pid_n = (pid % (GROUP_M * num_pid_n)) // group_size_m

    offs_m = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)) % M
    offs_n = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)) % N
    offs_k = tl.arange(0, BLOCK_K)
    a_offs = offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    a_ptrs = a_ptr + a_offs
    a2_ptrs = a2_ptr + a_offs
    b_offs = offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn
    b_ptrs = b_ptr + b_offs
    c_ptrs = c_ptr + b_offs

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, K // BLOCK_K):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        if MODE == 0:
            acc = tl.dot(a, b, acc)
        elif MODE == 1:
            c = tl.load(c_ptrs)
            acc = tl.dot(a, b + c, acc)
        elif MODE == 2:
            acc = tl.dot(a, b + b, acc)
        elif MODE == 3:
            a2 = tl.load(a2_ptrs)
            acc = tl.dot(a + a2, b, acc)
        else:
            c = tl.load(c_ptrs)
            acc = tl.dot(a, b, acc)
            acc = tl.dot(a, c, acc)
        a_ptrs += BLOCK_K * stride_ak
        a2_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk
        c_ptrs += BLOCK_K * stride_bk

    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    out_ptrs = out_ptr + rows[:, None] * stride_om + cols[None, :] * stride_on
    tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty), mask=(rows[:, None] < M) & (cols[None, :] < N))


def describe(kernel) -> str:
    """Return the shared memory size and the wgmma facts of the IR and of the PTX of a compiled kernel."""
    ttgir, ptx = kernel.asm["ttgir"], kernel.asm["ptx"]
    dots = re.findall(r"ttng\.warp_group_dot .*? : (\S+) \* ", ttgir)
    a_operand = ["register" if d.startswith("tensor") else "shared" for d in dots]
    pendings = re.findall(r"warp_group_dot_wait .*?pendings = (\d+)", ttgir)
    wgmma = re.findall(r"wgmma\.mma_async\S*\s+\{[^}]*\},\s*([^,]+),", ptx)
    a_ptx = sorted({"register list" if operand.strip().startswith("{") else "descriptor" for operand in wgmma})
    waits = re.findall(r"wgmma\.wait_group\S*\s+(\d+)", ptx)
    return (f"shared {kernel.metadata.shared // 1024:3d} KiB | IR: dot A operand {a_operand}, "
            f"register->shared local_alloc {len(re.findall(r'ttg.local_alloc %', ttgir))}, pendings {pendings} | "
            f"PTX: {len(wgmma)} wgmma, A operand {a_ptx}, wait_group {waits}")


def make_inputs(size: int):
    gen = torch.Generator(device="cuda").manual_seed(0)
    a = torch.randn(size, size, dtype=DTYPE, device="cuda", generator=gen)
    a2 = torch.randn(size, size, dtype=DTYPE, device="cuda", generator=gen)
    b = torch.randn(size, size, dtype=DTYPE, device="cuda", generator=gen) / math.sqrt(size)
    c = torch.randn(size, size, dtype=DTYPE, device="cuda", generator=gen) / math.sqrt(size)
    return a, a2, b, c


def references(a, a2, b, c) -> dict:
    a32, b32, c32 = a.float(), b.float(), c.float()
    return {"single": a32 @ b32, "sum": a32 @ (b32 + c32), "double_b": a32 @ (b32 + b32),
            "sum_a": (a32 + a2.float()) @ b32, "two": a32 @ b32 + a32 @ c32}


def settle(call) -> None:
    end = time.perf_counter() + 1.0
    while time.perf_counter() < end:
        call()
        torch.cuda.synchronize()


def event_ms(call, flush: torch.Tensor) -> float:
    """Return the median CUDA-event time in ms of one call, with a 256 MiB L2 flush that ends with a read before it."""
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(SAMPLES)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(SAMPLES)]
    for start, end in zip(starts, ends):
        flush.zero_()
        flush.sum()
        start.record()
        call()
        end.record()
    torch.cuda.synchronize()
    return statistics.median(start.elapsed_time(end) for start, end in zip(starts, ends))


if __name__ == "__main__":
    main()
