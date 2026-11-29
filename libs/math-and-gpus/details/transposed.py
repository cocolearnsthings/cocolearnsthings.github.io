"""Experiment: is a transposed fused kernel, out^T = (B + C)^T A^T, faster or slower than the normal fused A @ (B + C)?

On Hopper, wgmma reads its second operand from shared memory. Only the first operand can come from registers.
The transposed kernel makes the sum B + C the first operand of tl.dot.

The script times three kernels at m = k = n = N with the autotuner bypassed:
  plain        A @ B
  sum          A @ (B + C) with tl.dot(a, b + c, acc)
  transposed   A @ (B + C) with tl.dot(tl.trans(b + c), tl.trans(a), acc_t), then a store of tl.trans(acc_t)

The kernel body is a copy from lib/triton_fused. make_inputs is a copy from benchmark/shapes.py. The timing pattern mirrors details/triton_configs.py.
Run from the benchmark directory: CUDA_VISIBLE_DEVICES=1 uv run python details/transposed.py [N ...] | tee details/transposed.txt
"""
import math
import os
import pathlib
import random
import re
import statistics
import subprocess
import sys

import torch
import triton
import triton.language as tl

SIZES = [int(s) for s in sys.argv[1:]] or [4096, 8192]
# (BLOCK_M, BLOCK_N, BLOCK_K, num_stages, num_warps)
CONFIGS = [(128, 128, 64, 3, 8), (128, 256, 64, 3, 8), (256, 128, 64, 3, 8), (128, 128, 64, 4, 4), (64, 128, 64, 4, 4)]
KERNELS = ["plain", "sum", "transposed"]
ROUNDS = 3
SAMPLES = 30
WARMUP = 5
FLUSH_BYTES = 256 * 2**20
MAX_REL_ERR = 2e-2
DTYPE = torch.bfloat16
HERE = pathlib.Path(__file__).parent


def main() -> None:
    print(f"GPU {torch.cuda.get_device_name()}, torch {torch.__version__}, triton {triton.__version__}")
    check()
    best = {}
    for size in SIZES:
        best[size] = time_size(size)
    print("\n== summary: best config of each kernel, median [min..max] us over rounds")
    for size, row in best.items():
        for name in KERNELS:
            ts, cfg = row[name]
            print(f"N={size:5d} {name:10s} {statistics.median(ts):9.1f} [{min(ts):9.1f}..{max(ts):9.1f}] us  {cfg}")
        med = {name: statistics.median(row[name][0]) for name in KERNELS}
        print(f"N={size:5d} transposed/sum {med['transposed'] / med['sum']:.3f}  "
              f"transposed/plain {med['transposed'] / med['plain']:.3f}  sum/plain {med['sum'] / med['plain']:.3f}")
    report_ir(best)


@triton.jit
def _transposed_kernel(a_ptr, b_ptr, c_ptr, out_ptr, M, N, K,
                       stride_am, stride_ak, stride_bk, stride_bn, stride_om, stride_on,
                       BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, GROUP_M: tl.constexpr):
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
    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_offs = offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn
    b_ptrs = b_ptr + b_offs
    c_ptrs = c_ptr + b_offs

    # acc_t is the transpose of the output tile: (B + C)^T A^T. The sum is the first (register) operand of the dot.
    acc_t = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
    for _ in range(0, K // BLOCK_K):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        c = tl.load(c_ptrs)
        acc_t = tl.dot(tl.trans(b + c), tl.trans(a), acc_t)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk
        c_ptrs += BLOCK_K * stride_bk

    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    out_ptrs = out_ptr + rows[:, None] * stride_om + cols[None, :] * stride_on
    tl.store(out_ptrs, tl.trans(acc_t).to(out_ptr.dtype.element_ty), mask=(rows[:, None] < M) & (cols[None, :] < N))


@triton.jit
def _matmul_kernel(a_ptr, b_ptr, c_ptr, out_ptr, M, N, K,
                   stride_am, stride_ak, stride_bk, stride_bn, stride_om, stride_on,
                   MODE: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
                   GROUP_M: tl.constexpr):
    """Copy of the kernel of lib/triton_fused. MODE 0 is A @ B. MODE 1 is A @ (B + C)."""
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
    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_offs = offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn
    b_ptrs = b_ptr + b_offs
    c_ptrs = c_ptr + b_offs

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, K // BLOCK_K):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        if MODE == 0:
            acc = tl.dot(a, b, acc)
        else:
            c = tl.load(c_ptrs)
            acc = tl.dot(a, b + c, acc)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk
        c_ptrs += BLOCK_K * stride_bk

    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    out_ptrs = out_ptr + rows[:, None] * stride_om + cols[None, :] * stride_on
    tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty), mask=(rows[:, None] < M) & (cols[None, :] < N))


def launch(name: str, cfg: tuple, a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, out: torch.Tensor):
    """Launch one kernel with one config and no autotuner. Return the compiled kernel."""
    bm, bn, bk, stages, warps = cfg
    m, k = a.shape
    n = b.shape[1]
    grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn),)
    args = (a, b, c, out, m, n, k, *a.stride(), *b.stride(), *out.stride())
    blocks = dict(BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, GROUP_M=8, num_warps=warps, num_stages=stages)
    if name == "transposed":
        return _transposed_kernel[grid](*args, **blocks)
    return _matmul_kernel[grid](*args, MODE={"plain": 0, "sum": 1}[name], **blocks)


def check() -> None:
    """Compare the transposed kernel and the normal fused kernel with an fp32 reference. Raise on a large error or NaN."""
    print("== correctness against a.float() @ (b.float() + c.float())")
    for m, k, n in [(100, 2048, 1000), (1024, 1024, 2048), (4096, 4096, 4096)]:
        a, b, c = make_inputs(m, k, n)
        ref = a.float() @ (b.float() + c.float())
        for name in ["sum", "transposed"]:
            for cfg in CONFIGS:
                out = torch.full((m, n), float("nan"), dtype=DTYPE, device="cuda")
                try:
                    launch(name, cfg, a, b, c, out)
                except triton.runtime.errors.OutOfResources as e:
                    print(f"SKIP m={m} k={k} n={n} {name} {cfg}: OutOfResources: {e}")
                    continue
                err = ((out.float() - ref).abs().max() / ref.abs().max()).item()
                print(f"m={m:5d} k={k:5d} n={n:5d} {name:10s} {str(cfg):24s} max rel err {err:.2e}")
                if not err <= MAX_REL_ERR:  # This form also fails on NaN.
                    raise RuntimeError(f"{name} {cfg} at m={m} k={k} n={n}: max relative error {err} is not <= {MAX_REL_ERR}")
    print("check passed")


def time_size(size: int) -> dict:
    """Time each kernel and config at m = k = n = size. Return {kernel: (round medians in us, best config)}."""
    a, b, c = make_inputs(size, size, size)
    out = torch.empty(size, size, dtype=DTYPE, device="cuda")
    flush = torch.empty(FLUSH_BYTES, dtype=torch.uint8, device="cuda")

    cells, shared = [], {}
    for name in KERNELS:
        for cfg in CONFIGS:
            try:
                shared[name, cfg] = launch(name, cfg, a, b, c, out).metadata.shared
                torch.cuda.synchronize()
                cells.append((name, cfg))
            except triton.runtime.errors.OutOfResources as e:
                print(f"SKIP N={size} {name} {cfg}: OutOfResources: {e}", flush=True)

    def sample_us(name: str, cfg: tuple) -> list[float]:
        for _ in range(WARMUP):
            launch(name, cfg, a, b, c, out)
        events = []
        for _ in range(SAMPLES):
            # The flush must end with a read. A write alone leaves the flush buffer lines dirty in L2.
            flush.zero_()
            flush.sum()
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            launch(name, cfg, a, b, c, out)
            end.record()
            events.append((start, end))
        torch.cuda.synchronize()
        return [s.elapsed_time(e) * 1e3 for s, e in events]

    results = {cell: [] for cell in cells}
    rng = random.Random(0)
    r = 0
    while r < ROUNDS:
        order = cells[:]
        rng.shuffle(order)
        round_times = {}
        for name, cfg in order:
            us = sample_us(name, cfg)
            round_times[name, cfg] = statistics.median(us)
            print(f"N={size} round{r} {name:10s} {str(cfg):24s} median {statistics.median(us):9.1f} us  "
                  f"min {min(us):9.1f}  max {max(us):9.1f}  ({len(us)} samples)", flush=True)
        foreign = foreign_gpu_processes()
        if foreign:
            print(f"DISCARD N={size} round{r}: foreign processes on the GPU: {foreign}", flush=True)
            continue
        for cell, t in round_times.items():
            results[cell].append(t)
        r += 1

    print(f"\n== N={size}: median over {ROUNDS} shuffled rounds, us [min..max] (shared memory bytes)")
    for cfg in CONFIGS:
        row = []
        for name in KERNELS:
            ts = results.get((name, cfg))
            row.append(f"{name} {statistics.median(ts):9.1f} [{min(ts):9.1f}..{max(ts):9.1f}] ({shared[name, cfg]:6d})"
                       if ts else f"{name} {'SKIP':>40s}")
        print(f"{str(cfg):24s} " + "  ".join(row))
    best = {}
    for name in KERNELS:
        cfg = min((cfg for cfg in CONFIGS if (name, cfg) in results), key=lambda cfg: statistics.median(results[name, cfg]))
        best[name] = (results[name, cfg], cfg)
    return best


def report_ir(best: dict) -> None:
    """Print the IR facts of each kernel at its best config. Write the TTGIR of the transposed kernel."""
    size = SIZES[0]
    a, b, c = make_inputs(size, size, size)
    out = torch.empty(size, size, dtype=DTYPE, device="cuda")
    print(f"\n== IR at the best config of each kernel for N={size}")
    for name in KERNELS:
        cfg = best[size][name][1]
        kernel = launch(name, cfg, a, b, c, out)
        ttgir = kernel.asm["ttgir"]
        register_allocs = [line.strip() for line in ttgir.splitlines() if re.search(r"ttg\.local_alloc %", line)]
        print(f"{name} {cfg}: shared = {kernel.metadata.shared} bytes, "
              f"ttng.warp_group_dot = {len(re.findall(r'ttng\.warp_group_dot ', ttgir))}, "
              f"ttg.local_alloc with a register tensor argument = {len(register_allocs)}, "
              f"ttg.local_alloc total = {len(re.findall(r'ttg\.local_alloc', ttgir))}, "
              f"warp_group_dot_wait pendings = {re.findall(r'warp_group_dot_wait.*?pendings = (\d+)', ttgir)}, "
              f"ttg.async_copy_global_to_local = {len(re.findall(r'ttg\.async_copy_global_to_local', ttgir))}, "
              f"tt.trans/ttg.memdesc_trans = {len(re.findall(r'tt\.trans|memdesc_trans', ttgir))}")
        for line in ttgir.splitlines():
            if re.search(r"ttg\.local_alloc %|warp_group_dot|tt\.trans|memdesc_trans|local_load", line):
                print(f"    {line.strip()[:260]}")
        if name == "transposed":
            (HERE / "transposed.ttgir").write_text(ttgir)
            print(f"    wrote {HERE / 'transposed.ttgir'}")


def foreign_gpu_processes() -> list[str]:
    """Return the nvidia-smi rows of compute processes on the visible GPU that are not this process."""
    uuid = torch.cuda.get_device_properties(0).uuid
    rows = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
                           "--format=csv,noheader"], capture_output=True, text=True, check=True).stdout.splitlines()
    return [row for row in rows if str(uuid) in row and int(row.split(",")[1]) != os.getpid()]


def make_inputs(m: int, k: int, n: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device="cuda").manual_seed(0)
    a = torch.randn(m, k, dtype=DTYPE, device="cuda", generator=gen)
    b = torch.randn(k, n, dtype=DTYPE, device="cuda", generator=gen) / math.sqrt(k)
    c = torch.randn(k, n, dtype=DTYPE, device="cuda", generator=gen) / math.sqrt(k)
    return a, b, c


main()
