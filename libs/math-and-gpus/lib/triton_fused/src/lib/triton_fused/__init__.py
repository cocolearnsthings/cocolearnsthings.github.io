"""Fused Triton kernels and a sum panel schedule with Triton adds and cuBLAS GEMMs.

The panel schedule mirrors `experiments/intermediate_tiles.py`.
`triton_sum_panels` adds each B+C panel once. All output rows use that panel.
The sum panels use 1024-column panels, two buffer slots, and two CUDA streams.
Each call replays a CUDA graph with fixed input addresses and a reusable output.
The panel variant uses HBM-backed global memory for W. It does not share SM memory between blocks.

Single-kernel variants:
  triton_sum     One Triton kernel. Each K-step loads tiles of A, B and C, adds the B and C tiles, then does one tl.dot.
  triton_two     One Triton kernel. Each K-step loads tiles of A, B and C, then does tl.dot(A, B) and tl.dot(A, C)
                 into the same accumulator. It loads each A tile one time.
The kernel has a third mode, MODE_SINGLE (A @ B only, without C). No variant uses it. It is the GEMM-only kernel
that `ir_diagnostics` and the scripts in `details/` compare the two fused modes with.

Each variant is a module attribute with the name of the variant. `VARIANTS` lists them all.

The first call of `triton_matmul` at each (M, N, K, MODE) autotunes: it compiles and times each config of
`autotune_configs()`. That call is slow. `prepare` of each fused variant makes that call, and its build report is
`autotune_report()` of that call.

`ir_diagnostics()` compiles the three modes with one fixed config and reports the facts of each software pipeline.

Needs: torch with CUDA, triton.
"""

import math
import re
from dataclasses import dataclass

import torch
import triton
import triton.language as tl
from lib._variant import KernelCost, PreparedVariant, Variant, fused_cost, gemm_cost

MODE_SINGLE, MODE_SUM, MODE_TWO = 0, 1, 2

triton_sum = Variant(name="triton_sum", expression="sum",
                     prepare=lambda a, b, c: _autotuned(a, b, c, MODE_SUM),
                     kernel_costs=lambda m, k, n: [fused_cost(2 * m * k * n, m, k, n)])

triton_two = Variant(name="triton_two", expression="two",
                     prepare=lambda a, b, c: _autotuned(a, b, c, MODE_TWO),
                     kernel_costs=lambda m, k, n: [fused_cost(4 * m * k * n, m, k, n)])

triton_sum_panels = Variant(
    name="triton_sum_panels", expression="sum",
    prepare=lambda a, b, c: prepare_panel_sum(a, b, c, panel_size=1024, cudagraphs=True),
    kernel_costs=lambda m, k, n: _panel_costs(m, k, n, 1024),
)

VARIANTS: list[Variant] = [triton_sum, triton_two, triton_sum_panels]

_AUTOTUNE_REPORTS: dict[tuple[int, int, int, int], dict] = {}
"""The autotune report of each (m, k, n, mode) that this process prepared."""


def prepare_panel_sum(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, *,
                      panel_size: int, cudagraphs: bool) -> PreparedVariant:
    """Prepare A @ BF16(B+C) with independent output-column panels.
    Inputs must be contiguous BF16 CUDA matrices on one device, without gradients.
    Input values can change in place. Input addresses and shapes must stay fixed.
    Each call overwrites the same output. Order calls on one CUDA stream.
    The call joins all private streams to the caller's stream before it returns.
    Set cudagraphs to False to let the caller capture the schedule.
    """
    if type(panel_size) is not int or panel_size <= 0:
        raise ValueError(f"panel_size must be a positive integer; got {panel_size!r}")
    if type(cudagraphs) is not bool:
        raise ValueError(f"cudagraphs must be True or False; got {cudagraphs!r}")
    for name, tensor in (("A", a), ("B", b), ("C", c)):
        if tensor.ndim != 2 or tensor.dtype != torch.bfloat16 or not tensor.is_cuda or not tensor.is_contiguous():
            raise ValueError(f"{name} must be a contiguous BF16 CUDA matrix; got shape={tuple(tensor.shape)}, "
                             f"dtype={tensor.dtype}, device={tensor.device}, stride={tensor.stride()}")
        if tensor.requires_grad:
            raise ValueError(f"{name} requires gradients; detach it before preparing a panel schedule")
    if a.device != b.device or a.device != c.device or b.shape != c.shape or a.shape[1] != b.shape[0]:
        raise ValueError(f"Inputs must have compatible shapes on one device; got "
                         f"A={tuple(a.shape)} on {a.device}, B={tuple(b.shape)} on {b.device}, "
                         f"C={tuple(c.shape)} on {c.device}")
    m, k = a.shape
    n = b.shape[1]
    if min(m, k, n) <= 0:
        raise ValueError(f"Matrix dimensions must be positive; got {(m, k, n)}")
    width = min(panel_size, n)
    panel_count = triton.cdiv(n, width)
    buffer_count = min(2, panel_count)
    with torch.cuda.device(a.device):
        out = torch.empty((m, n), dtype=a.dtype, device=a.device)
        shape = (k, width)
        buffers = [torch.empty(shape, dtype=a.dtype, device=a.device) for _ in range(buffer_count)]
        producer = torch.cuda.Stream(device=a.device)
        consumer = torch.cuda.Stream(device=a.device)
        ready = [torch.cuda.Event() for _ in buffers]
        consumed = [torch.cuda.Event() for _ in buffers]
        panels = []
        for index, start in enumerate(range(0, n, width)):
            end = min(start + width, n)
            scratch = buffers[index % buffer_count][..., :end-start]
            panels.append((b[:, start:end], c[:, start:end], scratch, out[:, start:end]))
    graph = None

    def add_panel(lhs: torch.Tensor, rhs: torch.Tensor, target: torch.Tensor) -> None:
        _add_panel[(triton.cdiv(target.numel(), 2048),)](
            lhs, rhs, target, target.numel(), target.shape[1], lhs.stride(0), target.stride(0), BLOCK=2048)

    def run() -> torch.Tensor:
        # Keep inputs, buffers, streams, and events alive for the lifetime of the graph.
        if graph is not None:
            graph.replay()
            return out
        current = torch.cuda.current_stream(a.device)
        producer.wait_stream(current)
        consumer.wait_stream(current)
        for index, (bp, cp, scratch, target) in enumerate(panels):
            slot = index % buffer_count
            with torch.cuda.stream(producer):
                # The consumer must release a slot before the producer overwrites it.
                if index >= buffer_count:
                    producer.wait_event(consumed[slot])
                add_panel(bp, cp, scratch)
                ready[slot].record()
            with torch.cuda.stream(consumer):
                consumer.wait_event(ready[slot])
                torch.mm(a, scratch, out=target)
                consumed[slot].record()
        current.wait_stream(producer)
        current.wait_stream(consumer)
        return out

    with torch.cuda.device(a.device):
        if cudagraphs:
            capture_stream = torch.cuda.Stream(device=a.device)
            capture_stream.wait_stream(torch.cuda.current_stream(a.device))
            with torch.cuda.stream(capture_stream):
                for _ in range(3):
                    run()
            capture_stream.synchronize()
            captured = torch.cuda.CUDAGraph()
            with torch.cuda.graph(captured, stream=capture_stream):
                run()
            graph = captured
        run()
    return PreparedVariant(run=run, artifacts={}, build_report={
        "backend": "Triton add + cuBLAS GEMM", "panel_axis": "n", "panel_size": width,
        "panel_count": panel_count, "buffer_count": buffer_count,
        "scratch_bytes": sum(x.numel() * x.element_size() for x in buffers),
        "cudagraphs": cudagraphs, "input_copies": False,
        "intermediate_dtype": "bfloat16",
        "rounding": "BF16(B+C) before GEMM",
        "cost_model": "Per-kernel traffic and FLOPs; the serial roofline sum does not model overlap or L2 reuse.",
    })


def _autotuned(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor | None, mode: int) -> PreparedVariant:
    """Call `triton_matmul` one time, which autotunes. Return the call with the autotune report of its shape and mode."""
    run = lambda: triton_matmul(a, b, c, mode=mode)
    run()
    # Triton autotunes each (M, N, K, MODE) one time in a process. `autotune_report()` is correct only
    # immediately after that autotune, so a later prepare of the same shape and mode must get the stored report.
    report = _AUTOTUNE_REPORTS.setdefault((*a.shape, b.shape[1], mode), autotune_report())
    return PreparedVariant(run=run, build_report=dict(report), artifacts={})


def triton_matmul(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor | None, mode: int) -> torch.Tensor:
    """Return A @ B (MODE_SINGLE), A @ (B + C) (MODE_SUM) or A @ B + A @ C (MODE_TWO), computed in one kernel."""
    m, k = a.shape
    n = b.shape[1]
    if mode == MODE_SINGLE:
        c = b  # The kernel does not read C in this mode. Pass a valid pointer.
    if b.shape != c.shape or b.stride() != c.stride():
        raise ValueError(f"B and C must have the same shape and strides; got {b.shape}/{b.stride()} and {c.shape}/{c.stride()}")
    if k % 256 != 0:
        raise ValueError(f"k must be a multiple of 256 (the largest BLOCK_K); got k={k}")
    out = torch.empty(m, n, dtype=a.dtype, device=a.device)
    grid = lambda meta: (triton.cdiv(m, meta["BLOCK_M"]) * triton.cdiv(n, meta["BLOCK_N"]),)
    _matmul_kernel[grid](a, b, c, out, m, n, k,
                         a.stride(0), a.stride(1), b.stride(0), b.stride(1), out.stride(0), out.stride(1),
                         MODE=mode)
    return out


def autotune_configs() -> list[triton.Config]:
    """Return the configs that the autotuner of `triton_matmul` selects from."""
    # Large tiles for the compute-bound square shapes, BLOCK_M = 16 or 32 for the shapes with m = 16.
    # The autotuner skips, without a message, a config that needs more shared memory than the GPU has (227 KiB).
    # MODE_SUM and MODE_TWO keep more tiles in shared memory than MODE_SINGLE, so the modes do not get the same
    # set of configs. The sweep records the selected config and the skipped configs of each mode.
    shapes = [(128, 256, 64, 3, 8), (256, 128, 64, 3, 8), (128, 128, 64, 4, 4), (128, 128, 64, 3, 8),
              (64, 256, 64, 4, 4), (64, 128, 64, 4, 4), (128, 128, 128, 3, 8),
              (16, 128, 128, 4, 4), (16, 64, 256, 4, 4), (16, 256, 128, 3, 4), (32, 128, 128, 4, 4)]
    return [triton.Config({"BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_K": bk, "GROUP_M": 8}, num_stages=s, num_warps=w)
            for bm, bn, bk, s, w in shapes]


def autotune_report() -> dict:
    """Return the config that the last autotuned call of `triton_matmul` selected, and the configs that it skipped."""
    return {"triton_config": str(_matmul_kernel.best_config),
            "triton_configs_skipped": [str(config) for config, timing in _matmul_kernel.configs_timings.items()
                                       if not math.isfinite(min(timing) if isinstance(timing, list) else timing)]}


def launch_with_config(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, out: torch.Tensor, mode: int, config: dict):
    """Launch the kernel one time with one fixed config, without the autotuner. Write the result to `out`.

    `config` has the keys BLOCK_M, BLOCK_N, BLOCK_K, GROUP_M, num_warps and num_stages.
    Return the compiled kernel. It has `.asm["ttgir"]` and `.metadata.shared`.
    Raise `triton.runtime.errors.OutOfResources` if the config needs more shared memory than the GPU has.
    """
    expected = {"BLOCK_M", "BLOCK_N", "BLOCK_K", "GROUP_M", "num_warps", "num_stages"}
    if set(config) != expected:
        raise ValueError(f"config has the keys {sorted(config)}; it must have exactly {sorted(expected)}")
    m, k = a.shape
    n = b.shape[1]
    grid = (triton.cdiv(m, config["BLOCK_M"]) * triton.cdiv(n, config["BLOCK_N"]),)
    return _matmul_kernel.fn[grid](a, b, c, out, m, n, k, *a.stride(), *b.stride(), *out.stride(), MODE=mode, **config)


@dataclass(frozen=True)
class IrDiagnostics:
    """The facts of the software pipeline that Triton builds for each mode, from `ir_diagnostics`."""

    summary: list[str]
    """Line 1 is the shape and the config. Then one line for each mode: the shared memory size, the number of
    warp_group_dot ops, the number of local_alloc ops of a register tensor and the wait pendings."""

    ttgir: dict[str, str]
    """The TTGIR text of each mode. The keys are "single", "sum" and "two"."""


def ir_diagnostics() -> IrDiagnostics:
    """Compile each mode at m = k = n = 4096 with one fixed config, and return the facts of its software pipeline.

    The function launches each kernel one time on the current CUDA device. It does not use the autotuner.
    """
    m = k = n = 4096
    a = torch.zeros(m, k, dtype=torch.bfloat16, device="cuda")
    b = torch.zeros(k, n, dtype=torch.bfloat16, device="cuda")
    c = torch.zeros(k, n, dtype=torch.bfloat16, device="cuda")
    out = torch.empty(m, n, dtype=torch.bfloat16, device="cuda")
    # BLOCK_N = 128 so that the three tiles of MODE_TWO fit in shared memory with 3 stages.
    config = {"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 64, "GROUP_M": 8, "num_warps": 8, "num_stages": 3}
    summary = [f"m = k = n = {m}, config {config}"]
    ttgir = {}
    for mode, name in [(MODE_SINGLE, "single"), (MODE_SUM, "sum"), (MODE_TWO, "two")]:
        kernel = launch_with_config(a, b, c, out, mode, config)
        ttgir[name] = kernel.asm["ttgir"]
        waits = [int(x) for x in re.findall(r"warp_group_dot_wait .*pendings = (\d+)", ttgir[name])]
        summary.append(f"{name:7s} shared memory {kernel.metadata.shared // 1024:4d} KiB   "
                       f"warp_group_dot per K-step {ttgir[name].count('ttng.warp_group_dot ')}   "
                       f"local_alloc of a register tensor (write back to shared memory) "
                       f"{len(re.findall(r'ttg.local_alloc %', ttgir[name]))}   "
                       f"warp_group_dot_wait pendings {waits}")
    return IrDiagnostics(summary=summary, ttgir=ttgir)


def _panel_costs(m: int, k: int, n: int, panel_size: int) -> list[KernelCost]:
    costs = []
    for start in range(0, n, panel_size):
        cols = min(panel_size, n - start)
        costs.extend([(0, 2 * k * cols, k * cols), gemm_cost(m, k, cols, 0)])
    return costs


@triton.jit
def _add_panel(b, c, out, ELEMENTS: tl.constexpr, COLS: tl.constexpr,
               INPUT_STRIDE: tl.constexpr, OUTPUT_STRIDE: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    rows, cols = offsets // COLS, offsets % COLS
    bv = tl.load(b + rows * INPUT_STRIDE + cols, offsets < ELEMENTS, other=0).to(tl.float32)
    cv = tl.load(c + rows * INPUT_STRIDE + cols, offsets < ELEMENTS, other=0).to(tl.float32)
    tl.store(out + rows * OUTPUT_STRIDE + cols, bv + cv, offsets < ELEMENTS)


@triton.autotune(configs=autotune_configs(), key=["M", "N", "K", "MODE"])
@triton.jit
def _matmul_kernel(a_ptr, b_ptr, c_ptr, out_ptr, M, N, K,
                   stride_am, stride_ak, stride_bk, stride_bn, stride_om, stride_on,
                   MODE: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
                   GROUP_M: tl.constexpr):
    # Grouped program order: GROUP_M row blocks share each column block, so B and C tiles stay in L2.
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    group_id = pid // (GROUP_M * num_pid_n)
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + (pid % (GROUP_M * num_pid_n)) % group_size_m
    pid_n = (pid % (GROUP_M * num_pid_n)) // group_size_m

    # Rows past M and columns past N wrap around for the loads. The store masks them.
    offs_m = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)) % M
    offs_n = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)) % N
    offs_k = tl.arange(0, BLOCK_K)
    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_offs = offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn
    b_ptrs = b_ptr + b_offs
    c_ptrs = c_ptr + b_offs

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(K // BLOCK_K):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        if MODE == 0:
            acc = tl.dot(a, b, acc)
        elif MODE == 1:
            c = tl.load(c_ptrs)
            acc = tl.dot(a, b + c, acc)
        else:
            c = tl.load(c_ptrs)
            acc = tl.dot(a, b, acc)
            acc = tl.dot(a, c, acc)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk
        c_ptrs += BLOCK_K * stride_bk

    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    out_ptrs = out_ptr + rows[:, None] * stride_om + cols[None, :] * stride_on
    tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty), mask=(rows[:, None] < M) & (cols[None, :] < N))
