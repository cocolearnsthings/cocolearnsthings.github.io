"""Compare shared B+C panels with a full intermediate and fused GEMM.

Mirrors `benchmark/sweeps.py` for shuffled rounds and cold-input timing.
Each panel is computed once in global memory. cuBLAS consumes it on all output rows.
The overlap schedule uses two buffers and separate producer and consumer streams.
K panels accumulate in FP32. N panels write separate output columns.
Run commands and limits are in `experiments/intermediate_tiles.md`.
"""

import argparse
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import statistics
import subprocess

import torch
import triton
import triton.language as tl

from benchmark.timing import event_ms, launched_kernels, wall_time
from lib.cuda_fused import cuda_sum
from lib.triton_fused import MODE_SINGLE, MODE_SUM, autotune_report, triton_matmul


@dataclass
class PreparedPanels:
    """A reusable panel schedule with a fixed output and private scratch buffers."""

    run: Callable[[], torch.Tensor]
    scratch_bytes: int
    panel_count: int


def prepare_panels(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, *,
                   axis: str, panel_size: int, overlap: bool) -> PreparedPanels:
    """Prepare A @ BF16(B+C) with K or N panels and a BF16 output.

    Inputs must be contiguous BF16 CUDA matrices on one device. The call joins its
    private streams to the caller's current stream before it returns. Calls must
    be ordered on one stream because each call reuses the output and scratch buffers.
    """
    if axis not in ("k", "n"):
        raise ValueError(f"unknown axis {axis!r}; supported: k, n")
    if not isinstance(panel_size, int) or panel_size <= 0:
        raise ValueError(f"panel_size must be a positive integer; got {panel_size!r}")
    if any(x.ndim != 2 or x.dtype != torch.bfloat16 or not x.is_cuda or not x.is_contiguous()
           for x in (a, b, c)):
        raise ValueError("Inputs must be contiguous BF16 CUDA matrices.")
    if any(x.requires_grad for x in (a, b, c)):
        raise ValueError("Panel schedules support forward execution only; detach inputs that require gradients.")
    if b.device != a.device or c.device != a.device or b.shape != c.shape or a.shape[1] != b.shape[0]:
        raise ValueError(f"Inputs must have compatible shapes on one device; got {a.shape}, {b.shape}, {c.shape}.")
    m, k = a.shape
    n = b.shape[1]
    if min(m, k, n) <= 0:
        raise ValueError(f"Matrix dimensions must be positive; got {(m, k, n)}.")
    length = k if axis == "k" else n
    width = min(panel_size, length)
    panel_count = triton.cdiv(length, width)
    buffer_count = min(2, panel_count) if overlap else 1
    with torch.cuda.device(a.device):
        shape = (width, n) if axis == "k" else (k, width)
        buffers = [torch.empty(shape, dtype=a.dtype, device=a.device) for _ in range(buffer_count)]
        out = torch.empty((m, n), dtype=a.dtype, device=a.device)
        accumulator = torch.empty((m, n), dtype=torch.float32, device=a.device) if axis == "k" else out
        producer = torch.cuda.Stream(device=a.device) if overlap else None
        consumer = torch.cuda.Stream(device=a.device) if overlap else None
        ready = [torch.cuda.Event() for _ in range(buffer_count)]
        consumed = [torch.cuda.Event() for _ in range(buffer_count)]
        panels = []
        for index, start in enumerate(range(0, length, width)):
            end = min(start + width, length)
            buffer = buffers[index % buffer_count]
            if axis == "k":
                panels.append((b[start:end], c[start:end], buffer[:end-start], a[:, start:end], accumulator))
            else:
                panels.append((b[:, start:end], c[:, start:end], buffer[:, :end-start], a, out[:, start:end]))

    def multiply(index: int) -> None:
        _, _, w, lhs, target = panels[index]
        if axis == "k":
            torch.addmm(accumulator, lhs, w, beta=0 if index == 0 else 1,
                        out_dtype=torch.float32, out=accumulator)
        else:
            torch.mm(lhs, w, out=target)

    def add(index: int) -> None:
        bp, cp, w, _, _ = panels[index]
        if axis == "n":
            _add_n_panel[(triton.cdiv(w.numel(), 2048),)](
                bp, cp, w, w.numel(), w.shape[1], bp.stride(0), w.stride(0), BLOCK=2048)
        else:
            torch.add(bp, cp, out=w)

    def run() -> torch.Tensor:
        current = torch.cuda.current_stream(a.device)
        if overlap:
            producer.wait_stream(current)
            consumer.wait_stream(current)
        for index in range(panel_count):
            slot = index % buffer_count
            if overlap:
                with torch.cuda.stream(producer):
                    # A slot cannot be overwritten while cuBLAS still reads its previous panel.
                    if index >= buffer_count:
                        producer.wait_event(consumed[slot])
                    add(index)
                    ready[slot].record()
                with torch.cuda.stream(consumer):
                    consumer.wait_event(ready[slot])
                    multiply(index)
                    consumed[slot].record()
            else:
                add(index)
                multiply(index)
        if overlap:
            current.wait_stream(producer)
            current.wait_stream(consumer)
        if axis == "k":
            out.copy_(accumulator)
        return out

    scratch = sum(x.numel() * x.element_size() for x in buffers)
    if axis == "k":
        scratch += accumulator.numel() * accumulator.element_size()
    return PreparedPanels(run, scratch, panel_count)


def main() -> None:
    """Check all schedules and save cold and repeated CUDA graph measurements."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=int, nargs="+", default=[1024, 4096, 8192, 16384])
    parser.add_argument("--panels", type=int, nargs="+", default=[256, 1024, 4096])
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--samples", type=int, default=30)
    parser.add_argument("--wall-seconds", type=float, default=0.2)
    parser.add_argument("--include-cuda", action="store_true")
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    if any(size <= 0 or size % 256 for size in args.sizes):
        parser.error(f"sizes must be positive multiples of 256; got {args.sizes}")
    if any(panel <= 0 for panel in args.panels) or min(args.rounds, args.samples) <= 0 or args.wall_seconds <= 0:
        parser.error("panels, rounds, samples, and wall-seconds must be positive")
    if not torch.cuda.is_available():
        raise RuntimeError("The panel experiment needs a CUDA GPU.")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(1234)
    args.results.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[1]
    data = {
        "time_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
        "source_sha256": {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
                          for path in (Path(__file__), root / "benchmark/src/benchmark/timing.py",
                                       root / "lib/triton_fused/src/lib/triton_fused/__init__.py")},
        "gpu": torch.cuda.get_device_name(), "gpu_uuid": str(torch.cuda.get_device_properties(0).uuid),
        "torch": torch.__version__, "triton": triton.__version__,
        "timing": "One CUDA graph per expression; 256 MiB flush for cold events; Timer for repeated graph replay.",
        "panel_add": "K: torch.add; N: direct Triton strided panel add",
        "rounds": args.rounds, "samples": args.samples, "wall_seconds": args.wall_seconds,
        "gpu_status": [],
        "rows": [],
    }
    if args.include_cuda:
        sources = root / "lib/cuda_fused/src/lib/cuda_fused"
        data["source_sha256"].update({str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
                                      for path in sources.iterdir() if path.suffix in (".cu", ".cuh", ".py")})
    rng = random.Random(0)
    flush = torch.empty(64 * 2**20, dtype=torch.int32, device="cuda")
    for size in args.sizes:
        print(f"Prepare N={size}", flush=True)
        a, b, c = [torch.randn((size, size), device="cuda", dtype=torch.bfloat16) for _ in range(3)]
        expected = a @ (b + c)
        single_expected = a @ b
        calls = {
            "eager_sum": PreparedPanels(lambda: a @ (b + c), 2 * size**2, 1),
            "ref_cublas": PreparedPanels(lambda: a @ b, 0, 1),
            "triton_sum": PreparedPanels(lambda: triton_matmul(a, b, c, MODE_SUM), 0, 1),
            "ref_triton": PreparedPanels(lambda: triton_matmul(a, b, None, MODE_SINGLE), 0, 1),
        }
        reports = {}
        if args.include_cuda:
            cuda_prepared = cuda_sum.prepare(a, b, c)
            calls["cuda_sum"] = PreparedPanels(cuda_prepared.run, 0, 1)
            reports["cuda_sum"] = cuda_prepared.build_report
            del cuda_prepared
        for axis in ("k", "n"):
            for panel in sorted(set(min(x, size) for x in [*args.panels, size])):
                for overlap in (False, True):
                    if overlap and panel == size:
                        continue
                    name = f"{axis}{panel}_{'overlap' if overlap else 'serial'}"
                    calls[name] = prepare_panels(a, b, c, axis=axis, panel_size=panel, overlap=overlap)
        graphs, rows = {}, {}
        for name, prepared in calls.items():
            for _ in range(3):
                prepared.run()
            if name in ("triton_sum", "ref_triton"):
                reports[name] = autotune_report()
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                output = prepared.run()
            graph.replay()
            reference = single_expected if name.startswith("ref_") else expected
            error = ((output.float() - reference.float()).abs().max() / reference.float().abs().max()).item()
            if not error <= 0.02:
                raise RuntimeError(f"{name} at N={size}: relative error {error}; maximum is 0.02")
            graphs[name] = graph
            rows[name] = {"size": size, "variant": name, "scratch_bytes": prepared.scratch_bytes,
                          "panel_count": prepared.panel_count, "max_relative_error": error,
                          "cold_ms_rounds": [], "repeated_ms_rounds": [],
                          "kernels": launched_kernels(prepared.run), "build_report": reports.get(name, {})}
        for round_index in range(args.rounds):
            names = list(graphs)
            rng.shuffle(names)
            for name in names:
                graph = graphs[name]
                rows[name]["cold_ms_rounds"].append(event_ms(graph.replay, args.samples, flush))
                rows[name]["repeated_ms_rounds"].append(
                    wall_time(graph.replay, min_run_time=args.wall_seconds).median * 1000)
            print(f"N={size}: round {round_index + 1}/{args.rounds}", flush=True)
            data["gpu_status"].append(subprocess.check_output(
                ["nvidia-smi", "--query-gpu=uuid,utilization.gpu,memory.used,power.draw,clocks.sm", "--format=csv"],
                text=True))
        for row in rows.values():
            row["cold_ms"] = statistics.median(row["cold_ms_rounds"])
            row["repeated_ms"] = statistics.median(row["repeated_ms_rounds"])
            print(f"N={size} {row['variant']:18s} cold {row['cold_ms'] * 1000:9.2f} us "
                  f"repeated {row['repeated_ms'] * 1000:9.2f} us", flush=True)
            data["rows"].append(row)
        (args.results / "measurements.json").write_text(json.dumps(data, indent=2) + "\n")
        del calls, graphs, rows, prepared, graph, output, expected, single_expected, reference, a, b, c
        torch.cuda.empty_cache()


@triton.jit
def _add_n_panel(b, c, w, ELEMENTS: tl.constexpr, COLS: tl.constexpr,
                 INPUT_STRIDE: tl.constexpr, OUTPUT_STRIDE: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    rows, cols = offsets // COLS, offsets % COLS
    bv = tl.load(b + rows * INPUT_STRIDE + cols, offsets < ELEMENTS, other=0).to(tl.float32)
    cv = tl.load(c + rows * INPUT_STRIDE + cols, offsets < ELEMENTS, other=0).to(tl.float32)
    tl.store(w + rows * OUTPUT_STRIDE + cols, bv + cv, offsets < ELEMENTS)


if __name__ == "__main__":
    main()
