"""The check and sweep subcommands: prepare each variant, check its output and time it."""

from collections.abc import Callable
from datetime import datetime
import json
import math
from pathlib import Path
import random
import statistics
import time

import torch
import triton

from benchmark.report import write_tables
from benchmark.shapes import BYTES_PER_ELEMENT, DTYPE, SWEEPS, make_inputs
from benchmark.timing import event_ms, launched_kernels, measure_roofs, wall_time
from lib._variant import KernelCost, Variant

TOLERANCE = 2e-2
ROUNDS = 5
MIN_SAMPLES = 20


def check(variants: list[Variant]) -> None:
    """Compare each variant with an fp32 reference. Raise if the relative error is not TOLERANCE or less."""
    _require_distinct_names(variants)
    for m, k, n in [(16, 1024, 1024), (1024, 1024, 2048), (100, 2048, 1000)]:
        a, b, c = make_inputs(m, k, n)
        # See the constraint on this order in `sweep`.
        ref = reference(a, b, c)
        for variant in variants:
            prepared = variant.prepare(a, b, c)
            err = max_rel_err(prepared.run, ref)
            print(f"m={m:5d} k={k:5d} n={n:5d} {variant.name:23s} max rel err {err:.2e}")
            if not err <= TOLERANCE:
                raise RuntimeError(f"{variant.name} at m={m} k={k} n={n}: max relative error {err:.2e} is not {TOLERANCE:.0e} or less")
    print("check passed")


def sweep(sweep_name: str, variants: list[Variant], baseline: str, results: Path) -> None:
    """Time and check each variant at each shape of one sweep. Write the JSON, the tables and the build artifacts.

    The JSON and the tables are complete after each shape: if the sweep stops, the files hold the finished shapes.

    Each variant is prepared and checked before timing. Each round uses a new random order of the variants.
    GPU elapsed time uses CUDA events with cold inputs. Repeated wall time uses Timer.blocked_autorange
    with the same inputs and no cache flush. The sweep does not condition power or set GPU clocks.
    """
    validate_selection(variants, baseline)
    if sweep_name not in SWEEPS:
        raise ValueError(f"unknown sweep {sweep_name!r}; supported: {list(SWEEPS)}")
    (results / "codegen").mkdir(parents=True, exist_ok=True)
    started = time.time()
    roofs = measure_roofs()
    print("measured roofs: " + ", ".join(f"{name} {value:.2f}" for name, value in roofs.items()), flush=True)
    flush = torch.empty(64 * 2**20, dtype=torch.int, device="cuda")
    rng = random.Random(0)
    rows, failures = [], []
    groups = SWEEPS[sweep_name]
    for m, k, n in (shape for shapes in groups.values() for shape in shapes):
        a, b, c = make_inputs(m, k, n)
        # Do NOT move this below the prepare of the variants. `reference` makes fp32 copies of A, B and C, which
        # are 6 times the bytes of the bf16 inputs. At a shape with a large k x n they do not fit in the GPU memory
        # next to the prepared variants. Here they are freed before a variant allocates its memory, and only the
        # m x n reference stays.
        ref = reference(a, b, c)
        print(f"[{sweep_name}] m={m} k={k} n={n}", flush=True)
        cells = {}
        for variant in variants:
            prepared = variant.prepare(a, b, c)
            shape_label = f"{k}" if len(groups) == 1 else f"m{m}_k{k}"
            for suffix, text in prepared.artifacts.items():
                (results / "codegen" / f"{variant.name}_{sweep_name}_{shape_label}{suffix}").write_text(text)
            kernel_costs = variant.kernel_costs(m, k, n)
            err = max_rel_err(prepared.run, ref)
            if not err <= TOLERANCE:
                failures.append(f"{variant.name} m={m} k={k} n={n}: error {err:.2e}")
            estimate_ms = event_ms(prepared.run, 5, flush)
            if not math.isfinite(estimate_ms) or estimate_ms <= 0:
                raise ValueError(f"{variant.name} at {(m, k, n)}: GPU estimate must be finite and positive; got {estimate_ms!r} ms")
            row = {"sweep": sweep_name, "m": m, "k": k, "n": n, "variant": variant.name,
                   "expression": variant.expression, "kernel_costs": [list(cost) for cost in kernel_costs],
                   "samples_per_round": min(max(MIN_SAMPLES, math.ceil(60 / estimate_ms)), 300),
                   "gpu_ms_rounds": [], "wall_ms_rounds": [], "wall_measurements": [],
                   "round_start_unix": [], "round_end_unix": [],
                   **prepared.build_report,
                   "model_ms": model_ms(kernel_costs, roofs), "err": err}
            rows.append(row)
            cells[variant.name] = (prepared.run, row)

        for _ in range(ROUNDS):
            order = list(cells)
            rng.shuffle(order)
            for name in order:
                run, row = cells[name]
                row["round_start_unix"].append(time.time())
                row["gpu_ms_rounds"].append(event_ms(run, row["samples_per_round"], flush))
                wall = wall_time(run, min_run_time=0.2)
                row["wall_ms_rounds"].append(wall.median * 1e3)
                row["wall_measurements"].append({"times_ms": [value * 1e3 for value in wall.times],
                                                 "number_per_run": wall.number_per_run, "iqr_ms": wall.iqr * 1e3})
                row["round_end_unix"].append(time.time())

        for name, (run, row) in cells.items():
            row["ms"] = statistics.median(row["gpu_ms_rounds"])
            row["wall_ms"] = statistics.median(row["wall_ms_rounds"])
            row["kernels"] = launched_kernels(run)
            print(f"  {name:23s} GPU cold {row['ms'] * 1e3:10.1f} us   repeated wall {row['wall_ms'] * 1e3:10.1f} us   err {row['err']:.1e}",
                  flush=True)
        # A CUDA graph and its static input buffers stay in memory until the compiler state is reset. Without the
        # reset, the buffers of all earlier shapes add up, and a later shape can run out of memory.
        del a, b, c, ref, cells, prepared, run, row
        torch.compiler.reset()
        torch.cuda.empty_cache()

        # The files are written again after each shape, so a failure at a later shape keeps the finished shapes.
        data = {"gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "triton": triton.__version__,
                "dtype": str(DTYPE), "allow_tf32": torch.backends.cuda.matmul.allow_tf32,
                "float32_matmul_precision": torch.get_float32_matmul_precision(),
                "time": datetime.now().isoformat(timespec="seconds"), "start_unix": started, "end_unix": time.time(),
                "timing": {"gpu": "cuda_event_cold_inputs_v2", "wall": "torch_timer_blocked_autorange",
                           "wall_min_run_time_s": 0.2, "num_threads": torch.get_num_threads(), "conditioning": "none"},
                "rounds": ROUNDS, "tolerance": TOLERANCE, "roofs": roofs, "baseline": baseline, "rows": rows}
        (results / f"sweep_{sweep_name}.json").write_text(json.dumps(data, indent=1))
        write_tables(sweep_name, data, results)
    if failures:
        raise RuntimeError(f"errors above the tolerance {TOLERANCE:.0e}: {failures}")


def validate_selection(variants: list[Variant], baseline: str) -> None:
    """Raise if the variants do not have distinct names, or if no variant has the name `baseline`."""
    _require_distinct_names(variants)
    names = [variant.name for variant in variants]
    if baseline not in names:
        raise ValueError(f"unknown baseline {baseline!r}; the variants of this experiment are: {names}")


def reference(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """Return A @ (B + C), computed in fp32. Raise if torch is set to use TF32 for an fp32 matmul."""
    if torch.backends.cuda.matmul.allow_tf32:
        raise RuntimeError("torch.backends.cuda.matmul.allow_tf32 is True, so the fp32 reference would be TF32 (10-bit mantissa); "
                           "set it to False and unset TORCH_ALLOW_TF32_CUBLAS_OVERRIDE")
    return a.float() @ (b.float() + c.float())


def max_rel_err(fn: Callable[[], torch.Tensor], expected: torch.Tensor) -> float:
    """Return max |out - expected| / max |expected| of one call of fn. NaN if the call leaves output memory unwritten."""
    # The free blocks of the allocator with the output size now hold NaN, so a torch.empty of that size returns NaN.
    torch.cuda.empty_cache()
    poison = [torch.full(expected.shape, math.nan, dtype=DTYPE, device="cuda") for _ in range(3)]
    del poison
    return ((fn().float() - expected).abs().max() / expected.abs().max()).item()


def model_ms(kernel_costs: list[KernelCost], roofs: dict) -> float:
    """Return the roofline time: the sum over the kernels of one call of max(compute time, HBM time).

    The compute time of a kernel is FLOPs / sustained GEMM rate. The HBM time is bytes read / read rate + bytes
    written / write rate. The model ignores L2 hits and the fixed cost of each kernel (see `Variant.kernel_costs`).
    """
    return sum(max(flops / (roofs["gemm_sustained_tflops"] * 1e12),
                   BYTES_PER_ELEMENT * (read / (roofs["hbm_read_tbps"] * 1e12) + written / (roofs["hbm_write_tbps"] * 1e12)))
               for flops, read, written in kernel_costs) * 1e3


def _require_distinct_names(variants: list[Variant]) -> None:
    if not variants:
        raise ValueError("the list of variants is empty; give the benchmark one variant or more")
    names = [variant.name for variant in variants]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ValueError(f"the variant names {duplicates} are in the list more than one time; the list is: {names}")
