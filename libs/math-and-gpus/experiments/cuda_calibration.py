"""Measure the cost of fusion against matching plain-GEMM kernels.

Mirrors `benchmark.sweeps` for timing and random order.
Run: uv run python experiments/cuda_calibration.py --shapes 4096,4096,4096 16,4096,4096
The report includes fixed-config pairs and independently tuned pairs.
"""

import argparse
import functools
import hashlib
import json
import random
import statistics
from pathlib import Path

import torch

from benchmark import ROUNDS, TOLERANCE, event_ms, launched_kernels, make_inputs, max_rel_err, wall_time
from lib.cuda_fused import CONFIGS, config_details, cuda_matmul, prepare_matmul, ref_cuda
from lib.triton_fused import (MODE_SINGLE, MODE_SUM, MODE_TWO, autotune_report, launch_with_config,
                              triton_matmul, triton_sum, triton_two)


def main() -> None:
    """Check and time fixed and tuned kernels. Write the rows after each shape."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shapes", nargs="+", default=["4096,4096,4096", "16,4096,4096"])
    parser.add_argument("--fixed-config", choices=CONFIGS,
                        help="Use this tile for fixed pairs. Otherwise use the selected CUDA sum tile at each shape.")
    parser.add_argument("--results", type=Path, default=Path(__file__).resolve().parents[1] / "results/cuda_calibration")
    args = parser.parse_args()
    shapes = []
    for value in args.shapes:
        try:
            m, k, n = (int(part) for part in value.split(","))
        except ValueError:
            parser.error(f"invalid shape {value!r}; use positive M,K,N integers")
        if min(m, k, n) <= 0 or k % 256 or n % 8:
            parser.error(f"invalid shape {value!r}; M must be positive, K a multiple of 256, N a multiple of 8")
        shapes.append((m, k, n))
    if len(set(shapes)) != len(shapes):
        parser.error(f"shapes must be distinct; got {args.shapes}")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        raise RuntimeError("CUDA calibration needs an sm90 GPU; select one with CUDA_VISIBLE_DEVICES")
    if torch.backends.cuda.matmul.allow_tf32:
        raise RuntimeError("FP32 checks need TF32 disabled; unset TORCH_ALLOW_TF32_CUBLAS_OVERRIDE")
    args.results.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[1]
    source_hashes = {name: hashlib.sha256((root / name).read_bytes()).hexdigest()
                     for name in ("lib/cuda_fused/src/lib/cuda_fused/fused_sum.cu", "lib/cuda_fused/src/lib/cuda_fused/__init__.py",
                                  "lib/triton_fused/src/lib/triton_fused/__init__.py", "experiments/cuda_calibration.py")}
    source_hashes.update({str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
                          for path in (root / "lib/cuda_fused/src/lib/cuda_fused").glob("*.cuh")})
    flush = torch.empty(64 * 2**20, dtype=torch.int, device="cuda")
    gpu_uuid = str(torch.cuda.get_device_properties(0).uuid)
    rows = []
    rng = random.Random(0)
    for m, k, n in shapes:
        a, b, c = make_inputs(m, k, n)
        expected_single = a.float() @ b.float()
        expected_sum = a.float() @ (b + c).float()
        expected_two = expected_single + a.float() @ c.float()
        expected = {"single": expected_single, "sum": expected_sum, "two": expected_two}
        cuda_single = prepare_matmul(a, b, None, mode="single")
        cuda_sum = prepare_matmul(a, b, c, mode="sum")
        cuda_dual = prepare_matmul(a, b, c, mode="two")
        triton_fused = triton_sum.prepare(a, b, c)
        triton_dual = triton_two.prepare(a, b, c)
        triton_reference = functools.partial(triton_matmul, a, b, None, mode=MODE_SINGLE)
        triton_reference()
        triton_reference_report = autotune_report()

        fixed_config = args.fixed_config or cuda_sum.build_report["cuda_config"]
        fixed_details = config_details(fixed_config)
        bm, bn, bk = fixed_details["cuda_tile"]
        triton_config = {"BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_K": bk, "GROUP_M": 8,
                         "num_warps": fixed_details["cuda_threads"] // 32,
                         "num_stages": fixed_details["cuda_stages"]}

        def fixed_triton(mode: int) -> torch.Tensor:
            out = torch.empty((m, n), device=a.device, dtype=a.dtype)
            launch_with_config(a, b, c, out, mode, triton_config)
            return out

        fixed_triton(MODE_SINGLE)
        fixed_triton(MODE_SUM)
        fixed_triton(MODE_TWO)
        calls = {
            "eager_sum": (lambda: a @ (b + c), "sum", {}),
            "ref_cublas": (lambda: a @ b, "single", {}),
            "ref_cuda_fixed": (functools.partial(ref_cuda, a, b, config=fixed_config), "single",
                               {"cuda_config": fixed_config, **fixed_details}),
            "cuda_sum_fixed": (functools.partial(cuda_matmul, a, b, c, mode="sum", config=fixed_config), "sum",
                               {"cuda_config": fixed_config, **fixed_details}),
            "cuda_two_fixed": (functools.partial(cuda_matmul, a, b, c, mode="two", config=fixed_config), "two",
                               {"cuda_config": fixed_config, **fixed_details}),
            "ref_triton_fixed": (functools.partial(fixed_triton, MODE_SINGLE), "single",
                                 {"triton_config": triton_config}),
            "triton_sum_fixed": (functools.partial(fixed_triton, MODE_SUM), "sum",
                                 {"triton_config": triton_config}),
            "triton_two_fixed": (functools.partial(fixed_triton, MODE_TWO), "two",
                                 {"triton_config": triton_config}),
            "ref_cuda_tuned": (cuda_single.run, "single", cuda_single.build_report),
            "cuda_sum_tuned": (cuda_sum.run, "sum", cuda_sum.build_report),
            "cuda_two_tuned": (cuda_dual.run, "two", cuda_dual.build_report),
            "ref_triton_tuned": (triton_reference, "single", triton_reference_report),
            "triton_sum_tuned": (triton_fused.run, "sum", triton_fused.build_report),
            "triton_two_tuned": (triton_dual.run, "two", triton_dual.build_report),
        }
        cells = {}
        for name, (run, expression, metadata) in calls.items():
            run()
            err = max_rel_err(run, expected[expression])
            if not err <= TOLERANCE:
                raise RuntimeError(f"{name} at {(m, k, n)}: relative error {err}; maximum {TOLERANCE}")
            cells[name] = {"variant": name, "m": m, "k": k, "n": n, "expression": expression,
                           "gpu_uuid": gpu_uuid,
                           "err": err, "gpu_ms_rounds": [], "wall_ms_rounds": [], "wall_measurements": [], **metadata}
        for _ in range(ROUNDS):
            order = list(calls)
            rng.shuffle(order)
            for name in order:
                run = calls[name][0]
                cells[name]["gpu_ms_rounds"].append(event_ms(run, 30, flush))
                wall = wall_time(run, min_run_time=0.2)
                cells[name]["wall_ms_rounds"].append(wall.median * 1e3)
                cells[name]["wall_measurements"].append({"times_ms": [value * 1e3 for value in wall.times],
                                                        "number_per_run": wall.number_per_run, "iqr_ms": wall.iqr * 1e3})
        for name, row in cells.items():
            row["ms"] = statistics.median(row["gpu_ms_rounds"])
            row["wall_ms"] = statistics.median(row["wall_ms_rounds"])
            row["kernels"] = launched_kernels(calls[name][0])
            print(f"{m=}, {k=}, {n=}: {name:22s} {row['ms'] * 1000:10.2f} us", flush=True)
            rows.append(row)
        data = {"gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "rounds": ROUNDS,
                "timing": {"gpu": "cuda_event_cold_inputs_v2", "wall": "torch_timer_blocked_autorange",
                           "wall_min_run_time_s": 0.2, "num_threads": torch.get_num_threads(), "conditioning": "none"},
                "fixed_config": args.fixed_config, "source_sha256": source_hashes, "rows": rows}
        (args.results / "calibration.json").write_text(json.dumps(data, indent=2) + "\n")
        table = ["# CUDA fusion calibration", "", "GPU elapsed times use cold inputs after an L2 flush.",
                 "Repeated wall times use Timer.blocked_autorange with no flush. Their difference is not CPU overhead.",
                 "The reference computes A @ B only. Its time is a calibration, not an expression speedup.",
                 "Sum rounds B+C to BF16 before multiplication. Two performs two BF16 matrix products with FP32 accumulation.", "",
                 "| M | K | N | Variant | GPU cold us | Repeated wall us |", "|---|---|---|---|---:|---:|"]
        table.extend(f"| {r['m']} | {r['k']} | {r['n']} | {r['variant']} | {r['ms'] * 1000:.2f} | "
                     f"{r['wall_ms'] * 1000:.2f} |" for r in rows)
        (args.results / "calibration.md").write_text("\n".join(table) + "\n")
        del calls, cells, cuda_single, cuda_sum, cuda_dual, triton_fused, triton_dual, triton_reference, run
        del a, b, c, expected_single, expected_sum, expected_two, expected
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
