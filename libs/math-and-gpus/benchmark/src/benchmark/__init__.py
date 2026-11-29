"""Benchmark of ways to compute A @ (B + C) or A @ B + A @ C on one GPU: checks, timing, reports and plots.

A is m x k. B and C are k x n. All tensors are bf16 (DTYPE) and contiguous, so each timed GEMM is a bf16 GEMM.

An experiment script selects the variants and calls `main`. See `experiments/` in the workspace root. This package reads only the
fields of `lib._variant.Variant` and `lib._variant.PreparedVariant`. It does not import a variant family.

Method:
  dtype    bf16 for all inputs, intermediates and outputs. TF32 applies only to an fp32 matmul, and no timed call
           has one. The only fp32 matmul is the reference of the output check (reference). It is not timed, and
           it stops if torch.backends.cuda.matmul.allow_tf32 is True.
  timers   GPU elapsed time: CUDA events with cold inputs after an L2 flush (event_ms).
           Repeated wall time: Timer.blocked_autorange with no cache flush (wall_time).
           Both timers run untimed calls before collecting samples. The sweep does not condition power.
  prepare  `Variant.prepare` builds each variant before all rounds. The sweep checks its output against
           an fp32 reference. Five CUDA-event samples set the GPU sample count. Timer sets its own batch size.
  shapes   Two sweeps: square and grid (below). All timed shapes are powers of 2.
  rates    The plot subcommand shows, next to the time, the tensor-core TFLOP/s and the HBM TB/s that each
           variant gets, against the measured roofs (measure_roofs).

Needs (see the package pyproject.toml):
  torch with CUDA, triton (the kernel of the HBM read roof) and matplotlib (the plot subcommand).

Shape sweeps:
  square   m = k = n = N. Compute bound for N >= 2048.
  grid     k = n = N, for each pair of m in GRID_M and N in SIZES. The shape of a LoRA layer: m is the number
           of activation rows and N is the hidden size. m = 16 is memory bound: each output tile does little
           work for each byte of B and C.
All shapes have a k that is a multiple of 256, because the fused Triton kernels need it.
For square and for each m of grid, N = 1024 and N = 2048 put all inputs and outputs in the 50 MiB L2 of an H100.
The larger N do not.

Subcommands of `main`:
  check    Compare each variant with an fp32 reference at a few shapes that are not multiples of the tile sizes.
           Fails if an error is too large.
  sweep    Measure the roofs. Then, at each shape, prepare each variant, compare its output with an fp32
           reference, time it, and record the CUDA kernels that it launches. Writes sweep_<sweep>.json,
           sweep_<sweep>.txt and sweep_<sweep>_tables.md into the results directory, and the build artifacts
           of the variants (for example the Inductor output code) into its codegen/ directory.
           The sweep writes the three files again after each shape, so a sweep that stops keeps its finished shapes.
           Use --sweeps to run one sweep, for example one sweep for each GPU.
  plot     Read sweep_*.json in the results directory. Write times.png (time, achieved TFLOP/s and achieved
           TB/s against the measured roofs) and speedup.png, with one column for square and one column for
           each m of grid. From grid, write
           heatmap_gpu.png, heatmap_wall.png and heatmap_speedup.png (one heat map for each variant, m against
           k = n) and heatmap_sum_over_two.png (the time of each _sum variant / the time of its _two variant).
           From all sweeps, write variants_by_shape.png (the time of each variant, one line for each shape).
           For each sweep, write <sweep>_sum_vs_two_bars.png (for each shape, the time of the _sum variant and
           of the _two variant of each family, as two bars) and <sweep>_latency_lines.png (the time of each
           variant against N, one panel for A @ (B + C) and one panel for A @ B + A @ C). The grid files have
           one row for each m.
           This subcommand reads only the JSON files. It does not prepare a variant.

Layout:
  __init__.py  This text, `main` and the public names.
  shapes.py    The dtype, the shapes of the two sweeps and the inputs.
  timing.py    The timers, the measured roofs and the record of the launched kernels.
  sweeps.py    The check and sweep subcommands, the output check and the roofline model.
  report.py    The text report and the Markdown tables of a sweep.
  plots.py     The plot subcommand.

The CUDA-event timing and the output check (max_rel_err) mirror
`optimisations/202611_pairwise_distance_benchmarking/pdist_bench.py`.
"""

import argparse
from pathlib import Path

from benchmark.plots import plot
from benchmark.report import write_tables
from benchmark.shapes import BYTES_PER_ELEMENT, DTYPE, GRID_M, SIZES, SWEEPS, make_inputs
from benchmark.sweeps import (MIN_SAMPLES, ROUNDS, TOLERANCE, check, max_rel_err, model_ms, reference, sweep,
                              validate_selection)
from benchmark.timing import SETTLE_SECONDS, event_ms, launched_kernels, measure_roofs, settle, sustained_rate, wall_time
from lib._variant import Variant

__all__ = ["main", "check", "sweep", "plot", "write_tables", "validate_selection",
           "event_ms", "wall_time", "settle", "sustained_rate", "measure_roofs", "launched_kernels",
           "make_inputs", "reference", "max_rel_err", "model_ms",
           "DTYPE", "BYTES_PER_ELEMENT", "SIZES", "GRID_M", "SWEEPS",
           "TOLERANCE", "ROUNDS", "MIN_SAMPLES", "SETTLE_SECONDS"]


def main(variants: list[Variant], baseline: str, results: Path) -> None:
    """Run the command line of one experiment: the subcommand check, sweep or plot.

    variants  The variants of the experiment. Their order is the order of the tables and the plots.
    baseline  The name of the variant that the speedups are relative to.
    results   The directory that the sweep and plot subcommands write into.
    """
    validate_selection(variants, baseline)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["check", "sweep", "plot"])
    parser.add_argument("--sweeps", nargs="+", choices=list(SWEEPS), default=list(SWEEPS))
    args = parser.parse_args()
    if args.command == "check":
        check(variants)
    elif args.command == "sweep":
        for sweep_name in args.sweeps:
            sweep(sweep_name, variants, baseline, results)
    else:
        plot(results)
