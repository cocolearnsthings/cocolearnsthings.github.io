"""The text report and the Markdown tables of one sweep."""

from collections.abc import Callable
from pathlib import Path

from benchmark.shapes import BYTES_PER_ELEMENT, SWEEPS


def write_tables(sweep_name: str, data: dict, results: Path) -> None:
    """Write sweep_<sweep>.txt (all measurements of each cell) and sweep_<sweep>_tables.md (the tables of README.md).

    `data` is the content of sweep_<sweep>.json. The order of the variants is the order of its rows.
    The tables have the shapes that `data` has rows for, so `data` can be from a sweep that did not finish.
    """
    roofs = data["roofs"]
    lines = [f"GPU {data['gpu']}, torch {data['torch']}, triton {data['triton']}, {data['time']}",
             f"dtype {data['dtype']} for all tensors. allow_tf32 {data['allow_tf32']}, "
             f"float32_matmul_precision {data['float32_matmul_precision']} (for the fp32 reference only, not timed).",
             "measured roofs: " + ", ".join(f"{name} {value:.2f}" for name, value in roofs.items()),
             f"GPU cold: GPU elapsed time with cold inputs after an L2 flush. Median [min..max] over {data['rounds']} rounds.",
             "repeated wall: elapsed time per call with repeated inputs and no flush. Median [min..max] over the rounds.",
             "CPU submission and GPU execution overlap. The difference between the two times is not CPU overhead.",
             "model: roofline time. TFLOP/s counts 2mkn (the work of A @ (B + C)). TB/s counts the compulsory bytes",
             "2(mk + 2kn + mn) of a fused kernel. The two rates use the GPU time. n: GPU samples in each round."]
    if timing := data.get("timing"):
        lines.append(f"wall timer: {timing['wall']}, minimum {timing['wall_min_run_time_s']} s per round, "
                     f"{timing['num_threads']} PyTorch threads. Power conditioning: {timing['conditioning']}.")
    provenance = []
    if merged := data.get("merged"):
        provenance = [
            f"Separate runs: {', '.join(merged['variants'])} came from {merged['from']} at {merged['time']}.",
            f"The other rows and the {data['baseline']} baseline came from the original run at {data['time']}. "
            "Comparisons between merged rows and original rows use separate runs.",
            "The reported roofs are from the original run. Model times for merged rows use the source run's roofs.",
        ]
        lines += ["", *provenance]
    shape = None
    for r in data["rows"]:
        m, k, n = r["m"], r["k"], r["n"]
        if shape != (m, k, n):
            shape = (m, k, n)
            ws_mib = (m * k + 2 * k * n + m * n) * BYTES_PER_ELEMENT / 2**20
            lines += ["", f"[{sweep_name}] m={m} k={k} n={n}  inputs + output = {ws_mib:.0f} MiB"]
        seconds = r["ms"] * 1e-3
        lines.append(f"  {r['variant']:23s} GPU cold {r['ms'] * 1e3:9.1f} [{min(r['gpu_ms_rounds']) * 1e3:9.1f}..{max(r['gpu_ms_rounds']) * 1e3:9.1f}] us"
                     f"   repeated wall {r['wall_ms'] * 1e3:9.1f} [{min(r['wall_ms_rounds']) * 1e3:9.1f}..{max(r['wall_ms_rounds']) * 1e3:9.1f}] us"
                     f"   model {r['model_ms'] * 1e3:9.1f} us"
                     f"   {2 * m * k * n / seconds / 1e12:5.0f} TFLOP/s   {(m * k + 2 * k * n + m * n) * BYTES_PER_ELEMENT / seconds / 1e12:5.2f} TB/s"
                     f"   n {r['samples_per_round']:3d}   err {r['err']:.1e}   kernels: {', '.join(r['kernels'])}"
                     + (f"   config: {r['triton_config']}" if "triton_config" in r else ""))
    (results / f"sweep_{sweep_name}.txt").write_text("\n".join(line.rstrip() for line in lines) + "\n")

    baseline = data["baseline"]
    variants = list(dict.fromkeys(r["variant"] for r in data["rows"]))
    cell_of = {(r["variant"], r["m"], r["k"], r["n"]): r for r in data["rows"]}
    us = lambda ms: f"{ms * 1e3:,.0f}" if ms >= 0.1 else f"{ms * 1e3:.1f}"

    def table(title: str, shapes: list[tuple[int, int, int]], cell: Callable[[dict, dict], str]) -> list[str]:
        out = [f"### {title}", "", "| Variant | " + " | ".join(f"k={k}" for _, k, _ in shapes) + " |", "|---|" + "---|" * len(shapes)]
        for name in variants:
            out.append(f"| `{name}` | " + " | ".join(cell(cell_of[name, *shape], cell_of[baseline, *shape]) for shape in shapes) + " |")
        return out + [""]

    md = ["GPU elapsed time uses cold inputs after an L2 flush. Repeated wall time uses the same inputs without a flush.",
          "Their difference is not CPU overhead. Spread is (max - min) / median over the round medians.", "",
          *[line for note in provenance for line in (note, "")]]
    for group, all_shapes in SWEEPS[sweep_name].items():
        shapes = [shape for shape in all_shapes if (baseline, *shape) in cell_of]
        if not shapes:
            continue
        md += table(f"{group}: GPU elapsed time with cold inputs in us (speedup over {baseline})", shapes,
                    lambda r, base: f"{us(r['ms'])} ({base['ms'] / r['ms']:.2f}x)")
        md += table(f"{group}: spread of the GPU time over the rounds, (max - min) / median", shapes,
                    lambda r, base: f"{(max(r['gpu_ms_rounds']) - min(r['gpu_ms_rounds'])) / r['ms']:.1%}")
        md += table(f"{group}: repeated wall time in us per call, no flush (speedup over {baseline})", shapes,
                    lambda r, base: f"{us(r['wall_ms'])} ({base['wall_ms'] / r['wall_ms']:.2f}x)")
        md += table(f"{group}: spread of repeated wall time over the rounds, (max - min) / median", shapes,
                    lambda r, base: f"{(max(r['wall_ms_rounds']) - min(r['wall_ms_rounds'])) / r['wall_ms']:.1%}")
    (results / f"sweep_{sweep_name}_tables.md").write_text("\n".join(md))
