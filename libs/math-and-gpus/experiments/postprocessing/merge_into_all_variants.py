"""Copy validated CUDA results into results/all_variants/. Write the tables and plots again.

Use this script when only the CUDA variants were measured again. The other rows stay.
The merged JSON records the source file, time and measured roofs. CUDA speedups use
an original baseline from a separate run. The script prints the baseline change.
All sweeps must pass validation before the script writes any result file.

Run from the benchmark directory: uv run python experiments/postprocessing/merge_into_all_variants.py
"""
import json
import math
import statistics
from pathlib import Path

import benchmark

MERGED = ["cuda_sum", "cuda_two"]
INSERT_AFTER = "triton_two"


def main(results: Path) -> None:
    """Validate all CUDA sweeps, merge their rows, and write the reports."""
    merged = {}
    for sweep_name in benchmark.SWEEPS:
        source = json.loads((results / "cuda_variants" / f"sweep_{sweep_name}.json").read_text())
        target = json.loads((results / "all_variants" / f"sweep_{sweep_name}.json").read_text())
        merged[sweep_name] = merge_sweep(sweep_name, source, target)
    for sweep_name, data in merged.items():
        (results / "all_variants" / f"sweep_{sweep_name}.json").write_text(json.dumps(data, indent=1))
        benchmark.write_tables(sweep_name, data, results / "all_variants")
    benchmark.plot(results / "all_variants")


def merge_sweep(sweep_name: str, source: dict, target: dict) -> dict:
    """Return a validated merged sweep. Keep the input records unchanged."""
    if source.get("timing") != target.get("timing"):
        raise ValueError(f"{sweep_name}: timing methods differ: {source.get('timing')!r} in cuda_variants and "
                         f"{target.get('timing')!r} in all_variants; run both sweeps with the same timing settings")
    for key in ("gpu", "torch", "triton", "dtype", "allow_tf32", "float32_matmul_precision",
                "rounds", "tolerance", "baseline"):
        if source[key] != target[key]:
            raise ValueError(f"{sweep_name}: {key} is {source[key]!r} in cuda_variants and {target[key]!r} in "
                             "all_variants; the rows of the two runs are not comparable")
    _validate_rows(f"{sweep_name}/cuda_variants", source)
    _validate_rows(f"{sweep_name}/all_variants", target)
    shape_of = lambda row: (row["m"], row["k"], row["n"])
    source_of = {(row["variant"], *shape_of(row)): row for row in source["rows"]}
    kept = [row for row in target["rows"] if row["variant"] not in MERGED]
    shapes = list(dict.fromkeys(shape_of(row) for row in kept))
    required = [*MERGED, target["baseline"]]
    missing = [(name, *shape) for shape in shapes for name in required if (name, *shape) not in source_of]
    if missing:
        raise ValueError(f"{sweep_name}: cuda_variants has no row for {missing}; run its sweep to the end first")
    rows = []
    for row in kept:
        rows.append(row)
        if row["variant"] == INSERT_AFTER:
            rows += [source_of[name, *shape_of(row)] for name in MERGED]
        if row["variant"] == target["baseline"]:
            again = source_of[row["variant"], *shape_of(row)]["ms"]
            print(f"[{sweep_name}] m={row['m']:5d} k={row['k']:5d} n={row['n']:5d} {row['variant']}: "
                  f"{row['ms'] * 1e3:9.1f} us in all_variants, {again * 1e3:9.1f} us in cuda_variants "
                  f"({again / row['ms'] - 1:+.1%})")
    if len(rows) != len(kept) + len(MERGED) * len(shapes):
        raise ValueError(f"{sweep_name}: all_variants has a shape with no {INSERT_AFTER} row; "
                         "set INSERT_AFTER to a variant that each shape has")
    return {**target, "rows": rows,
            "merged": {"variants": MERGED, "from": f"results/cuda_variants/sweep_{sweep_name}.json",
                       "time": source["time"], "roofs": source["roofs"]}}


def _validate_rows(label: str, data: dict) -> None:
    tolerance, rounds = data["tolerance"], data["rounds"]
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError(f"{label}: tolerance {tolerance!r} must be finite and nonnegative")
    if not isinstance(rounds, int) or rounds < 1:
        raise ValueError(f"{label}: rounds {rounds!r} must be a positive integer")
    if not data["rows"]:
        raise ValueError(f"{label}: rows are empty; run the sweep to the end first")
    seen = set()
    for row in data["rows"]:
        key = (row["variant"], row["m"], row["k"], row["n"])
        if key in seen:
            raise ValueError(f"{label}: duplicate row {key}")
        seen.add(key)
        error = row["err"]
        if not math.isfinite(error) or not 0 <= error <= tolerance:
            raise ValueError(f"{label}: {key} error {error!r} must be finite and between 0 and {tolerance}")
        for field, aggregate in (("gpu_ms_rounds", "ms"), ("wall_ms_rounds", "wall_ms")):
            values = row[field]
            if len(values) != rounds:
                raise ValueError(f"{label}: {key} has {len(values)} values in {field}; expected {rounds}")
            if any(not math.isfinite(value) or value <= 0 for value in values):
                raise ValueError(f"{label}: {key} {field} contains invalid times {values!r}; expected finite positive times")
            if row[aggregate] != statistics.median(values):
                raise ValueError(f"{label}: {key} {aggregate} is {row[aggregate]!r}; expected the median of {field}")
    for _, m, k, n in seen:
        if (data["baseline"], m, k, n) not in seen:
            raise ValueError(f"{label}: no {data['baseline']} baseline row for {(m, k, n)}")


if __name__ == "__main__":
    main(Path(__file__).resolve().parents[2] / "results")
