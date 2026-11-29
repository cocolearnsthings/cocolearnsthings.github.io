"""The plot subcommand. It reads only the sweep_<sweep>.json files: it does not need a variant family."""

import json
import math
from pathlib import Path
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from benchmark.shapes import BYTES_PER_ELEMENT, SWEEPS


def plot(results: Path) -> None:
    """Write the plots of the sweeps that have a sweep_<sweep>.json in `results`.

    In each plot, the order of the variants is the order of the rows of the JSON file. A plot has the shapes
    that the JSON file has rows for, so the file can be from a sweep that did not finish.
    """
    files = sorted(results.glob("sweep_*.json"))
    if not files:
        raise FileNotFoundError(f"no sweep_*.json in {results}; run the sweep subcommand first")
    data_of = {f.stem.removeprefix("sweep_"): json.loads(f.read_text()) for f in files}
    for f, data in zip(files, data_of.values()):
        missing = [key for key in ("expression", "kernel_costs") if key not in data["rows"][0]]
        if "baseline" not in data or missing:
            raise ValueError(f"{f} has no baseline name or its rows have no {missing}; "
                             "an older version of the benchmark wrote it. Run the sweep subcommand again")
    plot_against_size(data_of, results)
    plot_variants_by_shape(data_of, results)
    for sweep_name in data_of:
        plot_sum_against_two(sweep_name, data_of, results)
        plot_latency_lines(sweep_name, data_of, results)
    if "grid" in data_of:
        data = data_of["grid"]
        run_note = _merged_run_note({"grid": data})
        gpus, baseline, variants = data["gpu"], data["baseline"], _variants_in_row_order(data)
        row_of = {(r["variant"], r["m"], r["k"]): r for r in data["rows"]}
        cells = sorted({(r["m"], r["k"]) for r in data["rows"]})
        each_variant = lambda value: {name: {cell: value(row_of[name, *cell], row_of[baseline, *cell]) for cell in cells}
                                      for name in variants}
        plot_heatmaps(results / "heatmap_gpu.png", f"GPU elapsed time (us), cold inputs, {gpus}",
                      each_variant(lambda r, base: r["ms"] * 1e3), is_ratio=False, run_note=run_note)
        plot_heatmaps(results / "heatmap_wall.png", f"Repeated wall time (us/call), no flush, {gpus}",
                      each_variant(lambda r, base: r["wall_ms"] * 1e3), is_ratio=False, run_note=run_note)
        plot_heatmaps(results / "heatmap_speedup.png",
                      f"GPU-time speedup over {baseline} (above 1: faster than {baseline}), {gpus}",
                      each_variant(lambda r, base: base["ms"] / r["ms"]), is_ratio=True, run_note=run_note)
        sum_of_two = {two: two.replace("_two", "_sum") for two in variants
                      if "_two" in two and two.replace("_two", "_sum") in variants}
        if sum_of_two:
            plot_heatmaps(results / "heatmap_sum_over_two.png",
                          f"GPU time of A @ (B + C) / GPU time of A @ B + A @ C (below 1: A @ (B + C) is faster), {gpus}",
                          {f"{sum_name} / {two}": {cell: row_of[sum_name, *cell]["ms"] / row_of[two, *cell]["ms"] for cell in cells}
                           for two, sum_name in sum_of_two.items()}, is_ratio=True, run_note=run_note)


def plot_against_size(data_of: dict[str, dict], results: Path) -> None:
    """Write times.png and speedup.png: one column for each group of shapes, with N = k = n on the x axis.

    times.png has three rows for each group: the time, the achieved tensor-core rate and the achieved HBM rate
    of each variant. The two rates count the work that the variant executes (see `Variant.kernel_costs`).
    Each rate row shows the measured roofs of the sweep of the group. speedup.png is the time of the baseline /
    the time of each variant.

    A variant has the color and the marker of its position in the variant list, and the line style of its
    expression: A @ (B + C) solid, A @ B + A @ C dashed.
    """
    groups = _measured_groups(data_of)
    line_styles = {"sum": "-", "two": "--"}
    # 20 colors and 7 markers: the pair of color and marker is different for each of the first 140 variants.
    colors = [plt.get_cmap("tab20")(index) for index in [*range(0, 20, 2), *range(1, 20, 2)]]
    markers = ["o", "s", "^", "D", "v", "P", "X"]

    # Each panel kind: y label, y value of a row (base is the baseline row of the same shape), roofs to draw.
    panels = {
        "time": ("GPU elapsed time (us), cold inputs", lambda r, base: r["ms"] * 1e3, {}),
        "tflops": ("executed tensor-core TFLOP/s", lambda r, base: sum(c[0] for c in r["kernel_costs"]) / r["ms"] / 1e9,
                   {"gemm_burst_tflops": "cuBLAS GEMM roof, first 0.5 s after idle",
                    "gemm_sustained_tflops": "cuBLAS GEMM roof, continuous load (700 W limit)"}),
        "tbps": ("compulsory HBM traffic TB/s",
                 lambda r, base: BYTES_PER_ELEMENT * sum(c[1] + c[2] for c in r["kernel_costs"]) / r["ms"] / 1e9,
                 {"hbm_read_tbps": "HBM read roof", "hbm_copy_tbps": "HBM copy roof (read and write)"}),
        "speedup": ("speedup over {baseline} (higher is faster)", lambda r, base: base["ms"] / r["ms"], {}),
    }
    for file_name, kinds in [("times", ["time", "tflops", "tbps"]), ("speedup", ["speedup"])]:
        fig, axes = plt.subplots(len(kinds), len(groups), figsize=(5.5 * len(groups) + 2.6, 5 * len(kinds)), squeeze=False)
        for column, (sweep_name, group, shapes) in enumerate(groups):
            data = data_of[sweep_name]
            sub = [r for r in data["rows"] if (r["m"], r["k"], r["n"]) in shapes]
            sizes = sorted({r["k"] for r in sub})
            base = {r["k"]: r for r in sub if r["variant"] == data["baseline"]}
            # The sizes where A, B, C and the output fit together in the 50 MiB L2.
            l2_sizes = [r["k"] for r in base.values()
                        if (r["m"] * r["k"] + 2 * r["k"] * r["n"] + r["m"] * r["n"]) * BYTES_PER_ELEMENT <= 50 * 2**20]
            for ax, kind in zip(axes[:, column], kinds):
                ylabel, value, roof_labels = panels[kind]
                for index, name in enumerate(_variants_in_row_order(data)):
                    pts = sorted((r["k"], value(r, base[r["k"]]), r["expression"]) for r in sub if r["variant"] == name)
                    ax.plot([s for s, _, _ in pts], [y for _, y, _ in pts], color=colors[index % len(colors)],
                            linestyle=line_styles[pts[0][2]], marker=markers[index % len(markers)], label=name)
                if l2_sizes:
                    ax.axvspan(sizes[0] / 1.3, max(l2_sizes) * 1.3, color="green", alpha=0.08, label="fits in L2")
                roof_lines = [ax.axhline(data["roofs"][key], color="black", linewidth=1.2, linestyle=ls,
                                         label=f"{label}: {data['roofs'][key]:.3g}")
                              for (key, label), ls in zip(roof_labels.items(), ["--", "-"])]
                ax.set_xscale("log", base=2)
                ax.set_xticks(sizes, [str(s) for s in sizes])
                ax.set_xlabel("N = k = n")
                ax.set_ylabel(ylabel.format(baseline=data["baseline"]))
                if kind == "time":
                    ax.set_yscale("log")
                elif kind == "speedup":
                    ax.axhline(1, color="black", linewidth=0.8)
                else:
                    ax.set_ylim(bottom=0)
                    ax.legend(handles=roof_lines, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12))
                ax.set_title(f"{sweep_name}: {group}")
                ax.grid(True, which="both", alpha=0.3)
        # One legend for the figure. Two sweeps of one results directory can have different variants.
        entries = {label: handle for ax in axes[0] for handle, label in zip(*ax.get_legend_handles_labels())}
        fig.legend(entries.values(), entries.keys(), fontsize=8, loc="upper right", bbox_to_anchor=(1.0, 0.95))
        gpus = sorted({data["gpu"] for data in data_of.values()})
        fig.suptitle(f"A @ (B + C) vs A @ B + A @ C, {data_of[groups[0][0]]['dtype'].removeprefix('torch.')}, {', '.join(gpus)}"
                     + _merged_run_note(data_of))
        fig.tight_layout(rect=(0, 0, 1 - 2.6 / fig.get_figwidth(), 0.98))
        fig.savefig(results / f"{file_name}.png", dpi=120)
        print(f"wrote {results / f'{file_name}.png'}")


def plot_variants_by_shape(data_of: dict[str, dict], results: Path) -> None:
    """Write variants_by_shape.png: the GPU time of each variant, one panel for each group of shapes, one line for each shape."""
    panels = _measured_groups(data_of)
    fig, axes = plt.subplots(len(panels), 1, figsize=(14, 4.6 * len(panels)), squeeze=False)
    for ax, (sweep_name, group, shapes) in zip(axes[:, 0], panels):
        variants = _variants_in_row_order(data_of[sweep_name])
        ms_of = {(r["variant"], r["m"], r["k"], r["n"]): r["ms"] for r in data_of[sweep_name]["rows"]}
        for index, shape in enumerate(shapes):
            ax.plot(range(len(variants)), [ms_of[name, *shape] * 1e3 for name in variants], marker="o", linewidth=2,
                    color=plt.get_cmap("viridis_r")(0.1 + 0.85 * index / max(1, len(shapes) - 1)), label=f"k = {shape[1]}")
        ax.set_xticks(range(len(variants)), variants, rotation=30, ha="right", fontsize=8)
        ax.set_yscale("log")
        ax.set_ylabel("GPU elapsed time (us), cold inputs")
        ax.set_title(f"{sweep_name}: {group}")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.0, 0.5))
    if run_note := _merged_run_note(data_of):
        fig.suptitle(run_note.lstrip())
    fig.tight_layout()
    fig.savefig(results / "variants_by_shape.png", dpi=110)
    print(f"wrote {results / 'variants_by_shape.png'}")


def plot_sum_against_two(sweep_name: str, data_of: dict[str, dict], results: Path) -> None:
    """Write <sweep>_sum_vs_two_bars.png: for each shape of the sweep, the GPU time of each family that has a
    _sum variant and a _two variant, as two bars side by side. One row for each group of shapes."""
    data = data_of[sweep_name]
    variants = _variants_in_row_order(data)
    pairs = [(name, name.replace("_sum", "_two")) for name in variants
             if "_sum" in name and name.replace("_sum", "_two") in variants]
    if not pairs:
        return
    us_of = {(r["variant"], r["m"], r["k"], r["n"]): r["ms"] * 1e3 for r in data["rows"]}
    groups = [(group, shapes) for name, group, shapes in _measured_groups(data_of) if name == sweep_name]
    columns = max(len(shapes) for _, shapes in groups)
    bars = [("A @ (B + C)  (_sum)", "C0", -0.2, 0), ("A @ B + A @ C  (_two)", "C1", 0.2, 1)]
    fig, axes = plt.subplots(len(groups), columns, figsize=(4.4 * columns, 0.6 + 4.6 * len(groups)), squeeze=False,
                             layout="constrained")
    for row, (group, shapes) in zip(axes, groups):
        for ax in row[len(shapes):]:
            ax.set_visible(False)
        for ax, shape in zip(row, shapes):
            for label, color, offset, member in bars:
                values = [us_of[pair[member], *shape] for pair in pairs]
                drawn = ax.bar([x + offset for x in range(len(pairs))], values, width=0.38, color=color, label=label)
                ax.bar_label(drawn, labels=[f"{v:,.0f}" if v >= 100 else f"{v:.1f}" for v in values], fontsize=7, padding=2)
            ax.set_xticks(range(len(pairs)), [sum_name.replace("_sum", "") for sum_name, _ in pairs], rotation=20, ha="right")
            ax.set_title(f"m = {shape[0]}, k = n = {shape[1]}")
            ax.set_ylabel("GPU elapsed time (us), cold inputs")
            ax.margins(y=0.1)
            ax.grid(True, axis="y", alpha=0.3)
            ax.set_axisbelow(True)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=2, fontsize=10)
    fig.suptitle(f"{sweep_name} sweep: A @ (B + C) against A @ B + A @ C in each family, {data['gpu']}. "
                 "Each panel has its own y scale." + _merged_run_note({sweep_name: data}))
    fig.savefig(results / f"{sweep_name}_sum_vs_two_bars.png", dpi=110)
    print(f"wrote {results / f'{sweep_name}_sum_vs_two_bars.png'}")


def plot_latency_lines(sweep_name: str, data_of: dict[str, dict], results: Path) -> None:
    """Write <sweep>_latency_lines.png: the GPU time of each variant against N = k = n. One row for each group of
    shapes, with one panel for the variants that compute A @ (B + C) and one panel for the variants that compute
    A @ B + A @ C."""
    data = data_of[sweep_name]
    variants = _variants_in_row_order(data)
    expression_of = {r["variant"]: r["expression"] for r in data["rows"]}
    us_of = {(r["variant"], r["m"], r["k"], r["n"]): r["ms"] * 1e3 for r in data["rows"]}
    groups = [(group, shapes) for name, group, shapes in _measured_groups(data_of) if name == sweep_name]
    # A _sum variant and its _two variant have the same color and marker in the two panels.
    families = list(dict.fromkeys(name.replace("_sum", "").replace("_two", "") for name in variants))
    markers = ["o", "s", "^", "D", "v", "P", "X", "*", "<", ">"]
    panels = [("sum", "A @ (B + C)"), ("two", "A @ B + A @ C")]
    fig, axes = plt.subplots(len(groups), len(panels), figsize=(8 * len(panels), 0.4 + 5.6 * len(groups)), squeeze=False,
                             sharey="row", layout="constrained")
    for row, (group, shapes) in zip(axes, groups):
        sizes = [shape[1] for shape in shapes]
        for ax, (expression, title) in zip(row, panels):
            for name in variants:
                if expression_of[name] != expression:
                    continue
                family = families.index(name.replace("_sum", "").replace("_two", ""))
                ax.plot(sizes, [us_of[name, *shape] for shape in shapes], color=f"C{family % 10}",
                        marker=markers[family % len(markers)], linewidth=2, markersize=7, label=name)
            ax.set_xscale("log", base=2)
            ax.set_yscale("log")
            ax.set_xticks(sizes, [str(size) for size in sizes])
            ax.set_xlabel("N = k = n")
            ax.set_title(f"{group}: variants that compute {title}")
            ax.grid(True, which="both", alpha=0.3)
            ax.legend(fontsize=9, loc="upper left")
            ax.tick_params(labelleft=True)
        row[0].set_ylabel("GPU elapsed time (us), cold inputs")
    fig.suptitle(f"{sweep_name} sweep: GPU elapsed time with cold inputs against N, {data['gpu']}. The two panels of a row have the same y scale."
                 + _merged_run_note({sweep_name: data}))
    fig.savefig(results / f"{sweep_name}_latency_lines.png", dpi=110)
    print(f"wrote {results / f'{sweep_name}_latency_lines.png'}")


def plot_heatmaps(file: Path, title: str, panels: dict[str, dict[tuple[int, int], float]], is_ratio: bool,
                  run_note: str) -> None:
    """Write one heat map for each panel from the grid sweep: m on the y axis, k = n on the x axis.

    panels is the value of each (m, k = n) cell, for each panel title. A cell with no value is blank. All heat maps of
    one file use one log color scale, so a color is the same value in each panel. The scale of a ratio has its neutral midpoint at 1.
    """
    logs = {name: {cell: math.log10(v) for cell, v in values.items()} for name, values in panels.items()}
    all_logs = [v for values in logs.values() for v in values.values()]
    cells = next(iter(panels.values()))
    grid_m, grid_k = sorted({m for m, _ in cells}), sorted({k for _, k in cells})
    if is_ratio:
        # A scale of 1.1x or more, so a file where each ratio is 1 (the baseline only) has a color scale.
        limit = max(max(abs(v) for v in all_logs), math.log10(1.1))
        cmap, low, high = "RdBu", -limit, limit
    else:
        cmap, low, high = "Blues", min(all_logs), max(max(all_logs), min(all_logs) + math.log10(1.1))
    columns = min(5, len(panels))
    rows = math.ceil(len(panels) / columns)
    fig, axes = plt.subplots(rows, columns, figsize=(max(4.4 * columns, 9), 4.5 * rows), squeeze=False, layout="constrained")
    for ax in axes.flat[len(panels):]:
        ax.set_visible(False)
    for ax, (name, values) in zip(axes.flat, panels.items()):
        image = ax.imshow([[logs[name].get((m, k), math.nan) for k in grid_k] for m in grid_m],
                          cmap=cmap, vmin=low, vmax=high, origin="lower", aspect="auto")
        for row, m in enumerate(grid_m):
            for column, k in enumerate(grid_k):
                if (m, k) not in values:
                    continue
                v = values[m, k]
                text = f"{v:.2f}x" if is_ratio else (f"{v:,.0f}" if v >= 100 else f"{v:.1f}")
                shade = (logs[name][m, k] - low) / (high - low)
                dark_cell = abs(shade - 0.5) > 0.3 if is_ratio else shade > 0.55
                ax.text(column, row, text, ha="center", va="center", fontsize=8, color="white" if dark_cell else "black")
        ax.set_xticks(range(len(grid_k)), [str(k) for k in grid_k])
        ax.set_yticks(range(len(grid_m)), [str(m) for m in grid_m])
        ax.set_xlabel("k = n")
        ax.set_ylabel("m")
        ax.set_title(name, fontsize=10)
    tick_values = ([0.1, 0.125, 0.2, 0.25, 0.33, 0.5, 0.67, 1, 1.5, 2, 3, 4, 5, 8, 10] if is_ratio
                   else [mantissa * 10 ** exponent for exponent in range(7) for mantissa in (1, 2, 5)])
    ticks = [math.log10(t) for t in tick_values if low <= math.log10(t) <= high]
    bar = fig.colorbar(image, ax=axes, ticks=ticks, fraction=0.02)
    bar.ax.set_yticklabels([f"{10 ** t:g}x" if is_ratio else f"{10 ** t:,.0f} us" for t in ticks])
    fig.suptitle(f"{title}. Log color scale." + run_note, wrap=True)
    fig.savefig(file, dpi=110)
    print(f"wrote {file}")


def _merged_run_note(data_of: dict[str, dict]) -> str:
    notes = []
    for sweep_name, data in data_of.items():
        if merged := data.get("merged"):
            notes.append(textwrap.fill(
                f"{sweep_name}: {', '.join(merged['variants'])} from {merged['from']} at {merged['time']}; "
                f"{data['baseline']} and other rows from {data['time']}.",
                width=120, break_long_words=False, break_on_hyphens=False,
            ))
    if not notes:
        return ""
    return ("\nSeparate runs: merged rows and other variants were measured independently. "
            "Roof lines use the original run.\n" + "\n".join(notes))


def _measured_groups(data_of: dict[str, dict]) -> list[tuple[str, str, list[tuple[int, int, int]]]]:
    """Return (sweep name, group title, measured shapes) of each group of SWEEPS that has one measured shape or more."""
    unknown = sorted(set(data_of) - set(SWEEPS))
    if unknown:
        raise ValueError(f"the results directory has sweep_<sweep>.json for the unknown sweeps {unknown}; "
                         f"supported: {list(SWEEPS)}. Delete the files of the unknown sweeps")
    measured = {sweep_name: {(r["m"], r["k"], r["n"]) for r in data["rows"]} for sweep_name, data in data_of.items()}
    groups = [(sweep_name, group, [shape for shape in shapes if shape in measured[sweep_name]])
              for sweep_name, sweep_groups in SWEEPS.items() if sweep_name in data_of for group, shapes in sweep_groups.items()]
    return [group for group in groups if group[2]]


def _variants_in_row_order(data: dict) -> list[str]:
    return list(dict.fromkeys(r["variant"] for r in data["rows"]))
