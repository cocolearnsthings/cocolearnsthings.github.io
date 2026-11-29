# Results

Each experiment script in `../experiments/` writes into the directory with its name.
`experiments/postprocessing/merge_into_all_variants.py` also writes the combined reports in `all_variants/`.

| Directory | Written by | Run with |
|---|---|---|
| `all_variants/` | `experiments/all_variants.py` has 15 variants. The saved tables have 14 variants. Their `cuda_sum` and `cuda_two` rows are from `cuda_variants/`: see the `merged` entry of each `sweep_<sweep>.json`. | `./run.sh GPU_INDEX` |
| `cuda_variants/` | `experiments/cuda_variants.py` (`eager_sum`, `cuda_sum`, `cuda_two`). `experiments/postprocessing/merge_into_all_variants.py` copies its CUDA rows into `all_variants/` and writes the tables and the plots of `all_variants/` again. | `EXPERIMENT=cuda_variants ./run.sh GPU_INDEX check sweep_square sweep_grid`, then `python experiments/postprocessing/merge_into_all_variants.py` |
| `eager_vs_compiled/` | `experiments/eager_vs_compiled.py` | `EXPERIMENT=eager_vs_compiled ./run.sh GPU_INDEX` |
| `fused_comparison/` | `experiments/fused_comparison.py` | `EXPERIMENT=fused_comparison ./run.sh GPU_INDEX` |
| `triton_ir/` | `experiments/triton_ir.py` | `./run.sh GPU_INDEX ir` |
| `triton_panels/` | `experiments/triton_panels.py` (five active variants in CUDA graphs; the saved six-variant run also records the removed `two` panel experiment). | `EXPERIMENT=triton_panels ./run.sh GPU_INDEX check sweep_square plot` |
| `cuda_calibration/` | `experiments/cuda_calibration.py` | See the docstring of the script. |
| `cuda_comparison/` | `experiments/cuda_comparison.py` | `EXPERIMENT=cuda_comparison ./run.sh GPU_INDEX` |

A directory is in the repository only after its experiment has run.

## Combined runs and source versions

`all_variants/` contains 14 variants. Its first 12 variants were measured together in each original sweep.
The `cuda_sum` and `cuda_two` rows come from separate `cuda_variants/` runs.
The merge keeps the original rows, baseline, and measured roofs. The JSON `merged` records identify each source run.
CUDA-to-original-variant speedups therefore compare separate runs.
The source CUDA sweep includes an `eager_sum` control from the same run. Use that control to check changes between runs.
The generated text, tables, and plots identify the separate source runs.
The merge checks numerical errors, timing rounds, duplicate rows, and precision settings before it writes any result.
Run the reporting checks from the benchmark directory with `uv run python -m unittest discover -s tests -p test_merge_into_all_variants.py`.

`cuda_calibration/` compares CUDA, Triton, and cuBLAS within each run.
Its combined JSON retains the source hashes and configurations for each run.
The earlier square and skinny calibrations used earlier source versions; they are not exact reruns of the current checkout.
The CUDA sweep's `codegen/` files retain the CUDA sources used for its measurements.

The numeric tables embedded in the main README describe the original 12-variant runs.
The generated tables and plots in `all_variants/` contain all 14 variants.

## Files of one experiment directory

| File | Content |
|---|---|
| `sweep_<sweep>.json` | The raw data of one sweep (`square` or `grid`): one row for each variant and shape, with the GPU time and the wall time of each round, the output error, the launched CUDA kernels and the build report. |
| `sweep_<sweep>.txt` | The same data as text, one line for each variant and shape. |
| `sweep_<sweep>_tables.md` | The tables of the GPU time, the spread over the rounds and the wall time. |
| `check.txt` | The output of the `check` step: the error of each variant against the fp32 reference. |
| `codegen/` | The build artifacts of the variants. For a compiled variant, the Inductor output code of each shape. |
| `times.png`, `speedup.png` | Time, achieved rates and speedup against N, one column for each group of shapes. |
| `variants_by_shape.png` | The GPU time of each variant, one line for each shape. |
| `square_sum_vs_two_bars.png`, `grid_sum_vs_two_bars.png` | For each shape of the sweep: the GPU time of the `_sum` variant and of the `_two` variant of each family, as two bars. The grid file has one row for each m. |
| `square_latency_lines.png`, `grid_latency_lines.png` | The GPU time of each variant against N. One panel for the variants that compute `A @ (B + C)`, one panel for the variants that compute `A @ B + A @ C`. The grid file has one row for each m. |
| `heatmap_gpu.png`, `heatmap_wall.png`, `heatmap_speedup.png`, `heatmap_sum_over_two.png` | One heat map for each variant from the grid sweep: m against k = n. |
| `smi_<step>.csv`, `apps_<step>.txt` | The GPU state and the compute processes on the GPU during one step of `run.sh`. |
| `<step>.log` | The full output of one step. Git ignores these files. |

## Timing fields

New sweeps record a `timing` object with the GPU method, wall method, wall-time budget, PyTorch thread count,
and power-conditioning policy. Runs without this object use fixed-count wall timing and a settle loop.
The merge script requires equal timing settings. The report and plot commands can read either format.

- `ms` and `gpu_ms_rounds`: GPU elapsed time with cold inputs, in ms. `ms` is the median of the round medians.
- `wall_ms` and `wall_ms_rounds`: repeated wall time per call, in ms. `wall_ms` is the median of the round medians.
- `samples_per_round`: the number of GPU-event samples. It does not set the wall timer's batch size.
- `wall_measurements`: one record per round. `times_ms` contains block averages in ms per call.
  `number_per_run` is the number of calls in each block. `iqr_ms` is the interquartile range of those averages.

GPU-event measurements flush L2 before each call. Wall measurements reuse the inputs without a flush.
CPU submission overlaps GPU execution. The difference between the two measurements is not CPU overhead.
Both text and Markdown reports show variation across rounds.
