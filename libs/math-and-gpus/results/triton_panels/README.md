# Triton/cuBLAS panel results

This saved run compares six variants on an NVIDIA H100 80 GB.
Its source is commit `97e8b2aba369a70d4f7763f9ad0b1aaf216fadaf`.
The active experiment has five variants and retains only the sum panel schedule.
The `two` panel rows remain as measured evidence of no clear improvement.
Every variant replays a CUDA graph with fixed input addresses and no input copies.
The panel variants use 1024-column panels and two buffer slots.
The source and commands are in the [package README](../../lib/triton_fused/README.md).

Five rounds use shuffled variant order. Cold CUDA-event measurements flush L2
before each call. Repeated wall measurements use the same inputs without a flush.
The run does not fix clocks or power. The [full tables](sweep_square_tables.md)
include both times and the spread over rounds.

At M=K=N=8192, repeated wall times are:

| Expression | Eager graph | Fused Triton graph | Panel graph |
|---|---:|---:|---:|
| `sum` | 1.751 ms | 2.857 ms | 1.682 ms |
| `two` | 3.376 ms | 3.359 ms | 3.350 ms |

The `sum` panel time is 4.0% below eager and 41.1% below fused Triton in this run.
The `two` difference is smaller than the variation over rounds.
Neither panel variant has a consistent advantage over eager across all sizes.
At 2048, both panel variants are slower. At 16384, the `sum` panel time is
13.500 ms against eager's 13.410 ms. The fixed panel width needs shape-specific tuning.

The sum panel schedule uses HBM-backed global memory for W, as eager does.
It can start GEMM before the whole B+C matrix is ready and overlap later panel
adds with GEMM. Its scratch buffers are smaller than a full intermediate.
Panel width also changes the cuBLAS kernel selection. All controls used graphs,
so graph submission alone does not explain the improvement over eager.
See the [serial/overlap control and interpretation](../../lib/triton_fused/README.md#why-it-can-improve-sum).

The `two` panel schedule overlaps output addition with later GEMMs.
It does not remove a repeated B+C addition, because that expression has none.
It rounds both product panels to BF16 before addition, as eager does.
The fused `triton_two` uses one FP32 accumulator instead.

All 30 sweep outputs passed the FP32 reference check.
The largest normalized maximum absolute error was 0.00472; the limit was 0.02.
The check command also passed all 18 variant/shape cases.
Tests at that commit covered partial panels, changing inputs, graph replay, buffer lifetime,
non-default streams, invalid inputs, and the BF16 rounding difference.

| File | Content |
|---|---|
| `sweep_square.json` | Raw timings, errors, kernel names, and build reports. |
| `sweep_square.txt` | Text report with the serial roofline estimates. |
| `sweep_square_tables.md` | Times and variation across rounds. |
| `source_snapshot.json` | GPU UUID and hashes of the source files saved with these results. |

The panel cost model sums separate kernel costs. It does not model stream overlap
or L2 reuse. Use the measured times to compare schedules.

To measure the five active variants from `optimisations/202610_GEMM_benchmarking`:

```bash
CUDA_VISIBLE_DEVICES=1 uv run python experiments/triton_panels.py check
CUDA_VISIBLE_DEVICES=1 uv run python experiments/triton_panels.py sweep --sweeps square
uv run python experiments/triton_panels.py plot
```
