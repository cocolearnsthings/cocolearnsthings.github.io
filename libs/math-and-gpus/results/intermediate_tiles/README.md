# Shared intermediate panel measurements

Each W panel is computed once and consumed by cuBLAS for all output rows.
K panels update an FP32 output accumulator. N panels write independent output columns.
Overlap schedules use two global-memory buffers and two CUDA streams.
These are multiple-kernel schedules. They do not use shared memory between thread blocks.

## Repeat at M=K=N=8192

The repeat uses a new input seed, seven shuffled rounds, and a 0.5-second minimum for each repeated-time measurement.
All methods use CUDA graphs. Cold input timing flushes L2 before each replay.

| Variant | Cold us | Repeated us |
|---|---:|---:|
| eager_sum | 1696.75 | 1729.53 |
| ref_cublas | 1568.82 | 1625.86 |
| n1024_serial | 1668.72 | 1713.33 |
| n1024_overlap | 1610.69 | 1672.35 |
| n8192_serial | 1698.99 | 1729.42 |

N-panel overlap reduced repeated time by 3.3% and cold time by 5.1% against eager.
Its repeated time was 2.9% above plain cuBLAS GEMM.
The first five-round sweep measured a larger repeated-time reduction of 6.7% at this shape.
Clocks and power were not fixed. Treat the result as a modest gain for this shape and schedule.
Panel sizes also change the GEMM shape and the cuBLAS kernel selection. The gain is not a pure measure of overlap.

## Five-round sweep

The best K and N schedules below are selected by repeated time. Full-matrix panels are excluded from that selection.
Each listed time is in microseconds. The JSON retains all candidates and all rounds.

| N | Eager | Triton fused | CUDA fused | Best K panels | K schedule | Best N panels | N schedule |
|---:|---:|---:|---:|---:|---|---:|---|
| 1024 | 8.62 | 13.65 | 15.76 | 24.86 | k256_overlap | 19.73 | n256_overlap |
| 4096 | 234.29 | 362.63 | 355.08 | 418.38 | k1024_overlap | 229.27 | n1024_overlap |
| 8192 | 1740.55 | 2851.05 | 2711.92 | 1982.01 | k4096_serial | 1624.54 | n1024_overlap |
| 16384 | 13719.64 | 22705.70 | 20860.93 | 15100.34 | k4096_overlap | 13278.56 | n4096_serial |

K panels lost at every tested size. Each K panel reads and writes the full FP32 output.
N panels kept the full K dimension and avoided partial-output updates.
At 1024, the extra launches and small GEMMs outweighed the savings.

## Checks and trace

All 64 measured cases passed the output check. The largest maximum-relative error against eager was 0.005264.
The stream tests passed. They cover partial panels, repeated input changes, graph replay, and a non-default stream.
The N-panel trace shows the next add overlapping the current GEMM.
Kernel intervals can include resource waits. Their overlap does not mean that all add work is free.

## Files and reproduction

- `measurements.json`: the five-round sweep, kernels, source hashes, and GPU status.
- `confirmation_8192.json`: the seven-round repeat.
- `overlap_summary.json`: the measured kernel intervals from one profiled call.
- [Run instructions and design](../../experiments/intermediate_tiles.md).
