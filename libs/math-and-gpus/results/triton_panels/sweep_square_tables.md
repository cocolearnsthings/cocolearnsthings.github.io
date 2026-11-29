GPU elapsed time uses cold inputs after an L2 flush. Repeated wall time uses the same inputs without a flush.
Their difference is not CPU overhead. Spread is (max - min) / median over the round medians.

### m = k = n: GPU elapsed time with cold inputs in us (speedup over eager_sum_graph)

| Variant | k=1024 | k=2048 | k=4096 | k=8192 | k=16384 |
|---|---|---|---|---|---|
| `eager_sum_graph` | 13.3 (1.00x) | 37.0 (1.00x) | 210 (1.00x) | 1,648 (1.00x) | 13,123 (1.00x) |
| `eager_two_graph` | 19.0 (0.70x) | 60.0 (0.62x) | 388 (0.54x) | 3,325 (0.50x) | 26,021 (0.50x) |
| `triton_sum_graph` | 17.7 (0.75x) | 49.5 (0.75x) | 343 (0.61x) | 2,923 (0.56x) | 22,413 (0.59x) |
| `triton_two_graph` | 16.6 (0.80x) | 53.5 (0.69x) | 373 (0.56x) | 3,323 (0.50x) | 26,352 (0.50x) |
| `triton_sum_panels` | 13.4 (0.99x) | 40.7 (0.91x) | 207 (1.02x) | 1,558 (1.06x) | 13,296 (0.99x) |
| `triton_two_panels` | 18.9 (0.70x) | 65.5 (0.57x) | 389 (0.54x) | 3,256 (0.51x) | 26,081 (0.50x) |

### m = k = n: spread of the GPU time over the rounds, (max - min) / median

| Variant | k=1024 | k=2048 | k=4096 | k=8192 | k=16384 |
|---|---|---|---|---|---|
| `eager_sum_graph` | 6.3% | 2.2% | 0.4% | 6.7% | 4.2% |
| `eager_two_graph` | 6.6% | 1.3% | 2.9% | 10.5% | 2.8% |
| `triton_sum_graph` | 2.0% | 0.9% | 3.8% | 6.0% | 1.3% |
| `triton_two_graph` | 3.5% | 0.4% | 2.8% | 6.2% | 2.3% |
| `triton_sum_panels` | 7.4% | 2.3% | 0.6% | 2.6% | 1.6% |
| `triton_two_panels` | 6.2% | 0.9% | 0.7% | 15.4% | 4.4% |

### m = k = n: repeated wall time in us per call, no flush (speedup over eager_sum_graph)

| Variant | k=1024 | k=2048 | k=4096 | k=8192 | k=16384 |
|---|---|---|---|---|---|
| `eager_sum_graph` | 8.6 (1.00x) | 34.9 (1.00x) | 226 (1.00x) | 1,751 (1.00x) | 13,410 (1.00x) |
| `eager_two_graph` | 14.6 (0.59x) | 63.6 (0.55x) | 440 (0.51x) | 3,376 (0.52x) | 26,362 (0.51x) |
| `triton_sum_graph` | 13.7 (0.63x) | 47.3 (0.74x) | 356 (0.63x) | 2,857 (0.61x) | 22,974 (0.58x) |
| `triton_two_graph` | 12.6 (0.69x) | 56.2 (0.62x) | 426 (0.53x) | 3,359 (0.52x) | 26,695 (0.50x) |
| `triton_sum_panels` | 8.6 (1.00x) | 39.1 (0.89x) | 224 (1.01x) | 1,682 (1.04x) | 13,500 (0.99x) |
| `triton_two_panels` | 14.8 (0.58x) | 68.1 (0.51x) | 453 (0.50x) | 3,350 (0.52x) | 26,510 (0.51x) |

### m = k = n: spread of repeated wall time over the rounds, (max - min) / median

| Variant | k=1024 | k=2048 | k=4096 | k=8192 | k=16384 |
|---|---|---|---|---|---|
| `eager_sum_graph` | 3.2% | 2.3% | 3.6% | 1.4% | 6.2% |
| `eager_two_graph` | 2.9% | 1.8% | 5.1% | 2.2% | 1.9% |
| `triton_sum_graph` | 0.3% | 2.7% | 2.2% | 1.8% | 2.0% |
| `triton_two_graph` | 1.1% | 3.3% | 2.3% | 1.2% | 2.7% |
| `triton_sum_panels` | 6.2% | 1.2% | 3.3% | 1.5% | 0.5% |
| `triton_two_panels` | 6.2% | 1.2% | 5.2% | 5.1% | 3.0% |
