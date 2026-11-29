Separate runs: cuda_sum, cuda_two came from results/cuda_variants/sweep_square.json at 2026-11-28T03:03:14.

The other rows and the eager_sum baseline came from the original run at 2026-11-28T02:01:25. Comparisons between merged rows and original rows use separate runs.

The reported roofs are from the original run. Model times for merged rows use the source run's roofs.

### m = k = n: GPU time in us (speedup over eager_sum)

| Variant | k=1024 | k=2048 | k=4096 | k=8192 | k=16384 |
|---|---|---|---|---|---|
| `eager_sum` | 15.0 (1.00x) | 38.3 (1.00x) | 211 (1.00x) | 1,679 (1.00x) | 13,264 (1.00x) |
| `eager_two` | 23.2 (0.65x) | 62.7 (0.61x) | 389 (0.54x) | 3,300 (0.51x) | 26,021 (0.51x) |
| `compiled_sum` | 14.8 (1.01x) | 38.5 (1.00x) | 213 (0.99x) | 1,664 (1.01x) | 13,265 (1.00x) |
| `compiled_two` | 19.2 (0.78x) | 55.1 (0.70x) | 361 (0.58x) | 3,249 (0.52x) | 25,668 (0.52x) |
| `compiled_sum_cudagraphs` | 33.4 (0.45x) | 58.1 (0.66x) | 246 (0.86x) | 1,750 (0.96x) | 13,633 (0.97x) |
| `compiled_two_cudagraphs` | 37.4 (0.40x) | 73.8 (0.52x) | 389 (0.54x) | 3,277 (0.51x) | 25,925 (0.51x) |
| `triton_sum` | 17.8 (0.84x) | 49.5 (0.77x) | 340 (0.62x) | 2,784 (0.60x) | 22,477 (0.59x) |
| `triton_two` | 16.8 (0.89x) | 53.4 (0.72x) | 372 (0.57x) | 3,275 (0.51x) | 26,491 (0.50x) |
| `cuda_sum` | 19.4 (0.77x) | 56.5 (0.68x) | 331 (0.64x) | 2,539 (0.66x) | 19,878 (0.67x) |
| `cuda_two` | 17.2 (0.87x) | 64.4 (0.60x) | 419 (0.50x) | 3,522 (0.48x) | 29,288 (0.45x) |
| `cublas_kcat` | 23.3 (0.64x) | 72.6 (0.53x) | 439 (0.48x) | 3,494 (0.48x) | 26,845 (0.49x) |
| `cublas_kcat_prebuilt` | 14.0 (1.08x) | 48.5 (0.79x) | 346 (0.61x) | 3,130 (0.54x) | 25,847 (0.51x) |
| `cutlass_dual` | 24.8 (0.60x) | 78.6 (0.49x) | 563 (0.37x) | 4,887 (0.34x) | 39,107 (0.34x) |
| `cutlass_sm90_prebuilt` | 17.4 (0.86x) | 61.6 (0.62x) | 413 (0.51x) | 3,932 (0.43x) | 37,094 (0.36x) |

### m = k = n: spread of the GPU time over the rounds, (max - min) / median

| Variant | k=1024 | k=2048 | k=4096 | k=8192 | k=16384 |
|---|---|---|---|---|---|
| `eager_sum` | 2.1% | 1.6% | 0.5% | 3.4% | 0.6% |
| `eager_two` | 1.9% | 0.8% | 3.1% | 2.1% | 1.1% |
| `compiled_sum` | 0.6% | 1.3% | 0.6% | 5.9% | 15.2% |
| `compiled_two` | 0.7% | 1.3% | 3.0% | 18.4% | 3.4% |
| `compiled_sum_cudagraphs` | 2.0% | 1.4% | 0.7% | 16.5% | 12.1% |
| `compiled_two_cudagraphs` | 0.4% | 0.4% | 0.3% | 2.6% | 3.2% |
| `triton_sum` | 3.1% | 0.6% | 1.1% | 1.5% | 1.5% |
| `triton_two` | 2.1% | 0.6% | 1.2% | 2.1% | 1.6% |
| `cuda_sum` | 1.3% | 0.4% | 0.5% | 3.0% | 2.8% |
| `cuda_two` | 1.7% | 0.6% | 0.5% | 5.0% | 1.0% |
| `cublas_kcat` | 5.4% | 1.4% | 0.7% | 3.2% | 0.5% |
| `cublas_kcat_prebuilt` | 1.8% | 1.1% | 2.3% | 1.3% | 0.4% |
| `cutlass_dual` | 1.4% | 0.3% | 4.3% | 4.5% | 0.1% |
| `cutlass_sm90_prebuilt` | 2.8% | 0.5% | 0.9% | 2.8% | 1.7% |

### m = k = n: wall time in us for each call of a back-to-back series (speedup over eager_sum)

| Variant | k=1024 | k=2048 | k=4096 | k=8192 | k=16384 |
|---|---|---|---|---|---|
| `eager_sum` | 24.2 (1.00x) | 36.5 (1.00x) | 210 (1.00x) | 1,706 (1.00x) | 13,377 (1.00x) |
| `eager_two` | 39.2 (0.62x) | 59.6 (0.61x) | 399 (0.53x) | 3,255 (0.52x) | 26,274 (0.51x) |
| `compiled_sum` | 111 (0.22x) | 86.4 (0.42x) | 214 (0.98x) | 1,695 (1.01x) | 13,377 (1.00x) |
| `compiled_two` | 128 (0.19x) | 140 (0.26x) | 374 (0.56x) | 3,212 (0.53x) | 26,021 (0.51x) |
| `compiled_sum_cudagraphs` | 123 (0.20x) | 134 (0.27x) | 246 (0.85x) | 1,766 (0.97x) | 13,682 (0.98x) |
| `compiled_two_cudagraphs` | 122 (0.20x) | 135 (0.27x) | 400 (0.53x) | 3,341 (0.51x) | 26,322 (0.51x) |
| `triton_sum` | 45.6 (0.53x) | 52.0 (0.70x) | 334 (0.63x) | 2,800 (0.61x) | 22,722 (0.59x) |
| `triton_two` | 46.2 (0.52x) | 51.8 (0.70x) | 374 (0.56x) | 3,282 (0.52x) | 26,695 (0.50x) |
| `cuda_sum` | 16.0 (1.51x) | 52.7 (0.69x) | 331 (0.63x) | 2,576 (0.66x) | 20,200 (0.66x) |
| `cuda_two` | 13.6 (1.78x) | 61.8 (0.59x) | 417 (0.50x) | 3,570 (0.48x) | 29,364 (0.46x) |
| `cublas_kcat` | 36.7 (0.66x) | 72.4 (0.50x) | 446 (0.47x) | 3,485 (0.49x) | 27,109 (0.49x) |
| `cublas_kcat_prebuilt` | 14.1 (1.71x) | 46.2 (0.79x) | 361 (0.58x) | 3,166 (0.54x) | 25,823 (0.52x) |
| `cutlass_dual` | 21.0 (1.15x) | 73.5 (0.50x) | 581 (0.36x) | 4,974 (0.34x) | 39,190 (0.34x) |
| `cutlass_sm90_prebuilt` | 26.0 (0.93x) | 57.5 (0.63x) | 428 (0.49x) | 3,979 (0.43x) | 37,140 (0.36x) |
