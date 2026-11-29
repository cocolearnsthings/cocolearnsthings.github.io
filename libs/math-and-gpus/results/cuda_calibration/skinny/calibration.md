# CUDA fusion calibration

The 16384 rows are excluded. Another process used GPU1 during these timing rounds.

GPU times use CUDA events and an L2 flush before each call.
The reference computes A @ B only. Its time is a calibration, not an expression speedup.
Sum rounds B+C to BF16 before multiplication. Two multiplies B and C separately in FP32.

| M | K | N | Variant | GPU us | Wall us |
|---|---|---|---|---:|---:|
| 16 | 1024 | 1024 | eager_sum | 13.07 | 28.76 |
| 16 | 1024 | 1024 | ref_cublas | 8.66 | 17.25 |
| 16 | 1024 | 1024 | ref_cuda_fixed | 13.30 | 21.27 |
| 16 | 1024 | 1024 | cuda_sum_fixed | 14.37 | 23.29 |
| 16 | 1024 | 1024 | cuda_two_fixed | 15.15 | 22.83 |
| 16 | 1024 | 1024 | ref_triton_fixed | 12.22 | 36.06 |
| 16 | 1024 | 1024 | triton_sum_fixed | 12.78 | 36.77 |
| 16 | 1024 | 1024 | triton_two_fixed | 12.78 | 36.43 |
| 16 | 1024 | 1024 | ref_cuda_tuned | 11.04 | 8.16 |
| 16 | 1024 | 1024 | cuda_sum_tuned | 14.30 | 11.12 |
| 16 | 1024 | 1024 | cuda_two_tuned | 14.98 | 11.70 |
| 16 | 1024 | 1024 | ref_triton_tuned | 9.66 | 49.75 |
| 16 | 1024 | 1024 | triton_sum_tuned | 11.04 | 49.27 |
| 16 | 1024 | 1024 | triton_two_tuned | 11.79 | 48.75 |
| 16 | 4096 | 4096 | eager_sum | 49.04 | 49.70 |
| 16 | 4096 | 4096 | ref_cublas | 19.54 | 26.76 |
| 16 | 4096 | 4096 | ref_cuda_fixed | 32.72 | 30.42 |
| 16 | 4096 | 4096 | cuda_sum_fixed | 38.93 | 37.74 |
| 16 | 4096 | 4096 | cuda_two_fixed | 40.37 | 39.15 |
| 16 | 4096 | 4096 | ref_triton_fixed | 30.96 | 41.72 |
| 16 | 4096 | 4096 | triton_sum_fixed | 37.70 | 44.35 |
| 16 | 4096 | 4096 | triton_two_fixed | 38.00 | 44.87 |
| 16 | 4096 | 4096 | ref_cuda_tuned | 25.20 | 21.39 |
| 16 | 4096 | 4096 | cuda_sum_tuned | 39.01 | 37.15 |
| 16 | 4096 | 4096 | cuda_two_tuned | 40.58 | 38.66 |
| 16 | 4096 | 4096 | ref_triton_tuned | 18.61 | 55.00 |
| 16 | 4096 | 4096 | triton_sum_tuned | 31.42 | 54.61 |
| 16 | 4096 | 4096 | triton_two_tuned | 30.26 | 54.93 |
| 16 | 16384 | 16384 | eager_sum | 705.04 | 703.70 |
| 16 | 16384 | 16384 | ref_cublas | 178.45 | 177.32 |
| 16 | 16384 | 16384 | ref_cuda_fixed | 192.29 | 192.06 |
| 16 | 16384 | 16384 | cuda_sum_fixed | 379.26 | 378.33 |
| 16 | 16384 | 16384 | cuda_two_fixed | 379.06 | 378.45 |
| 16 | 16384 | 16384 | ref_triton_fixed | 187.68 | 187.63 |
| 16 | 16384 | 16384 | triton_sum_fixed | 345.87 | 346.06 |
| 16 | 16384 | 16384 | triton_two_fixed | 345.65 | 345.70 |
| 16 | 16384 | 16384 | ref_cuda_tuned | 192.42 | 191.07 |
| 16 | 16384 | 16384 | cuda_sum_tuned | 379.38 | 378.06 |
| 16 | 16384 | 16384 | cuda_two_tuned | 379.39 | 377.55 |
| 16 | 16384 | 16384 | ref_triton_tuned | 177.84 | 178.50 |
| 16 | 16384 | 16384 | triton_sum_tuned | 350.77 | 351.11 |
| 16 | 16384 | 16384 | triton_two_tuned | 350.83 | 350.87 |
