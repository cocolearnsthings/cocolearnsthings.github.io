# CUDA fusion calibration

GPU times use CUDA events and an L2 flush before each call.
The reference computes A @ B only. Its time is a calibration, not an expression speedup.
Sum rounds B+C to BF16 before multiplication. Two multiplies B and C separately in FP32.

| M | K | N | Variant | GPU us | Wall us |
|---|---|---|---|---:|---:|
| 1024 | 1024 | 1024 | eager_sum | 15.06 | 28.43 |
| 1024 | 1024 | 1024 | ref_cublas | 10.72 | 15.86 |
| 1024 | 1024 | 1024 | ref_cuda_fixed | 20.42 | 26.53 |
| 1024 | 1024 | 1024 | cuda_sum_fixed | 28.02 | 28.53 |
| 1024 | 1024 | 1024 | cuda_two_fixed | 25.17 | 28.79 |
| 1024 | 1024 | 1024 | ref_triton_fixed | 19.65 | 32.72 |
| 1024 | 1024 | 1024 | triton_sum_fixed | 29.84 | 33.86 |
| 1024 | 1024 | 1024 | triton_two_fixed | 26.32 | 34.29 |
| 1024 | 1024 | 1024 | ref_cuda_tuned | 20.27 | 16.97 |
| 1024 | 1024 | 1024 | cuda_sum_tuned | 28.00 | 23.60 |
| 1024 | 1024 | 1024 | cuda_two_tuned | 24.94 | 22.45 |
| 1024 | 1024 | 1024 | ref_triton_tuned | 11.62 | 47.09 |
| 1024 | 1024 | 1024 | triton_sum_tuned | 17.82 | 46.52 |
| 1024 | 1024 | 1024 | triton_two_tuned | 16.66 | 45.93 |
| 4096 | 4096 | 4096 | eager_sum | 224.18 | 216.66 |
| 4096 | 4096 | 4096 | ref_cublas | 197.89 | 181.74 |
| 4096 | 4096 | 4096 | ref_cuda_fixed | 296.38 | 291.01 |
| 4096 | 4096 | 4096 | cuda_sum_fixed | 340.61 | 333.97 |
| 4096 | 4096 | 4096 | cuda_two_fixed | 480.83 | 463.94 |
| 4096 | 4096 | 4096 | ref_triton_fixed | 223.86 | 210.04 |
| 4096 | 4096 | 4096 | triton_sum_fixed | 343.63 | 337.81 |
| 4096 | 4096 | 4096 | triton_two_fixed | 402.02 | 377.08 |
| 4096 | 4096 | 4096 | ref_cuda_tuned | 282.69 | 285.16 |
| 4096 | 4096 | 4096 | cuda_sum_tuned | 349.57 | 335.08 |
| 4096 | 4096 | 4096 | cuda_two_tuned | 435.36 | 414.58 |
| 4096 | 4096 | 4096 | ref_triton_tuned | 200.83 | 191.77 |
| 4096 | 4096 | 4096 | triton_sum_tuned | 339.97 | 335.49 |
| 4096 | 4096 | 4096 | triton_two_tuned | 396.40 | 378.09 |
| 8192 | 8192 | 8192 | eager_sum | 1701.81 | 1681.09 |
| 8192 | 8192 | 8192 | ref_cublas | 1599.65 | 1548.71 |
| 8192 | 8192 | 8192 | ref_cuda_fixed | 2162.64 | 2192.90 |
| 8192 | 8192 | 8192 | cuda_sum_fixed | 2559.60 | 2624.93 |
| 8192 | 8192 | 8192 | cuda_two_fixed | 3692.27 | 3792.39 |
| 8192 | 8192 | 8192 | ref_triton_fixed | 1779.39 | 1754.76 |
| 8192 | 8192 | 8192 | triton_sum_fixed | 2777.47 | 2831.07 |
| 8192 | 8192 | 8192 | triton_two_fixed | 3245.07 | 3308.23 |
| 8192 | 8192 | 8192 | ref_cuda_tuned | 2175.90 | 2211.19 |
| 8192 | 8192 | 8192 | cuda_sum_tuned | 2576.93 | 2613.19 |
| 8192 | 8192 | 8192 | cuda_two_tuned | 3579.60 | 3642.37 |
| 8192 | 8192 | 8192 | ref_triton_tuned | 1606.34 | 1575.80 |
| 8192 | 8192 | 8192 | triton_sum_tuned | 2764.83 | 2854.43 |
| 8192 | 8192 | 8192 | triton_two_tuned | 3247.06 | 3332.31 |
| 16384 | 16384 | 16384 | eager_sum | 13265.76 | 13346.89 |
| 16384 | 16384 | 16384 | ref_cublas | 12746.00 | 12911.27 |
| 16384 | 16384 | 16384 | ref_cuda_fixed | 16953.25 | 17114.11 |
| 16384 | 16384 | 16384 | cuda_sum_fixed | 20147.02 | 20256.10 |
| 16384 | 16384 | 16384 | cuda_two_fixed | 29301.63 | 29470.91 |
| 16384 | 16384 | 16384 | ref_triton_fixed | 14232.24 | 14326.21 |
| 16384 | 16384 | 16384 | triton_sum_fixed | 22511.92 | 22655.20 |
| 16384 | 16384 | 16384 | triton_two_fixed | 26481.81 | 26489.60 |
| 16384 | 16384 | 16384 | ref_cuda_tuned | 16892.74 | 17151.17 |
| 16384 | 16384 | 16384 | cuda_sum_tuned | 20065.73 | 20165.49 |
| 16384 | 16384 | 16384 | cuda_two_tuned | 29494.42 | 29458.69 |
| 16384 | 16384 | 16384 | ref_triton_tuned | 12959.07 | 13088.20 |
| 16384 | 16384 | 16384 | triton_sum_tuned | 22534.70 | 22658.12 |
| 16384 | 16384 | 16384 | triton_two_tuned | 26392.30 | 26631.53 |
