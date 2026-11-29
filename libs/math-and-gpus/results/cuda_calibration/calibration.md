# CUDA fusion calibration

These times use five shuffled rounds and a 256 MiB L2 flush before each call.
Each row is the median of five round medians. All times are in microseconds.
Sum adds B+C on chip and rounds to BF16 before multiplication.
Two performs two BF16 matrix products with FP32 accumulation. Single computes A @ B only.

| M | K=N | CUDA single | Triton single | CUDA sum | Triton sum | CUDA two | Triton two |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1024 | 1024 | 14.66 | 11.71 | 19.02 | 18.10 | 16.98 | 16.90 |
| 4096 | 4096 | 282.69 | 200.83 | 349.57 | 339.97 | 435.36 | 396.40 |
| 8192 | 8192 | 2175.90 | 1606.34 | 2576.93 | 2764.83 | 3579.60 | 3247.06 |
| 16384 | 16384 | 16892.74 | 12959.07 | 20065.73 | 22534.70 | 29494.42 | 26392.30 |
| 16 | 1024 | 11.04 | 9.66 | 14.30 | 11.04 | 14.98 | 11.79 |
| 16 | 4096 | 25.20 | 18.61 | 39.01 | 31.42 | 40.58 | 30.26 |
| 16 | 16384 | 191.39 | 177.66 | 377.87 | 350.50 | 377.39 | 349.87 |

The table uses independently tuned configurations. The complete rows below also include fixed-config pairs.
GPU identity, each timing round, selected configurations, launch counts, and source hashes are in calibration.json.
The JSON keeps source hashes separately for each run. No affected timing from the first skinny 16384 run is included.
Fixed CUDA calls include public input checks. Tuned CUDA calls use the prepared native call.

| M | K | N | Variant | GPU us | Wall us | Run |
|---:|---:|---:|---|---:|---:|---|
| 1024 | 1024 | 1024 | eager_sum | 14.91 | 28.01 | square_small |
| 1024 | 1024 | 1024 | ref_cublas | 10.77 | 16.20 | square_small |
| 1024 | 1024 | 1024 | ref_cuda_fixed | 14.83 | 26.77 | square_small |
| 1024 | 1024 | 1024 | cuda_sum_fixed | 19.26 | 28.88 | square_small |
| 1024 | 1024 | 1024 | cuda_two_fixed | 17.02 | 29.34 | square_small |
| 1024 | 1024 | 1024 | ref_triton_fixed | 14.48 | 34.22 | square_small |
| 1024 | 1024 | 1024 | triton_sum_fixed | 20.00 | 32.95 | square_small |
| 1024 | 1024 | 1024 | triton_two_fixed | 17.97 | 31.89 | square_small |
| 1024 | 1024 | 1024 | ref_cuda_tuned | 14.66 | 12.01 | square_small |
| 1024 | 1024 | 1024 | cuda_sum_tuned | 19.02 | 16.65 | square_small |
| 1024 | 1024 | 1024 | cuda_two_tuned | 16.98 | 14.40 | square_small |
| 1024 | 1024 | 1024 | ref_triton_tuned | 11.71 | 45.08 | square_small |
| 1024 | 1024 | 1024 | triton_sum_tuned | 18.10 | 44.75 | square_small |
| 1024 | 1024 | 1024 | triton_two_tuned | 16.90 | 46.40 | square_small |
| 4096 | 4096 | 4096 | eager_sum | 224.18 | 216.66 | square |
| 4096 | 4096 | 4096 | ref_cublas | 197.89 | 181.74 | square |
| 4096 | 4096 | 4096 | ref_cuda_fixed | 296.38 | 291.01 | square |
| 4096 | 4096 | 4096 | cuda_sum_fixed | 340.61 | 333.97 | square |
| 4096 | 4096 | 4096 | cuda_two_fixed | 480.83 | 463.94 | square |
| 4096 | 4096 | 4096 | ref_triton_fixed | 223.86 | 210.04 | square |
| 4096 | 4096 | 4096 | triton_sum_fixed | 343.63 | 337.81 | square |
| 4096 | 4096 | 4096 | triton_two_fixed | 402.02 | 377.08 | square |
| 4096 | 4096 | 4096 | ref_cuda_tuned | 282.69 | 285.16 | square |
| 4096 | 4096 | 4096 | cuda_sum_tuned | 349.57 | 335.08 | square |
| 4096 | 4096 | 4096 | cuda_two_tuned | 435.36 | 414.58 | square |
| 4096 | 4096 | 4096 | ref_triton_tuned | 200.83 | 191.77 | square |
| 4096 | 4096 | 4096 | triton_sum_tuned | 339.97 | 335.49 | square |
| 4096 | 4096 | 4096 | triton_two_tuned | 396.40 | 378.09 | square |
| 8192 | 8192 | 8192 | eager_sum | 1701.81 | 1681.09 | square |
| 8192 | 8192 | 8192 | ref_cublas | 1599.65 | 1548.71 | square |
| 8192 | 8192 | 8192 | ref_cuda_fixed | 2162.64 | 2192.90 | square |
| 8192 | 8192 | 8192 | cuda_sum_fixed | 2559.60 | 2624.93 | square |
| 8192 | 8192 | 8192 | cuda_two_fixed | 3692.27 | 3792.39 | square |
| 8192 | 8192 | 8192 | ref_triton_fixed | 1779.39 | 1754.76 | square |
| 8192 | 8192 | 8192 | triton_sum_fixed | 2777.47 | 2831.07 | square |
| 8192 | 8192 | 8192 | triton_two_fixed | 3245.07 | 3308.23 | square |
| 8192 | 8192 | 8192 | ref_cuda_tuned | 2175.90 | 2211.19 | square |
| 8192 | 8192 | 8192 | cuda_sum_tuned | 2576.93 | 2613.19 | square |
| 8192 | 8192 | 8192 | cuda_two_tuned | 3579.60 | 3642.37 | square |
| 8192 | 8192 | 8192 | ref_triton_tuned | 1606.34 | 1575.80 | square |
| 8192 | 8192 | 8192 | triton_sum_tuned | 2764.83 | 2854.43 | square |
| 8192 | 8192 | 8192 | triton_two_tuned | 3247.06 | 3332.31 | square |
| 16384 | 16384 | 16384 | eager_sum | 13265.76 | 13346.89 | square |
| 16384 | 16384 | 16384 | ref_cublas | 12746.00 | 12911.27 | square |
| 16384 | 16384 | 16384 | ref_cuda_fixed | 16953.25 | 17114.11 | square |
| 16384 | 16384 | 16384 | cuda_sum_fixed | 20147.02 | 20256.10 | square |
| 16384 | 16384 | 16384 | cuda_two_fixed | 29301.63 | 29470.91 | square |
| 16384 | 16384 | 16384 | ref_triton_fixed | 14232.24 | 14326.21 | square |
| 16384 | 16384 | 16384 | triton_sum_fixed | 22511.92 | 22655.20 | square |
| 16384 | 16384 | 16384 | triton_two_fixed | 26481.81 | 26489.60 | square |
| 16384 | 16384 | 16384 | ref_cuda_tuned | 16892.74 | 17151.17 | square |
| 16384 | 16384 | 16384 | cuda_sum_tuned | 20065.73 | 20165.49 | square |
| 16384 | 16384 | 16384 | cuda_two_tuned | 29494.42 | 29458.69 | square |
| 16384 | 16384 | 16384 | ref_triton_tuned | 12959.07 | 13088.20 | square |
| 16384 | 16384 | 16384 | triton_sum_tuned | 22534.70 | 22658.12 | square |
| 16384 | 16384 | 16384 | triton_two_tuned | 26392.30 | 26631.53 | square |
| 16 | 1024 | 1024 | eager_sum | 13.07 | 28.76 | skinny |
| 16 | 1024 | 1024 | ref_cublas | 8.66 | 17.25 | skinny |
| 16 | 1024 | 1024 | ref_cuda_fixed | 13.30 | 21.27 | skinny |
| 16 | 1024 | 1024 | cuda_sum_fixed | 14.37 | 23.29 | skinny |
| 16 | 1024 | 1024 | cuda_two_fixed | 15.15 | 22.83 | skinny |
| 16 | 1024 | 1024 | ref_triton_fixed | 12.22 | 36.06 | skinny |
| 16 | 1024 | 1024 | triton_sum_fixed | 12.78 | 36.77 | skinny |
| 16 | 1024 | 1024 | triton_two_fixed | 12.78 | 36.43 | skinny |
| 16 | 1024 | 1024 | ref_cuda_tuned | 11.04 | 8.16 | skinny |
| 16 | 1024 | 1024 | cuda_sum_tuned | 14.30 | 11.12 | skinny |
| 16 | 1024 | 1024 | cuda_two_tuned | 14.98 | 11.70 | skinny |
| 16 | 1024 | 1024 | ref_triton_tuned | 9.66 | 49.75 | skinny |
| 16 | 1024 | 1024 | triton_sum_tuned | 11.04 | 49.27 | skinny |
| 16 | 1024 | 1024 | triton_two_tuned | 11.79 | 48.75 | skinny |
| 16 | 4096 | 4096 | eager_sum | 49.04 | 49.70 | skinny |
| 16 | 4096 | 4096 | ref_cublas | 19.54 | 26.76 | skinny |
| 16 | 4096 | 4096 | ref_cuda_fixed | 32.72 | 30.42 | skinny |
| 16 | 4096 | 4096 | cuda_sum_fixed | 38.93 | 37.74 | skinny |
| 16 | 4096 | 4096 | cuda_two_fixed | 40.37 | 39.15 | skinny |
| 16 | 4096 | 4096 | ref_triton_fixed | 30.96 | 41.72 | skinny |
| 16 | 4096 | 4096 | triton_sum_fixed | 37.70 | 44.35 | skinny |
| 16 | 4096 | 4096 | triton_two_fixed | 38.00 | 44.87 | skinny |
| 16 | 4096 | 4096 | ref_cuda_tuned | 25.20 | 21.39 | skinny |
| 16 | 4096 | 4096 | cuda_sum_tuned | 39.01 | 37.15 | skinny |
| 16 | 4096 | 4096 | cuda_two_tuned | 40.58 | 38.66 | skinny |
| 16 | 4096 | 4096 | ref_triton_tuned | 18.61 | 55.00 | skinny |
| 16 | 4096 | 4096 | triton_sum_tuned | 31.42 | 54.61 | skinny |
| 16 | 4096 | 4096 | triton_two_tuned | 30.26 | 54.93 | skinny |
| 16 | 16384 | 16384 | eager_sum | 704.08 | 703.05 | skinny_large |
| 16 | 16384 | 16384 | ref_cublas | 178.24 | 177.10 | skinny_large |
| 16 | 16384 | 16384 | ref_cuda_fixed | 191.47 | 191.37 | skinny_large |
| 16 | 16384 | 16384 | cuda_sum_fixed | 377.66 | 377.00 | skinny_large |
| 16 | 16384 | 16384 | cuda_two_fixed | 377.54 | 377.16 | skinny_large |
| 16 | 16384 | 16384 | ref_triton_fixed | 187.18 | 187.45 | skinny_large |
| 16 | 16384 | 16384 | triton_sum_fixed | 345.46 | 345.73 | skinny_large |
| 16 | 16384 | 16384 | triton_two_fixed | 345.22 | 345.16 | skinny_large |
| 16 | 16384 | 16384 | ref_cuda_tuned | 191.39 | 190.19 | skinny_large |
| 16 | 16384 | 16384 | cuda_sum_tuned | 377.87 | 376.47 | skinny_large |
| 16 | 16384 | 16384 | cuda_two_tuned | 377.39 | 375.96 | skinny_large |
| 16 | 16384 | 16384 | ref_triton_tuned | 177.66 | 178.14 | skinny_large |
| 16 | 16384 | 16384 | triton_sum_tuned | 350.50 | 350.05 | skinny_large |
| 16 | 16384 | 16384 | triton_two_tuned | 349.87 | 349.88 | skinny_large |
