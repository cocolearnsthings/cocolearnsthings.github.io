# CUDA fusion calibration

GPU times use CUDA events and an L2 flush before each call.
The reference computes A @ B only. Its time is a calibration, not an expression speedup.
Sum rounds B+C to BF16 before multiplication. Two multiplies B and C separately in FP32.

| M | K | N | Variant | GPU us | Wall us |
|---|---|---|---|---:|---:|
| 16 | 16384 | 16384 | eager_sum | 704.08 | 703.05 |
| 16 | 16384 | 16384 | ref_cublas | 178.24 | 177.10 |
| 16 | 16384 | 16384 | ref_cuda_fixed | 191.47 | 191.37 |
| 16 | 16384 | 16384 | cuda_sum_fixed | 377.66 | 377.00 |
| 16 | 16384 | 16384 | cuda_two_fixed | 377.54 | 377.16 |
| 16 | 16384 | 16384 | ref_triton_fixed | 187.18 | 187.45 |
| 16 | 16384 | 16384 | triton_sum_fixed | 345.46 | 345.73 |
| 16 | 16384 | 16384 | triton_two_fixed | 345.22 | 345.16 |
| 16 | 16384 | 16384 | ref_cuda_tuned | 191.39 | 190.19 |
| 16 | 16384 | 16384 | cuda_sum_tuned | 377.87 | 376.47 |
| 16 | 16384 | 16384 | cuda_two_tuned | 377.39 | 375.96 |
| 16 | 16384 | 16384 | ref_triton_tuned | 177.66 | 178.14 |
| 16 | 16384 | 16384 | triton_sum_tuned | 350.50 | 350.05 |
| 16 | 16384 | 16384 | triton_two_tuned | 349.87 | 349.88 |
