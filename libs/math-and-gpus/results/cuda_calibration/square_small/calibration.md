# CUDA fusion calibration

GPU times use CUDA events and an L2 flush before each call.
The reference computes A @ B only. Its time is a calibration, not an expression speedup.
Sum rounds B+C to BF16 before multiplication. Two performs two BF16 matrix products with FP32 accumulation.

| M | K | N | Variant | GPU us | Wall us |
|---|---|---|---|---:|---:|
| 1024 | 1024 | 1024 | eager_sum | 14.91 | 28.01 |
| 1024 | 1024 | 1024 | ref_cublas | 10.77 | 16.20 |
| 1024 | 1024 | 1024 | ref_cuda_fixed | 14.83 | 26.77 |
| 1024 | 1024 | 1024 | cuda_sum_fixed | 19.26 | 28.88 |
| 1024 | 1024 | 1024 | cuda_two_fixed | 17.02 | 29.34 |
| 1024 | 1024 | 1024 | ref_triton_fixed | 14.48 | 34.22 |
| 1024 | 1024 | 1024 | triton_sum_fixed | 20.00 | 32.95 |
| 1024 | 1024 | 1024 | triton_two_fixed | 17.97 | 31.89 |
| 1024 | 1024 | 1024 | ref_cuda_tuned | 14.66 | 12.01 |
| 1024 | 1024 | 1024 | cuda_sum_tuned | 19.02 | 16.65 |
| 1024 | 1024 | 1024 | cuda_two_tuned | 16.98 | 14.40 |
| 1024 | 1024 | 1024 | ref_triton_tuned | 11.71 | 45.08 |
| 1024 | 1024 | 1024 | triton_sum_tuned | 18.10 | 44.75 |
| 1024 | 1024 | 1024 | triton_two_tuned | 16.90 | 46.40 |
