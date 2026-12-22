+++
date = '2026-08-08T12:00:00+11:00'
title = 'LoRAs, torch operations and GPU roofline, Part 1'
description = "Is A @ (B + C) faster than A @ B + A @ C on a GPU? A back-of-the-envelope roofline estimate, then a PyTorch benchmark on an H100."
+++

I did some work on LoRAs earlier in the year, and while deploying the models, a GPU optimisation question came to mind. 

The beauty of low-rank adapters is that you train two small decomposition matrices without having to re-train the big backbone, then at inference time, you merge the LoRA weights back - or do you? 

This was an interesting question from a compute optimisation pov: given two projection matrices M and N, is it faster to fuse their dot product into the base weights first and run one matmul? Or to dot product the base input with the base and projections separately, then sum up the results?

```text
fused:    y = x @ (W + M @ N)
unfused:  y = x @ W + (x @ M) @ N
```

Let's make the problem simpler first. Collapse the adapter `M @ N` into one dense matrix (I know, it kind of defeats the idea of LoRAs, but humour me on this exploration), we're basically applying the distributive property of multiplication and comparing the two.

Given two matrices `A` (m × k) and `B`, `C` (both k × n), which is would be faster to multiple on GPU?

```text
sum:  A @ (B + C)
two:  A @ B + A @ C
```

We'll come back to the LoRAs in Part 3.

## Back of the napkin

How much data is being moved and calculated? If we assume a basic pytorch implementation, it would look something like this, with a kernel per operation:

```python
import torch

m, k, n = 8192, 8192, 8192
A = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
B = torch.randn(k, n, dtype=torch.bfloat16, device="cuda")
C = torch.randn(k, n, dtype=torch.bfloat16, device="cuda")

def sum_version(A, B, C):
    BC = B + C       # kernel 1, add:  reads B and C (2kn), writes BC (kn)
    return A @ BC    # kernel 2, GEMM: reads A (mk) and BC (kn), writes y (mn). 2mkn FLOPs

def two_version(A, B, C):
    AB = A @ B       # kernel 1, GEMM: reads A (mk) and B (kn), writes AB (mn). 2mkn FLOPs
    AC = A @ C       # kernel 2, GEMM: reads A (mk) and C (kn), writes AC (mn). 2mkn FLOPs
    return AB + AC   # kernel 3, add:  reads AB and AC (2mn), writes y (mn)
```

Each intermediate (`BC`, `AB`, `AC`) is written to HBM, and the next kernel reads it back. Add up the comments and you get:

| | `A @ (B + C)` | `A @ B + A @ C` |
|---|---|---|
| Kernels | add, GEMM | GEMM, GEMM, add |
| FLOPs | 2mkn + kn | 4mkn + mn |
| HBM traffic | mk + **4kn** + mn | 2mk + 2kn + **5mn** |

- The add in `sum` reads B and C and writes B + C (3kn). The GEMM then reads B + C again (kn).
- The add in `two` reads the two m × n results and writes one (3mn).

**We can already see that, if k, m and n are similar in magnitude, `A @ B + A @ C` requires more compute and moves more bytes. In this naive implementation, it will likely be the slower implementation.**

If we want to be a little bit more concrete, we can run some numbers.

Nvidia advertises the following for a H100: 989 TFLOP/s for peak bf16 GEMM and about 3.35 TB/s from HBM. Using these numbers, we can estimate how long a kernel should be expected to run for assuming negligible overheads.

We can go a step further and calculate whether each operation is compute or memory bound (the ridge is at about **295 FLOP/byte**), but for simplicity, we already know GEMMs are typically compute bound and element wise ops are memory bound for large enough m, so let's go ahead and estimate the time it takes to execute each kernel.

Take m = k = n = 8192, so each matrix has 8192² ≈ 67.1M elements. In bf16, each element is 2 bytes.

- An add is memory bound: `time ≈ bytes / 3.35 TB/s`.
- A GEMM is compute bound: `time ≈ FLOPs / 989 TFLOP/s`.

| Version | Kernel | What it costs | Amount | Estimated time |
|---|---|---|---|---|
| `A @ (B + C)` | add `B + C` | 3kn elements: read B and C, write B + C | 201M elements = 403 MB | 403 MB / 3.35 TB/s = **120 µs** |
| | GEMM `A @ BC` | 2mkn FLOPs | 1.10 TFLOP | 1.10 TFLOP / 989 TFLOP/s = **1,112 µs** |
| | **Total** | | | **1.23 ms** |
| `A @ B + A @ C` | GEMM `A @ B` | 2mkn FLOPs | 1.10 TFLOP | **1,112 µs** |
| | GEMM `A @ C` | 2mkn FLOPs | 1.10 TFLOP | **1,112 µs** |
| | add `AB + AC` | 3mn elements: read AB and AC, write y | 201M elements = 403 MB | **120 µs** |
| | **Total** | | | **2.34 ms** |

According to our napkin, `A @ B + A @ C` should take about 1.9× as long.

## Benchmark on a H100

Let's see if our numbers hold up with a quick benchmark.

My setup: 
- GPU: one H100
- precision used: bf16
- Square matrices, `m = k = n = N`

Imitating the most common scenario with matmuls: nothing stays cached on GPU L2 between calls and every kernel reads its inputs from HBM and writes its output back.

![GPU time of A @ (B + C) and A @ B + A @ C for square matrices on an H100. The second form takes 1.5x to 2x as long.](square-sweep.png)

| N | `A @ (B + C)` | `A @ B + A @ C` | two / sum |
|---|---|---|---|
| 1024 | 15.6 µs | 22.9 µs | 1.47× |
| 2048 | 38.0 µs | 62.8 µs | 1.65× |
| 4096 | 212 µs | 392 µs | 1.84× |
| 8192 | 1.68 ms | 3.34 ms | 1.98× |
| 16384 | 13.3 ms | 26.3 ms | 1.98× |

As expected. The second form does a whole extra matmul, and it takes about twice as long.

## Past our assumptions

Assuming every operation is a kernel, m=n=k and that m is large is a pretty big bag of assumptions.

In [part two](../part-2-optimising-kernels/) and three, we'll dig into these more.
