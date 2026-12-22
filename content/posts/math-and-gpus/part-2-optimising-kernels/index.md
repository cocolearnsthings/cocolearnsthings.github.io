+++
date = '2026-08-14T12:00:00+11:00'
title = 'Playing with Kernels, Part 2'
description = "Does A @ (B + C) still beat A @ B + A @ C with optimised kernels? I try torch.compile, fused Triton kernels, cuBLAS and CUTLASS."
+++

Last time, we assumed that naive pytorch was all we had our disposal, and compared `A @ (B + C)` to `A @ B + A @ C` with `A @ (B + C)` winning by about 2x on big square matrices.

```text
sum:  A @ (B + C)
two:  A @ B + A @ C

Assumptions: m=n=k and that m is large 
```

But who would be happy with leaving stones unturned?

## As the engineers love to do, I indulge myself on a journey to [optimise](https://xkcd.com/974/)...

Speeding things up usually mean running things in parallel and removing any bottlenecks.

On the `sum` option, we can fuse operations together: split B & C across GPU tiles, add them in parallel batches while multiplying and accumulating with tiles of A.

On the `two` option, `A @ B` and `A @ C` can be calculated in parallel.

(Of course, you can also use machines that can do FLOPS faster, but that's a moot point for our question!)

Both of these however, mostly reduce bytes moved across HBM, and the `two` option still does more computations. **Intuitively, we would still expect `sum` to win.**

Let's verify empirically...

## Fused Kernel Variants

These are the variants I played with.

| Family | `A @ (B + C)` | `A @ B + A @ C` | Who chooses the kernels |
| --- | --- | --- | --- |
| eager | `eager_sum` | `eager_two` | PyTorch eager mode. Each op is one kernel. Matmuls go to cuBLAS. |
| compiled | `compiled_sum`, `compiled_sum_cudagraphs` | `compiled_two`, `compiled_two_cudagraphs` | `torch.compile` (Inductor), without and with CUDA graphs |
| triton | `triton_sum` | `triton_two` | A Triton kernel written for this benchmark |
| cuda | `cuda_sum` | `cuda_two` | A CUDA C++ kernel written for this benchmark |
| cublas | none | `cublas_kcat`, `cublas_kcat_prebuilt` | torch operations, but concatenating B & C into a single matrix to perform only a single GEMM |
| cutlass | none | `cutlass_dual`, `cutlass_sm90_prebuilt` | Existing CUTLASS kernels with an add epilogue |

Same setup: H100, bf16, L2 flushed before each call. A is m × k, and B and C are k × n.
Each number is the median GPU time of one call, timed with CUDA events over 5 rounds in random order, after a 1 s warm-up at each shape (torch 2.13, Triton 3.7.1).
Matrix sizes are > 4096.

All the benchmark code is in [`libs/math-and-gpus`](https://github.com/cocolearnsthings/cocolearnsthings.github.io/tree/main/libs/math-and-gpus) in this blog's repo, with a README on how to run it.
The numbers below come from [`experiments/all_variants.py`](https://github.com/cocolearnsthings/cocolearnsthings.github.io/blob/main/libs/math-and-gpus/experiments/all_variants.py), and the full tables are in [`results/all_variants/sweep_square_tables.md`](https://github.com/cocolearnsthings/cocolearnsthings.github.io/blob/main/libs/math-and-gpus/results/all_variants/sweep_square_tables.md).

## Results

![GPU time of every variant at m = k = n = 8192 on an H100. The three unfused A @ (B + C) variants are fastest at 1.66 to 1.75 ms, the fused CUDA and Triton A @ (B + C) kernels take 2.54 ms and 2.78 ms, and every A @ B + A @ C variant takes 3.1 ms or more.](all-variants-n8192.png#half)

| Variant | N = 4096 | N = 8192 | N = 16384 | vs `eager_sum` at N = 8192 |
|---|---|---|---|---|
| `eager_sum` | 211 µs | 1.68 ms | 13.3 ms | 1.00× |
| `compiled_sum` | 213 µs | 1.66 ms | 13.3 ms | 0.99× |
| `compiled_sum_cudagraphs` | 246 µs | 1.75 ms | 13.6 ms | 1.04× |
| `triton_sum` | 340 µs | 2.78 ms | 22.5 ms | 1.66× |
| `cuda_sum` | 331 µs | 2.54 ms | 19.9 ms | 1.51× |
| `eager_two` | 389 µs | 3.30 ms | 26.0 ms | 1.97× |
| `compiled_two` | 361 µs | 3.25 ms | 25.7 ms | 1.94× |
| `compiled_two_cudagraphs` | 389 µs | 3.28 ms | 25.9 ms | 1.95× |
| `triton_two` | 372 µs | 3.27 ms | 26.5 ms | 1.95× |
| `cuda_two` | 419 µs | 3.52 ms | 29.3 ms | 2.10× |
| `cublas_kcat` | 439 µs | 3.49 ms | 26.8 ms | 2.08× |
| `cublas_kcat_prebuilt` | 346 µs | 3.13 ms | 25.8 ms | 1.86× |
| `cutlass_dual` | 563 µs | 4.89 ms | 39.1 ms | 2.91× |
| `cutlass_sm90_prebuilt` | 413 µs | 3.93 ms | 37.1 ms | 2.34× |

The last column is time over `eager_sum` time, so above 1× is slower. Run to run, a cell moves by up to about 5%, so don't read anything into gaps smaller than that.

## Does `A @ (B + C)` still win over `A @ B + A @ C` even under optimised and fused kernels?

Yes, as expected, since we're already compute bound, `A @ (B + C)` performing less computation makes it the winner.

![GPU time of A @ (B + C) next to A @ B + A @ C for the eager, compiled, compiled with CUDA graphs, Triton and CUDA families at N = 4096, 8192 and 16384. A @ (B + C) is faster in every pair: by 1.6x to 2x for eager and both compiled families, by 27% to 47% for CUDA, and by only 9% to 18% for Triton.](sum-vs-two.png)


## Does torch.compile fuse kernels?

Interestingly, torch.compile doesn't actually fuse our kernels at all.

I compiled both forms with `torch.compile(mode="max-autotune-no-cudagraphs")` and read the code Inductor generated. It is the same at N = 4096, 8192 and 16384.

Reading the [code Inductor generated](https://github.com/cocolearnsthings/cocolearnsthings.github.io/blob/main/libs/math-and-gpus/results/all_variants/codegen/compiled_sum_square_8192.py#L102-L109) for `A @ (B + C)`, there are two kernels called:

```python
triton_poi_fused_add_0.run(arg0_1, arg1_1, buf0, 67108864, stream=raw_stream0)  # buf0 = B + C
extern_kernels.mm(arg2_1, buf0, out=buf1)                                       # cuBLAS: A @ buf0
```

One add kernel that writes B + C to HBM, then one cuBLAS GEMM that reads it back. That is exactly what eager mode does.

For `A @ B + A @ C` ([generated code](https://github.com/cocolearnsthings/cocolearnsthings.github.io/blob/main/libs/math-and-gpus/results/all_variants/codegen/compiled_two_square_8192.py#L60)):

```python
extern_kernels._mm_plus_mm(arg0_1, arg1_1, arg0_1, arg2_1, out=buf0)
```

Inductor does spot this pattern. `_mm_plus_mm` runs two cuBLAS GEMMs, and the second one adds its product straight into the output of the first. So the add kernel is gone, but both GEMMs are still there.

Additionally, Using CUDA graphs also make things worse , as the CUDA graph version additionally copied A into a static input buffer on each call

So if you want `B + C` added inside the matmul, you have to write that kernel yourself. Which is what `triton_sum` is.

## But... Does fusing kernels actually help much?

You might've noticed already, fusing the kernels... didn't really help much - in fact, it often made things worse!

First of all, since we're already compute bound, fusing doesn't really help much. 
More importantly, our implementations also introduce problems.

## Let's look at our Triton `sum` code: 

Without fusing, simple GEMM can be tiled across multiple cores and have a batch of tensor-core work in flight while preparing subsequent work

With fusing, the B + C addition causes a bit of a problem on our H100: [Hopper’s WGMMA tensor-core instruction requires its right-hand operand to be in shared memory. It cannot directly consume the B+C values that the addition produces in registers](https://docs.nvidia.com/cutlass/4.8.1/media/docs/pythonDSL/guides/mma/wgmma_programming.html#global-memory-gmem-to-mma-data-flow-overview), and the fused implementation ends up doing:

```text
B and C tiles in shared memory
  -> read into registers
  -> add
  -> write the sum back to shared memory
  -> synchronize
  -> issue tensor-core multiplication
  -> wait for it to finish
```
That means instead of issuing other tensor work, compiler instead emits a completion wait at each step.

If we instead [modify the implementation](https://github.com/cocolearnsthings/cocolearnsthings.github.io/blob/main/libs/math-and-gpus/lib/triton_fused/src/lib/triton_fused/__init__.py#L58-L151) to write the tile sum of B + C to HBM, then we can get the GPU running again instead of waiting. However, this is much closer to the eager implementation, than a fused one.

![GPU time of eager A @ (B + C), the fused Triton kernel and the panel version at N = 4096, 8192 and 16384 on an H100. The panel version takes 0.21 ms, 1.56 ms and 13.3 ms, which is 40% to 47% less than the fused Triton kernel at 0.34 ms, 2.92 ms and 22.4 ms, and within 6% of eager at 0.21 ms, 1.65 ms and 13.1 ms.](sum-panels.png)

The panel version takes 40% to 47% less time than the fused Triton kernel. At N = 8192 that is 1.56 ms against 2.92 ms. **But it only gets us back level with eager.** It is about 5% ahead of eager at N = 8192 and within 2% at the other two sizes.

This implementation keeps the tensor cores busy:

{{< embed src="gemm-panel-sum.html" title="Animation of panels of B + C feeding cuBLAS GEMM, with the next add overlapping the current GEMM" height="1450" >}}

We cut B and C into panels of 1024 columns. A small Triton kernel adds one panel and writes it to HBM, and cuBLAS multiplies A by that panel. Two CUDA streams and two buffers let the add for the next panel run while the GEMM for the current one is still going:

```python
for index, (bp, cp, scratch, target) in enumerate(panels):
    slot = index % buffer_count
    with torch.cuda.stream(producer):
        # The consumer must release a slot before the producer overwrites it.
        if index >= buffer_count:
            producer.wait_event(consumed[slot])
        add_panel(bp, cp, scratch)
        ready[slot].record()
    with torch.cuda.stream(consumer):
        consumer.wait_event(ready[slot])
        torch.mm(a, scratch, out=target)
        consumed[slot].record()
```

That loop is the core of [`prepare_panel_sum`](https://github.com/cocolearnsthings/cocolearnsthings.github.io/blob/main/libs/math-and-gpus/lib/triton_fused/src/lib/triton_fused/__init__.py#L115-L126). The panel numbers come from [`experiments/triton_panels.py`](https://github.com/cocolearnsthings/cocolearnsthings.github.io/blob/main/libs/math-and-gpus/experiments/triton_panels.py).


## Being clever with torch operations

the `cuBLAS_*` implementation cleverly sidestep separate GEMMs:

```python
torch.cat([a, a], dim=1) @ torch.cat([b, c], dim=0)
```

but incur concatenations allocate and copy data. This is mitigated through `cublas_kcat_prebuilt` where the concatenation is done before hand. 

`cublas_kcat_prebuilt` performance is comparable to `eager_two`.

## What's going on with the cutlass kernels?

There are the most poorly performing kernels.

`cutlass_dual` relies on older hardware, rather than Hopper’s TMA/WGMMA path.

`cutlass_sm90_prebuilt` uses TMA and WGMMA, but we fixed the tile at 128×128×64, the cluster at 2×1×1, and the schedule at warp-specialized ping-pong
