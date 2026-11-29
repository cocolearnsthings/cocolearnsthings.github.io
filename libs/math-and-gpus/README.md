# A @ (B + C) or A @ B + A @ C?

This directory answers one interview question with theory and with measurements on an H100.

> Given 3 matrices: A of size m x k, and B, C both of size k x n. You want to compute A x (B + C).
> For most values of m, n, k, which way is faster? Bonus: why?
>
> - A x (B + C)
> - A x B + A x C

**Short answer:** A x (B + C) is faster. It does half the matmul FLOPs (2mkn against 4mkn), and a large GEMM is compute bound.
The exception is small m when the add is not fused into the matmul. Then the GEMMs are memory bound, and
A x (B + C) moves more bytes, because it writes B + C to HBM and reads it back.

**All measurements are in bf16.** A, B, C, each intermediate and each output are `torch.bfloat16`, so each GEMM is a bf16
tensor-core GEMM. No result here is for fp32, TF32 or FP8.

The original 12-variant measurements on an H100 agree, with one surprise:

- **Compute bound (m = k = n >= 4096, and m = 4096 at each N):** `A @ (B + C)` with cuBLAS is 1.8x to 2.0x faster than
  `A @ B + A @ C`.
- **Memory bound (m = 16 or m = 256, N >= 4096):** unfused `A @ B + A @ C` is 1.2x to 2.0x faster than unfused `A @ (B + C)`.
  At m = 16 and N >= 8192 it is 1.8x to 2.0x faster.
- **Fused, memory bound:** the two fused Triton kernels tie (350 us and 350 us at m = 16, N = 16384, 3.07 TB/s each).
- **Fused, compute bound (the surprise):** the fused Triton `A @ (B + C)` keeps only a small part of the 2x.
  It is 9% to 15% faster than the fused Triton `A @ B + A @ C` at m = k = n >= 4096.
  It takes 1.6x to 1.7x the time of `eager_sum`, which runs a separate add kernel.
  On Hopper the summed B tile must go back to shared memory before each `wgmma`, and the add and the matmul then run
  one after the other. See "Why fused A @ (B + C) is slow in Triton".
- **torch.compile does neither fusion that we want.** For `A @ (B + C)` it runs a separate add kernel and then one GEMM.
  For `A @ B + A @ C` it usually lowers to `_mm_plus_mm`, which is two cuBLAS GEMMs with the second adding into the first.
  So the best practical choice is `A @ (B + C)` in eager or compiled mode, unless m is small.
  CUDA graphs (mode `max-autotune`) add a copy of A to each call. They increase the GPU time in every cell.
- **The library kernels measured here compute `A @ B + A @ C`:**
  cuBLAS with a concatenated K (`[A, A] @ [B; C]`), CUTLASS DualGemm and the CUTLASS sm90 gated GEMM.
  They do 4mkn FLOPs, so in the compute-bound shapes (m = k = n >= 4096) they are 1.6x to 2.9x slower than `eager_sum`.
  In the memory-bound shapes, the best of them tie with the fused Triton kernels at the HBM read rate.
  See "Existing fused kernels".

The custom CUDA C++ family adds separate fused `A @ (B + C)` and `A @ B + A @ C` kernels.
It also provides a matching plain-GEMM reference.
See [its implementation and run commands](lib/cuda_fused/README.md).
`experiments/cuda_comparison.py` measures it against Triton and eager cuBLAS.
`experiments/cuda_calibration.py` measures the cost of fusion at fixed and independently tuned tile settings.
The [combined results](results/all_variants/) contain 14 variants. They include `cuda_sum` and `cuda_two`
from a separate [CUDA sweep](results/cuda_variants/). The measurements above describe the original 12 variants.
The [calibration](results/cuda_calibration/calibration.md) compares CUDA, Triton, and cuBLAS within each run.

The Triton package also provides the experimental `triton_sum_panels` variant.
It stores B+C panels in HBM-backed global memory and multiplies them with cuBLAS.
This is close to eager sum. Two buffers and two streams let the next addition
start while GEMM consumes the current panel. At 8192 square, repeated time was
1.682 ms against eager's 1.751 ms, with both in CUDA graphs. At 16384 it was
slightly slower than eager. Panel width also changes the cuBLAS kernel selection.
See [the explanation, control measurements, and run commands](lib/triton_fused/README.md#why-it-can-improve-sum).
The `two` expression uses the original fused implementation. The saved
`all_variants` tables do not include the sum panel variant.

## Layout

The directory has three parts. `lib/` holds the variants. `benchmark/` checks and times a list of variants.
`experiments/` holds the scripts that run experiments. Each script writes into `results/<script name>/`.
`experiments/postprocessing/` holds the scripts that combine saved results and write reports.
[`results/README.md`](results/README.md) maps each results directory to its script and explains each file type.

```text
README.md                    The question, the theory, the results and how to run the benchmark
VARIANTS.md                  Index of all variants: what each one runs, links to its code, and what its result shows
run.sh                       Waits for an idle GPU, runs the steps of one experiment on it, and logs power, clock and GPU processes
pyproject.toml               Workspace members, experiment dependencies, and the CUDA package index
uv.lock                      Locked Python dependencies for all workspace members
.python-version              The Python version used by this workspace
.gitignore                   Keeps lib/ in Git. The .gitignore of the repository root ignores lib/

benchmark/pyproject.toml     Dependencies and build settings for the benchmark
benchmark/src/benchmark/__init__.py  The method (docstring), `main` (the command line of an experiment) and the public names
benchmark/src/benchmark/shapes.py          The dtype, the shapes of the two sweeps and the inputs
benchmark/src/benchmark/timing.py          The timers, the measured roofs and the record of the launched kernels
benchmark/src/benchmark/sweeps.py          The check and sweep subcommands, the output check and the roofline model
benchmark/src/benchmark/report.py          The text report and the Markdown tables of a sweep
benchmark/src/benchmark/plots.py           The plot subcommand

experiments/all_variants.py        All variants of all families
experiments/eager_vs_compiled.py   The eager variants against their torch.compile variants. Needs torch and triton only
experiments/fused_comparison.py    The fused kernels against eager_sum
experiments/triton_panels.py       Panel, eager, and fused Triton variants, all in CUDA graphs
experiments/triton_ir.py           Writes the Triton GPU IR of the three modes of the fused Triton kernel, and a summary

lib/core/pyproject.toml       Dependencies and build settings for the shared interface
lib/core/src/lib/_variant/__init__.py  The contract between a family and the benchmark: Variant, PreparedVariant and the shared cost helpers
lib/torch_ops/src/lib/torch_ops/__init__.py    eager_sum, eager_two, cublas_kcat, cublas_kcat_prebuilt
lib/torch_ops/pyproject.toml        The direct dependencies of lib/torch_ops
lib/compiled/src/lib/compiled/__init__.py     Compiled variants, with and without CUDA graphs
lib/compiled/pyproject.toml         The direct dependencies of lib/compiled
lib/triton_fused/src/lib/triton_fused/__init__.py triton_sum, triton_two: the fused Triton kernel, its autotune configs, its launchers and its IR diagnostics
lib/triton_fused/pyproject.toml     The direct dependencies of lib/triton_fused
lib/cutlass_kernels/src/lib/cutlass_kernels/__init__.py       CUTLASS variants and kernel preparation
lib/cutlass_kernels/pyproject.toml  The direct dependencies of lib/cutlass_kernels
lib/cuda_toolchain/pyproject.toml     Compiler wheels, build tools, and Python dependencies
lib/cuda_toolchain/src/lib/cuda_toolchain/__init__.py  Shared native extension loader
lib/cuda_toolchain/src/lib/cuda_toolchain/setup_toolchain.sh  Makes the CUDA 13.0 toolkit and the CUTLASS checkout for this environment
lib/cutlass_kernels/src/lib/cutlass_kernels/dual_gemm_add.cu    CUTLASS DualGemm (examples/45_dual_gemm) with an add epilogue, bf16
lib/cutlass_kernels/src/lib/cutlass_kernels/hopper_gated_add.cu CUTLASS sm90 gated GEMM (examples/113) with an add epilogue, bf16
lib/cutlass_kernels/src/lib/cutlass_kernels/sm90_visitor_gated_act.hpp  Copy of the example 113 epilogue visitor. One line changes * to +
lib/cutlass_kernels/src/lib/cutlass_kernels/gated_builder.hpp   Unchanged copy of the example 113 builder, so it includes the changed visitor
tests/test_packages.py       Installed imports, native source files, and toolchain setup checks

details/                     One script for each claim that the sweeps do not show. Each script has its log (and IR or PTX) next to it
details/power_cap.py         The 700 W power limit: GEMM rate, power and clock for each second of a continuous load
details/flush_penalty.py     The cost of an L2 flush that ends with a write
details/skinny_fixed_cost.py The fixed cost of a memory-bound kernel at m = 16, and the causes of the small gap at N = 4096
details/triton_configs.py    Each Triton config for each mode: which ones fit in shared memory, and which one is best
details/fused_cause.py       Why the fused Triton A @ (B + C) is slow: one changed factor for each kernel, with the PTX
details/transposed.py        The transposed fused Triton kernel
details/lora_single.py       C = A @ B (one LoRA adapter on one linear layer): merged W' against the unfused forms, the swap cost, bf16 error

results/README.md                        The map from each results directory to its script, and the content of each file type
results/all_variants/check.txt           Max relative error of each variant against an fp32 reference, at shapes that are not tile multiples
results/all_variants/sweep_square.json   The raw data of the square sweep: each round of each cell, the measured roofs, the baseline name
results/all_variants/sweep_grid.json     The same for the grid sweep
results/all_variants/sweep_*.txt         All measurements of each cell as text: GPU time with its range, wall time, model time,
                                         rates, sample count, error against the fp32 reference, launched kernels, Triton config
results/all_variants/sweep_*_tables.md   The tables of this README: GPU time, spread over the rounds, wall time
results/all_variants/codegen/*.py        The Inductor output code of the four compiled variants at each shape
results/all_variants/times.png           Against N, for each variant: median GPU time, executed tensor-core TFLOP/s and HBM traffic TB/s
results/all_variants/speedup.png         Time of eager_sum / time of each variant, against N
results/all_variants/variants_by_shape.png  The GPU time of each variant, one line for each shape
results/all_variants/heatmap_gpu.png     GPU time of each variant in the grid sweep: m against k = n
results/all_variants/heatmap_wall.png    Wall time of each variant in the grid sweep: m against k = n
results/all_variants/heatmap_speedup.png Speedup of each variant over eager_sum in the grid sweep: m against k = n
results/all_variants/heatmap_sum_over_two.png  Time of each _sum variant / time of its _two variant in the grid sweep
results/all_variants/smi_*.csv           Power, clock, temperature and throttle reasons of the GPU each 200 ms during each step
results/all_variants/apps_*.txt          The compute processes on the GPU during each step. Proof that the GPU was not shared
results/all_variants/*.log               Full stdout and stderr of each step. Git ignores these files
results/triton_ir/*.ttgir                The Triton GPU IR of the single, sum and two kernels at N = 4096
results/triton_ir/summary.txt            Shared memory, wgmma count and wgmma wait depth of each Triton kernel
results/triton_ir/smi_ir.csv, apps_ir.txt  The GPU state and the GPU processes during the ir step
```

The files of the CUDA C++ family:

```text
lib/cuda_fused/                    cuda_sum, cuda_two and the calibration function ref_cuda. See lib/cuda_fused/README.md
experiments/cuda_comparison.py     cuda_sum and cuda_two against triton_sum, triton_two and eager_sum
experiments/cuda_variants.py       cuda_sum and cuda_two with an eager_sum control, for the combined results
experiments/postprocessing/merge_into_all_variants.py  Adds the CUDA sweep rows to all_variants and regenerates its reports
experiments/cuda_calibration.py    The cost of fusion against matching plain-GEMM kernels, at fixed and tuned tile configs
results/cuda_comparison/           The output of experiments/cuda_comparison.py
results/cuda_variants/             The CUDA sweep rows, control measurements, and source snapshots
results/cuda_calibration/          The output of experiments/cuda_calibration.py
```

## Theory

All counts are in elements. Multiply by 2 for bf16 bytes.

### Unfused: each op is its own kernel

| | A @ (B + C) | A @ B + A @ C | GEMM, then GEMM with beta = 1 |
|---|---|---|---|
| Kernels | add, GEMM | GEMM, GEMM, add | GEMM, GEMM that adds into the first result |
| HBM traffic | mk + **4kn** + mn | 2mk + **2kn** + 5mn | 2mk + 2kn + 3mn |
| FLOPs | **2mkn** + kn | **4mkn** + mn | 4mkn + mn |

- The add of A @ (B + C) reads B and C and writes B + C (3kn). The GEMM then reads B + C again (kn).
- The final add of A @ B + A @ C reads two m x n tensors and writes one (3mn).
- A GEMM with beta = 1 reads the first result and adds into it, so it needs no add kernel (2mn instead of 3mn).
  `torch.compile` emits this form (`_mm_plus_mm`).

### Which cost decides

The arithmetic intensity of a GEMM is about 2mkn / (2(mk + kn + mn)) FLOP/byte. For m = k = n = N, that is about N / 3.
The H100 ridge point is about 990 TFLOP/s / 3.35 TB/s, or about 300 FLOP/byte (spec numbers).
With the measured sustained roofs (see "Results"), it is about 220 FLOP/byte.

- **Large m, k, n (compute bound):** FLOPs decide. A @ (B + C) does half the tensor-core work, so it is about 2x faster.
  The add costs 3kn elements of traffic, which is small next to 2mkn FLOPs.
  The fused form can thus save at most the add kernel. A form with two products always does twice the tensor-core work.
- **Small m (memory bound):** bytes decide. The kn term is the largest, and A @ (B + C) pays it twice.
  Unfused A @ B + A @ C moves fewer bytes when 2kn > mk + 4mn, for example when m << k, n.
  At m = 16, k = n = 4096, A @ B + A @ C moves about half the bytes, so it can be about 2x faster.

### Fused: one kernel for the whole expression

| | Fused A @ (B + C) | Fused A @ B + A @ C |
|---|---|---|
| Compulsory HBM traffic | mk + 2kn + mn | mk + 2kn + mn (the same) |
| Tensor-core FLOPs | 2mkn | 4mkn |
| Extra work | about kn x (m / BLOCK_M) adds on the CUDA cores | none |

- Fused A @ B + A @ C does not read A twice. Each K-step loads one A tile and uses it with the B tile and the C tile,
  into one accumulator. This is the same as one GEMM `[A, A] @ [B; C]` with K' = 2k.
- So, fused, the only difference is FLOPs. Fused A @ (B + C) is never slower in this model.
  In the compute-bound regime it is about 2x faster. In the memory-bound regime the two tie.
- Each output row block adds its B and C tiles again, so the adds happen m / BLOCK_M times.
  The adds run on the CUDA cores, which are about 12x slower than the tensor cores
  (measured in `../202611_pairwise_distance_benchmarking/`).
  With BLOCK_M = 128 the adds still cost about 1/20 of the second GEMM that they replace.
- Tiles of B and C are read from L2 or HBM about m / BLOCK_M times, not one time. The compulsory traffic above is a floor.

### A hardware cost that the model does not show

On Hopper, `wgmma` must read its B operand from shared memory. Only the A operand can come from registers.
A kernel that adds B + C in the prologue must load the B and C tiles into shared memory, read them into registers,
add them, and write the sum back to shared memory before the `wgmma`. This breaks the asynchronous
TMA to `wgmma` pipeline, uses more shared memory and leaves fewer pipeline stages.
In theory, you can avoid the write-back if you compute the transpose, out^T = (B + C)^T A^T. Then the sum is the register operand.
The results below show that this cost is real in Triton, and that the transpose does not fix it in Triton 3.7.

### When A @ B + A @ C wins

1. **No fusion, small m.** See "Unfused" above.
2. **B and C have a different structure.** The distributive law saves a GEMM only if B + C costs the same to multiply as B.
   - C is low rank (C = UV, as in LoRA): A @ C = (A @ U) @ V is very cheap. B + UV is dense.
   - C is sparse (2:4 or block sparse): B + C is dense, so the sparse kernel is lost.
   - B and C have different dtypes or quantization scales (for example FP8 B and bf16 C).
     To add them, you must dequantize, so the whole GEMM runs in the slower dtype.
3. **Reuse.** If A @ B is cached or is necessary for other work, A @ B + A @ C costs one new GEMM.

The shape alone (k very large or very small) does not change the fused result. It changes the unfused result only
through the 2kn > mk + 4mn condition.

## The variants

For each variant's implementation, code links and significance, see [VARIANTS.md](VARIANTS.md).

| Variant | What it runs |
|---|---|
| `eager_sum` | `a @ (b + c)`: an add kernel, then cuBLAS |
| `eager_two` | `a @ b + a @ c`: two cuBLAS GEMMs, then an add kernel |
| `compiled_sum` | `torch.compile(mode="max-autotune-no-cudagraphs")` of `eager_sum` |
| `compiled_two` | `torch.compile(mode="max-autotune-no-cudagraphs")` of `eager_two` |
| `compiled_sum_cudagraphs` | `torch.compile(mode="max-autotune")` of a module that computes `eager_sum`. B and C are buffers of the module. A is the argument. Each call copies A into the static input buffer of one CUDA graph, then replays the graph |
| `compiled_two_cudagraphs` | `torch.compile(mode="max-autotune")` of a module that computes `eager_two`, with the same buffers, the same copy of A and the same replay |
| `triton_sum` | One Triton kernel: each K-step loads A, B and C tiles and does `tl.dot(a, b + c)` |
| `triton_two` | One Triton kernel: each K-step loads A, B and C tiles and does `tl.dot(a, b)` and `tl.dot(a, c)` |
| `cuda_sum` | One CUDA C++ kernel: add B and C tiles on chip, round to BF16, then multiply by A with FP32 accumulation |
| `cuda_two` | One CUDA C++ kernel: multiply A by separate B and C tiles into one FP32 accumulator |
| `cublas_kcat` | `cat([a, a], 1) @ cat([b, c], 0)`: one cuBLAS GEMM with K = 2k computes A @ B + A @ C. The two concat kernels are timed |
| `cublas_kcat_prebuilt` | The same GEMM, with the concatenated operands made before the timing |
| `cutlass_dual` | CUTLASS DualGemm, 128x128x32 tiles, sm80 `mma.sync`. Each A tile is loaded one time for B and C. Each product is rounded to bf16 before the add |
| `cutlass_sm90_prebuilt` | CUTLASS sm90 gated GEMM, TMA + `wgmma`, pingpong 128x128x64, cluster 2x1x1. B and C are one 2n x k operand, made before the timing. The add is in fp32 |

The contract of a variant is in [`lib/core/src/lib/_variant/__init__.py`](lib/core/src/lib/_variant/__init__.py): `Variant(name, expression, prepare, kernel_costs)`.
`prepare(a, b, c)` returns `PreparedVariant(run, build_report, artifacts)`.
`prepare` does all work that is not part of a timed call: compiles, autotuning, the record of a CUDA graph and operand layouts.
Thus the first call of `run()` does the same work as each later call.

The Triton kernels are one `@triton.jit` function with a `MODE` constexpr, so they share the tiling code,
the grouped program order and the list of autotuning configs. The function has a third mode, `MODE_SINGLE`, which
computes `a @ b` only. No variant uses it. `experiments/triton_ir.py` and the scripts in `details/` compare the two
fused modes with it.
The modes do not always get the same set of configs. `triton_sum` and `triton_two` keep more tiles in shared memory than
the plain mode, and the autotuner skips, without a message, each config that needs more than the 227 KiB of shared memory.
The selected config and the skipped configs of each cell are in `results/all_variants/sweep_*.json`.

Shapes:

| Sweep | m | k = n = N | Inputs + output fit in the 50 MiB L2 |
|---|---|---|---|
| `square` | N | 1024, 2048, 4096, 8192, 16384 | N = 1024 (8 MiB), N = 2048 (32 MiB) |
| `grid` | 16 | 1024, 2048, 4096, 8192, 16384 | N = 1024 (4 MiB), N = 2048 (16 MiB) |
| `grid` | 256 | 1024, 2048, 4096, 8192, 16384 | N = 1024 (5 MiB), N = 2048 (18 MiB) |
| `grid` | 4096 | 1024, 2048, 4096, 8192, 16384 | N = 1024 (20 MiB), N = 2048 (48 MiB) |

- **`grid` is the realistic shape family.** It is the shape of a linear layer with a LoRA adapter: A is the activations
  with m rows (batch x tokens), and B and C are the k x n weights W and delta-W. The hidden size N is large,
  and m is small or large as the batch is. The groups m = 16 and m = 256 are memory bound. The group m = 4096 is compute bound.
- **`square` is the compute-bound limit case.** m increases with N, so the FLOPs for each byte increase with N.
  It shows the largest gain of `A @ (B + C)`. A real layer does not usually have m = k = n.

All timed shapes have k = n and powers of 2. All shapes have a k that is a multiple of 256, because the fused Triton
kernels need it. The `check` step runs (m, k, n) = (16, 1024, 1024), (1024, 1024, 2048) and (100, 2048, 1000),
for correctness only.

All tensors are bf16, so each timed GEMM is a bf16 GEMM. TF32 applies only to an fp32 matmul, and no timed call has one.
The only fp32 matmul is the reference of the output check. It is not timed, and it is true fp32: the benchmark does not change
`torch.backends.cuda.matmul.allow_tf32` (default False), and `reference()` stops if it is True.
Each sweep records `dtype`, `allow_tf32` and `float32_matmul_precision` in `sweep_*.json` and in the first lines
of `sweep_*.txt`.

### How the time is measured

Each cell is timed in 5 rounds. Each round uses a new random order of the variants.

| Measurement | Method | Meaning |
|---|---|---|
| GPU elapsed time with cold inputs | CUDA events, with a 256 MiB L2 flush before each call | Elapsed time between GPU markers. This can include waits for CPU submission. |
| Repeated wall time | `torch.utils.benchmark.Timer.blocked_autorange(min_run_time=0.2)`, with no flush | Elapsed time per call for repeated calls on the same inputs. CPU submission overlaps GPU execution. Inputs can stay in L2. |

The difference between these measurements is not CPU overhead. Their cache conditions differ.
Repeated wall time is not the latency of one isolated request.
The sweep does not condition power or set GPU clocks. `run.sh` records power and clocks for inspection.
The separate burst and sustained roof measurements remain in `measure_roofs`.

The work at each shape, in this order:

1. The sweep computes the fp32 reference. It frees the temporary fp32 inputs before preparing the variants.
2. Each variant's `prepare` completes compilation, autotuning, graph capture and operand preparation.
3. The sweep checks the prepared output against the fp32 reference.
4. Five CUDA-event samples estimate the GPU time. The sweep selects 20 to 300 GPU samples per round,
   with a target of 60 ms of measured operation time. The estimate is not a reported sample.
5. In each round, the event timer runs one untimed call and initializes its events before collecting samples.
   The wall timer then selects its own batch size and collects timed blocks for at least 0.2 seconds.
   It preserves the caller's PyTorch thread count. Calibration and warmup take extra time.
6. The sweep records the CUDA kernels that each variant launches. It resets the compiler state and frees the shape's inputs.
7. The sweep writes JSON, text and Markdown reports after each shape. A stopped sweep retains its completed shapes.

Each reported time is the median of the round medians. Both measurements include a range across rounds in the text report
and a spread table in Markdown. The JSON also stores each wall timer's block averages in ms per call,
its calls per block, and its interquartile range (the width of the middle half of its samples).
The JSON `timing` object records the method, wall-time budget, PyTorch thread count and conditioning policy.
The merge script rejects runs with different timing settings.

The event timer records one event before each call and one after it, in the current CUDA stream.
The call must use that stream or join other streams before returning.
A cache flush runs before each start event. The CPU can submit the measured work while the flush runs.
If submission falls behind, the event interval includes GPU idle time. Use a timeline to check representative variants.
An intermediate such as B + C can still hit in L2 within one call.
The flush ends with a read. The supporting measurements are in `details/flush_penalty.txt`.

The "model" column is a roofline estimate. For each kernel it uses the larger of FLOPs / measured GEMM rate
and bytes read / read rate + bytes written / write rate. It ignores L2 hits and fixed kernel costs.

## Results

The saved results below use the timing method recorded with their run. Runs without a `timing` object use
fixed-count wall timing and a one-second `settle` loop before each round. Do not merge them with Timer-based runs.

From 2026-11-28 on an AWS `p5.48xlarge` devbox: H100 80GB HBM3, torch 2.13.0+cu130, Triton 3.7.1.
The combined files are in [`results/all_variants/`](results/all_variants/).
For the content of each file type, see [`results/README.md`](results/README.md).

`results/all_variants/` has these 14 variants: `eager_sum`, `eager_two`, `compiled_sum`, `compiled_two`,
`compiled_sum_cudagraphs`, `compiled_two_cudagraphs`, `triton_sum`, `triton_two`, `cublas_kcat`, `cublas_kcat_prebuilt`,
`cutlass_dual`, `cutlass_sm90_prebuilt`, `cuda_sum` and `cuda_two`.

The first 12 variants were measured together. The CUDA rows were measured in separate `cuda_variants` runs,
with `eager_sum` as a control. The merge keeps the original rows and their baseline.
Thus a CUDA speedup against an original row compares separate runs. The `merged` records in the JSON identify the source runs.
Use the [CUDA sweep](results/cuda_variants/) for its same-run eager control, and the
[calibration](results/cuda_calibration/calibration.md) for same-run CUDA, Triton, and cuBLAS comparisons.

The numeric tables and analysis embedded below describe the original 12-variant runs.
The linked tables and plots in `results/all_variants/` include all 14 variants.

The output check passed for each variant at each shape. In the original runs, the largest relative error is 4.8e-3 in the sweeps and 4.4e-3 in
[`check.txt`](results/all_variants/check.txt). The tolerance is 2e-2.

Measured roofs. Each sweep measures them before its first shape:

| Roof | `square` sweep | `grid` sweep |
|---|---|---|
| HBM read | 3.16 TB/s | 3.16 TB/s |
| HBM write | 3.28 TB/s | 3.28 TB/s |
| HBM copy (read and write) | 3.01 TB/s | 3.02 TB/s |
| bf16 cuBLAS GEMM at 8192^3, continuous load for 8 s (at the 700 W power limit) | 672 TFLOP/s | 680 TFLOP/s |
| bf16 cuBLAS GEMM at 8192^3, first 0.5 s after 15 s of idle time | 716 TFLOP/s | 706 TFLOP/s |

The GEMM roof is not a strict ceiling. The rate depends on the power state: in the square sweep `cublas_kcat_prebuilt`
gets 794 TFLOP/s at N = 4096, where the flush between the calls keeps the GPU below the power limit, and 681 TFLOP/s at N = 16384.

Each cell of the tables is the median GPU time in us and, in brackets, the speedup over `eager_sum` (more than 1x is faster).
All measurements of each cell are in `sweep_*.txt`. The spread of each cell over the 5 rounds and the wall times are in
[`sweep_square_tables.md`](results/all_variants/sweep_square_tables.md) and [`sweep_grid_tables.md`](results/all_variants/sweep_grid_tables.md).

The plots:

| Plot | What it shows |
|---|---|
| [`speedup.png`](results/all_variants/speedup.png) | Time of `eager_sum` / time of each variant, against N. One column for `square`, then one column for each m of `grid` |
| [`times.png`](results/all_variants/times.png) | The same columns, with three rows: median GPU time, executed tensor-core TFLOP/s and HBM traffic TB/s. The two rate rows show the measured roofs |
| [`variants_by_shape.png`](results/all_variants/variants_by_shape.png) | The GPU time of each variant. One panel for each group of shapes, one line for each N |
| [`heatmap_gpu.png`](results/all_variants/heatmap_gpu.png) | One heat map for each variant from the grid sweep: m on the y axis, k = n on the x axis. Each cell is the median GPU time in us |
| [`heatmap_wall.png`](results/all_variants/heatmap_wall.png) | The same heat maps for the wall time in us |
| [`heatmap_speedup.png`](results/all_variants/heatmap_speedup.png) | The same heat maps for the GPU-time speedup over `eager_sum`. Blue is faster than `eager_sum`, red is slower |
| [`heatmap_sum_over_two.png`](results/all_variants/heatmap_sum_over_two.png) | One heat map for each family that has the two expressions: time of the `_sum` variant / time of the `_two` variant. Below 1 (red), `A @ (B + C)` is faster |

In each line plot, a solid line is a variant that computes `A @ (B + C)` and a dashed line is a variant that computes
`A @ B + A @ C`. The green band shows the sizes where the inputs and the output fit in L2.

![speedup](results/all_variants/speedup.png)

![time of A @ (B + C) / time of A @ B + A @ C](results/all_variants/heatmap_sum_over_two.png)

`heatmap_sum_over_two.png` is the answer to the question for the LoRA-shaped family:

- **m = 4096:** each `_sum` variant is faster than its `_two` variant at each N. For the eager pair the ratio is 0.51 to 0.56.
- **m = 16 and m = 256, eager pair:** `eager_sum` is slower at N >= 4096 (ratio 1.23 to 1.97) and faster at N <= 2048
  (ratio 0.73 to 0.90), where all tensors fit in L2.
- **Triton pair:** the ratio is 0.81 to 1.12 in all cells. A fused kernel removes the traffic penalty at small m,
  and the fused Triton `A @ (B + C)` does not get the 2x at large m.
- The two dark red cells of the compiled pairs (m = 256, N = 2048 and m = 4096, N = 1024) are cells where
  Inductor selected a slow kernel for `compiled_two`. See "Caveats".

### Achieved rates against the roofs

A time alone does not show if a kernel is at the roofline. `times.png` shows, below the time of each variant,
the two rates that the variant gets, with the measured roofs of the same sweep as horizontal lines:

- **Executed tensor-core TFLOP/s:** the GEMM FLOPs that the variant executes (2mkn for one GEMM, 4mkn for the two-GEMM forms)
  divided by the GPU time.
- **HBM traffic TB/s:** the compulsory bytes that all kernels of the variant read and write (the "Theory" tables)
  divided by the GPU time. An intermediate that stays in L2 is counted, so this rate is too high in the L2-resident shapes.

These are not the rates in `sweep_*.txt`. Those count the same useful work for all variants (2mkn FLOPs and the
bytes of a fused kernel), so they are the time in a different unit.

![time and achieved rates](results/all_variants/times.png)

- **Square, N >= 8192: the cuBLAS variants are at the compute roof.** They execute 628 to 703 TFLOP/s.
  The roof is 672 TFLOP/s (continuous load) to 716 TFLOP/s (after idle). `triton_two` is also there (664 to 672 TFLOP/s).
  Their HBM traffic is 0.61 TB/s or less, far below the 3.0 TB/s roof. So the factor of 2 between `eager_sum` and `eager_two`
  is a factor of 2 in FLOPs at the same rate.
- **Square: three kernels are not at the roof.** `triton_sum` executes 391 to 395 TFLOP/s at N >= 8192 (58% of the roof),
  `cutlass_dual` 450 TFLOP/s and `cutlass_sm90_prebuilt` 474 to 559 TFLOP/s. They are below the two roofs,
  so their limit is the kernel, not the hardware. For `triton_sum`, see "Why fused A @ (B + C) is slow in Triton".
- **Square, N = 4096: some variants are above the continuous-load roof** (up to 794 TFLOP/s). See the note on the power state above.
- **m = 16, N = 16384: all variants but three are at the HBM roof.** They move 2.98 to 3.09 TB/s. The roof is 3.02 TB/s (copy)
  to 3.16 TB/s (read). The exceptions are `cutlass_sm90_prebuilt` (2.56 TB/s), `compiled_two_cudagraphs` (2.89 TB/s)
  and `cublas_kcat` (2.92 TB/s).
  The tensor-core rate is 49 TFLOP/s or less, below 8% of its roof.
  `eager_sum` is also at the roof (3.05 TB/s). It is 2x slower than `eager_two` because it moves 2x the bytes at the same rate.
- **m = 16, N <= 8192: the variants are below the two roofs** (2.02 to 2.92 TB/s at N = 8192, 0.95 to 2.76 TB/s at N = 4096).
  The fixed cost of each kernel is a large part of the time there (see "m = 16" below).
- **m = 256, N = 16384: the two-GEMM cuBLAS forms are near the two roofs.** `eager_two` executes 711 TFLOP/s and moves 2.93 TB/s.
  This shape is near the ridge point of the form with two GEMMs. `eager_sum` moves 3.04 TB/s and executes 193 TFLOP/s: it is memory bound.
- **m = 4096: the picture is that of the square sweep.** At N >= 4096 the cuBLAS variants execute 592 to 788 TFLOP/s,
  `triton_sum` 392 to 405 TFLOP/s and `cutlass_dual` 448 to 484 TFLOP/s.

### Square: m = k = n = N (compute bound for N >= 2048)

| Variant | N=1024 | N=2048 | N=4096 | N=8192 | N=16384 |
|---|---|---|---|---|---|
| `eager_sum` | 15.0 (1.00x) | 38.3 (1.00x) | 211 (1.00x) | 1,679 (1.00x) | 13,264 (1.00x) |
| `eager_two` | 23.2 (0.65x) | 62.7 (0.61x) | 389 (0.54x) | 3,300 (0.51x) | 26,021 (0.51x) |
| `compiled_sum` | 14.8 (1.01x) | 38.5 (1.00x) | 213 (0.99x) | 1,664 (1.01x) | 13,265 (1.00x) |
| `compiled_two` | 19.2 (0.78x) | 55.1 (0.70x) | 361 (0.58x) | 3,249 (0.52x) | 25,668 (0.52x) |
| `compiled_sum_cudagraphs` | 33.4 (0.45x) | 58.1 (0.66x) | 246 (0.86x) | 1,750 (0.96x) | 13,633 (0.97x) |
| `compiled_two_cudagraphs` | 37.4 (0.40x) | 73.8 (0.52x) | 389 (0.54x) | 3,277 (0.51x) | 25,925 (0.51x) |
| `triton_sum` | 17.8 (0.84x) | 49.5 (0.77x) | 340 (0.62x) | 2,784 (0.60x) | 22,477 (0.59x) |
| `triton_two` | 16.8 (0.89x) | 53.4 (0.72x) | 372 (0.57x) | 3,275 (0.51x) | 26,491 (0.50x) |
| `cublas_kcat` | 23.3 (0.64x) | 72.6 (0.53x) | 439 (0.48x) | 3,494 (0.48x) | 26,845 (0.49x) |
| `cublas_kcat_prebuilt` | 14.0 (1.08x) | 48.5 (0.79x) | 346 (0.61x) | 3,130 (0.54x) | 25,847 (0.51x) |
| `cutlass_dual` | 24.8 (0.60x) | 78.6 (0.49x) | 563 (0.37x) | 4,887 (0.34x) | 39,107 (0.34x) |
| `cutlass_sm90_prebuilt` | 17.4 (0.86x) | 61.6 (0.62x) | 413 (0.51x) | 3,932 (0.43x) | 37,094 (0.36x) |

- The unfused theory holds. At N >= 4096, the cuBLAS forms of `A @ B + A @ C` take 1.6x to 2.1x the time of `eager_sum`.
  `eager_two` takes 1.85x at N = 4096 and 1.96x to 1.97x at N >= 8192.
- The add kernel of `eager_sum` is the most that a fused `A @ (B + C)` can save. The model gives its cost: the add moves
  3kn elements at the HBM rate, and the GEMM does 2mkn FLOPs. The sweep does not measure a GEMM without the add.
- At N = 1024 and 2048 (in L2), fixed costs of each kernel are a large part of the time, so the 2x gap shrinks to 1.55x and 1.64x.
- `compiled_sum` has the same GPU time as `eager_sum` (within 2% at each N). The two run an add kernel and one GEMM.
  At N = 2048 the GEMM of `compiled_sum` is a Triton mm template, not cuBLAS (see "Caveats").
- **Spread.** The range of a cell over the 5 rounds is 6% or less, with four exceptions of 12% to 18%:
  `compiled_two` and `compiled_sum_cudagraphs` at N = 8192, and `compiled_sum` and `compiled_sum_cudagraphs` at N = 16384.
  Do not make a conclusion from a difference of less than 5% in this sweep.
  For example, the order of `eager_two`, `compiled_two`, `compiled_two_cudagraphs`, `cublas_kcat_prebuilt` and `triton_two` at N >= 8192 is not a result.

### Grid, m = 16: k = n = N (memory bound)

| Variant | N=1024 | N=2048 | N=4096 | N=8192 | N=16384 |
|---|---|---|---|---|---|
| `eager_sum` | 13.0 (1.00x) | 18.6 (1.00x) | 48.8 (1.00x) | 185 (1.00x) | 704 (1.00x) |
| `eager_two` | 17.0 (0.76x) | 20.7 (0.90x) | 39.5 (1.23x) | 102 (1.81x) | 357 (1.97x) |
| `compiled_sum` | 12.6 (1.03x) | 19.2 (0.97x) | 62.4 (0.78x) | 184 (1.00x) | 701 (1.00x) |
| `compiled_two` | 13.8 (0.94x) | 17.4 (1.07x) | 37.5 (1.30x) | 98.2 (1.88x) | 354 (1.99x) |
| `compiled_sum_cudagraphs` | 20.4 (0.63x) | 30.3 (0.61x) | 67.2 (0.73x) | 203 (0.91x) | 720 (0.98x) |
| `compiled_two_cudagraphs` | 22.1 (0.59x) | 29.6 (0.63x) | 55.8 (0.87x) | 117 (1.58x) | 373 (1.89x) |
| `triton_sum` | 10.8 (1.20x) | 14.1 (1.32x) | 31.2 (1.57x) | 94.0 (1.97x) | 350 (2.01x) |
| `triton_two` | 11.3 (1.15x) | 15.7 (1.18x) | 30.0 (1.63x) | 94.4 (1.96x) | 350 (2.01x) |
| `cublas_kcat` | 17.9 (0.72x) | 27.0 (0.69x) | 81.6 (0.60x) | 288 (0.64x) | 1,103 (0.64x) |
| `cublas_kcat_prebuilt` | 9.8 (1.32x) | 14.1 (1.31x) | 30.6 (1.60x) | 93.5 (1.98x) | 348 (2.02x) |
| `cutlass_dual` | 24.4 (0.53x) | 39.9 (0.47x) | 70.8 (0.69x) | 133 (1.39x) | 358 (1.96x) |
| `cutlass_sm90_prebuilt` | 14.4 (0.90x) | 19.6 (0.95x) | 38.0 (1.28x) | 111 (1.67x) | 421 (1.67x) |

Effective bandwidth = compulsory bytes of a fused kernel, 2(mk + 2kn + mn), divided by the time. All variants have the
same numerator here, so a low value can mean more bytes moved, not a slower rate. For the rate of the bytes that each
variant moves, see "Achieved rates against the roofs":

| Variant | N=4096 | N=8192 | N=16384 |
|---|---|---|---|
| `eager_sum` | 1.38 TB/s | 1.45 TB/s | 1.53 TB/s |
| `eager_two` | 1.70 TB/s | 2.64 TB/s | 3.01 TB/s |
| `triton_sum`, `triton_two` | 2.16 to 2.25 TB/s | 2.85 to 2.86 TB/s | 3.07 TB/s |

- The unfused theory holds. `eager_sum` reaches about half of the HBM read rate because it moves about 4kn elements, not 2kn.
  At N >= 8192, `eager_two` and `compiled_two` are 1.8x to 2.0x faster.
- The fused theory holds. `triton_sum` and `triton_two` tie (350 us and 350 us at N = 16384, 94.0 us and 94.4 us at N = 8192).
  The extra FLOPs of `triton_two` cost nothing here.
- The fused kernels are at the HBM limit. At N = 16384 the roofline model gives 341 us and the two measured times are 350 us.
  The difference is the fixed cost of a kernel. It is a larger part of the time at smaller N, which is why the effective bandwidth
  increases with N. The time fits "fixed cost + bytes / speed": 9 us + bytes / 3.13 TB/s for `triton_sum`, and
  8 us + bytes / 3.16 TB/s for one cuBLAS GEMM `a @ b` (the name `ref_cublas` in `details/skinny_fixed_cost.txt`).
- At N = 4096 the gap between `eager_two` and `eager_sum` is only 1.23x. The main cause is fixed cost: each kernel has about 8 us
  that does not change with the number of bytes, and `A @ B + A @ C` has three kernels where `A @ (B + C)` has two.
  The ratio increases with N: 0.88, 1.11, 1.21, 1.56, 1.63, 1.82, 1.88, 1.97 for N = 2048, 3072, 4096, 5120, 6144, 8192, 12288, 16384.
  There are two smaller effects (`details/skinny_fixed_cost.txt`):
  - At N = 4096 cuBLAS selects a split-K kernel with a second reduce kernel. One GEMM is then about 2 us slower than the line
    through the sizes next to it, and `eager_two` has two GEMMs.
  - At N >= 5120, B + C does not fit in L2, and the GEMM of `eager_sum` is 5 us to 8 us slower than the same GEMM on cold data.
    A flush after the add removes this cost, which agrees with modified lines that the add leaves in L2.
  An L2 hit on B + C does not make the GEMM faster at N = 4096: a flush after the add changes its time by 0.2 us.
- One cuBLAS GEMM `a @ b` at N = 16384 takes 178 us, half the time of a fused kernel, because it reads only B, not B and C
  (`details/skinny_fixed_cost.txt`).
- **Spread.** The range of a cell over the 5 rounds is 1.2% or less at N >= 4096, and 6.1% or less at the smaller N.

### Grid, m = 256: k = n = N (memory bound, with more compute)

| Variant | N=1024 | N=2048 | N=4096 | N=8192 | N=16384 |
|---|---|---|---|---|---|
| `eager_sum` | 12.9 (1.00x) | 20.7 (1.00x) | 57.3 (1.00x) | 189 (1.00x) | 712 (1.00x) |
| `eager_two` | 17.7 (0.73x) | 23.7 (0.87x) | 46.1 (1.24x) | 114 (1.66x) | 387 (1.84x) |
| `compiled_sum` | 13.1 (0.98x) | 20.0 (1.04x) | 56.5 (1.01x) | 188 (1.00x) | 710 (1.00x) |
| `compiled_two` | 14.8 (0.87x) | 42.0 (0.49x) | 42.6 (1.34x) | 108 (1.75x) | 380 (1.88x) |
| `compiled_sum_cudagraphs` | 32.0 (0.40x) | 39.2 (0.53x) | 75.8 (0.76x) | 209 (0.90x) | 733 (0.97x) |
| `compiled_two_cudagraphs` | 33.8 (0.38x) | 62.1 (0.33x) | 61.3 (0.93x) | 130 (1.45x) | 402 (1.77x) |
| `triton_sum` | 13.1 (0.99x) | 20.6 (1.01x) | 48.9 (1.17x) | 126 (1.50x) | 363 (1.96x) |
| `triton_two` | 12.7 (1.02x) | 24.0 (0.87x) | 45.0 (1.27x) | 113 (1.67x) | 397 (1.80x) |
| `cublas_kcat` | 18.7 (0.69x) | 31.6 (0.66x) | 92.4 (0.62x) | 300 (0.63x) | 1,129 (0.63x) |
| `cublas_kcat_prebuilt` | 10.8 (1.20x) | 16.7 (1.24x) | 36.8 (1.56x) | 103 (1.84x) | 370 (1.92x) |
| `cutlass_dual` | 24.7 (0.52x) | 40.1 (0.52x) | 72.1 (0.79x) | 148 (1.28x) | 574 (1.24x) |
| `cutlass_sm90_prebuilt` | 14.4 (0.90x) | 20.4 (1.02x) | 36.7 (1.56x) | 117 (1.62x) | 437 (1.63x) |

- The order of the unfused forms is that of m = 16. `eager_two` is 1.24x, 1.66x and 1.84x faster than `eager_sum`
  at N = 4096, 8192 and 16384. At N <= 2048, `eager_sum` is faster.
- The fused Triton kernels do not tie here. `triton_two` is faster at N = 4096 and N = 8192, and `triton_sum` is faster
  at N = 16384 (363 us against 397 us). The compute part is not negligible at m = 256.
- `cublas_kcat_prebuilt` is within 3% of the fastest variant at each N.
- `compiled_two` and `compiled_two_cudagraphs` are slow at N = 2048 (42.0 us and 62.1 us, against 23.7 us for `eager_two`).
  Inductor selected one Triton template kernel there, not `_mm_plus_mm`. See "Caveats".
- **Spread.** The range of a cell over the 5 rounds is 2.4% or less at N >= 4096, and 6.2% or less at the smaller N.

### Grid, m = 4096: k = n = N (compute bound)

| Variant | N=1024 | N=2048 | N=4096 | N=8192 | N=16384 |
|---|---|---|---|---|---|
| `eager_sum` | 23.1 (1.00x) | 59.3 (1.00x) | 212 (1.00x) | 846 (1.00x) | 3,616 (1.00x) |
| `eager_two` | 43.2 (0.53x) | 116 (0.51x) | 390 (0.54x) | 1,583 (0.53x) | 6,477 (0.56x) |
| `compiled_sum` | 23.5 (0.99x) | 62.9 (0.94x) | 212 (1.00x) | 843 (1.00x) | 3,644 (0.99x) |
| `compiled_two` | 55.5 (0.42x) | 102 (0.58x) | 364 (0.58x) | 1,530 (0.55x) | 6,339 (0.57x) |
| `compiled_sum_cudagraphs` | 46.2 (0.50x) | 86.0 (0.69x) | 246 (0.86x) | 894 (0.95x) | 3,714 (0.97x) |
| `compiled_two_cudagraphs` | 75.9 (0.30x) | 124 (0.48x) | 391 (0.54x) | 1,576 (0.54x) | 6,521 (0.55x) |
| `triton_sum` | 29.8 (0.78x) | 93.7 (0.63x) | 340 (0.62x) | 1,366 (0.62x) | 5,607 (0.64x) |
| `triton_two` | 31.6 (0.73x) | 103 (0.57x) | 374 (0.57x) | 1,611 (0.53x) | 6,964 (0.52x) |
| `cublas_kcat` | 45.0 (0.51x) | 127 (0.47x) | 443 (0.48x) | 1,767 (0.48x) | 7,230 (0.50x) |
| `cublas_kcat_prebuilt` | 29.0 (0.80x) | 92.1 (0.64x) | 349 (0.61x) | 1,504 (0.56x) | 6,452 (0.56x) |
| `cutlass_dual` | 46.0 (0.50x) | 154 (0.38x) | 568 (0.37x) | 2,432 (0.35x) | 9,815 (0.37x) |
| `cutlass_sm90_prebuilt` | 33.7 (0.69x) | 103 (0.57x) | 412 (0.51x) | 1,820 (0.47x) | 9,019 (0.40x) |

- The result is that of the square sweep. `eager_sum` is 1.8x to 2.0x faster than `eager_two` at each N.
  At N = 4096 the shape is the same as in the square sweep, and the times agree within 1%.
- `triton_sum` takes 1.55x to 1.61x the time of `eager_sum` at N >= 2048.
  `triton_two` takes 1.10x to 1.24x the time of `triton_sum` at N >= 2048.
- `compiled_two` and `compiled_two_cudagraphs` are slow at N = 1024 (55.5 us and 75.9 us, against 43.2 us for `eager_two`).
  Inductor selected one Triton template kernel there, not `_mm_plus_mm`. See "Caveats".
- **Spread.** The range of a cell over the 5 rounds is 6% or less, with three exceptions of 9% to 14%:
  `compiled_two` at N = 8192, and `compiled_sum_cudagraphs` at N = 8192 and N = 16384.

### Why fused A @ (B + C) is slow in Triton

`triton_sum` does the same tensor-core FLOPs as a plain Triton GEMM. With the best config of each mode, it takes
1.72x to 1.74x the time of the plain mode at m = k = n = 4096 and 8192, and `triton_two` takes 2.0x
(`details/triton_configs.txt`). In the square sweep, `triton_sum` is 9% to 15% faster than `triton_two` at N >= 4096, not 2x.

The configs are not the same for the three modes. In the square sweep at N >= 2048, the autotuner selects the 256x128x64 tile for
`triton_sum` and `triton_two`. The best tile of the plain mode is 128x256x64 (`details/triton_configs.txt`).
`triton_two` cannot use 128x256x64: it needs 240 KiB of shared memory, and the limit is 227 KiB.

`uv run python experiments/triton_ir.py` (the `ir` step of `run.sh`) compiles the three modes with one fixed config
(128x128x64, 3 stages, 8 warps) at m = k = n = 4096 and reads their TTGIR. The output is in
[`results/triton_ir/`](results/triton_ir/summary.txt):

| Kernel | Shared memory | `warp_group_dot` per K-step | Sum written back to shared memory | `warp_group_dot_wait pendings` |
|---|---|---|---|---|
| single (plain GEMM) | 96 KiB | 1 | no | 1 in the loop |
| sum (`triton_sum`) | 128 KiB | 1 | yes (`local_alloc`) | 0 |
| two (`triton_two`) | 144 KiB | 2 | no | 0 |

The PTX of the kernels (`details/fused_cause_*.ptx`) shows the same thing in the instructions that the GPU runs:

- The `wgmma` of the plain kernel takes two shared-memory descriptors (A and B). When an add is on the A side, A becomes
  a list of registers and B stays a descriptor. There is no `wgmma` form with B in registers.
- Each K-step of `triton_sum` does: `ld.shared` of the B and C tiles into registers, `add.bf16x2`, `st.shared` of the sum,
  `fence.proxy.async.shared`, `bar.sync` (all warps wait), `wgmma`, then `wgmma.wait_group 0`.
- The plain kernel has `wgmma.wait_group 1` in the loop: one `wgmma` stays in flight while the next tiles load.
  With `wait_group 0`, each `wgmma` must complete before the `ld.shared` and the add of the next step start.

`details/fused_cause.py` changes one factor of the plain kernel at a time. Each cell is the time divided by the time
of the plain kernel with the same config, at N = 4096 and (in brackets) at N = 8192:

| Kernel | What it adds to the plain kernel | 256x128x64 | 128x256x64 | 128x128x64 |
|---|---|---|---|---|
| `A @ (B + B)` | An add on the B side, with no second operand load | 1.31x (1.36x) | 1.70x (1.76x) | 1.40x (1.23x) |
| `A @ (B + C)` (`triton_sum`) | A second operand load and an add on the B side | 1.54x (1.59x) | 2.01x (2.05x) | 2.30x (1.96x) |
| `(A + A2) @ B` | A second operand load and an add on the A side | 1.42x (1.51x) | 1.33x (1.39x) | 1.69x (1.47x) |
| `A @ B + A @ C` (`triton_two`) | A second operand load and a second `wgmma` | 1.79x (1.85x) | does not fit | 1.93x (1.69x) |

The ratios change by up to 0.1 between two runs of the script.

- **The add on the B side alone costs 1.2x to 1.8x.** `A @ (B + B)` has the write to shared memory and `wait_group 0`, and it loads no more data than the plain kernel.
  With the best tile for the fused kernel (256x128x64), this is about 60% of the slowdown of `triton_sum`.
- **The second operand tile costs the remainder.** It needs more `cp.async` copies and more shared memory in each K-step.
- **The stall is not the only cause.** `(A + A2) @ B` keeps `wait_group 1` and has no write to shared memory, because A can be a
  register operand. It is still 1.3x to 1.7x the plain kernel. So an add before the `wgmma` is not free in Triton 3.7 on the two sides.
- The experiment does not separate the cost of the `st.shared` write, the `bar.sync` and the `wait_group 0` from each other.

A transposed kernel, out^T = (B + C)^T A^T with `tl.dot(tl.trans(b + c), tl.trans(a))`, makes the sum the register operand.
It is 1.6x slower than `triton_sum` with the best config of each (547 us against 336 us at N = 4096, 4,188 us against 2,579 us
at N = 8192), so it is not in the benchmark. Its IR shows that Triton 3.7 still writes the sum to shared memory for the transpose,
and that it loads B and C with no prefetch. The script, the log and the IR are `details/transposed.*`.
A kernel that keeps the full 2x would need warp specialization: producer warps add B + C into a shared-memory stage while
consumer warps run `wgmma` on the previous stage.

### Existing fused kernels

A survey of cuBLAS and CUTLASS v4.8.1 for a kernel that computes either expression in one launch:

| Kernel | Computes | Change needed | Used here as |
|---|---|---|---|
| cuBLAS GEMM, K = 2k | `[A, A] @ [B; C]` = A @ B + A @ C | None, if the data is stored as `[A, A]` and `[B; C]` | `cublas_kcat`, `cublas_kcat_prebuilt` |
| CUTLASS `examples/45_dual_gemm` (sm80) | A @ B0 and A @ B1 with one A load, combined in the epilogue | Epilogue: add, not SiLU-and-multiply | `cutlass_dual` |
| CUTLASS `examples/113_hopper_gemm_activation_fusion` (sm90) | One GEMM against B and C interleaved in groups of 8 columns, epilogue `x0 * act(x1)` | Epilogue: `x0 + x1` (one line in a copy of `sm90_visitor_gated_act.hpp`) | `cutlass_sm90_prebuilt` |
| CUTLASS `examples/37` (`gemm_layernorm_mainloop_fusion.h`) | Per-column scale and bias of A in the mainloop | Cannot add a second matrix | Not used |
| CUTLASS `examples/55` (sm90 mixed input, register operand) | Type conversion and per-group scale of one operand in registers before `wgmma` | Cannot add a second matrix. It shows the mechanism that a fast fused A @ (B + C) would need | Not used |

No kernel adds two operand matrices in the mainloop, so no library kernel computes A @ (B + C) with 2mkn FLOPs in one launch.

What the results show:

- **Compute bound:** all of the existing kernels do 4mkn FLOPs. `cublas_kcat` is within 6% of `eager_two` at N >= 8192
  in the square sweep (1 GEMM launch, but the same FLOPs). The two CUTLASS kernels are slower than cuBLAS: they execute
  450 and 474 TFLOP/s at N = 16384, against 655 to 685 TFLOP/s for the cuBLAS forms of `A @ B + A @ C`.
  DualGemm uses sm80 `mma.sync`, not `wgmma`.
  The sm90 kernel uses an example config (pingpong 128x128x64) that is not tuned for large shapes.
- **Memory bound:** `cublas_kcat_prebuilt` (348 us) and `cutlass_dual` (358 us) are within 3% of the fused Triton kernels (350 us)
  at m = 16, N = 16384, at the HBM limit. `cutlass_sm90_prebuilt` is slower (421 us). `cublas_kcat` is 3.2x slower than the prebuilt form,
  because the two concat kernels write [A, A] and [B; C] to HBM.
- DualGemm rounds each product to bf16 before the add (`dual_epilogue.h` passes bf16 fragments to the combine step).
  The error is still 4.0e-3 to 4.8e-3, the same as `eager_two`.

### What torch.compile does

From `results/all_variants/codegen/` and the launched kernels in `sweep_*.txt`. The first three items are for the mode
`max-autotune-no-cudagraphs`. The last item is for the mode `max-autotune`, which adds CUDA graphs:

- `compiled_sum`: no prologue fusion at any shape, although `torch._inductor.config.prologue_fusion` is True.
  It runs `triton_poi_fused_add_0` (writes B + C), then one GEMM that reads only A and B + C.
  The GEMM is `extern_kernels.mm` (cuBLAS) in 12 of the 20 cells and a Triton mm template (`triton_tem_fused_add_mm_1`) in 8 cells.
  For example, `compiled_sum_square_4096.py` lines 102 and 109 (cuBLAS), and `compiled_sum_square_2048.py` lines 213 and 221 (template).
- `compiled_two`: Inductor matches `A @ B + A @ C` to `extern_kernels._mm_plus_mm` in 18 of the 20 cells
  (line 60 of `compiled_two_square_4096.py`).
  It is two cuBLAS GEMMs, the second with beta = 1 (`nvjet ... bz`, then `nvjet ... badd`). It has no add kernel and no copy.
  In these 18 cells `compiled_two` is 1% to 19% faster than `eager_two`.
  In the other two cells (m = 256, N = 2048 and m = 4096, N = 1024) Inductor selected one Triton template kernel,
  `triton_tem_fused_add_0`. `compiled_two` is 1.77x and 1.28x slower than `eager_two` there.
- The GPU time of `compiled_sum` is within 4% of that of `eager_sum` in 18 of the 20 cells. The exceptions are
  m = 16, N = 4096 (62.4 us against 48.8 us) and m = 4096, N = 2048 (62.9 us against 59.3 us). See "Caveats".
  The repeated wall time is different. At N <= 2048, in all four groups, the wall time of a compiled call without CUDA graphs is
  67 us to 140 us. The wall time of `eager_sum` is 24 us to 59 us there.
  Compiled calls are slower than eager calls in these repeated wall measurements. These times include GPU execution.
- `compiled_sum_cudagraphs` and `compiled_two_cudagraphs`: each timed call replays one CUDA graph. The graph has the same kernels
  as the matching variant without CUDA graphs, at every shape.
  - **Input copy.** The compiled object is a module that holds B and C as buffers. A is its argument.
    torch copies each argument of a CUDA graph into a static input buffer before each replay. It does not copy a buffer of the module.
    Thus one call copies A only: one `multi_tensor_apply` kernel before the kernels of the graph (two at m = k = n = 16384).
    If B and C are arguments of a compiled function, torch copies all of B and C on each call. That is why the set-up uses buffers.
  - **GPU time.** It is more than that of the matching variant without CUDA graphs in every cell.
    The copy has a fixed cost of about 18 us to 20 us: the difference is 18 us to 20 us in the square sweep at N <= 2048,
    19 us to 23 us at m = 256 and 19 us to 20 us at m = 16, N >= 8192.
    The difference is less at m = 16, N <= 2048 (8 us to 12 us). It is more when A is large: 256 us and 369 us at m = k = n = 16384,
    where the copy reads and writes 512 MiB.
    At N = 16384 the time is 1.01x to 1.06x that of the matching variant, in all four groups.
  - **Wall time.** At N <= 2048, in all four groups, a call takes 120 us to 135 us.
    That is 2.2x to 5.1x the wall time of `eager_sum`.
  - These CUDA-graph variants have higher repeated wall times than eager here. They also copy A on each call.

### Caveats

- The roofline model ignores L2 and the fixed cost of each kernel. At N <= 2048 the measured GPU time is 0.9x to 18x the model time.
- **Inductor `max-autotune` does not always select the same kernel between runs.** It times its candidates during the compile,
  and the fastest candidate at that moment wins. An empty Inductor cache directory does not change this.
  In these results:
  - `compiled_two` and `compiled_two_cudagraphs` selected the single Triton template `triton_tem_fused_add_0` at m = 256, N = 2048
    and at m = 4096, N = 1024. They are much slower there than in the cells next to them (42.0 us at m = 256, N = 2048,
    against 14.8 us at N = 1024 and 42.6 us at N = 4096).
  - `compiled_sum` selected a Triton mm template, not cuBLAS, in 8 cells: N = 2048 in the square sweep, N = 1024, 8192 and 16384
    at m = 16, N = 2048 and 4096 at m = 256, and N = 1024 and 2048 at m = 4096. Its GPU time is within 6% of `eager_sum` in these cells.
  Do not make a conclusion about `torch.compile` from one cell of a compiled variant.
- `compiled_sum` at m = 16, N = 4096 takes 62.4 us, against 48.8 us for `eager_sum`, with the same cuBLAS kernels and an add kernel
  of the same work. The spread of the cell is 0.2%. The cause is not known. Do not make a conclusion from this cell.
- The Triton kernels use pointer loads (`cp.async`), not TMA descriptors or warp specialization.
  The plain mode of the kernel is not a weak GEMM for the compute-bound shapes: with its best config it takes 205 us at
  m = k = n = 4096 and 1,634 us at 8192 (`details/triton_configs.txt`). In the square sweep `eager_sum`, which is one add kernel
  and one cuBLAS GEMM, takes 211 us and 1,679 us. The two numbers of each pair are from different runs.
- The Triton config list is short. Of 8 more configs, none is faster than the best config of the list for any mode at N = 4096
  and N = 8192 (`details/triton_configs.txt`). The Triton results are still for this list, not for the best possible kernel.
- GPU clocks can change during a run. A warmup does not guarantee operation at the power limit.
  The separate GEMM roof experiment measures how the rate changes during a longer load.
- The scripts and the logs in `details/` use the name `ref_cublas` for one cuBLAS GEMM `a @ b`, and the names `single` and `plain`
  for the plain mode of the Triton kernel. These are labels of the detail studies. They are not variants of the benchmark.

## Dependencies

This directory is a uv workspace. Each package has a `pyproject.toml` with its direct dependencies.
The workspace has one `uv.lock` and one `.venv`. The root project installs all variant families.
All members use compatible versions of their dependencies.

| Package | Import | Direct dependencies |
|---|---|---|
| `benchmark` | `benchmark` | gemm-core, torch, triton, matplotlib |
| `lib/core` | `lib._variant` | torch |
| `lib/torch_ops` | `lib.torch_ops` | gemm-core, torch |
| `lib/compiled` | `lib.compiled` | gemm-core, gemm-torch-ops, torch, triton |
| `lib/triton_fused` | `lib.triton_fused` | gemm-core, torch, triton |
| `lib/cuda_fused` | `lib.cuda_fused` | gemm-core, gemm-cuda-toolchain, torch |
| `lib/cutlass_kernels` | `lib.cutlass_kernels` | gemm-core, gemm-cuda-toolchain, torch |
| `lib/cuda_toolchain` | `lib.cuda_toolchain` | torch, ninja, setuptools, filelock, CUDA compiler and CCCL wheels |

`lib` is a Python namespace. Do not add `lib/__init__.py` in the workspace or in a member's `src` directory.
Each family owns its code under `src/lib/<family>/`. Packages are installed in editable mode.
Scripts can import `benchmark` and `lib.<family>` without changes to `sys.path`.

The supported platform is Linux x86_64. The workspace uses Python 3.13.11, torch 2.13.0+cu130,
triton 3.7.1, and matplotlib 3.10.8. The root selects the PyTorch CUDA 13.0 package index.
uv downloads its own Python. It does not install packages into the Canva environment or system Python.
Run commands through uv. Do not activate the Canva environment for this project.

The native packages need a compatible host C++ compiler, Bash, Git, and network access for the first build.
g++ 11.4 is tested. They use Ninja, which uv installs. They do not need Make or CMake.
GPU runs need an H100-class GPU and a compatible NVIDIA driver. `run.sh` also needs `nvidia-smi`.

uv installs CUDA compiler components 13.0.88 and CCCL headers 13.0.85 from the locked Python wheels.
On the first native build, `lib.cuda_toolchain` assembles those tools and fetches CUTLASS v4.8.1.
The setup script pins the CUTLASS revision. Git downloads are separate from `uv.lock`.
Both native families use CuTe or CUTLASS headers. Neither family imports the other.
The toolchain and native builds use a cache under `~/.cache/gemm_bench`, specific to the Python environment
and Torch version. CUDA runtime headers come from this workspace's environment.
Compilation runs during variant preparation, before benchmark timing.

## Run

1. Install uv if it is missing. Python does not need to be installed first.

   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

   Open a new shell if `uv` is not on PATH. From this directory, install the locked dependencies:

   ```bash
   uv sync --locked --no-active
   uv run --no-active python -c 'import sys; print(sys.executable); print(sys.base_prefix)'
   ```

   The executable must be in this directory's `.venv`. Its base Python must be managed by uv.
   `--no-active` ignores a different activated environment. Do not set `UV_PROJECT_ENVIRONMENT`
   to the Canva environment. No change to the shell's default Python is needed.

2. The first native build prepares its toolchain automatically. To prepare and compile before a run:

   ```bash
   uv run --no-active python -c 'from lib.cuda_fused import build_extension; build_extension()'
   ```

   The first build needs network access and can take several minutes. Later calls use cached files.
   To supply your own tools, set both `CUDA_HOME` and `CUTLASS_DIR` before starting Python.
   `CUDA_HOME` must contain a CUDA 13.0 toolkit. `CUTLASS_DIR` must contain CUTLASS v4.8.1.
   The CUDA compiler must match the CUDA runtime headers. The host compiler must support that CUDA version.

3. Run all steps of the default experiment (`all_variants`) on one GPU. The argument is the nvidia-smi index of the GPU.
   The steps are `check`, `sweep_square`, `sweep_grid`, `plot` and `ir`, in this order.
   The script waits until the GPU has no compute process.
   In the results above, the square sweep took 9 minutes and the grid sweep took 21 minutes.
   The first run is longer, because the toolchain downloads and the CUTLASS kernels compile:

   ```bash
   ./run.sh 0
   ```

4. Or run `check` first (it makes the toolchain and builds the CUTLASS kernels), then the two sweeps on two GPUs at the same time, then the plots:

   ```bash
   ./run.sh 0 check
   ```

   ```bash
   ./run.sh 0 sweep_square & ./run.sh 1 sweep_grid & wait
   ```

   ```bash
   ./run.sh 0 plot ir
   ```

5. To run a different experiment, set `EXPERIMENT` to the name of its script in `experiments/`.
   The steps are the same, without `ir`. The output goes into `results/<name>/`:

   ```bash
   EXPERIMENT=eager_vs_compiled ./run.sh 0
   ```

6. Or call an experiment script directly, from this directory. The subcommands are `check`, `sweep` and `plot`.
   `sweep` runs the two sweeps, or the sweeps that `--sweeps` names (`square`, `grid`).
   A direct call does not wait for an idle GPU and does not write the `smi_*.csv` and `apps_*.txt` logs:

   ```bash
   CUDA_VISIBLE_DEVICES=0 TORCHINDUCTOR_CACHE_DIR="$(mktemp -d)" uv run --no-active python experiments/all_variants.py check
   ```

   ```bash
   CUDA_VISIBLE_DEVICES=0 TORCHINDUCTOR_CACHE_DIR="$(mktemp -d)" uv run --no-active python experiments/all_variants.py sweep --sweeps grid
   ```

   ```bash
   uv run --no-active python experiments/all_variants.py plot
   ```

   ```bash
   CUDA_VISIBLE_DEVICES=0 uv run --no-active python experiments/triton_ir.py
   ```

7. Inductor keeps its autotune choices in a cache directory (`/tmp/torchinductor_<user>` by default).
   Stale entries from a different `torch.compile` run can make the `compiled_*` variants select other kernels.
   `run.sh` sets `TORCHINDUCTOR_CACHE_DIR` to a new, empty directory for each GPU step. For a direct call, set it as in step 6.
   An empty cache does not make the choice the same in each run (see "Caveats").

8. If a step stops with `POLLUTED`, a different process used the GPU during the step. Discard its results and run the step again.
   Do not use a result without `apps_<step>.txt` that shows only the benchmark process.

9. A sweep always runs all variants of the experiment at all sizes, in one process, and replaces `sweep_<sweep>.*` in the results directory.
   Do not put rows of different runs in one file: the GPU power state makes times of different runs differ by some percent.

10. After a sweep, copy the tables of `sweep_<sweep>_tables.md` into this README and check each sentence that cites a number.

### How to add a variant

1. Make a `Variant` (see [`lib/core/src/lib/_variant/__init__.py`](lib/core/src/lib/_variant/__init__.py)) as a module attribute of a family package, with the name of the variant.
   Add it to `VARIANTS` and to `__all__` of the package.
   - `prepare(a, b, c)` must do all compiles, autotuning and operand layouts, and must return a `PreparedVariant`.
     The first call returned by `prepare` must be ready to measure. Timer warmup is not a substitute for preparation.
   - `kernel_costs(m, k, n)` returns the FLOPs and the HBM elements of each kernel of one call. The roofline model and the rate plots use it.
   - Use a name that ends in `_sum` or `_two` if the family has the two expressions. `heatmap_sum_over_two.png` pairs the variants by this part of the name.
2. For a new family, copy a sibling package's layout into `lib/<family>/`.
   Set its project name, direct dependencies, and `module-name` in `pyproject.toml`.
   Put the code in `src/lib/<family>/__init__.py` and export `VARIANTS`.
   Add the project to the root dependencies and workspace sources. Run `uv lock` and `uv sync`.
   Add the family to "Dependencies" above and to [VARIANTS.md](VARIANTS.md).
3. Import the variant in each experiment that must measure it, and add it to the `variants` list of that experiment.
   The order of the list is the order of the tables and the plots. The plots give each variant a color and a marker from its position in the list.

### How to add an experiment

1. Copy [`experiments/eager_vs_compiled.py`](experiments/eager_vs_compiled.py) to `experiments/<name>.py`.
2. Import the variants that the experiment compares. Give `benchmark.main` the list `variants`, the name of the `baseline`
   variant (the speedups are relative to it) and the directory `results`.
3. Set `results` to `results/<name>`, with the same name as the script. `run.sh` writes the logs of the steps into that directory.
4. Run it with `EXPERIMENT=<name> ./run.sh GPU_INDEX`.
5. Add a row for the directory to [`results/README.md`](results/README.md).

### Package checks

To add a dependency to one package, use its project name:

```bash
uv add --package gemm-triton-fused packaging
```

uv updates that package's `pyproject.toml` and the shared `uv.lock`.
Commit both files. Existing dependencies stay at their locked versions unless the new requirement conflicts.

Run the CPU checks and the CUDA tests from this directory:

```bash
uv run --no-active python -m unittest discover -s tests -v
uv run --no-active python -m lib.cuda_fused.test_cuda_fused --require-gpu
```

The CUDA tests compile the extension and need an idle H100-class GPU.
To build distributable packages, run `uv build --all-packages`.
The wheels include native source and headers. They compile the native extension on first use.
They declare the CUDA compiler wheels as dependencies. The NVIDIA driver and CUTLASS source are separate.

Before publishing packages outside this workspace:

1. Publish `gemm-core` and `gemm-cuda-toolchain` to the chosen package index.
2. Publish `gemm-torch-ops`, then the other families and `gemm-benchmark`.
3. Configure the CUDA PyTorch index in each consuming project. Workspace source settings are not wheel metadata.
4. Verify the host compiler, NVIDIA driver, and GPU before deployment. Python wheels do not install these tools.
