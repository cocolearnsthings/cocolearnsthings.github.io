# Variant index

This file explains each variant of the benchmark, links to its code, and says what its result shows.
For the theory and the full result tables, see [README.md](README.md).

A is m x k. B and C are k x n. All tensors are bf16, row-major and contiguous.

## Naming

Each variant name is `<family>_<expression>` with optional suffixes.

| Part | Meaning |
|---|---|
| `_sum` | Computes `A @ (B + C)`. Tensor-core work: 2mkn FLOPs. |
| `_two` | Computes `A @ B + A @ C`. Tensor-core work: 4mkn FLOPs. |
| `_cudagraphs` | `torch.compile` with CUDA graphs. Each call replays one CUDA graph. |
| `_prebuilt` | The variant needs a special operand layout. That layout is made before the timing starts, so the time is for the GEMM only. |
| `_panels` | Triton addition and cuBLAS GEMM in N panels. Each call replays a CUDA graph without input copies. |

| Family | `A @ (B + C)` | `A @ B + A @ C` | Who chooses the kernels | Package and its pip packages |
|---|---|---|---|---|
| [eager](#eager) | [`eager_sum`](#eager_sum) | [`eager_two`](#eager_two) | PyTorch eager mode. Each op is one kernel. Matmuls go to cuBLAS. | [`lib/torch_ops`](lib/torch_ops/src/lib/torch_ops/__init__.py), [`pyproject.toml`](lib/torch_ops/pyproject.toml) |
| [compiled](#compiled) | [`compiled_sum`](#compiled_sum), [`compiled_sum_cudagraphs`](#compiled_sum_cudagraphs) | [`compiled_two`](#compiled_two), [`compiled_two_cudagraphs`](#compiled_two_cudagraphs) | `torch.compile` (Inductor) | [`lib/compiled`](lib/compiled/src/lib/compiled/__init__.py), [`pyproject.toml`](lib/compiled/pyproject.toml) |
| [triton](#triton) | [`triton_sum`](#triton_sum) | [`triton_two`](#triton_two) | A Triton kernel written for this benchmark | [`lib/triton_fused`](lib/triton_fused/src/lib/triton_fused/__init__.py), [`pyproject.toml`](lib/triton_fused/pyproject.toml) |
| [triton panels](#triton_sum_panels) | [`triton_sum_panels`](#triton_sum_panels) | none | Triton add and cuBLAS GEMM on separate streams | [Code and run commands](lib/triton_fused/README.md) |
| [cuda](#cuda) | [`cuda_sum`](#cuda_sum) | [`cuda_two`](#cuda_two) | Custom CUDA C++ kernels with WMMA or CuTe WGMMA | [`lib/cuda_fused`](lib/cuda_fused/src/lib/cuda_fused/__init__.py), [`pyproject.toml`](lib/cuda_fused/pyproject.toml) |
| [cublas](#cublas) | none | [`cublas_kcat`](#cublas_kcat), [`cublas_kcat_prebuilt`](#cublas_kcat_prebuilt) | cuBLAS, one GEMM call | [`lib/torch_ops`](lib/torch_ops/src/lib/torch_ops/__init__.py), [`pyproject.toml`](lib/torch_ops/pyproject.toml) |
| [cutlass](#cutlass) | none | [`cutlass_dual`](#cutlass_dual), [`cutlass_sm90_prebuilt`](#cutlass_sm90_prebuilt) | Existing CUTLASS kernels with an add epilogue | [`lib/cutlass_kernels`](lib/cutlass_kernels/src/lib/cutlass_kernels/__init__.py), [`pyproject.toml`](lib/cutlass_kernels/pyproject.toml) |
| [ref](#ref) | none | none | Baselines that compute `A @ B` only: [`ref_cuda`](#ref_cuda) | `ref_cuda`: [`lib/cuda_fused`](lib/cuda_fused/src/lib/cuda_fused/__init__.py) |

The cublas and cutlass families use existing GEMM kernels and have no `A @ (B + C)` variant.
See "Existing fused kernels" in [README.md](README.md).

The cuda family implements the operand addition in a custom GEMM loop.

## Where the code is

`lib/` holds the variants, one package for each family. `benchmark/` checks and times a list of variants.
It reads only the fields of `Variant` and `PreparedVariant`, and it imports no family.
Each script in `experiments/` imports the variants that it compares and calls `benchmark.main`.

| What | Code |
|---|---|
| The contract of a variant (name, expression, prepare, kernel costs) | [`Variant`](lib/core/src/lib/_variant/__init__.py#L18-L37) |
| What `prepare` returns (run, build report, artifacts) | [`PreparedVariant`](lib/core/src/lib/_variant/__init__.py#L40-L54) |
| The shared cost helpers | [`gemm_cost`](lib/core/src/lib/_variant/__init__.py#L57-L59), [`fused_cost`](lib/core/src/lib/_variant/__init__.py#L62-L64) |
| The list of the variants of one family | `VARIANTS` in the `__init__.py` of each family package |
| The variants and the baseline of one experiment | The `benchmark.main` call of each script in `experiments/`, for example [`eager_vs_compiled.py`](experiments/eager_vs_compiled.py#L15-L21) |
| The command line of an experiment (`check`, `sweep`, `plot`) | [`main`](benchmark/src/benchmark/__init__.py#L83-L101) |
| The fused Triton kernel (all three modes) | [`_matmul_kernel`](lib/triton_fused/src/lib/triton_fused/__init__.py#L275-L320), [`triton_matmul`](lib/triton_fused/src/lib/triton_fused/__init__.py#L165-L180), [autotune configs](lib/triton_fused/src/lib/triton_fused/__init__.py#L183-L193) |
| The CUTLASS wrappers | [`lib/cutlass_kernels/src/lib/cutlass_kernels/__init__.py`](lib/cutlass_kernels/src/lib/cutlass_kernels/__init__.py) |
| The shapes of the two sweeps, and the inputs | [`SWEEPS`](benchmark/src/benchmark/shapes.py#L12-L15), [`make_inputs`](benchmark/src/benchmark/shapes.py#L18-L24) |
| The roofline model of each variant (FLOPs and HBM bytes for each kernel) | [`model_ms`](benchmark/src/benchmark/sweeps.py#L155-L163), with the [`kernel_costs`](lib/core/src/lib/_variant/__init__.py#L32-L37) field of each variant |
| Timing (GPU time with L2 flushed before each call, and wall time; 5 rounds in random order) | [`sweep`](benchmark/src/benchmark/sweeps.py#L41-L127), [`event_ms`](benchmark/src/benchmark/timing.py#L19-L36), [`wall_ms`](benchmark/src/benchmark/timing.py#L39-L46), [`settle`](benchmark/src/benchmark/timing.py#L49-L54) |
| Which CUDA kernels a variant launches | [`launched_kernels`](benchmark/src/benchmark/timing.py#L104-L112) |
| Correctness against an fp32 reference, in `check` and at each timed shape | [`check`](benchmark/src/benchmark/sweeps.py#L25-L38), [`reference`](benchmark/src/benchmark/sweeps.py#L138-L143), [`max_rel_err`](benchmark/src/benchmark/sweeps.py#L146-L152) |
| The measured roofs | [`measure_roofs`](benchmark/src/benchmark/timing.py#L57-L76) |
| The reports and the plots | [`write_tables`](benchmark/src/benchmark/report.py#L9-L61), [`plot`](benchmark/src/benchmark/plots.py#L14-L51) |

Each "Result" line below gives the median GPU time at N = 16384 from `results/all_variants/`: for the `square` sweep
(m = k = n = N, compute bound) and for the m = 16 group of the `grid` sweep (m = 16, k = n = N, memory bound).
The speedup is against `eager_sum`. More than 1x is faster.
The combined reports contain 14 variants. The original 12 variants share one run per sweep.
The CUDA rows come from separate runs in [results/cuda_variants/](results/cuda_variants/), with their own eager control.
The JSON `merged` records identify those runs. Comparisons between CUDA and the original rows therefore span runs.

---

## eager

PyTorch eager mode. Each op launches its own kernel. Every intermediate result goes to HBM.
`prepare` calls the variant one time, so cuBLAS selects its kernel before the timing.

### eager_sum

- **Computes:** `a @ (b + c)`. Code: [function](lib/torch_ops/src/lib/torch_ops/__init__.py#L29-L31), [variant](lib/torch_ops/src/lib/torch_ops/__init__.py#L39-L44).
- **Kernels:** an ATen elementwise add that writes B + C (k x n), then one cuBLAS GEMM (`nvjet_sm90_*`).
- **Model cost:** [add: 3kn elements, GEMM: 2mkn FLOPs](lib/torch_ops/src/lib/torch_ops/__init__.py#L43).
- **Significance:** the baseline. It is the answer that the theory recommends, with no fusion.
  The add is cheap when the GEMM is compute bound. When m is small, the add doubles the traffic on the largest tensors (B, C).
- **Result:** square 13,264 us (1.00x). m = 16: 704 us (1.00x), about 1.5 TB/s, half the HBM read rate.

### eager_two

- **Computes:** `a @ b + a @ c`. Code: [function](lib/torch_ops/src/lib/torch_ops/__init__.py#L34-L36), [variant](lib/torch_ops/src/lib/torch_ops/__init__.py#L46-L51).
- **Kernels:** two cuBLAS GEMMs, then an elementwise add of the two m x n results.
- **Model cost:** [2 GEMMs and an add of 3mn](lib/torch_ops/src/lib/torch_ops/__init__.py#L50).
- **Significance:** the naive answer that the question wants you to reject. It does 2x the FLOPs.
  It reads B and C only one time each, so it wins when m is small.
- **Result:** square 26,021 us (0.51x). m = 16: 357 us (1.97x).

---

## compiled

The eager functions through `torch.compile(dynamic=False)`, made new for each shape. `compiled_sum` and `compiled_two` use
the mode `max-autotune-no-cudagraphs`. The `_cudagraphs` variants use the mode `max-autotune`, which adds CUDA graphs.
`prepare` calls the new `torch.compile` object [three times](lib/compiled/src/lib/compiled/__init__.py#L104-L112): Inductor compiles on the first call, and a
cudagraphs variant records its CUDA graph on the second call. Each timed call is thus a steady-state call.
The Inductor output code for each variant and shape is in `results/all_variants/codegen/`.

Inductor `max-autotune` times its candidate kernels during the compile, and it does not always select the same kernel between runs.
The "Kernels" lines below give the kernels of `results/all_variants/`. See "Caveats" in [README.md](README.md).

### compiled_sum

- **Computes:** `eager_sum` compiled. Code: [variant](lib/compiled/src/lib/compiled/__init__.py#L73-L78), [compile call](lib/compiled/src/lib/compiled/__init__.py#L43-L47).
- **Kernels:** `triton_poi_fused_add_0` (a Triton add that writes B + C), then `extern_kernels.mm` (cuBLAS, 12 of the 20 cells)
  or a Triton mm template (`triton_tem_fused_add_mm_1`, 8 cells).
  Inductor does no prologue fusion here, although `torch._inductor.config.prologue_fusion` is True.
  Example: [`results/all_variants/codegen/compiled_sum_square_4096.py`](results/all_variants/codegen/compiled_sum_square_4096.py#L102-L109).
- **Model cost:** [the same as eager_sum](lib/compiled/src/lib/compiled/__init__.py#L77).
- **Significance:** tests whether the compiler fuses the add into the matmul. It does not. Its GPU time is within 4% of that of
  `eager_sum` in 18 of the 20 cells.
- **Result:** square 13,265 us (1.00x). m = 16: 701 us (1.00x). At N <= 2048 in the square sweep its wall time is 86 us to 111 us,
  against 24 us to 36 us for `eager_sum`, because of a fixed host cost for each compiled call.

### compiled_two

- **Computes:** `eager_two` compiled. Code: [variant](lib/compiled/src/lib/compiled/__init__.py#L80-L85), [compile call](lib/compiled/src/lib/compiled/__init__.py#L43-L47).
- **Kernels:** Inductor matches the pattern to `extern_kernels._mm_plus_mm` in 18 of the 20 cells.
  It is two cuBLAS GEMMs, the second with beta = 1, with no copy and no add kernel.
  Example: [`results/all_variants/codegen/compiled_two_square_4096.py`](results/all_variants/codegen/compiled_two_square_4096.py#L60).
  At m = 256, N = 2048 and at m = 4096, N = 1024, Inductor selected one Triton template kernel, `triton_tem_fused_add_0`.
  Example: [`results/all_variants/codegen/compiled_two_grid_m256_k2048.py`](results/all_variants/codegen/compiled_two_grid_m256_k2048.py#L196).
- **Model cost:** [2 GEMMs, the second reads mn](lib/compiled/src/lib/compiled/__init__.py#L62-L65).
- **Significance:** Inductor knows the `A @ B + A @ C` pattern, but it does not use the distributive law to remove a GEMM.
- **Result:** square 25,668 us (0.52x). m = 16: 354 us (1.99x). In the two cells with the Triton template it is
  1.77x and 1.28x slower than `eager_two`.

### compiled_sum_cudagraphs

- **Computes:** `eager_sum` compiled with CUDA graphs. Code: [variant](lib/compiled/src/lib/compiled/__init__.py#L87-L92), [compile call](lib/compiled/src/lib/compiled/__init__.py#L50-L59).
- **Kernels:** one copy kernel (`multi_tensor_apply`; two at m = k = n = 16384), then the kernels of [`compiled_sum`](#compiled_sum).
  Each timed call replays one CUDA graph.
  The compiled object is a module that holds B and C as buffers, and A is its argument. torch copies each argument of a CUDA graph
  into a static input buffer before each replay, but it does not copy a buffer. Thus one call copies A only.
  If B and C are arguments also, one call copies all of B and C.
  Example: [`results/all_variants/codegen/compiled_sum_cudagraphs_square_4096.py`](results/all_variants/codegen/compiled_sum_cudagraphs_square_4096.py#L86-L92).
- **Model cost:** [one copy that reads and writes mk elements](lib/compiled/src/lib/compiled/__init__.py#L68-L70), then [the kernels of compiled_sum](lib/compiled/src/lib/compiled/__init__.py#L91).
- **Significance:** tests whether CUDA graphs remove the fixed host cost of a compiled call. They do not, and the input copy adds GPU time.
  The GPU time is more than that of `compiled_sum` in every cell. The copy has a fixed cost of about 18 us to 20 us,
  and more when A is large (369 us more at m = k = n = 16384).
- **Result:** square 13,633 us (0.97x). m = 16: 720 us (0.98x). At N <= 2048 in the square sweep its wall time is 123 us to 134 us,
  against 86 us to 111 us for `compiled_sum` and 24 us to 36 us for `eager_sum`.

### compiled_two_cudagraphs

- **Computes:** `eager_two` compiled with CUDA graphs. Code: [variant](lib/compiled/src/lib/compiled/__init__.py#L94-L99), [compile call](lib/compiled/src/lib/compiled/__init__.py#L50-L59).
- **Kernels:** one copy kernel (`multi_tensor_apply`; two at m = k = n = 16384), then the kernels of [`compiled_two`](#compiled_two).
  Each timed call replays one CUDA graph.
  The buffers and the input copy are the same as those of [`compiled_sum_cudagraphs`](#compiled_sum_cudagraphs).
  Example: [`results/all_variants/codegen/compiled_two_cudagraphs_square_4096.py`](results/all_variants/codegen/compiled_two_cudagraphs_square_4096.py#L42).
- **Model cost:** [one copy that reads and writes mk elements](lib/compiled/src/lib/compiled/__init__.py#L68-L70), then [the kernels of compiled_two](lib/compiled/src/lib/compiled/__init__.py#L98).
- **Significance:** shows the cost of the input copy next to two memory-bound GEMMs. At m = 16 the copy of A is small,
  and the GPU time is 8 us to 20 us more than that of `compiled_two`. That is 1.61x at N = 1024 and 1.06x at N = 16384.
- **Result:** square 25,925 us (0.51x). m = 16: 373 us (1.89x). At N <= 2048 in the square sweep its wall time is 122 us to 135 us,
  against 128 us to 140 us for `compiled_two`.

---

## triton

One `@triton.jit` kernel with a `MODE` constexpr: [`_matmul_kernel`](lib/triton_fused/src/lib/triton_fused/__init__.py#L275-L320).
All modes share the tiling code, the grouped program order and the list of [autotune configs](lib/triton_fused/src/lib/triton_fused/__init__.py#L183-L193).
The autotuner skips each config that does not fit in shared memory for a mode, so the modes do not always get the same set of configs.
[`prepare`](lib/triton_fused/src/lib/triton_fused/__init__.py#L155-L162) makes the autotune call. The selected config of each cell is in `results/all_variants/sweep_*.txt`.
The kernel has a third mode, [`MODE_SINGLE`](lib/triton_fused/src/lib/triton_fused/__init__.py#L304-L305), which computes `a @ b` only. No variant uses it.
It is the plain GEMM that [`ir_diagnostics`](lib/triton_fused/src/lib/triton_fused/__init__.py#L231-L254) and the scripts in `details/` compare the two fused modes with.
`python experiments/triton_ir.py` writes the Triton GPU IR of the three modes to `results/triton_ir/`.

### triton_sum

- **Computes:** `A @ (B + C)` in one kernel. Code: [MODE 1 branch](lib/triton_fused/src/lib/triton_fused/__init__.py#L306-L308), [variant](lib/triton_fused/src/lib/triton_fused/__init__.py#L38-L40).
- **Implementation:** each K-step loads an A tile, a B tile and a C tile, adds the B and C tiles, and does one `tl.dot`.
- **Model cost:** [2mkn FLOPs, compulsory elements mk + 2kn + mn](lib/triton_fused/src/lib/triton_fused/__init__.py#L40).
- **Significance:** the ideal answer in theory: half the FLOPs and the minimum bytes. In practice, on Hopper `wgmma` reads its B operand
  from shared memory. The IR shows `local_load` B and C, `addf`, `local_alloc` (write the sum back to shared memory), a fence, then
  `wgmma` with `pendings = 0`. The add and the matmul cannot overlap. With the best config of each mode, the kernel takes
  1.72x to 1.74x the time of the plain mode at m = k = n = 4096 and 8192 (`details/triton_configs.txt`).
- **Result:** square 22,477 us (0.59x). m = 16: 350 us (2.01x), at the HBM limit.

### triton_two

- **Computes:** `A @ B + A @ C` in one kernel. Code: [MODE 2 branch](lib/triton_fused/src/lib/triton_fused/__init__.py#L309-L312), [variant](lib/triton_fused/src/lib/triton_fused/__init__.py#L42-L44).
- **Implementation:** each K-step loads an A tile, a B tile and a C tile, and does `tl.dot(a, b)` and `tl.dot(a, c)` into one accumulator.
  It loads each A tile one time.
- **Model cost:** [4mkn FLOPs, the same elements as triton_sum](lib/triton_fused/src/lib/triton_fused/__init__.py#L44).
- **Significance:** shows that fused `A @ B + A @ C` does not read A twice. It ties with `triton_sum` when memory bound.
  At N >= 4096 in the square sweep it takes only 9% to 18% more time than `triton_sum`, because `triton_sum` loses most of its 2x.
- **Result:** square 26,491 us (0.50x). m = 16: 350 us (2.01x).

### triton_sum_panels

- **Computes:** `A @ BF16(B+C)` with 1024-column panels.
- **Implementation:** Triton forms each sum panel once. cuBLAS consumes it for all output rows.
  Two buffers and two streams let the next add overlap the current GEMM.
- **Cost:** 2mkn FLOPs. Each GEMM reads A again. Scratch holds at most two K-by-1024 BF16 panels.
- **Execution:** each call replays a CUDA graph. Inputs keep fixed addresses; their values can change.
  The call reuses its output. The [package README](lib/triton_fused/README.md) gives the run commands and limits.

The sum panel schedule stores W in HBM-backed global memory, as eager does.
It can overlap the next panel addition with the current GEMM. At 8192 square,
its repeated time was 4.0% below eager with both in CUDA graphs. The result is
shape-dependent and also includes a change in the cuBLAS GEMM shape.
See [the measured controls and limits](lib/triton_fused/README.md#why-it-can-improve-sum).
The `two` expression retains `triton_two`; the panel experiment showed no clear gain.

---

## cuda

### cuda_sum

- **Computes:** `A @ (B + C)` in one CUDA C++ kernel. Code: [kernel](lib/cuda_fused/src/lib/cuda_fused/fused_sum.cu),
  [wrapper and tile selection](lib/cuda_fused/src/lib/cuda_fused/__init__.py).
- **Implementation:** each K-step loads A, B and C tiles. It adds B and C on chip and rounds the sum to BF16.
  The WGMMA paths store the sum tile in shared memory. The skinny WMMA path adds matching operand register fragments.
  All paths accumulate products in FP32. No B+C matrix is written to global memory.
- **Model cost:** 2mkn tensor-core FLOPs. Compulsory traffic is mk + 2kn + mn BF16 elements.
- **Tile selection:** `prepare` tests the configurations that support the input shape and records each timing round.
  Each mode selects its own configuration. Fixed-config calibration uses the same tile for all three modes.
- **Comparison:** [cuda_comparison.py](experiments/cuda_comparison.py) compares the full expression with
  `triton_sum` and `eager_sum`, using the standard benchmark timers.
- **Calibration:** [cuda_calibration.py](experiments/cuda_calibration.py) compares the fused kernel with `ref_cuda`,
  the same template computing only `A @ B`. It records fixed-config pairs and independently tuned pairs for CUDA
  and Triton, plus a cuBLAS reference. `ref_cuda` is a function, not an expression variant.
- **Paths:** skinny inputs use WMMA with three asynchronous-copy stages. Complete tiles can use TMA and WGMMA
  with four or eight compute warps. Other supported shapes use the masked WGMMA kernel.
- **Limits:** complete-tile optimizations do not apply to partial tiles. TMA descriptors are made on each call.
  A low fused/reference ratio does not prove high performance; compare the reference with cuBLAS too.
- **Measured results:** see the [CUDA family README](lib/cuda_fused/README.md#measured-performance)
  and [five-round calibration](results/cuda_calibration/calibration.md). Sum and two have separate measurements.

### cuda_two

- **Computes:** `A @ B + A @ C` in one CUDA C++ kernel. It shares each kernel template with `cuda_sum` and `ref_cuda`.
- **Implementation:** each K-step loads A once and multiplies it by separate B and C tiles.
  Both products update the FP32 accumulator. The kernel rounds the final output to BF16.
  It does not add B+C before multiplication.
- **Model cost:** 4mkn tensor-core FLOPs. Compulsory traffic is mk + 2kn + mn BF16 elements.
- **Rounding:** the result can differ from `cuda_sum`, which rounds B+C before multiplication.
  An exact test checks this distinction. The [calibration](results/cuda_calibration/calibration.md) reports sum and two separately.

Commands and input requirements are in [the CUDA family README](lib/cuda_fused/README.md).
The [CUDA sweeps](results/cuda_variants/) retain the source rows and their same-run eager control.
Their CUDA rows are also in the 14-variant [combined reports](results/all_variants/).
The calibration measures CUDA and Triton together within each run.

---

## cublas

One cuBLAS GEMM computes `A @ B + A @ C` as `[A, A] @ [B; C]`, with K = 2k.

### cublas_kcat

- **Computes:** `cat([a, a], 1) @ cat([b, c], 0)`. Code: [variant](lib/torch_ops/src/lib/torch_ops/__init__.py#L53-L60).
- **Kernels:** two `CatArrayBatchedCopy` kernels, then one cuBLAS GEMM.
- **Model cost:** [two concat copies, then a GEMM with K = 2k](lib/torch_ops/src/lib/torch_ops/__init__.py#L58-L59).
- **Significance:** the "already fused" cuBLAS answer when the inputs arrive as separate tensors. The concat writes 2(mk + kn) elements to HBM, so it costs more than it saves.
- **Result:** square 26,845 us (0.49x). m = 16: 1,103 us (0.64x).

### cublas_kcat_prebuilt

- **Computes:** the same GEMM, with `[A, A]` and `[B; C]` made before the timing. Code: [prepare function](lib/torch_ops/src/lib/torch_ops/__init__.py#L63-L65), [variant](lib/torch_ops/src/lib/torch_ops/__init__.py#L68-L73).
- **Kernels:** one cuBLAS GEMM.
- **Model cost:** [one GEMM with K = 2k](lib/torch_ops/src/lib/torch_ops/__init__.py#L72).
- **Significance:** the best case for a library `A @ B + A @ C`: the data is already stored this way (for example, weights concatenated at load time).
  It is within 3% of the fastest variant at each N of the m = 16 group. It still does 4mkn FLOPs, so it loses about 2x when compute bound.
- **Result:** square 25,847 us (0.51x). m = 16: 348 us (2.02x), at the HBM limit.

---

## cutlass

Existing CUTLASS v4.8.1 kernels, compiled in `prepare` of each variant by [`lib/cutlass_kernels/src/lib/cutlass_kernels/__init__.py`](lib/cutlass_kernels/src/lib/cutlass_kernels/__init__.py).
The first build runs [`setup_toolchain.sh`](lib/cuda_toolchain/src/lib/cuda_toolchain/setup_toolchain.sh) if the toolchain is not there. Both kernels load each A tile one time and multiply it by B and C into two fp32 accumulators.

### cutlass_dual

- **Computes:** `A @ B + A @ C` with CUTLASS DualGemm. Code: [variant](lib/cutlass_kernels/src/lib/cutlass_kernels/__init__.py),
  [Python wrapper](lib/cutlass_kernels/src/lib/cutlass_kernels/__init__.py), [add combine op](lib/cutlass_kernels/src/lib/cutlass_kernels/dual_gemm_add.cu#L26-L39),
  [kernel type and tiles](lib/cutlass_kernels/src/lib/cutlass_kernels/dual_gemm_add.cu#L45-L62).
- **Source:** CUTLASS `examples/45_dual_gemm` (sm80, `cp.async` and `mma.sync`). The SiLU-and-multiply epilogue is replaced by an add.
  Tile 128x128x32, 4 stages.
- **Model cost:** [4mkn FLOPs, compulsory elements](lib/cutlass_kernels/src/lib/cutlass_kernels/__init__.py).
- **Significance:** the textbook existing kernel for "one A, two B operands". It ties with the best kernels when memory bound.
  When compute bound it is slow, because it uses sm80 `mma.sync`, not Hopper `wgmma`.
  Each product is rounded to bf16 before the add (the DualGemm epilogue passes bf16 fragments to the combine step).
- **Result:** square 39,107 us (0.34x). m = 16: 358 us (1.96x).

### cutlass_sm90_prebuilt

- **Computes:** `A @ B + A @ C` with the CUTLASS Hopper gated GEMM. Code: [variant](lib/cutlass_kernels/src/lib/cutlass_kernels/__init__.py),
  [Python wrapper](lib/cutlass_kernels/src/lib/cutlass_kernels/__init__.py), [`interleave`](lib/cutlass_kernels/src/lib/cutlass_kernels/__init__.py),
  [kernel config](lib/cutlass_kernels/src/lib/cutlass_kernels/hopper_gated_add.cu#L45-L69), [the one changed line](lib/cutlass_kernels/src/lib/cutlass_kernels/sm90_visitor_gated_act.hpp#L218-L220).
- **Source:** CUTLASS `examples/113_hopper_gemm_activation_fusion` (TMA, `wgmma`, warp-specialized pingpong, tile 128x128x64, cluster 2x1x1).
  The epilogue `x0 * act(x1)` becomes `x0 + x1`, added in fp32. B and C are one 2n x k operand. The kernel interleaves them in groups of 8 columns inside each tile.
  `prepare` makes this operand before the timing.
- **Model cost:** [4mkn FLOPs, compulsory elements](lib/cutlass_kernels/src/lib/cutlass_kernels/__init__.py).
- **Significance:** the only Hopper-native existing kernel that shares A between B and C. Its config is the example default,
  not tuned for these shapes.
- **Result:** square 37,094 us (0.36x). m = 16: 421 us (1.67x).

---

## ref

Baselines that compute `A @ B` only. They are not answers to the question. They show the cost of one GEMM.

### ref_cuda

- **Computes:** `A @ B` with the same CUDA C++ templates as `cuda_sum` and `cuda_two`.
  Code: [public call](lib/cuda_fused/src/lib/cuda_fused/__init__.py), [kernel](lib/cuda_fused/src/lib/cuda_fused/fused_sum.cu).
- **Purpose:** measures the GEMM cost before the fused mode adds C loads and BF16 addition.
  Use an explicit matching tile configuration to compare the two modes.
- **Measured result:** the tuned reference takes 282.69 us at M=K=N=4096 in the
  [square calibration](results/cuda_calibration/square/calibration.md), and 191.39 us at M=16, K=N=16384 in the
  [large skinny calibration](results/cuda_calibration/skinny_large/calibration.md).
  These runs used earlier source versions. Their JSON files record the exact source hashes and selected configurations.
  They are measured evidence for those versions, not a rerun of the current checkout.
  The [combined calibration](results/cuda_calibration/calibration.json) keeps each run's source hashes.
  `ref_cuda` is a calibration function. It is not registered as a full-expression variant.
