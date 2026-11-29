# CUDA C++ fused GEMM

This package provides three CUDA C++ modes. Each call launches one kernel.

| Mode | Expression | Arithmetic |
|---|---|---|
| `sum` | `A @ (B + C)` | Add B+C on chip and round to BF16 before multiplication. |
| `two` | `A @ B + A @ C` | Multiply the B and C tiles separately into one FP32 accumulator. |
| `single` | `A @ B` | Run the matching plain-GEMM reference. |

All modes store BF16 output. The sum mode does not write a B+C matrix to global memory.
The sum and two modes can give different values because their rounding differs.
`cuda_sum` and `cuda_two` are separate benchmark variants. `ref_cuda` is a calibration function.

The WGMMA code mirrors the partitioning in CUTLASS `examples/cute/tutorial/hopper/wgmma_sm90.cu`.
Its TMA operand layout follows `include/cutlass/gemm/collective/sm90_mma_tma_gmma_ss.hpp`.
The shared toolchain loader is in `lib.cuda_toolchain`.

## Layout

| File | Purpose |
|---|---|
| `src/lib/cuda_fused/__init__.py` | Public calls, validation, variant registration, and tile selection. |
| `src/lib/cuda_fused/fused_sum.cu` | Masked WGMMA kernels, input checks, dispatch, and the PyTorch binding. |
| `src/lib/cuda_fused/skinny.cuh` | WMMA kernels for M <= 16, with asynchronous tile copies. |
| `src/lib/cuda_fused/square.cuh` | TMA and WGMMA kernels for complete tiles, with four or eight compute warps. |
| `src/lib/cuda_fused/test_cuda_fused.py` | Output, boundary, rounding, stream, and validation tests. |
| `pyproject.toml` | Direct Python dependencies and package build settings. |

## Requirements

Use an sm90 GPU, such as the H100. Inputs must be contiguous BF16 matrices on one device.
A is M by K. B and C are K by N. M can have any positive size.
K and N must be multiples of 8. Each input pointer must have 16-byte alignment.
Inputs that require gradients are rejected. The package implements forward execution only.

The CUDA compiler and CUTLASS requirements are the same as `lib/cutlass_kernels`.
The build uses CUDA 13.0 and targets sm90a. uv installs the compiler wheels. The shared setup script prepares the toolkit and fetches CUTLASS.

## Run

Run these commands from the benchmark directory. Select an idle GPU with `CUDA_VISIBLE_DEVICES`.

```bash
uv sync --locked --no-active
export CUDA_VISIBLE_DEVICES=0

uv run --no-active python -c 'from lib.cuda_fused import build_extension; build_extension()'
uv run --no-active python -m lib.cuda_fused.test_cuda_fused --require-gpu
uv run --no-active python experiments/cuda_comparison.py check
uv run --no-active python experiments/cuda_calibration.py --shapes 4096,4096,4096 16,4096,4096
```

For full square and skinny sweeps, the existing runner waits for an idle GPU and records competing processes:

```bash
EXPERIMENT=cuda_comparison ./run.sh 0 check sweep_square sweep_grid plot
```

The comparison writes to `results/cuda_comparison/`. Calibration writes to `results/cuda_calibration/`.
The calibration records fixed-config pairs, independently tuned pairs, and a cuBLAS GEMM reference.
The fixed CUDA and Triton pairs use the same tile dimensions, warp count, and stage count.
By default, each pair uses the selected CUDA sum tile for that shape. Use `--fixed-config` to specify a tile.
Their load scheduling and block order differ. This is not a test of language overhead alone.
Fixed CUDA calls include public input checks. Tuned CUDA calls use the prepared native call.
Their wall-time difference therefore includes Python API costs.

## Direct calls

```python
from lib.cuda_fused import cuda_matmul, prepare_matmul, ref_cuda

prepared = prepare_matmul(a, b, c, mode="sum")
fused = prepared.run()
print(prepared.build_report)

config = prepared.build_report["cuda_config"]
two = cuda_matmul(a, b, c, mode="two", config=config)
single = ref_cuda(a, b, config=config)
```

The example holds the selected tile fixed for all three modes. To tune two separately, pass `mode="two"` to `prepare_matmul`.
Preparation tests the configurations that support the input shape. It records each round and the selected configuration.
`available_configs(m, k, n)` lists the supported choices. `config_details(config)` reports the tile and pipeline settings.
The tuning calls use CUDA events with an L2 flush before each call, as in the benchmark measurements.
The plain-GEMM reference is not in `VARIANTS`: it does not compute the full benchmark expression.

The package has these kernel paths:

| Path | Input requirement | Tile choices | Pipeline |
|---|---|---|---|
| Skinny WMMA | M <= 16 | 16x32x64, 16x32x128, 16x64x128, 16x128x64 | Three shared-memory stages with asynchronous copies. |
| Small TMA WGMMA | M,N <= 1024; complete tiles | 64x64x128 | Two shared-memory stages and four compute warps. |
| TMA WGMMA | Complete M/N/K tiles | 128x128x64, 256x128x64 | Two or three shared-memory stages and eight compute warps. |
| Masked WGMMA | All supported inputs | 64x64x64, 64x128x64, 128x64x64, 128x128x64 | Boundary checks and two shared-memory buffers. |

Each path implements all three modes. The tuner compares only configurations that support the shape.
The TMA path adds B+C in shared memory for sum. The skinny path adds the loaded WMMA register fragments.
The two mode keeps the B and C operands separate in both paths.


## Measured performance

These H100 80GB measurements use five shuffled rounds. Each time is the median of the round medians.
The timer flushes L2 before each call. Each row uses the same GPU for every implementation.
The table uses independently selected configurations. All times are in microseconds. Lower is better.

| M | K=N | CUDA single | Triton single | CUDA sum | Triton sum | CUDA two | Triton two |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1024 | 1024 | 14.66 | 11.71 | 19.02 | 18.10 | 16.98 | 16.90 |
| 4096 | 4096 | 282.69 | 200.83 | 349.57 | 339.97 | 435.36 | 396.40 |
| 8192 | 8192 | 2175.90 | 1606.34 | 2576.93 | 2764.83 | 3579.60 | 3247.06 |
| 16384 | 16384 | 16892.74 | 12959.07 | 20065.73 | 22534.70 | 29494.42 | 26392.30 |
| 16 | 1024 | 11.04 | 9.66 | 14.30 | 11.04 | 14.98 | 11.79 |
| 16 | 4096 | 25.20 | 18.61 | 39.01 | 31.42 | 40.58 | 30.26 |
| 16 | 16384 | 191.39 | 177.66 | 377.87 | 350.50 | 377.39 | 349.87 |

The square sum path is close to Triton at 1024 and 4096. It is faster at 8192 and 16384.
The square two path is close at 1024 and remains about 10–12% slower at larger sizes.
At M=16, K=N=16384, all three CUDA modes are within 8% of Triton.
The smaller skinny fused cases remain 24–34% slower. The square plain-GEMM reference also remains slower.
These measurements describe the selected kernels. They do not establish a performance limit for CUDA C++.

The [full report](../../results/cuda_calibration/calibration.md) includes fixed-config pairs, eager sum, and cuBLAS GEMM.
The [JSON data](../../results/cuda_calibration/calibration.json) includes each round, GPU UUID, selected tiles,
launch counts, and source hashes for each independent run. One run with a competing GPU process was excluded.

Fourteen tests passed. They cover all configurations, partial tiles, one-step and odd-step pipelines,
exact sum/two rounding, repeated buffer reuse, non-default streams, and native input validation.
The standard comparison checks also passed. See the [validation log](../../results/cuda_calibration/validation.txt).
Every timed CUDA variant launches one kernel. Compute Sanitizer was not available on this host.

To repeat the full comparison, run:

```bash
uv run --no-active python experiments/cuda_calibration.py --shapes \
  1024,1024,1024 4096,4096,4096 8192,8192,8192 16384,16384,16384 \
  16,1024,1024 16,4096,4096 16,16384,16384
```

## Performance limits and further work

The tuning experiments tested larger tiles, larger K steps, more pipeline stages, register limits,
block order, separate producer warps, and multiple pending WGMMA batches.
The skinny experiments also tested split-K kernels. Those kernels did not improve the one-launch implementation.
These results do not establish a performance limit for CUDA C++.

1. Compare each mode with its matching Triton mode. Compare the plain-GEMM reference with cuBLAS too.
2. Profile the remaining square GEMM gap. TMA barrier scheduling and occupancy are candidates, not confirmed causes.
   Moving accumulator fences and changing the first MMA did not remove the gap.
3. Test partial tiles separately. They use the masked kernel and do not get the complete-tile TMA improvement.
4. Measure host time as well as GPU time. The TMA path constructs descriptors for the input pointers on each call.
5. Run Compute Sanitizer after pipeline changes. Use the kernel tests under
   `compute-sanitizer --tool memcheck` and `compute-sanitizer --tool racecheck`.
   The async-proxy fences and buffer-reuse barriers are required.
