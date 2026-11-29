# Shared intermediate panels

This experiment computes `W = BF16(B+C)` once per panel. cuBLAS uses each panel
for all output rows. The experiment compares K panels, N panels, a full W,
and the existing fused Triton kernel. All inputs and final outputs are BF16.

## Files

- `intermediate_tiles.py`: panel schedules, correctness checks, and measurements.
- `profile_intermediate_tiles.py`: CUDA traces and measured producer/GEMM overlap.
- `confirm_intermediate_tiles.py`: a seven-round repeat of the 8192-square N-panel comparison.
- `../tests/test_intermediate_tiles.py`: partial panels, repeated input changes, and stream tests.
- `../results/intermediate_tiles/measurements.json`: measured times, source hashes, errors, and kernel names.

## Run

Run these commands from `optimisations/202610_GEMM_benchmarking` on an idle CUDA GPU.
Use a Hopper GPU to compare with the existing H100 results.

```bash
uv sync --frozen
CUDA_VISIBLE_DEVICES=1 uv run python -m unittest discover -s tests -p test_intermediate_tiles.py -v
CUDA_VISIBLE_DEVICES=1 uv run python experiments/intermediate_tiles.py \
  --sizes 1024 4096 8192 16384 --panels 256 1024 4096 \
  --include-cuda --rounds 5 --samples 30 --wall-seconds 0.2 \
  --results results/intermediate_tiles
CUDA_VISIBLE_DEVICES=1 uv run python -m experiments.profile_intermediate_tiles \
  --size 8192 --panel 1024 --results work/intermediate_tiles/profile
CUDA_VISIBLE_DEVICES=1 uv run python -m experiments.confirm_intermediate_tiles
```

## Schedules

K panels implement the following sum. The accumulator stays in FP32 between
cuBLAS calls. The first call uses beta=0; later calls use beta=1. The last
step converts the output to BF16.

```text
For each K panel P:
    W = BF16(B[P, :] + C[P, :])
    Y_fp32 += A[:, P] @ W
Y = BF16(Y_fp32)
```

N panels produce independent output columns. These calls keep the full K
dimension and write BF16 output directly. A Triton add reads each strided
input panel and writes the packed W buffer. K panels use `torch.add`.

```text
For each N panel J:
    W = BF16(B[:, J] + C[:, J])
    Y[:, J] = A @ W
```

Each serial schedule uses one W buffer. Each overlap schedule uses two W
buffers and two CUDA streams. The producer records a ready event after the
add. The consumer waits for that event before GEMM. The producer waits for
the consumer to finish with a buffer before it writes the next panel there.
The caller's stream joins both private streams before it reads the output.

The panels are global-memory intermediates. This is a multiple-kernel schedule.
It is not a kernel that shares on-chip memory between thread blocks.

## Measurements and limits

Every variant runs in a CUDA graph, including eager and the existing fused
Triton kernel. This removes most Python submission costs from the comparison.
The graph calls differ from the compiled CUDA graph variants in the main sweep:
these graphs use the original input addresses and do not copy the inputs.

Cold measurements flush L2 with a 256 MiB buffer before each graph replay.
Repeated measurements use `torch.utils.benchmark.Timer` with no flush. Each
round shuffles variant order. The benchmark does not fix clocks or power.
Both times include all panel adds, GEMMs, synchronization, and final conversion.
Scratch bytes exclude inputs, final output, and cuBLAS workspace. Kernel lists
come from separate profiler calls outside the timing rounds.

`ref_cublas` and `ref_triton` compute only `A @ B`. They are GEMM references,
not full-expression alternatives. A full N panel uses eager sum's two-stage
schedule with preallocated buffers and a Triton add. A full K panel also
measures the cost of FP32 output and conversion.
K panels change the accumulation order. Checks allow a maximum absolute error
of 2% of the maximum reference magnitude against eager sum. Tests also compare
with FP32 multiplication of the rounded BF16 sum.

Timing differences of a few percent require another run. The selected panel
size changes the GEMM shape and can cause cuBLAS to choose a different kernel.
A slower K schedule does not establish a limit for all producer/consumer designs.

## Further experiments

1. Use `profile_intermediate_tiles.py` to check whether panel addition overlaps
   GEMM. Check the recorded kernel names for a change in the cuBLAS kernel shape.
2. Test a cluster of two output-row blocks. One block forms a sum tile. Copy it
   to the other block's shared memory before WGMMA. Use cluster barriers before
   consumption, before buffer reuse, and before any block exits. See NVIDIA's
   [distributed shared memory example](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#distributed-shared-memory).
   The existing Hopper WGMMA path uses a local shared-memory B descriptor;
   distributed shared memory is not a direct replacement for that descriptor.
3. Separate sum preparation from multiplication with producer and consumer warps.
   Compare with the same plain-GEMM schedule first. See Triton's
   [warp specialization tutorial](https://triton-lang.org/main/getting-started/tutorials/gluon/warp-specialization.html).
4. Run a memory and synchronization checker before accepting a cluster kernel.
   A consumer block that spins on an unscheduled producer can prevent progress.
   Use supported cluster scheduling and synchronization rather than grid-wide spin waits.
