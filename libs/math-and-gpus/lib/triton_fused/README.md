# Triton GEMM variants

This package has two fused Triton kernels and one experimental sum panel variant.
The panel variant uses Triton for addition and cuBLAS for multiplication.
The panel variant replays a CUDA graph. It does not copy the inputs.

| File | Purpose |
|---|---|
| [`src/lib/triton_fused/__init__.py`](src/lib/triton_fused/__init__.py#L58) | Variant definitions, panel schedules, kernels, and IR checks. |
| [`fused_method.html`](fused_method.html) | Animate one fused GPU block through its K tiles and final output store. |
| [`duplicate_loads.html`](duplicate_loads.html) | Show two fused GPU blocks loading and adding the same B and C tiles. |
| [`panel_sum.html`](panel_sum.html) | Animate shared sum panels, K accumulation, stream overlap, and buffer reuse. |
| `../../experiments/triton_panels.py` | Compare both expressions with eager and fused Triton in CUDA graphs. |
| `../../tests/test_triton_panels.py` | Check output values, buffer ownership, and stream order. |

## Animated explanations

Open the HTML files in a browser. Each file includes its styles and playback code.
Use Play, Previous, and Next to follow the operations. Restart starts playback
from the first step. The files also work offline.

The fused views follow `_matmul_kernel` in
[`src/lib/triton_fused/__init__.py`](src/lib/triton_fused/__init__.py#L277).
The panel view follows `prepare_panel_sum` and `_add_panel` in the same file.
It mirrors the fused views with full matrices, active tiles, and numeric accumulators.
The small tiles explain the data flow. They do not show the exact cuBLAS tiles
or measured GPU timing. The stream view shows a valid overlap schedule.

The panel animation splits N into three panels. Each panel spans all of K.
Two output-row groups read each stored sum panel. Each group accumulates its
K contributions into a separate output rectangle. Different N panels write
separate output columns. They do not add to the same output cells.
The next addition can overlap the current GEMM. A buffer can be reused only
after its consumer finishes. These dependencies match the CUDA events in the code.

To view the files through a local web server, run this command from the repository root:

```bash
python3 -m http.server 8000 --directory optimisations/202610_GEMM_benchmarking/lib/triton_fused
```

Open `http://localhost:8000/panel_sum.html`. To embed an explanation in a website:

1. Copy its HTML file to the site's static files.
2. Add an iframe with that file as its source. Set its title and height for the page.
   Small screens need more height because the diagrams stack.

```html
<iframe src="/visuals/panel_sum.html"
        title="How shared sum panels feed GEMM"
        style="width:100%; height:1450px; border:0;" loading="lazy"></iframe>
```

## Sum panel schedule

`triton_sum_panels` splits N into panels with at most 1024 columns.
For each panel J, Triton writes `W = BF16(B[:, J] + C[:, J])` once.
cuBLAS computes `Y[:, J] = A @ W` for all rows of A.
Two buffers let the next addition overlap the current GEMM.
W is an intermediate in HBM-backed device global memory. L2 can serve some
accesses. This schedule does not keep W only in SM memory, and it does not remove
the intermediate write and read as a fully fused kernel would.

The panel variant needs contiguous BF16 CUDA matrices on one device.
It supports positive dimensions and partial final panels.
It does not support gradients.
Each prepared call owns its scratch buffers and reuses one output tensor.
Input values can change in place. Input addresses and shapes must stay fixed.
Order calls on one stream. The call joins its private streams to that stream.
Copy the output if it must remain valid after the next call.

`prepare_panel_sum(a, b, c, panel_size=1024, cudagraphs=False)`
returns the same schedule without internal graph capture.
Set the panel size explicitly for tuning.
The build report records the panel count, buffer count, and scratch bytes.
Scratch bytes exclude inputs, final output, and library workspace.
The cost list counts each panel's kernels and repeated reads of A.
The serial roofline sum does not model stream overlap or L2 reuse.

## Why it can improve sum

This is much closer to eager `A @ (B+C)` than to the single-kernel fused variant.
Both eager and the panel schedule store the BF16 sum in global memory, then use
cuBLAS for GEMM. The large gain over fused `triton_sum` comes from giving cuBLAS
an already formed operand. The GEMM no longer forms B+C inside each output-row
block or puts that addition on the path that feeds its matrix instructions.

Eager finishes the whole B+C matrix before it starts its GEMM. The panel schedule
can start GEMM as soon as the first panel is ready. A second stream forms the
next panel while cuBLAS consumes the current one. Two buffers protect data that
is still in use. At K=N=8192, they use 32 MiB for W instead of 128 MiB for a full
intermediate. This reduces scratch capacity, not the total number of sum elements
written and read. The smaller active working set can also change cache behavior.

In the [five-round H100 run](../../results/triton_panels/sweep_square_tables.md),
at M=K=N=8192 the panel schedule took 1.682 ms, eager took 1.751 ms, and fused
Triton took 2.857 ms. These are repeated wall times. Every variant used a CUDA
graph without input copies, so the 4.0% gain over eager is not a graph-only benefit.

A separate [seven-round control](../../results/intermediate_tiles/confirmation_8192.json)
measured the same 1024-column panels at 1.713 ms without overlap and 1.672 ms with
overlap; eager took 1.730 ms. This supports overlap as one source of the gain.
Panel width also changes the GEMM shape and the kernel that cuBLAS selects.
The measurements do not separate every kernel-selection and cache effect.

The result is shape-dependent. At 16384, this fixed-width panel schedule took
13.500 ms against eager's 13.410 ms. It is an observed improvement for some
shapes, not a general replacement for eager or an on-chip fusion improvement.
The `two` expression retains the original fused `triton_two` implementation.
It has no B+C intermediate to share, and the panel experiment showed no clear gain.

## Run

Run from `optimisations/202610_GEMM_benchmarking` on an idle CUDA GPU:

```bash
uv sync --frozen
CUDA_VISIBLE_DEVICES=1 uv run python -m unittest tests.test_triton_panels -v
CUDA_VISIBLE_DEVICES=1 uv run python experiments/triton_panels.py check
CUDA_VISIBLE_DEVICES=1 uv run python experiments/triton_panels.py sweep --sweeps square
uv run python experiments/triton_panels.py plot
```

`triton_panels.py` also captures eager and fused Triton calls in CUDA graphs.
The names of these controls end in `_graph`. No control copies its inputs.
This makes the graph submission method the same for all variants.
The script writes results to `results/triton_panels/`.
`experiments/all_variants.py` includes the sum panel variant with the normal
calls of the other families. Existing saved tables do not include this row.

## Further work

1. Measure other panel widths with `prepare_panel_sum`. The fixed width of
   1024 is an experiment setting. It is not the best width for all shapes.
2. Use a CUDA trace to check overlap. The add and GEMM can compete for SMs and
   memory bandwidth. Concurrent streams alone do not establish a speedup.
3. Compare an SM cluster schedule with these global-memory panels. See the
   design constraints in `../../experiments/intermediate_tiles.md`.
