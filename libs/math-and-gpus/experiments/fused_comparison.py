"""The fused kernels (Triton, CUDA C++, and CUTLASS) against eager_sum. Writes into results/fused_comparison/.

Run from the benchmark directory: uv run python experiments/fused_comparison.py {check,sweep,plot} [--sweeps SWEEP ...]
"""
from pathlib import Path

import benchmark
from lib.cutlass_kernels import cutlass_dual, cutlass_sm90_prebuilt
from lib.cuda_fused import cuda_sum, cuda_two
from lib.torch_ops import eager_sum
from lib.triton_fused import triton_sum, triton_two

if __name__ == "__main__":
    benchmark.main(
        variants=[eager_sum, triton_sum, triton_two, cuda_sum, cuda_two, cutlass_dual, cutlass_sm90_prebuilt],
        baseline="eager_sum",
        results=Path(__file__).parent.parent / "results" / "fused_comparison",
    )
