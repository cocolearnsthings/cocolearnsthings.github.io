"""Compare CUDA C++ fusion with Triton and eager cuBLAS. Write results/cuda_comparison/.

Mirrors `experiments/fused_comparison.py`.
Run: uv run python experiments/cuda_comparison.py {check,sweep,plot} [--sweeps SWEEP ...]
"""

from pathlib import Path

import benchmark
from lib.cuda_fused import cuda_sum, cuda_two
from lib.torch_ops import eager_sum
from lib.triton_fused import triton_sum, triton_two

if __name__ == "__main__":
    benchmark.main(
        variants=[eager_sum, triton_sum, triton_two, cuda_sum, cuda_two],
        baseline="eager_sum",
        results=Path(__file__).parent.parent / "results" / "cuda_comparison",
    )
