"""The CUDA C++ variants and the baseline only. Writes into results/cuda_variants/.

`experiments/postprocessing/merge_into_all_variants.py` copies the CUDA rows of this experiment into results/all_variants/.
Mirrors `experiments/cuda_comparison.py`.
Run from the benchmark directory: uv run python experiments/cuda_variants.py {check,sweep,plot} [--sweeps SWEEP ...]
"""
from pathlib import Path

import benchmark
from lib.cuda_fused import cuda_sum, cuda_two
from lib.torch_ops import eager_sum

if __name__ == "__main__":
    benchmark.main(
        variants=[eager_sum, cuda_sum, cuda_two],
        baseline="eager_sum",
        results=Path(__file__).parent.parent / "results" / "cuda_variants",
    )
