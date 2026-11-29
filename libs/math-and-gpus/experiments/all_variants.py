"""All variants of all families. Writes into results/all_variants/.

Run from the benchmark directory: uv run python experiments/all_variants.py {check,sweep,plot} [--sweeps SWEEP ...]
"""
from pathlib import Path

import benchmark
from lib.compiled import (
    compiled_sum,
    compiled_sum_cudagraphs,
    compiled_two,
    compiled_two_cudagraphs,
)
from lib.cuda_fused import cuda_sum, cuda_two
from lib.cutlass_kernels import cutlass_dual, cutlass_sm90_prebuilt
from lib.torch_ops import cublas_kcat, cublas_kcat_prebuilt, eager_sum, eager_two
from lib.triton_fused import (
    triton_sum,
    triton_sum_panels,
    triton_two,
)

if __name__ == "__main__":
    benchmark.main(
        variants=[eager_sum, eager_two,
                  compiled_sum, compiled_two, compiled_sum_cudagraphs, compiled_two_cudagraphs,
                  triton_sum, triton_two, triton_sum_panels,
                  cuda_sum, cuda_two, cublas_kcat, cublas_kcat_prebuilt,
                  cutlass_dual, cutlass_sm90_prebuilt],
        baseline="eager_sum",
        results=Path(__file__).parent.parent / "results" / "all_variants",
    )
