"""The eager PyTorch variants against their torch.compile variants. Writes into results/eager_vs_compiled/.

This experiment needs torch and triton only. It does not import the fused Triton kernels or the CUTLASS kernels.

Run from the benchmark directory: uv run python experiments/eager_vs_compiled.py {check,sweep,plot} [--sweeps SWEEP ...]
"""
from pathlib import Path

import benchmark
from lib.compiled import compiled_sum, compiled_sum_cudagraphs, compiled_two, compiled_two_cudagraphs
from lib.torch_ops import eager_sum, eager_two

if __name__ == "__main__":
    benchmark.main(
        variants=[eager_sum, eager_two,
                  compiled_sum, compiled_two, compiled_sum_cudagraphs, compiled_two_cudagraphs],
        baseline="eager_sum",
        results=Path(__file__).parent.parent / "results" / "eager_vs_compiled",
    )
