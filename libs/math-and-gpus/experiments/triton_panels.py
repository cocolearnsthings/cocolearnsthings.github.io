"""Compare Triton/cuBLAS panel schedules with eager and fused Triton variants.

Mirrors `experiments/fused_comparison.py` for the benchmark entry point.
Run: uv run python experiments/triton_panels.py {check,sweep,plot}
All variants replay CUDA graphs with fixed input addresses and no input copies.
"""

from pathlib import Path

import torch
from lib._variant import PreparedVariant, Variant

import benchmark
from lib.torch_ops import eager_sum, eager_two
from lib.triton_fused import (
    triton_sum,
    triton_sum_panels,
    triton_two,
)


def _with_graph(variant: Variant) -> Variant:
    def prepare(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> PreparedVariant:
        prepared = variant.prepare(a, b, c)
        graph, output = None, None

        def run() -> torch.Tensor:
            if graph is None:
                return prepared.run()
            graph.replay()
            return output

        stream = torch.cuda.Stream(device=a.device)
        stream.wait_stream(torch.cuda.current_stream(a.device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                run()
        stream.synchronize()
        captured = torch.cuda.CUDAGraph()
        with torch.cuda.graph(captured, stream=stream):
            output = run()
        graph = captured
        run()
        return PreparedVariant(run, {**prepared.build_report, "cudagraphs": True, "input_copies": False},
                               prepared.artifacts)

    return Variant(variant.name + "_graph", variant.expression, prepare, variant.kernel_costs)


if __name__ == "__main__":
    benchmark.main(
        variants=[*map(_with_graph, (eager_sum, eager_two, triton_sum, triton_two)),
                  triton_sum_panels],
        baseline="eager_sum_graph",
        results=Path(__file__).parent.parent / "results" / "triton_panels",
    )
