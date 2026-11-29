"""The interface between a variant family and the benchmark.

A variant family is one package in `lib/`. It exports `VARIANTS`, a list of `Variant`.
The benchmark reads only the fields of `Variant` and `PreparedVariant`. It does not import a family, or the tools
that a family builds with. An experiment script imports the families that it compares.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import torch

KernelCost = tuple[float, float, float]
"""(tensor-core FLOPs, elements read from HBM, elements written to HBM) of one kernel launch."""


@dataclass(frozen=True)
class Variant:
    """One way to compute A @ (B + C) or A @ B + A @ C. A is m x k. B and C are k x n."""

    name: str

    expression: Literal["sum", "two"]
    """What the variant computes: A @ (B + C) ("sum") or A @ B + A @ C ("two"). The output must equal A @ (B + C)."""

    prepare: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], "PreparedVariant"]
    """Build the variant for A, B and C. All work that is not part of a timed call is done here: compiles,
    autotuning, the record of a CUDA graph and operand layouts. Thus the first call of `PreparedVariant.run`
    does the same work as each later call."""

    kernel_costs: Callable[[int, int, int], list[KernelCost]]
    """Return the cost of each kernel that one call launches, from m, k and n.

    The counts are compulsory HBM traffic only. They ignore L2 hits, so they are too large for an intermediate
    that stays in L2 (B + C, A @ B). They also ignore the re-reads of tiles inside a GEMM and the adds on the
    CUDA cores."""


@dataclass(frozen=True)
class PreparedVariant:
    """A variant that is built for one A, B and C."""

    run: Callable[[], torch.Tensor]
    """Compute the output from the A, B and C of `Variant.prepare`."""

    build_report: dict[str, object]
    """The facts about the build that a sweep records in its row. The keys are JSON keys of the row.
    Empty for a variant with no build-time choice."""

    artifacts: dict[str, str]
    """The text files that show what the build made, as file suffix -> text. For example ".py" -> the Inductor
    output code. The benchmark writes each one to codegen/<variant>_<sweep>_<shape><suffix> in the results directory
    of the experiment."""


def gemm_cost(m: int, k: int, n: int, extra_mn_reads: int) -> KernelCost:
    """Return the cost of one m x k by k x n GEMM. A beta = 1 GEMM also reads its output: extra_mn_reads = 1."""
    return 2 * m * k * n, m * k + k * n + extra_mn_reads * m * n, m * n


def fused_cost(flops: float, m: int, k: int, n: int) -> KernelCost:
    """Return the cost of one kernel that reads A, B and C one time each and writes the m x n output."""
    return flops, m * k + 2 * k * n, m * n
