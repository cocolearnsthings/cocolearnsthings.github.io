"""Variants that are a sequence of eager PyTorch ops. cuBLAS does each matmul.

Variants:
  eager_sum      A @ (B + C): one add kernel that writes B + C to HBM, then one cuBLAS GEMM.
  eager_two      A @ B + A @ C: two cuBLAS GEMMs, then one add kernel.
  cublas_kcat    [A, A] @ [B; C]: one cuBLAS GEMM with K = 2k computes A @ B + A @ C. Two torch.cat kernels make the operands.
  cublas_kcat_prebuilt
                 The cublas_kcat GEMM only. The operands are made before the timing. This is the time when the data
                 is already stored as [A, A] and [B; C].

Each variant is a module attribute with the name of the variant. `VARIANTS` lists them all.

cuBLAS selects its kernel on the first call of a GEMM shape. Thus `prepare` of each variant calls the variant
one time.

Needs: torch with CUDA. cuBLAS is in the torch wheel.
"""

from collections.abc import Callable

import torch

from lib._variant import PreparedVariant, Variant, gemm_cost

__all__ = ["VARIANTS", "eager_sum", "eager_two", "cublas_kcat", "cublas_kcat_prebuilt",
           "matmul_of_sum", "sum_of_matmuls"]


def matmul_of_sum(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """Return A @ (B + C). This is the function of eager_sum."""
    return a @ (b + c)


def sum_of_matmuls(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """Return A @ B + A @ C. This is the function of eager_two."""
    return a @ b + a @ c


eager_sum = Variant(
    name="eager_sum",
    expression="sum",
    prepare=lambda a, b, c: _prepared(lambda: matmul_of_sum(a, b, c)),
    kernel_costs=lambda m, k, n: [(0, 2 * k * n, k * n), gemm_cost(m, k, n, 0)],
)

eager_two = Variant(
    name="eager_two",
    expression="two",
    prepare=lambda a, b, c: _prepared(lambda: sum_of_matmuls(a, b, c)),
    kernel_costs=lambda m, k, n: [gemm_cost(m, k, n, 0), gemm_cost(m, k, n, 0), (0, 2 * m * n, m * n)],
)

cublas_kcat = Variant(
    name="cublas_kcat",
    expression="two",
    prepare=lambda a, b, c: _prepared(lambda: torch.cat([a, a], dim=1) @ torch.cat([b, c], dim=0)),
    # [A, A] is m x 2k and [B; C] is 2k x n. The concat reads and writes A twice and B and C once.
    kernel_costs=lambda m, k, n: [(0, 2 * m * k, 2 * m * k), (0, 2 * k * n, 2 * k * n),
                                  (4 * m * k * n, 2 * m * k + 2 * k * n, m * n)],
)


def _prepare_kcat_prebuilt(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> PreparedVariant:
    a_cat, bc_cat = torch.cat([a, a], dim=1), torch.cat([b, c], dim=0)
    return _prepared(lambda: a_cat @ bc_cat)


cublas_kcat_prebuilt = Variant(
    name="cublas_kcat_prebuilt",
    expression="two",
    prepare=_prepare_kcat_prebuilt,
    kernel_costs=lambda m, k, n: [(4 * m * k * n, 2 * m * k + 2 * k * n, m * n)],
)

VARIANTS: list[Variant] = [eager_sum, eager_two, cublas_kcat, cublas_kcat_prebuilt]


def _prepared(run: Callable[[], torch.Tensor]) -> PreparedVariant:
    """Call `run` one time. Return it as a variant with no build report and no artifacts."""
    run()
    return PreparedVariant(run=run, build_report={}, artifacts={})
