"""Variants that are torch.compile (Inductor) of the eager functions of `lib.torch_ops`.

Variants:
  compiled_sum             torch.compile(mode="max-autotune-no-cudagraphs") of A @ (B + C).
  compiled_two             torch.compile(mode="max-autotune-no-cudagraphs") of A @ B + A @ C.
  compiled_sum_cudagraphs  torch.compile(mode="max-autotune") of A @ (B + C). Each call replays one CUDA graph.
  compiled_two_cudagraphs  torch.compile(mode="max-autotune") of A @ B + A @ C. Each call replays one CUDA graph.

Each variant is a module attribute with the name of the variant. `VARIANTS` lists them all.

The cudagraphs variants compile a module that holds B and C as buffers, and A is its argument. torch copies
each argument of a CUDA graph into a static input buffer before each replay, but it does not copy a parameter or
a buffer of the module. Thus one call copies A only. If B and C are arguments also, one call copies all of B and C.

Each `prepare` makes a new torch.compile object and calls it CALLS_IN_PREPARE times. Inductor compiles on the
first call. A cudagraphs variant records its CUDA graph on the second call and replays it from the third call.
Thus each call of `PreparedVariant.run` is a steady-state call. `prepare` returns the Inductor output code of the
first call as the artifact ".py".

The output of a cudagraphs variant is memory of the CUDA graph: the next call writes over it.
A CUDA graph and its static input buffers stay in GPU memory until `torch.compiler.reset()`. A process that
prepares many shapes must call `torch.compiler.reset()` between the shapes, or the buffers add up.

Needs: torch with CUDA, and triton. Inductor generates Triton kernels on a GPU.
"""

import types
from collections.abc import Callable
from functools import partial

import torch
import torch._inductor.utils

from lib._variant import KernelCost, PreparedVariant, Variant, gemm_cost
from lib.torch_ops import eager_sum, matmul_of_sum, sum_of_matmuls

__all__ = ["VARIANTS", "compiled_sum", "compiled_two", "compiled_sum_cudagraphs", "compiled_two_cudagraphs"]

CALLS_IN_PREPARE = 3
"""Compile, record the CUDA graph, replay the CUDA graph one time."""


def _compiled(fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]) -> Callable:
    """Return the prepare function of the variant that compiles fn(a, b, c) with no CUDA graph."""
    def prepare(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> PreparedVariant:
        return _compile_now(partial(torch.compile(_fresh(fn), mode="max-autotune-no-cudagraphs", dynamic=False), a, b, c))
    return prepare


def _compiled_cudagraphs(fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]) -> Callable:
    """Return the prepare function of the variant that compiles fn as a module with the buffers B and C, with a CUDA graph."""
    def prepare(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> PreparedVariant:
        def forward(self: torch.nn.Module, a: torch.Tensor) -> torch.Tensor:
            return fn(a, self.b, self.c)
        module = type("WithWeights", (torch.nn.Module,), {"forward": _fresh(forward)})()
        module.register_buffer("b", b)
        module.register_buffer("c", c)
        return _compile_now(partial(torch.compile(module, mode="max-autotune", dynamic=False), a))
    return prepare


def _two_costs(m: int, k: int, n: int) -> list[KernelCost]:
    # Inductor lowers A @ B + A @ C to _mm_plus_mm: two cuBLAS GEMMs, the second with beta = 1, with no copy.
    # These are the kernels that torch 2.13 Inductor emits (see the ".py" artifact).
    return [gemm_cost(m, k, n, 0), gemm_cost(m, k, n, 1)]


def _input_copy_cost(m: int, k: int, n: int) -> KernelCost:
    """Return the cost of the copy of A into the static input buffer of a CUDA graph."""
    return 0, m * k, m * k


compiled_sum = Variant(
    name="compiled_sum",
    expression="sum",
    prepare=_compiled(matmul_of_sum),
    kernel_costs=eager_sum.kernel_costs,
)

compiled_two = Variant(
    name="compiled_two",
    expression="two",
    prepare=_compiled(sum_of_matmuls),
    kernel_costs=_two_costs,
)

compiled_sum_cudagraphs = Variant(
    name="compiled_sum_cudagraphs",
    expression="sum",
    prepare=_compiled_cudagraphs(matmul_of_sum),
    kernel_costs=lambda m, k, n: [_input_copy_cost(m, k, n), *eager_sum.kernel_costs(m, k, n)],
)

compiled_two_cudagraphs = Variant(
    name="compiled_two_cudagraphs",
    expression="two",
    prepare=_compiled_cudagraphs(sum_of_matmuls),
    kernel_costs=lambda m, k, n: [_input_copy_cost(m, k, n), *_two_costs(m, k, n)],
)

VARIANTS: list[Variant] = [compiled_sum, compiled_two, compiled_sum_cudagraphs, compiled_two_cudagraphs]


def _compile_now(run: Callable[[], torch.Tensor]) -> PreparedVariant:
    """Call a new torch.compile object until it is in its steady state. Return it with its Inductor output code."""
    _, codes = torch._inductor.utils.run_and_get_code(run)
    if not codes:
        raise RuntimeError("Inductor made no output code on the first call of the torch.compile object, so the "
                           "call ran in eager mode. Look for a torch._dynamo warning in the log.")
    for _ in range(CALLS_IN_PREPARE - 1):
        run()
    return PreparedVariant(run=run, build_report={}, artifacts={".py": "\n\n".join(codes)})


def _fresh(fn: Callable) -> Callable:
    """Return a copy of fn with a new code object."""
    # Dynamo counts the compiles of one code object, for all modes and shapes together. After 8 compiles
    # (recompile_limit) it runs the function in eager mode and only logs a warning. A new code object for
    # each prepare keeps each prepare at one compile.
    return types.FunctionType(fn.__code__.replace(), fn.__globals__, fn.__name__, fn.__defaults__, fn.__closure__)
