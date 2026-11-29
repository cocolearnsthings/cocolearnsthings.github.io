"""The CUTLASS variant family: two kernels that compute A @ B + A @ C in one launch.

Variants:

- `cutlass_dual` calls `dual_gemm_add`, which wraps DualGemm (sm80, cp.async + mma.sync).
  It mirrors `cutlass/examples/45_dual_gemm`. The SiLU-and-multiply epilogue is replaced by an add.
- `cutlass_sm90_prebuilt` calls `hopper_interleaved_add`, which wraps the sm90 gated GEMM (TMA + wgmma,
  warp-specialized pingpong). `prepare` of the variant makes the interleaved operand.
  It mirrors `cutlass/examples/113_hopper_gemm_activation_fusion/113_hopper_gemm_fused_gated_act.cu`.
  The copied `sm90_visitor_gated_act.hpp` adds the two products instead of multiplying them.

Both kernels read each A tile once and multiply it by the B tile and the C tile into two fp32
accumulators.

Each variant is a module attribute with the name of the variant. `VARIANTS` lists them all.
`prepare` of each variant builds or loads the extension of its kernel and calls the kernel one time.

Needs:

- torch with CUDA.
- ninja, installed by uv.
- A host C++ compiler. g++ 11.4 is tested.
- A CUDA 13.0 toolkit. nvcc 13.0.88 is tested. The nvcc version must match the version of the CUDA
  runtime headers of the torch wheel (the CCCL headers stop the build on a mismatch).
- A CUTLASS v4.8.1 checkout.
- An sm_90a (Hopper) GPU.

`setup_toolchain.sh` (in `lib.cuda_toolchain`) makes the CUDA toolkit and the CUTLASS checkout in
a directory in `~/.cache/gemm_bench` for this Python environment.
The package runs the script on the first `prepare` if the tools are missing.
uv installs the compiler wheels. The script needs git and network access for CUTLASS.

The first `prepare` of each kernel JIT-compiles its .cu file with `torch.utils.cpp_extension.load`.
This takes one to three minutes. The environment-specific toolchain cache keeps the result.

To use a different toolchain, set both environment variables before the import.
The package uses those tools and does not run `setup_toolchain.sh`:

- `CUDA_HOME`: a CUDA 13.0 toolkit (the folder that contains `bin/nvcc` and `include/`).
- `CUTLASS_DIR`: the root of a CUTLASS checkout (the folder that contains `include/` and `examples/`).
"""

import functools
from collections.abc import Callable
from pathlib import Path

import torch

from lib._variant import PreparedVariant, Variant, fused_cost
from lib.cuda_toolchain import CUTLASS_DIR, load_extension


cutlass_dual = Variant(
    name="cutlass_dual",
    expression="two",
    prepare=lambda a, b, c: _prepared(lambda: dual_gemm_add(a, b, c)),
    kernel_costs=lambda m, k, n: [fused_cost(4 * m * k * n, m, k, n)],
)

cutlass_sm90_prebuilt = Variant(
    name="cutlass_sm90_prebuilt",
    expression="two",
    prepare=lambda a, b, c: _prepared(functools.partial(hopper_interleaved_add, a, interleave(b, c))),
    kernel_costs=lambda m, k, n: [fused_cost(4 * m * k * n, m, k, n)],
)

VARIANTS: list[Variant] = [cutlass_dual, cutlass_sm90_prebuilt]

def _prepared(run: Callable[[], torch.Tensor]) -> PreparedVariant:
    """Call `run` one time, which builds or loads the extension. Return it with no build report and no artifacts."""
    run()
    return PreparedVariant(run=run, build_report={}, artifacts={})


DUAL_GEMM_TILES = ("128x128x32", "128x64x64")
"""Threadblock tile configs (M x N x K) that the DualGemm extension compiles."""


def dual_gemm_add(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, *, tile: str = "128x128x32") -> torch.Tensor:
    """Return a @ b + a @ c as one CUTLASS DualGemm launch.

    a is m x k, b and c are k x n. All three are bf16, row-major, contiguous and on one CUDA device.
    k and n must be multiples of 8. The result is a new m x n bf16 tensor. Each product is rounded
    to bf16 before the add.
    """
    if tile not in DUAL_GEMM_TILES:
        raise ValueError(f"unknown tile {tile!r}; supported: {DUAL_GEMM_TILES}")
    _check_operands(a=a, b=b, c=c)
    if b.shape != c.shape:
        raise ValueError(f"b has shape {tuple(b.shape)} and c has shape {tuple(c.shape)}; they must be equal")
    _check_matmul_shapes(a, b)
    return _dual_gemm_extension().dual_gemm_add(a, b, c, tile)


def interleave(b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """Return the 2n x k gated operand [B^T ; C^T] for `hopper_interleaved_add`.

    The kernel interleaves B and C in groups of 8 columns inside each tile, so a stack of the two
    transposed operands is the memory layout it needs. The kernel needs this operand K-major.
    Build it once per (b, c) pair, the same as a pre-concatenated weight.
    """
    _check_operands(b=b, c=c)
    if b.shape != c.shape:
        raise ValueError(f"b has shape {tuple(b.shape)} and c has shape {tuple(c.shape)}; they must be equal")
    return torch.cat([b, c], dim=1).t().contiguous()


def hopper_interleaved_add(a: torch.Tensor, bc_interleaved: torch.Tensor) -> torch.Tensor:
    """Return a @ b + a @ c as one CUTLASS sm90 gated GEMM launch, with bc_interleaved = interleave(b, c).

    a is m x k and bc_interleaved is 2n x k. Both are bf16, row-major, contiguous and on one CUDA
    device. k and n must be multiples of 8. The result is a new m x n bf16 tensor. The two products
    are added in fp32 and rounded once to bf16.
    """
    _check_operands(a=a, bc_interleaved=bc_interleaved)
    two_n, k = bc_interleaved.shape
    if two_n % 2:
        raise ValueError(f"bc_interleaved has shape {tuple(bc_interleaved.shape)}; its row count must be 2 * n")
    _check_matmul_shapes(a, bc_interleaved[: two_n // 2].t())
    return _hopper_extension().hopper_interleaved_add(a, bc_interleaved)


def _check_operands(**tensors: torch.Tensor) -> None:
    devices = {t.device for t in tensors.values()}
    if len(devices) != 1:
        raise ValueError(f"operands are on devices {sorted(map(str, devices))}; they must be on one device")
    for name, t in tensors.items():
        if t.dtype != torch.bfloat16:
            raise TypeError(f"{name}.dtype is {t.dtype}; the CUTLASS kernels need torch.bfloat16")
        if t.dim() != 2:
            raise ValueError(f"{name} has shape {tuple(t.shape)}; the CUTLASS kernels need a 2-D tensor")
        if not t.is_cuda:
            raise ValueError(f"{name} is on {t.device}; the CUTLASS kernels need a CUDA tensor")
        if not t.is_contiguous():
            raise ValueError(f"{name} has strides {t.stride()}; the CUTLASS kernels need a row-major contiguous tensor")
        if t.data_ptr() % 16:
            raise ValueError(f"{name}.data_ptr() = {t.data_ptr():#x}; the CUTLASS kernels need a 16-byte aligned pointer")


def _check_matmul_shapes(a: torch.Tensor, b: torch.Tensor) -> None:
    if a.shape[1] != b.shape[0]:
        raise ValueError(f"a has shape {tuple(a.shape)} and b has shape {tuple(b.shape)}; a.shape[1] must equal b.shape[0]")
    k, n = b.shape
    # Both kernels load 8 bf16 values (16 bytes) per access along each contiguous dimension.
    if k % 8 or n % 8:
        raise ValueError(f"(k, n) = ({k}, {n}); the CUTLASS kernels need k and n to be multiples of 8")


@functools.cache
def _dual_gemm_extension():
    return _load("cutlass_dual_gemm_ext", "dual_gemm_add.cu", CUTLASS_DIR / "examples" / "45_dual_gemm")


@functools.cache
def _hopper_extension():
    return _load(
        "cutlass_hopper_gated_add_ext",
        "hopper_gated_add.cu",
        CUTLASS_DIR / "examples" / "113_hopper_gemm_activation_fusion",
    )


def _load(name: str, source: str, example_dir: Path):
    return load_extension(name, Path(__file__).with_name(source), example_dir)
