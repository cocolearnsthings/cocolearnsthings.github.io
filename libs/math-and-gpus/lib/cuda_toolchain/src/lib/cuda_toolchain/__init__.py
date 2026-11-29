"""Build CUDA extensions with the shared CUDA and CUTLASS tools.

Each Python environment has its own toolchain cache.
"""

import hashlib
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import ninja
import torch
from filelock import FileLock
from torch.utils import cpp_extension


def load_extension(name: str, source: Path, example_dir: Path):
    """Build a CUDA C++ source with the shared CUDA and CUTLASS toolchain."""
    if _TOOLCHAIN_IS_FROM_USER and not all(os.environ.get(key) for key in ("CUDA_HOME", "CUTLASS_DIR")):
        raise RuntimeError("Set both CUDA_HOME and CUTLASS_DIR, or unset both to use the managed toolchain.")
    compiler = shlex.split(os.environ.get("CXX", "c++"))
    if not compiler or shutil.which(compiler[0]) is None:
        raise RuntimeError(f"C++ compiler {compiler!r} was not found. Install g++ or set CXX to a compiler.")
    if not source.is_file():
        raise FileNotFoundError(f"CUDA source {str(source)!r} does not exist. Reinstall the kernel package.")
    nvcc = CUDA_HOME / "bin" / "nvcc"
    cutlass_header = CUTLASS_DIR / "include" / "cutlass" / "cutlass.h"
    if _TOOLCHAIN_IS_FROM_USER:
        remedy = (
            "Set {variable} to {content}, or unset CUDA_HOME and CUTLASS_DIR. "
            f"If the two are not set, this package makes its own toolchain in {str(_TOOLS)!r}."
        )
    else:
        remedy = "Delete {folder!r} and build again. This package then makes {content} again."
        _TOOLS.mkdir(parents=True, exist_ok=True)
        with FileLock(str(_TOOLS / "setup.lock")):
            _prepare_toolchain(nvcc, cutlass_header)
    if not nvcc.is_file():
        raise RuntimeError(
            f"CUDA_HOME={str(CUDA_HOME)!r} has no bin/nvcc. "
            + remedy.format(variable="CUDA_HOME", folder=str(CUDA_HOME), content="a CUDA 13.0 toolkit")
        )
    if not cutlass_header.is_file():
        raise RuntimeError(
            f"CUTLASS_DIR={str(CUTLASS_DIR)!r} has no include/cutlass/cutlass.h. "
            + remedy.format(variable="CUTLASS_DIR", folder=str(CUTLASS_DIR), content="a CUTLASS v4.8.1 checkout")
        )
    if not example_dir.is_dir():
        raise RuntimeError(
            f"CUTLASS example directory {str(example_dir)!r} does not exist. "
            + remedy.format(variable="CUTLASS_DIR", folder=str(CUTLASS_DIR), content="a CUTLASS v4.8.1 checkout")
        )
    # cpp_extension reads CUDA_HOME once, at import time, so set the module global as well.
    os.environ["CUDA_HOME"] = str(CUDA_HOME)
    cpp_extension.CUDA_HOME = str(CUDA_HOME)
    if ninja.BIN_DIR not in os.environ.get("PATH", "").split(os.pathsep):
        os.environ["PATH"] = ninja.BIN_DIR + os.pathsep + os.environ.get("PATH", "")
    build_directory = _TOOLS / "extensions" / name
    build_directory.mkdir(parents=True, exist_ok=True)
    return cpp_extension.load(
        name=name,
        sources=[str(source)],
        build_directory=str(build_directory),
        extra_include_paths=[
            str(CUTLASS_DIR / "include"),
            str(CUTLASS_DIR / "tools" / "util" / "include"),
            str(example_dir),
        ],
        extra_cuda_cflags=[
            "-O3",
            "-std=c++17",
            "-gencode=arch=compute_90a,code=sm_90a",
            "--expt-relaxed-constexpr",
            "-DNDEBUG",
        ],
        verbose=bool(os.environ.get("CUTLASS_DUAL_GEMM_VERBOSE")),
    )


def _prepare_toolchain(nvcc: Path, cutlass_header: Path) -> None:
    if not (nvcc.is_file() and cutlass_header.is_file() and (_TOOLS / ".ready").is_file()):
        script = Path(__file__).with_name("setup_toolchain.sh")
        print(
            f"[cuda_toolchain] Prepare tools in {str(_TOOLS)!r}. "
            "Use the installed CUDA 13.0 tools and download CUTLASS from GitHub.",
            file=sys.stderr,
            flush=True,
        )
        try:
            subprocess.run(
                ["bash", str(script), str(_TOOLS)],
                check=True,
                env={**os.environ, "PYTHON": sys.executable},
                stdout=sys.stderr,
            )
        except subprocess.CalledProcessError as error:
            raise RuntimeError(
                f"{script} stopped with exit status {error.returncode}. Its output is above. "
                "It needs git and network access. As an alternative, set CUDA_HOME to a CUDA 13.0 "
                "toolkit and CUTLASS_DIR to a CUTLASS v4.8.1 checkout."
            ) from error


_TOOLS = Path.home() / ".cache" / "gemm_bench" / hashlib.sha256(
    f"{sys.prefix}:{torch.__version__}:cuda13.0.88:cutlass4.8.1".encode()
).hexdigest()[:16]
# Read the environment only here. `load_extension` writes CUDA_HOME into os.environ, so a later read cannot
# tell a value from the user from a value from this package.
_TOOLCHAIN_IS_FROM_USER = "CUDA_HOME" in os.environ or "CUTLASS_DIR" in os.environ
CUDA_HOME = Path(os.environ.get("CUDA_HOME", _TOOLS / "cuda_home"))
CUTLASS_DIR = Path(os.environ.get("CUTLASS_DIR", _TOOLS / "cutlass"))
