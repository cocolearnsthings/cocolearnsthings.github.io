"""Check installed imports, native source files, and CUDA build setup."""

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from importlib.resources import files
from pathlib import Path
from unittest.mock import patch

from lib import cuda_toolchain


class PackageTests(unittest.TestCase):
    def test_imports_work_outside_the_checkout(self):
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run(
                [sys.executable, "-I", "-c", "import benchmark; from lib import "
                 "_variant, torch_ops, compiled, triton_fused, cuda_fused, cutlass_kernels; "
                 "assert isinstance(cuda_fused.cuda_sum, _variant.Variant); "
                 "assert benchmark.Variant is _variant.Variant"],
                cwd=directory, capture_output=True, text=True,
            )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_native_sources_are_installed(self):
        assets = {
            "lib.cuda_fused": ("fused_sum.cu", "skinny.cuh", "square.cuh"),
            "lib.cutlass_kernels": ("dual_gemm_add.cu", "hopper_gated_add.cu",
                                    "gated_builder.hpp", "sm90_visitor_gated_act.hpp"),
            "lib.cuda_toolchain": ("setup_toolchain.sh",),
        }
        for package, names in assets.items():
            for name in names:
                with self.subTest(package=package, name=name):
                    self.assertTrue(files(package).joinpath(name).read_bytes())


class RunnerTests(unittest.TestCase):
    def test_runner_uses_its_own_environment(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            shutil.copyfile(Path(__file__).resolve().parents[1] / "run.sh", root / "run.sh")
            (root / "experiments").mkdir()
            (root / "experiments/probe.py").touch()
            commands = {
                "bin/uv": '#!/bin/sh\nprintf "%s" "$UV_PROJECT_ENVIRONMENT" > sync-environment.txt\n',
                "bin/nvidia-smi": '#!/bin/sh\necho GPU-test\n',
                ".venv/bin/python": '#!/bin/sh\nprintf "%s" "$0" > interpreter.txt\n',
            }
            for name, content in commands.items():
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(content)
                path.chmod(0o755)
            env = {**os.environ, "PATH": f"{root / 'bin'}:{os.environ['PATH']}",
                   "VIRTUAL_ENV": "/other-project/.venv", "UV_PROJECT_ENVIRONMENT": "/other-project/.venv",
                   "PYTHON": "/other-project/.venv/bin/python", "EXPERIMENT": "probe"}
            result = subprocess.run(["bash", str(root / "run.sh"), "0", "plot"],
                                    env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual((root / "sync-environment.txt").read_text(), str(root / ".venv"))
            self.assertEqual((root / "interpreter.txt").read_text(), str(root / ".venv/bin/python"))


class ToolchainTests(unittest.TestCase):
    def test_build_receives_source_and_environment_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            root, source, example = _make_toolchain(Path(directory))
            with patch.multiple(cuda_toolchain, _TOOLS=root, CUDA_HOME=root / "cuda_home",
                                CUTLASS_DIR=root / "cutlass", _TOOLCHAIN_IS_FROM_USER=False), \
                    patch.object(cuda_toolchain.cpp_extension, "load", return_value="extension") as build, \
                    patch.object(cuda_toolchain.cpp_extension, "CUDA_HOME"), patch.dict(os.environ):
                self.assertEqual(cuda_toolchain.load_extension("test_kernel", source, example), "extension")
                self.assertEqual(build.call_args.kwargs["sources"], [str(source)])
                self.assertEqual(build.call_args.kwargs["build_directory"], str(root / "extensions/test_kernel"))
                self.assertIn(str(example), build.call_args.kwargs["extra_include_paths"])
                self.assertEqual(os.environ["CUDA_HOME"], str(root / "cuda_home"))

    def test_setup_failure_keeps_the_cause_and_uses_current_python(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            error = subprocess.CalledProcessError(7, "setup_toolchain.sh")
            with patch.object(cuda_toolchain, "_TOOLS", root), \
                    patch.object(cuda_toolchain.subprocess, "run", side_effect=error) as setup:
                with self.assertRaisesRegex(RuntimeError, "exit status 7") as caught:
                    cuda_toolchain._prepare_toolchain(root / "nvcc", root / "cutlass.h")
            self.assertIs(caught.exception.__cause__, error)
            self.assertEqual(setup.call_args.kwargs["env"]["PYTHON"], sys.executable)
            self.assertFalse((root / ".ready").exists())

    def test_incomplete_cache_runs_setup_again(self):
        with tempfile.TemporaryDirectory() as directory:
            root, _, _ = _make_toolchain(Path(directory))
            (root / ".ready").unlink()
            with patch.object(cuda_toolchain, "_TOOLS", root), \
                    patch.object(cuda_toolchain.subprocess, "run") as setup:
                cuda_toolchain._prepare_toolchain(root / "cuda_home/bin/nvcc", root / "cutlass/include/cutlass/cutlass.h")
            setup.assert_called_once()

    def test_missing_compiler_fails_before_setup(self):
        with patch.dict(os.environ, {"CXX": "/missing/gemm-cxx"}), \
                patch.object(cuda_toolchain, "_TOOLCHAIN_IS_FROM_USER", False), \
                patch.object(cuda_toolchain.subprocess, "run") as setup:
            with self.assertRaisesRegex(RuntimeError, "/missing/gemm-cxx.*Install g\\+\\+"):
                cuda_toolchain.load_extension("test_kernel", Path("unused.cu"), Path("unused"))
            setup.assert_not_called()

    def test_partial_toolchain_override_fails_before_setup(self):
        with patch.dict(os.environ, {"CUDA_HOME": "/custom/cuda"}, clear=True), \
                patch.object(cuda_toolchain, "_TOOLCHAIN_IS_FROM_USER", True):
            with self.assertRaisesRegex(RuntimeError, "Set both CUDA_HOME and CUTLASS_DIR"):
                cuda_toolchain.load_extension("test_kernel", Path("unused.cu"), Path("unused"))


def _make_toolchain(root: Path) -> tuple[Path, Path, Path]:
    for name in ("cuda_home/bin/nvcc", "cutlass/include/cutlass/cutlass.h", "kernel.cu", ".ready"):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    example = root / "cutlass/examples/test"
    example.mkdir(parents=True)
    return root, root / "kernel.cu", example
