#!/usr/bin/env bash
# Build the CUDA 13.0 toolkit and fetch CUTLASS v4.8.1 for this Python environment.
set -euo pipefail

tools="${1:?Pass the toolchain cache directory}"
python="${PYTHON:?Set PYTHON to the project interpreter}"
cutlass_tag="v4.8.1"

if [[ ! -x "$python" ]]; then
  echo "error: no Python interpreter at $python" >&2
  exit 1
fi
venv_cuda="$("$python" -c 'import nvidia, pathlib; print(pathlib.Path(nvidia.__path__[0]) / "cu13")')"
if [[ ! -f "$venv_cuda/include/cuda_runtime.h" ]]; then
  echo "error: no CUDA runtime headers at $venv_cuda/include" >&2
  exit 1
fi
if ! command -v git >/dev/null; then
  echo "error: git is not installed. Install it before building CUDA kernels." >&2
  exit 1
fi
for required in bin/nvcc nvvm/bin/cicc include/crt/host_config.h include/nv/target lib/libcudart.so.13; do
  if [[ ! -f "$venv_cuda/$required" ]]; then
    echo "error: missing $venv_cuda/$required. Run uv sync to install the CUDA toolchain dependencies." >&2
    exit 1
  fi
done
mkdir -p "$tools"

if [[ ! -d "$tools/cutlass" ]]; then
  git clone --depth 1 --branch "$cutlass_tag" https://github.com/NVIDIA/cutlass "$tools/cutlass"
fi

if [[ ! -f "$tools/.ready" || ! -x "$tools/cuda_home/bin/nvcc" || ! -f "$tools/cuda_home/lib/libcudart.so" ]]; then
  rm -rf "$tools/cuda_home"
  cuda_root="$tools/cuda_home"
  mkdir -p "$cuda_root/include" "$cuda_root/lib"
  # bin/ and nvvm/ must be real copies: nvcc finds the toolkit from the real path of its binary.
  cp -r "$venv_cuda/bin" "$cuda_root/bin"
  cp -r "$venv_cuda/nvvm" "$cuda_root/nvvm"
  chmod +x "$cuda_root"/bin/* "$cuda_root"/nvvm/bin/*
  for f in "$venv_cuda"/include/*; do ln -s "$f" "$cuda_root/include/"; done
  for f in "$venv_cuda"/lib/*; do ln -s "$f" "$cuda_root/lib/"; done
  ln -s "$venv_cuda/lib/libcudart.so.13" "$cuda_root/lib/libcudart.so"
  ln -s lib "$cuda_root/lib64"
fi

"$tools/cuda_home/bin/nvcc" --version | tail -2
touch "$tools/.ready"
echo "CUDA_HOME=$tools/cuda_home"
echo "CUTLASS_DIR=$tools/cutlass"
