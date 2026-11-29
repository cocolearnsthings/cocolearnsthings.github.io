"""Claim: a continuous bf16 GEMM load gets to the 700 W power limit of the H100, and the GPU then decreases its clock.

The script waits 15 s with an idle GPU, then runs an 8192^3 bf16 cuBLAS GEMM back to back for 12 s.
For each second it prints the GEMM rate and the power, clock and throttle reasons that nvidia-smi reports.
Throttle reason 0x4 is the software power cap.

Run from the benchmark directory: CUDA_VISIBLE_DEVICES=0 uv run python details/power_cap.py | tee details/power_cap.txt
"""
import os
import subprocess
import time

import torch

SIZE = 8192


def main() -> None:
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not gpu.isdigit():
        raise RuntimeError(f"CUDA_VISIBLE_DEVICES must be one GPU index, so nvidia-smi reads the same GPU; got {gpu!r}")
    a = torch.randn(SIZE, SIZE, dtype=torch.bfloat16, device="cuda")
    b = torch.randn_like(a)
    a @ b
    torch.cuda.synchronize()
    time.sleep(15)
    print(f"idle: {smi(gpu)}")
    start = time.perf_counter()
    while time.perf_counter() - start < 12:
        second, calls = time.perf_counter(), 0
        while time.perf_counter() - second < 1.0:
            for _ in range(20):
                a @ b
            torch.cuda.synchronize()
            calls += 20
        seconds_per_call = (time.perf_counter() - second) / calls
        print(f"t = {time.perf_counter() - start:4.1f} s   {seconds_per_call * 1e6:6.0f} us for each GEMM   "
              f"{2 * SIZE**3 / seconds_per_call / 1e12:4.0f} TFLOP/s   {smi(gpu)}", flush=True)


def smi(gpu: str) -> str:
    """Return "power, clock, throttle reasons" of the GPU from nvidia-smi."""
    query = "power.draw,clocks.gr,clocks_throttle_reasons.active"
    return subprocess.run(["nvidia-smi", "-i", gpu, f"--query-gpu={query}", "--format=csv,noheader"],
                          capture_output=True, text=True, check=True).stdout.strip()


if __name__ == "__main__":
    main()
