"""Claims about one linear layer with one LoRA adapter, y = x @ (W + A @ B):

1. The fused form x @ W' (W' = W + A @ B, made before the call) is faster than the two unfused forms for each m.
2. The extra time of the unfused forms does not depend on the rank. It is the fixed cost of the extra kernels plus
   the HBM traffic of x and y, which is about m(k + 2n) elements for unfused_addmm.
3. One adapter swap (one addmm that writes W') costs as much as a small number of unfused calls.
4. In bf16, W' does not hold A @ B accurately when A @ B is small against W. The output of the fused form is
   not less accurate for that: the unfused forms round the output two times (x @ W, then the sum), and the second
   rounding is as large as the error from W'.

x is m x k. W is k x n. A is k x r. B is r x n. All timed tensors are bf16 and k = n = 4096.

Forms:
  fused          x @ W'. One GEMM.
  unfused_eager  x @ W + (x @ A) @ B. Three GEMMs, then one add kernel.
  unfused_addmm  (x @ W).addmm_(x @ A, B). Three GEMMs. The third GEMM adds into the result of the first (beta = 1).
  swap           torch.addmm(W, A, B, out=W'). This is the cost to change the adapter of the fused form.

The synthetic adapter has rms(A @ B) = DELTA_RATIO * rms(W). Claim 4 depends on this ratio.

The script prints, for each rank and each m: the GPU time of each form, the extra time of the unfused forms against
the model, the number of calls for each swap at which the fused form and unfused_addmm have the same total time, the
output error of each form against an fp32 reference, and the kernels of each form.

Mirrors `skinny_fixed_cost.py`. The timing uses settle, then event_ms, for this separate experiment.

Run from the benchmark directory: CUDA_VISIBLE_DEVICES=0 uv run python details/lora_single.py | tee details/lora_single.txt
"""
import math
import statistics
import sys
from collections.abc import Callable

import torch

import benchmark

K = N = 4096
RANKS = [16, 64]
MS = [16, 512, 4096, 32768]
DELTA_RATIO = 0.01
SAMPLES = 200
ROUNDS = 3
# The fixed cost of one memory-bound kernel, from the fit of ref_cublas in skinny_fixed_cost.txt.
FIXED_US_PER_KERNEL = 8.4


def main() -> None:
    if torch.backends.cuda.matmul.allow_tf32:
        raise RuntimeError("torch.backends.cuda.matmul.allow_tf32 is True, so the fp32 reference would be TF32; set it to False")
    roofs = benchmark.measure_roofs()
    print("measured roofs: " + ", ".join(f"{name} {value:.2f}" for name, value in roofs.items()), flush=True)
    flush = torch.empty(64 * 2**20, dtype=torch.int, device="cuda")
    extra_addmm = {}
    for rank in RANKS:
        w, a, b = make_layer(rank)
        w_merged = torch.addmm(w, a, b)
        delta = a.float() @ b.float()
        merged_fp32 = w.float() + delta
        print(f"\nrank {rank}: rms(A @ B) / rms(W) = {rms(delta) / rms(w):.4f}."
              f" RMS error of W' - W against A @ B: {rms(w_merged.float() - merged_fp32) / rms(delta):.1%} (W' from the bf16 addmm),"
              f" {rms(merged_fp32.to(benchmark.DTYPE).float() - merged_fp32) / rms(delta):.1%} (W' rounded from an fp32 merge)")
        for m in MS:
            x = torch.randn(m, K, dtype=benchmark.DTYPE, device="cuda")
            forms = {"fused": lambda: x @ w_merged,
                     "unfused_eager": lambda: x @ w + (x @ a) @ b,
                     "unfused_addmm": lambda: (x @ w).addmm_(x @ a, b),
                     "swap": lambda: torch.addmm(w, a, b, out=w_merged)}
            us = gpu_us(forms, flush)
            extra_addmm[rank, m] = us["unfused_addmm"] - us["fused"]
            print(f"\n  rank {rank} m={m}")
            print("    GPU time: " + "   ".join(f"{name} {us[name]:.1f} us" for name in forms)
                  + f"   fused is {us['unfused_eager'] / us['fused']:.2f}x faster than unfused_eager"
                  + f" and {us['unfused_addmm'] / us['fused']:.2f}x faster than unfused_addmm")
            for name in ["unfused_eager", "unfused_addmm"]:
                kernels, traffic_us = extra_model(name, m, rank, roofs)
                print(f"    extra time of {name}: {us[name] - us['fused']:.1f} us."
                      f" Model: {kernels} kernels x {FIXED_US_PER_KERNEL} us + {traffic_us:.1f} us = {kernels * FIXED_US_PER_KERNEL + traffic_us:.1f} us")
            print(f"    swap: {us['swap']:.1f} us = the extra time of "
                  + (f"{us['swap'] / extra_addmm[rank, m]:.1f}" if extra_addmm[rank, m] > 0 else "no number of")
                  + " calls of unfused_addmm")
            reference = x.float() @ merged_fp32
            adapter_part = rms(x.float() @ delta)
            for name in ["fused", "unfused_eager", "unfused_addmm"]:
                err = rms(forms[name]().float() - reference)
                print(f"    RMS error of {name:13s} against fp32: {err / rms(reference):.2%} of the output,"
                      f" {err / adapter_part:.1%} of the adapter part x @ A @ B")
            base = x.float() @ w.float()
            print("    Parts of the error, as a fraction of the adapter part, computed in fp32:"
                  f" W' in bf16 {rms(x.float() @ w_merged.float() - reference) / adapter_part:.1%},"
                  f" x @ W rounded to bf16 {rms(base.to(benchmark.DTYPE).float() - base) / adapter_part:.1%},"
                  f" the output rounded to bf16 {rms(reference.to(benchmark.DTYPE).float() - reference) / adapter_part:.1%}")
            for name, form in forms.items():
                print(f"    kernels of {name:13s}: {benchmark.launched_kernels(form)}")
            sys.stdout.flush()
            del x, forms, reference, base
            torch.cuda.empty_cache()

    print("\nextra time of unfused_addmm (us), and the rank-free traffic m(k + 2n) at the HBM read and write roofs:")
    for m in MS:
        traffic_us = benchmark.BYTES_PER_ELEMENT * (m * (K + N) / roofs["hbm_read_tbps"] + m * N / roofs["hbm_write_tbps"]) / 1e6
        print(f"  m={m:5d}  " + "  ".join(f"rank {rank}: {extra_addmm[rank, m]:7.1f}" for rank in RANKS)
              + f"  rank {RANKS[-1]} / rank {RANKS[0]}: {extra_addmm[RANKS[-1], m] / extra_addmm[RANKS[0], m]:.2f}"
              + f"  m(k + 2n) traffic: {traffic_us:7.1f}")


def make_layer(rank: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return bf16 W, A and B with rms(A @ B) = DELTA_RATIO * rms(W). W has the scale of benchmark.make_inputs."""
    gen = torch.Generator(device="cuda").manual_seed(0)
    w = torch.randn(K, N, device="cuda", generator=gen) / math.sqrt(K)
    a = torch.randn(K, rank, device="cuda", generator=gen) / math.sqrt(K)
    b = torch.randn(rank, N, device="cuda", generator=gen)
    b *= DELTA_RATIO * rms(w) / rms(a @ b)
    return w.to(benchmark.DTYPE), a.to(benchmark.DTYPE), b.to(benchmark.DTYPE)


def gpu_us(calls: dict[str, Callable[[], object]], flush: torch.Tensor) -> dict[str, float]:
    """Return the GPU time in us of each call: the median over ROUNDS of the median CUDA-event time, L2 flushed before each sample."""
    for call in calls.values():
        call()
    rounds = {name: [] for name in calls}
    for _ in range(ROUNDS):
        for name, call in calls.items():
            benchmark.settle(call)
            rounds[name].append(benchmark.event_ms(call, SAMPLES, flush) * 1e3)
    return {name: statistics.median(values) for name, values in rounds.items()}


def extra_model(form: str, m: int, rank: int, roofs: dict) -> tuple[int, float]:
    """Return the number of kernels that the unfused form adds to the fused form, and their roofline time in us.

    The roofline time of a kernel is max(FLOPs / sustained GEMM rate, HBM time), as in benchmark.model_ms.
    The counts ignore L2 hits.
    """
    # (tensor-core FLOPs, elements read, elements written) of each added kernel.
    x_a = (2 * m * K * rank, m * K + K * rank, m * rank)
    kernels = {
        "unfused_eager": [x_a, (2 * m * rank * N, m * rank + rank * N, m * N), (0, 2 * m * N, m * N)],
        "unfused_addmm": [x_a, (2 * m * rank * N, m * rank + rank * N + m * N, m * N)],
    }
    if form not in kernels:
        raise ValueError(f"unknown form {form!r}; supported: {sorted(kernels)}")
    seconds = sum(max(flops / (roofs["gemm_sustained_tflops"] * 1e12),
                      benchmark.BYTES_PER_ELEMENT * (read / (roofs["hbm_read_tbps"] * 1e12) + written / (roofs["hbm_write_tbps"] * 1e12)))
                  for flops, read, written in kernels[form])
    return len(kernels[form]), seconds * 1e6


def rms(t: torch.Tensor) -> float:
    return t.float().pow(2).mean().sqrt().item()


if __name__ == "__main__":
    main()
