"""Claims about the Triton configs (square shapes):

1. The three modes of the Triton kernel do not fit the same configs in shared memory.
2. The best config is different for each mode.
3. The config list of lib/triton_fused is short: a config outside the list can be faster.

The script times each config of triton_fused.autotune_configs() that has BLOCK_M >= 64, and some configs outside the
list, for each mode, with the autotuner bypassed. It prints the time of each cell, the configs that do not fit, and the best
config of each mode inside and outside the list.

Run from the benchmark directory: CUDA_VISIBLE_DEVICES=0 uv run python details/triton_configs.py | tee details/triton_configs.txt
"""
import random
import statistics

import torch
import triton

import benchmark
from lib import triton_fused

SIZES = [4096, 8192]
MODES = {"single": triton_fused.MODE_SINGLE, "sum": triton_fused.MODE_SUM, "two": triton_fused.MODE_TWO}
# (BLOCK_M, BLOCK_N, BLOCK_K, num_stages, num_warps)
EXTRA = [(256, 128, 64, 2, 8), (256, 128, 64, 4, 8), (256, 128, 32, 4, 8), (256, 64, 64, 4, 8), (128, 256, 64, 2, 8),
         (128, 256, 32, 4, 8), (128, 128, 64, 4, 8), (256, 256, 64, 2, 8)]
ROUNDS = 3
SAMPLES = 30


def main() -> None:
    listed = [(c.kwargs["BLOCK_M"], c.kwargs["BLOCK_N"], c.kwargs["BLOCK_K"], c.num_stages, c.num_warps)
              for c in triton_fused.autotune_configs() if c.kwargs["BLOCK_M"] >= 64]
    flush = torch.empty(64 * 2**20, dtype=torch.int, device="cuda")
    rng = random.Random(0)
    for size in SIZES:
        a, b, c = benchmark.make_inputs(size, size, size)
        out = torch.empty(size, size, dtype=benchmark.DTYPE, device="cuda")

        def launch(mode: str, cfg: tuple):
            bm, bn, bk, stages, warps = cfg
            return triton_fused.launch_with_config(a, b, c, out, MODES[mode], {
                "BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_K": bk, "GROUP_M": 8, "num_warps": warps, "num_stages": stages})

        cells = {}
        for mode in MODES:
            for cfg in listed + EXTRA:
                try:
                    launch(mode, cfg)
                    cells[mode, cfg] = lambda mode=mode, cfg=cfg: launch(mode, cfg)
                except triton.runtime.errors.OutOfResources as error:
                    print(f"N={size} {mode:6s} {cfg}: does not fit. {str(error)[:80]}")
        times = {cell: [] for cell in cells}
        for _ in range(ROUNDS):
            order = list(cells)
            rng.shuffle(order)
            for cell in order:
                benchmark.settle(cells[cell])
                times[cell].append(benchmark.event_ms(cells[cell], SAMPLES, flush) * 1e3)
        median = {cell: statistics.median(values) for cell, values in times.items()}
        print(f"\n== N={size}: median us over {ROUNDS} rounds. * = in triton_fused.autotune_configs()")
        for cfg in listed + EXTRA:
            print(f"{'*' if cfg in listed else ' '} {str(cfg):24s} " + "  ".join(
                f"{mode} {median[mode, cfg]:8.1f}" if (mode, cfg) in median else f"{mode} {'no fit':>8s}" for mode in MODES))
        for mode in MODES:
            best_listed = min((median[mode, cfg], cfg) for cfg in listed if (mode, cfg) in median)
            best_all = min((median[mode, cfg], cfg) for cfg in listed + EXTRA if (mode, cfg) in median)
            print(f"N={size} {mode:6s} best in the list {best_listed[0]:8.1f} us {best_listed[1]}   "
                  f"best of all {best_all[0]:8.1f} us {best_all[1]}   list / all {best_listed[0] / best_all[0]:.3f}")
        del a, b, c, out, cells
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
