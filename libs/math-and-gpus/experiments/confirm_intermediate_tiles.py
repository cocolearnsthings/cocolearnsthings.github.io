"""Repeat the 8192-square panel comparison with seven shuffled rounds.

Mirrors `experiments/intermediate_tiles.py` for CUDA graph capture and timing.
Run from the benchmark directory: python -m experiments.confirm_intermediate_tiles
"""

import hashlib
import json
from pathlib import Path
import random
import statistics

import torch

from benchmark.timing import event_ms, wall_time
from experiments.intermediate_tiles import prepare_panels


def main() -> None:
    """Save a second measurement of the selected N-panel schedule and its controls."""
    root = Path("results/intermediate_tiles")
    torch.manual_seed(345)
    a, b, c = [
        torch.randn((8192, 8192), device="cuda", dtype=torch.bfloat16) for _ in range(3)
    ]
    prepared = {
        name: prepare_panels(a, b, c, axis="n", panel_size=panel, overlap=overlap)
        for name, panel, overlap in [
            ("n1024_serial", 1024, False),
            ("n1024_overlap", 1024, True),
            ("n8192_serial", 8192, False),
        ]
    }
    calls = {"eager_sum": lambda: a @ (b + c), "ref_cublas": lambda: a @ b}
    calls.update({name: p.run for name, p in prepared.items()})
    expected = a @ (b + c)
    graphs = {}
    rows = {}
    for name, run in calls.items():
        for _ in range(3):
            run()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = run()
        graph.replay()
        if name != "ref_cublas":
            error = (
                (output.float() - expected.float()).abs().max()
                / expected.float().abs().max()
            ).item()
            if not error < 0.02:
                raise RuntimeError(f"{name}: relative error {error}")
        graphs[name] = graph
        rows[name] = {
            "variant": name,
            "size": 8192,
            "cold_ms_rounds": [],
            "repeated_ms_rounds": [],
        }
    flush = torch.empty(64 * 2**20, device="cuda", dtype=torch.int32)
    rng = random.Random(271)
    for index in range(7):
        names = list(graphs)
        rng.shuffle(names)
        for name in names:
            graph = graphs[name]
            rows[name]["cold_ms_rounds"].append(event_ms(graph.replay, 30, flush))
            rows[name]["repeated_ms_rounds"].append(
                wall_time(graph.replay, min_run_time=0.5).median * 1000
            )
        print("round", index + 1, flush=True)
    for row in rows.values():
        row["cold_ms"] = statistics.median(row["cold_ms_rounds"])
        row["repeated_ms"] = statistics.median(row["repeated_ms_rounds"])
        print(row, flush=True)
    source = Path("experiments/intermediate_tiles.py")
    data = {
        "gpu_uuid": str(torch.cuda.get_device_properties(0).uuid),
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "rounds": 7,
        "samples": 30,
        "wall_seconds": 0.5,
        "seed": 345,
        "rows": list(rows.values()),
    }
    (root / "confirmation_8192.json").write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
