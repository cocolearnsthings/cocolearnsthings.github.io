"""Record producer and GEMM overlap for shared intermediate panels.

Mirrors `benchmark/timing.py:launched_kernels` for profiler use outside timing rounds.
Run from the benchmark directory with `python -m experiments.profile_intermediate_tiles`.
"""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from experiments.intermediate_tiles import prepare_panels


def main() -> None:
    """Save a Chrome trace and measured add/GEMM overlap for each panel axis."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=8192)
    parser.add_argument("--panel", type=int, default=1024)
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    if min(args.size, args.panel) <= 0:
        parser.error("size and panel must be positive")
    args.results.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(1234)
    a, b, c = [torch.randn((args.size, args.size), device="cuda", dtype=torch.bfloat16) for _ in range(3)]
    rows = []
    for axis in ("k", "n"):
        prepared = prepare_panels(a, b, c, axis=axis, panel_size=args.panel, overlap=True)
        for _ in range(3):
            prepared.run()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = prepared.run()
        for _ in range(10):
            graph.replay()
        torch.cuda.synchronize()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                               torch.profiler.ProfilerActivity.CUDA]) as prof:
            graph.replay()
            torch.cuda.synchronize()
        path = args.results / f"trace_{axis}{args.panel}_overlap.json"
        prof.export_chrome_trace(str(path))
        trace = json.loads(path.read_text())
        kernels = sorted((event for event in trace["traceEvents"] if event.get("cat") == "kernel"),
                         key=lambda event: event["ts"])
        adds = [event for event in kernels if "_add_n_panel" in event["name"] or "elementwise" in event["name"]]
        # K schedules end with an elementwise FP32-to-BF16 conversion after the last GEMM.
        if axis == "k":
            adds = adds[:-1]
        if len(adds) != prepared.panel_count:
            raise RuntimeError(f"Expected {prepared.panel_count} panel adds for {axis}; found {len(adds)}.")
        gemms = [event for event in kernels if "nvjet" in event["name"] or "gemm" in event["name"].lower()]
        if not gemms:
            raise RuntimeError("No GEMM kernels were found in the trace; update the kernel name filter.")
        overlap = sum(max(0, min(add["ts"] + add["dur"], gemm["ts"] + gemm["dur"])
                          - max(add["ts"], gemm["ts"])) for add in adds for gemm in gemms)
        row = {"axis": axis, "size": args.size, "panel_size": args.panel,
               "adds_us": sum(event["dur"] for event in adds), "add_overlap_with_gemm_us": overlap,
               "kernels": [{"name": event["name"], "ts": event["ts"], "dur": event["dur"],
                            "stream": event["args"].get("stream")} for event in kernels]}
        rows.append(row)
        print(f"{axis}: panel adds {row['adds_us']:.2f} us; overlap with GEMM {overlap:.2f} us", flush=True)
        del graph, output, prepared
    source = Path(__file__).with_name("intermediate_tiles.py")
    data = {"source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "gpu_uuid": str(torch.cuda.get_device_properties(0).uuid), "rows": rows}
    (args.results / "overlap_summary.json").write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
