"""Write the TTGIR of the three modes of the fused Triton kernel, and the facts of their software pipelines.

Writes results/triton_ir/<mode>.ttgir and results/triton_ir/summary.txt. Prints the summary.
`lib.triton_fused.ir_diagnostics` compiles the kernels and finds the facts.

Run from the benchmark directory: uv run python experiments/triton_ir.py
"""
from pathlib import Path

from lib.triton_fused import ir_diagnostics


def main(out_dir: Path) -> None:
    diagnostics = ir_diagnostics()
    out_dir.mkdir(parents=True, exist_ok=True)
    for mode, ttgir in diagnostics.ttgir.items():
        (out_dir / f"{mode}.ttgir").write_text(ttgir)
    print("\n".join(diagnostics.summary))
    (out_dir / "summary.txt").write_text("\n".join(diagnostics.summary) + "\n")


if __name__ == "__main__":
    main(Path(__file__).parent.parent / "results" / "triton_ir")
