"""Check result validation and the source labels of generated reports."""

import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmark.report import write_tables
from experiments.postprocessing.merge_into_all_variants import main, merge_sweep


class MergeTests(unittest.TestCase):
    def test_rejects_different_timing_methods(self):
        source, target = _make_sweeps()
        source["timing"] = {"wall": "torch_timer_blocked_autorange"}
        with self.assertRaisesRegex(ValueError, "timing methods differ"):
            merge_sweep("square", source, target)
        target["timing"] = dict(source["timing"])
        merged = merge_sweep("square", source, target)
        self.assertEqual(merged["timing"], source["timing"])

    def test_preserves_measurements_and_records_source(self):
        source, target = _make_sweeps()
        before = copy.deepcopy((source, target))
        merged = merge_sweep("square", source, target)
        self.assertEqual((source, target), before)
        self.assertEqual(merged["rows"], target["rows"] + source["rows"][1:])
        self.assertEqual(merged["time"], target["time"])
        self.assertEqual(merged["merged"]["time"], source["time"])
        self.assertEqual(merged["merged"]["roofs"], source["roofs"])
        self.assertEqual(merge_sweep("square", source, merged), merged)

    def test_rejects_numerical_failures_including_baseline(self):
        for index in (0, 1, 2):
            for error in (0.03, float("nan"), float("inf"), -0.01):
                with self.subTest(index=index, error=error):
                    source, target = _make_sweeps()
                    source["rows"][index]["err"] = error
                    with self.assertRaisesRegex(ValueError, "cuda_variants.*error"):
                        merge_sweep("square", source, target)

    def test_rejects_incomplete_or_invalid_timing_rounds(self):
        for field in ("gpu_ms_rounds", "wall_ms_rounds"):
            for values in ([1.0], [1.0, 2.0, float("nan")], [1.0, 2.0, float("inf")], [0.0, 2.0, 3.0]):
                with self.subTest(field=field, values=values):
                    source, target = _make_sweeps()
                    source["rows"][1][field] = values
                    with self.assertRaisesRegex(ValueError, field):
                        merge_sweep("square", source, target)

    def test_rejects_wrong_timing_median(self):
        for field in ("ms", "wall_ms"):
            with self.subTest(field=field):
                source, target = _make_sweeps()
                source["rows"][1][field] = 10.0
                with self.assertRaisesRegex(ValueError, "expected the median"):
                    merge_sweep("square", source, target)

    def test_rejects_duplicate_or_missing_rows(self):
        source, target = _make_sweeps()
        source["rows"].append(copy.deepcopy(source["rows"][1]))
        with self.assertRaisesRegex(ValueError, "duplicate row"):
            merge_sweep("square", source, target)
        for index, message in ((0, "baseline row"), (1, "no row")):
            with self.subTest(index=index):
                source, target = _make_sweeps()
                source["rows"].pop(index)
                with self.assertRaisesRegex(ValueError, message):
                    merge_sweep("square", source, target)

    def test_rejects_different_precision_settings(self):
        for field, value in (("allow_tf32", True), ("float32_matmul_precision", "high")):
            with self.subTest(field=field):
                source, target = _make_sweeps()
                source[field] = value
                with self.assertRaisesRegex(ValueError, field):
                    merge_sweep("square", source, target)

    def test_invalid_later_sweep_leaves_all_files_unchanged(self):
        with tempfile.TemporaryDirectory() as directory:
            results = Path(directory)
            (results / "cuda_variants").mkdir()
            (results / "all_variants").mkdir()
            for sweep in ("square", "grid"):
                source, target = _make_sweeps()
                if sweep == "grid":
                    source["rows"][1]["err"] = 0.03
                for family, data in (("cuda_variants", source), ("all_variants", target)):
                    (results / family / f"sweep_{sweep}.json").write_text(json.dumps(data))
            before = {path: path.read_bytes() for path in results.rglob("*") if path.is_file()}
            with patch("experiments.postprocessing.merge_into_all_variants.benchmark.write_tables") as report, \
                 patch("experiments.postprocessing.merge_into_all_variants.benchmark.plot") as plot:
                with self.assertRaisesRegex(ValueError, "grid/cuda_variants.*error"):
                    main(results)
                report.assert_not_called()
                plot.assert_not_called()
            self.assertEqual({path: path.read_bytes() for path in results.rglob("*") if path.is_file()}, before)

    def test_text_and_markdown_identify_both_runs(self):
        source, target = _make_sweeps()
        merged = merge_sweep("square", source, target)
        with tempfile.TemporaryDirectory() as directory:
            results = Path(directory)
            write_tables("square", merged, results)
            for suffix in (".txt", "_tables.md"):
                text = (results / f"sweep_square{suffix}").read_text()
                for expected in (source["time"], target["time"], merged["merged"]["from"], "separate run"):
                    self.assertIn(expected, text)
                self.assertTrue(all(line == line.rstrip() for line in text.splitlines()))
            write_tables("square", target, results)
            for suffix in (".txt", "_tables.md"):
                text = (results / f"sweep_square{suffix}").read_text()
                self.assertNotIn(source["time"], text)
                self.assertNotIn("separate run", text)


def _make_sweeps():
    def make_row(name):
        return {"variant": name, "m": 1024, "k": 1024, "n": 1024, "err": 0.003,
                "ms": 2.0, "wall_ms": 3.0, "gpu_ms_rounds": [1.0, 2.0, 3.0],
                "wall_ms_rounds": [2.0, 3.0, 4.0], "samples_per_round": 20,
                "model_ms": 1.0, "kernels": ["test_kernel "], "expression": "two" if name.endswith("two") else "sum",
                "kernel_costs": [[2 * 1024**3, 3 * 1024**2, 1024**2]]}

    common = {"gpu": "test GPU", "torch": "test torch", "triton": "test triton", "dtype": "torch.bfloat16",
              "allow_tf32": False, "float32_matmul_precision": "highest", "rounds": 3,
              "tolerance": 0.02, "baseline": "eager_sum",
              "roofs": {"gemm_burst_tflops": 100.0, "gemm_sustained_tflops": 80.0,
                        "hbm_read_tbps": 3.0, "hbm_copy_tbps": 2.0}}
    source = {**copy.deepcopy(common), "time": "2026-11-28T03:00:00",
              "rows": [make_row(name) for name in ("eager_sum", "cuda_sum", "cuda_two")]}
    target = {**copy.deepcopy(common), "time": "2026-11-28T02:00:00",
              "rows": [make_row(name) for name in ("eager_sum", "triton_two")]}
    return source, target


if __name__ == "__main__":
    unittest.main()
