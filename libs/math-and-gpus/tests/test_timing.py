"""Check timing units, input validation, and sweep measurement records.

Mirrors `tests/test_packages.py` for unittest setup.
"""

import json
from pathlib import Path
import statistics
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch.utils.benchmark import Measurement, TaskSpec

from benchmark import sweeps
from benchmark.timing import event_ms, wall_time
from lib._variant import PreparedVariant, Variant


class WallTimeTests(unittest.TestCase):
    def test_calls_operation_and_preserves_thread_count(self):
        observed_threads = set()

        def run():
            observed_threads.add(torch.get_num_threads())

        threads = torch.get_num_threads()
        measurement = wall_time(run, min_run_time=0.01)
        self.assertEqual(observed_threads, {threads})
        self.assertEqual(torch.get_num_threads(), threads)
        self.assertGreater(measurement.median, 0)
        self.assertGreaterEqual(sum(measurement.raw_times), 0.01)
        self.assertEqual(measurement.times, [value / measurement.number_per_run for value in measurement.raw_times])

    def test_invalid_budget_fails_before_call(self):
        for budget in (0, -1, float("inf"), float("nan")):
            with self.subTest(budget=budget):
                with self.assertRaisesRegex(ValueError, "min_run_time.*finite and positive"):
                    wall_time(lambda: self.fail("operation ran with an invalid budget"), min_run_time=budget)

    def test_operation_failure_keeps_the_cause(self):
        error = RuntimeError("operation failed")

        def run():
            raise error

        with self.assertRaises(RuntimeError) as caught:
            wall_time(run, min_run_time=0.01)
        self.assertIs(caught.exception, error)


class SweepTimingTests(unittest.TestCase):
    def test_prepares_and_checks_before_timing_and_saves_per_call_units(self):
        actions = []

        def prepare(a, b, c):
            actions.append("prepare")
            return PreparedVariant(run=lambda: None, build_report={}, artifacts={})

        def check(run, reference):
            actions.append("check")
            return 0.0

        def gpu_time(run, samples, flush):
            self.assertEqual(actions[:2], ["prepare", "check"])
            actions.append(("gpu", samples))
            return 2.0

        wall = Measurement(number_per_run=10, raw_times=[0.01, 0.02, 0.03], task_spec=TaskSpec(stmt="call()", setup="pass"))
        variant = Variant(name="test_sum", expression="sum", prepare=prepare, kernel_costs=lambda *shape: [])
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(sweeps, "ROUNDS", 2), \
                patch.dict(sweeps.SWEEPS, {"test": {"test shape": [(16, 32, 32)]}}), \
                patch.object(sweeps, "make_inputs", return_value=(None, None, None)), \
                patch.object(sweeps, "reference", return_value=None), \
                patch.object(sweeps, "max_rel_err", side_effect=check), \
                patch.object(sweeps, "measure_roofs", return_value={}), \
                patch.object(sweeps.torch, "empty", return_value=None), \
                patch.object(sweeps.torch.cuda, "get_device_name", return_value="test GPU"), \
                patch.object(sweeps.torch.cuda, "empty_cache"), \
                patch.object(sweeps.torch.compiler, "reset"), \
                patch.object(sweeps, "event_ms", side_effect=gpu_time), \
                patch.object(sweeps, "wall_time", return_value=wall) as measure_wall, \
                patch.object(sweeps, "launched_kernels", return_value=[]):
            results = Path(directory)
            sweeps.sweep("test", [variant], "test_sum", results)
            data = json.loads((results / "sweep_test.json").read_text())
            text = (results / "sweep_test.txt").read_text()
            markdown = (results / "sweep_test_tables.md").read_text()

        row = data["rows"][0]
        self.assertEqual(actions, ["prepare", "check", ("gpu", 5), ("gpu", 30), ("gpu", 30)])
        self.assertEqual(measure_wall.call_count, 2)
        self.assertTrue(all(call.kwargs == {"min_run_time": 0.2} for call in measure_wall.call_args_list))
        self.assertEqual(row["wall_ms_rounds"], [2.0, 2.0])
        self.assertEqual(row["wall_ms"], statistics.median(row["wall_ms_rounds"]))
        self.assertEqual(row["wall_measurements"][0]["times_ms"], [1.0, 2.0, 3.0])
        self.assertEqual(row["wall_measurements"][0]["number_per_run"], 10)
        self.assertAlmostEqual(row["wall_measurements"][0]["iqr_ms"], 1.0)
        self.assertEqual(data["timing"]["conditioning"], "none")
        self.assertIn("not CPU overhead", text)
        self.assertIn("spread of repeated wall time", markdown)

    def test_invalid_event_count_fails_before_call(self):
        for samples in (0, -1, 1.5):
            with self.subTest(samples=samples):
                with self.assertRaisesRegex(ValueError, "samples.*positive integer"):
                    event_ms(lambda: self.fail("operation ran with an invalid sample count"), samples, None)


if __name__ == "__main__":
    unittest.main()
