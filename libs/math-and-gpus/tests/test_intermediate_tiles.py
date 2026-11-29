"""Check panel ownership, accumulation, and CUDA stream ordering."""

import unittest

import torch

from experiments.intermediate_tiles import prepare_panels


@unittest.skipUnless(torch.cuda.is_available(), "A CUDA GPU is required.")
class PanelTests(unittest.TestCase):
    def test_partial_panels_and_repeated_inputs(self):
        for axis in ("k", "n"):
            for overlap in (False, True):
                for panel_size in (33, 128, 1024):
                    with self.subTest(axis=axis, overlap=overlap, panel_size=panel_size):
                        a, b, c = _make_inputs()
                        prepared = prepare_panels(a, b, c, axis=axis, panel_size=panel_size, overlap=overlap)
                        for _ in range(3):
                            b.normal_()
                            c.normal_()
                            _assert_sum(self, prepared.run(), a, b, c)

    def test_graph_replay_on_nondefault_stream(self):
        for axis in ("k", "n"):
            with self.subTest(axis=axis):
                a, b, c = _make_inputs()
                prepared = prepare_panels(a, b, c, axis=axis, panel_size=33, overlap=True)
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        prepared.run()
                stream.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    output = prepared.run()
                with torch.cuda.stream(stream):
                    for _ in range(5):
                        a.normal_()
                        b.normal_()
                        c.normal_()
                        graph.replay()
                        _assert_sum(self, output, a, b, c)
                stream.synchronize()

    def test_invalid_inputs(self):
        a, b, c = _make_inputs()
        with self.assertRaisesRegex(ValueError, "unknown axis"):
            prepare_panels(a, b, c, axis="m", panel_size=32, overlap=False)
        with self.assertRaisesRegex(ValueError, "positive integer"):
            prepare_panels(a, b, c, axis="k", panel_size=0, overlap=False)
        with self.assertRaisesRegex(ValueError, "compatible shapes"):
            prepare_panels(a, b, c[:1], axis="n", panel_size=32, overlap=False)


def _make_inputs():
    torch.manual_seed(12)
    return (torch.randn(79, 272, dtype=torch.bfloat16, device="cuda"),
            torch.randn(272, 280, dtype=torch.bfloat16, device="cuda"),
            torch.randn(272, 280, dtype=torch.bfloat16, device="cuda"))


def _assert_sum(test, actual, a, b, c):
    expected = a.float() @ (b + c).float()
    error = ((actual.float() - expected).abs().max() / expected.abs().max()).item()
    test.assertLess(error, 0.01)


if __name__ == "__main__":
    unittest.main()
