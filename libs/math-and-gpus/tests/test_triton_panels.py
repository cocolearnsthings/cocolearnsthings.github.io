"""Check panel results, buffer reuse, graph inputs, and stream ordering."""

import gc
import unittest

import torch

from lib.triton_fused import (
    prepare_panel_sum,
    triton_sum_panels,
)


@unittest.skipUnless(torch.cuda.is_available(), "A CUDA GPU is required.")
class TritonPanelTests(unittest.TestCase):
    def test_partial_panels_and_updated_inputs(self):
        for panel_size in (33, 128, 1024):
            for cudagraphs in (False, True):
                with self.subTest(panel_size=panel_size, cudagraphs=cudagraphs):
                    a, b, c = _make_inputs()
                    prepared = prepare_panel_sum(a, b, c, panel_size=panel_size,
                                                 cudagraphs=cudagraphs)
                    first = prepared.run()
                    for _ in range(3):
                        a.normal_()
                        b.normal_()
                        c.normal_()
                        actual = prepared.run()
                        self.assertEqual(first.data_ptr(), actual.data_ptr())
                        _assert_result(self, actual, a, b, c)

    def test_graph_replay_on_nondefault_stream(self):
        a, b, c = _make_inputs(n=2057)
        prepared = triton_sum_panels.prepare(a, b, c)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(5):
                a.normal_()
                b.normal_()
                c.normal_()
                _assert_result(self, prepared.run(), a, b, c)
        stream.synchronize()

    def test_caller_can_capture_schedule(self):
        a, b, c = _make_inputs()
        prepared = prepare_panel_sum(a, b, c, panel_size=33, cudagraphs=False)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = prepared.run()
        for _ in range(3):
            b.normal_()
            c.normal_()
            graph.replay()
            _assert_result(self, output, a, b, c)

    def test_graph_retains_inputs_and_scratch(self):
        a, b, c = _make_inputs(n=2057)
        prepared = triton_sum_panels.prepare(a, b, c)
        expected = prepared.run().clone()
        del a, b, c
        gc.collect()
        churn = [torch.empty(1024, 1024, dtype=torch.bfloat16, device="cuda") for _ in range(8)]
        for tensor in churn:
            tensor.fill_(17)
        torch.testing.assert_close(prepared.run(), expected, rtol=0, atol=0)

    def test_invalid_inputs(self):
        a, b, c = _make_inputs()
        cases = [
            ((a, b, c), {"panel_size": 0}, "positive integer"),
            ((a, b, c), {"panel_size": True}, "positive integer"),
            ((a, b, c), {"cudagraphs": "yes"}, "True or False"),
            ((a, b, c[:1]), {}, "compatible shapes"),
            ((a.T, b, c), {}, "A must be a contiguous"),
            ((a.float(), b, c), {}, "A must be a contiguous BF16"),
            ((a.cpu(), b, c), {}, "A must be a contiguous BF16 CUDA"),
            ((a[:0], b, c), {}, "dimensions must be positive"),
            ((a, b, c.clone().requires_grad_()), {}, "C requires gradients"),
        ]
        for inputs, overrides, message in cases:
            with self.subTest(message=message):
                options = {"panel_size": 32, "cudagraphs": True, **overrides}
                with self.assertRaisesRegex(ValueError, message):
                    prepare_panel_sum(*inputs, **options)


def _make_inputs(n=280):
    torch.manual_seed(25)
    return (torch.randn(79, 272, dtype=torch.bfloat16, device="cuda"),
            torch.randn(272, n, dtype=torch.bfloat16, device="cuda"),
            torch.randn(272, n, dtype=torch.bfloat16, device="cuda"))


def _assert_result(test, actual, a, b, c):
    expected = a @ (b + c)
    error = ((actual.float() - expected.float()).abs().max() / expected.float().abs().max()).item()
    test.assertLess(error, 0.01)


if __name__ == "__main__":
    unittest.main()
