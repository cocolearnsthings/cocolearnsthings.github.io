"""Check CUDA C++ outputs, tile boundaries, input validation, and stream use.

Run from the benchmark directory: uv run python -m lib.cuda_fused.test_cuda_fused --require-gpu
"""

import sys
import unittest

import torch

from lib.cuda_fused import CONFIGS, available_configs, build_extension, cuda_matmul, cuda_sum, cuda_two, prepare_matmul, ref_cuda


class InputTests(unittest.TestCase):
    def test_unknown_config_fails_before_build(self):
        a = torch.empty(8, 8, dtype=torch.bfloat16)
        with self.assertRaisesRegex(ValueError, "unknown config.*supported"):
            ref_cuda(a, a, config="missing")

    def test_cpu_input_fails_before_build(self):
        a = torch.empty(8, 8, dtype=torch.bfloat16)
        with self.assertRaisesRegex(ValueError, "same CUDA device"):
            ref_cuda(a, a, config=CONFIGS[0])

    def test_empty_input_fails_before_build(self):
        a = torch.empty(0, 8, dtype=torch.bfloat16)
        with self.assertRaisesRegex(ValueError, "dimensions"):
            ref_cuda(a, a, config=CONFIGS[0])

    def test_mode_requires_the_correct_operands(self):
        a = torch.empty(8, 8, dtype=torch.bfloat16)
        for mode, c in [("sum", None), ("two", None), ("single", a), ("typo", a)]:
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "mode"):
                cuda_matmul(a, a, c, mode=mode, config=CONFIGS[0])

    def test_variants_keep_distinct_expressions_and_work(self):
        self.assertEqual(cuda_sum.expression, "sum")
        self.assertEqual(cuda_two.expression, "two")
        self.assertEqual(cuda_sum.kernel_costs(16, 32, 64)[0][0], 2 * 16 * 32 * 64)
        self.assertEqual(cuda_two.kernel_costs(16, 32, 64)[0][0], 4 * 16 * 32 * 64)

    def test_skinny_configs_require_at_most_sixteen_rows(self):
        self.assertTrue(any(config.startswith("skinny_") for config in available_configs(16, 256, 128)))
        self.assertFalse(any(config.startswith("skinny_") for config in available_configs(17, 256, 128)))

    def test_square_configs_require_complete_tiles(self):
        square = {config for config in CONFIGS if config.startswith("square_")}
        self.assertEqual(square & set(available_configs(256, 256, 256)), square)
        for shape in [(129, 256, 256), (256, 72, 256), (256, 256, 136), (2**29, 64, 2**29)]:
            with self.subTest(shape=shape):
                self.assertFalse(square & set(available_configs(*shape)))

    def test_small_square_config_is_limited_to_small_outputs(self):
        config = "square_64x64x128_s2"
        self.assertIn(config, available_configs(1024, 4096, 1024))
        self.assertNotIn(config, available_configs(2048, 256, 1024))
        self.assertNotIn(config, available_configs(1024, 256, 2048))


class KernelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
            raise unittest.SkipTest("CUDA kernel tests need an sm90 GPU")
        torch.backends.cuda.matmul.allow_tf32 = False

    def test_all_configs_and_partial_tiles(self):
        for shape in [(1, 8, 8), (7, 72, 104), (64, 128, 64), (192, 384, 192),
                      (100, 256, 1000), (128, 256, 128),
                      (129, 520, 136), (256, 64, 256), (256, 256, 256)]:
            a, b, c = _make_inputs(*shape)
            expected_sum = a.float() @ (b + c).float()
            expected_single = a.float() @ b.float()
            expected_two = expected_single + a.float() @ c.float()
            for config in available_configs(a.shape[0], a.shape[1], b.shape[1]):
                with self.subTest(shape=shape, config=config):
                    _assert_output(self, cuda_matmul(a, b, c, mode="sum", config=config), expected_sum)
                    _assert_output(self, ref_cuda(a, b, config=config), expected_single)
                    _assert_output(self, cuda_matmul(a, b, c, mode="two", config=config), expected_two)

    def test_sum_rounds_before_multiplication(self):
        for m, k, n in [(1, 8, 8), (256, 256, 256)]:
            a = torch.ones((m, k), device="cuda", dtype=torch.bfloat16)
            b = torch.ones((k, n), device="cuda", dtype=torch.bfloat16)
            c = torch.full_like(b, 2**-8)
            a[:, 1::2] = -1
            c[1::2] = 0
            expected = torch.zeros((m, n), device="cuda", dtype=torch.bfloat16)
            for config in available_configs(m, k, n):
                with self.subTest(shape=(m, k, n), config=config):
                    torch.testing.assert_close(cuda_matmul(a, b, c, mode="sum", config=config),
                                               expected, rtol=0, atol=0)
                    torch.testing.assert_close(cuda_matmul(a, b, c, mode="two", config=config),
                                               torch.full_like(expected, k / 512), rtol=0, atol=0)

    def test_cancellation_and_repeated_buffer_reuse(self):
        for shape in [(16, 4096, 256), (100, 4096, 136), (256, 4096, 256)]:
            a, b, c = _make_inputs(*shape)
            for config in available_configs(a.shape[0], a.shape[1], b.shape[1]):
                with self.subTest(shape=shape, config=config):
                    torch.testing.assert_close(cuda_matmul(a, b, -b, mode="sum", config=config),
                                               torch.zeros((a.shape[0], b.shape[1]), device=a.device, dtype=a.dtype),
                                               rtol=0, atol=0)
                    for iteration in range(4):
                        c.fill_(iteration / 4)
                        _assert_output(self, cuda_matmul(a, b, c, mode="sum", config=config),
                                       a.float() @ (b + c).float())
                        _assert_output(self, cuda_matmul(a, b, c, mode="two", config=config),
                                       a.float() @ b.float() + a.float() @ c.float())

    def test_current_stream(self):
        for shape in [(16, 256, 256), (100, 256, 136), (256, 256, 256)]:
            a, b, c = _make_inputs(*shape)
            ref_cuda(a, b, config=CONFIGS[0])
            for config in available_configs(a.shape[0], a.shape[1], b.shape[1]):
                with self.subTest(shape=shape, config=config):
                    stream = torch.cuda.Stream()
                    stream.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(stream):
                        a.fill_(1)
                        b.fill_(2)
                        c.fill_(3)
                        results = [cuda_matmul(a, b, c, mode=mode, config=config) for mode in ("sum", "two")]
                        single = ref_cuda(a, b, config=config)
                    torch.cuda.current_stream().wait_stream(stream)
                    for result in results:
                        torch.testing.assert_close(result, torch.full_like(result, 1280), rtol=0, atol=0)
                    torch.testing.assert_close(single, torch.full_like(single, 512), rtol=0, atol=0)

    def test_native_entry_validates_inputs(self):
        a, b, c = _make_inputs(16, 72, 104)
        module = build_extension()
        with self.assertRaisesRegex(RuntimeError, "multiples of 8"):
            module.matmul(a[:, :71].contiguous(), b[:71].contiguous(), c[:71].contiguous(), 0, 1)
        with self.assertRaisesRegex(RuntimeError, "must be BF16"):
            module.matmul(a.float(), b, c, 0, 1)
        with self.assertRaisesRegex(RuntimeError, "must be contiguous"):
            module.matmul(a.t(), b, c, 0, 1)
        with self.assertRaisesRegex(RuntimeError, "unknown config"):
            module.matmul(a, b, c, 99, 1)
        with self.assertRaisesRegex(RuntimeError, "mode"):
            module.matmul(a, b, c, 0, 99)
        with self.assertRaisesRegex(RuntimeError, "C"):
            module.matmul(a, b, None, 0, 2)
        for config in ("square_128x128x64_s2", "square_256x128x64_s3", "square_64x64x128_s2"):
            with self.subTest(config=config):
                with self.assertRaisesRegex(ValueError, "does not support"):
                    cuda_matmul(a, b, c, mode="sum", config=config)
                with self.assertRaisesRegex(RuntimeError, "complete tiles"):
                    module.matmul(a, b, c, CONFIGS.index(config), 1)

        a, b, c = _make_inputs(2048, 128, 128)
        with self.assertRaisesRegex(RuntimeError, "M,N <= 1024"):
            module.matmul(a, b, c, CONFIGS.index("square_64x64x128_s2"), 1)

    def test_prepare_selects_a_real_config_and_preserves_inputs(self):
        a, b, c = _make_inputs(16, 256, 128)
        for operand in [c, None]:
            prepared = prepare_matmul(a, b, operand, mode="sum" if operand is not None else "single")
            self.assertIn(prepared.build_report["cuda_config"], CONFIGS)
            self.assertEqual(set(prepared.build_report["cuda_tune_ms"]), set(available_configs(a.shape[0], a.shape[1], b.shape[1])))
            expected = a.float() @ ((b + c).float() if operand is not None else b.float())
            _assert_output(self, prepared.run(), expected)
        for variant in (cuda_sum, cuda_two):
            c.fill_(1)
            prepared = variant.prepare(a, b, c)
            c.zero_()
            _assert_output(self, prepared.run(), a.float() @ b.float())


def _make_inputs(m: int, k: int, n: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    generator = torch.Generator(device="cuda").manual_seed(17)
    return (torch.randn((m, k), device="cuda", dtype=torch.bfloat16, generator=generator),
            torch.randn((k, n), device="cuda", dtype=torch.bfloat16, generator=generator),
            torch.randn((k, n), device="cuda", dtype=torch.bfloat16, generator=generator))


def _assert_output(test: unittest.TestCase, actual: torch.Tensor, expected: torch.Tensor) -> None:
    test.assertEqual(actual.shape, expected.shape)
    test.assertEqual(actual.dtype, torch.bfloat16)
    test.assertTrue(torch.isfinite(actual).all().item())
    error = (actual.float() - expected).abs().max().item()
    scale = expected.abs().max().item()
    test.assertLessEqual(error, max(scale * 0.01, 1e-5))


if __name__ == "__main__":
    if "--require-gpu" in sys.argv:
        sys.argv.remove("--require-gpu")
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
            raise SystemExit("CUDA kernel tests need an sm90 GPU; no usable sm90 GPU is available")
    unittest.main()
