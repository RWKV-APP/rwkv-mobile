"""Reference agreement for the bounded RWKV7 conversion path."""
import unittest
from unittest.mock import patch
from contextlib import redirect_stderr
from io import StringIO
import numpy as np
import torch
import gguf
from convert_rwkv_pth_to_gguf import quantize_tensor, parse_args
from rwkv7_q4 import Q, normalized, pack_rows, protected_channels, protect_rows, tensor_type


class QuantizeRowsTest(unittest.TestCase):
    def test_channel_selection_follows_the_checkpoint(self):
        x = torch.from_numpy(np.random.default_rng(7).standard_normal((512, 128), dtype=np.float32))
        for positions in ([], [3], [13, 14], [34, 73, 101]):
            gain = np.ones(128, dtype=np.float32)
            gain[positions] = 100
            self.assertEqual(protected_channels(x, gain), positions)
        self.assertEqual(protected_channels(torch.zeros_like(x), gain), [])

    def test_shared_scale_correction_and_unchanged_head(self):
        x = np.random.default_rng(8).standard_normal((48, 128), dtype=np.float32)
        gain = np.ones(128, dtype=np.float32)
        channels = [5, 10, 68]
        gain[channels] = 100
        raw = pack_rows(x, Q.Q4_0, None)
        fixed = protect_rows(x, raw, gain, channels)
        reference = normalized(x)[0]
        def loss(data):
            z = normalized(gguf.quants.dequantize(data, Q.Q4_0))[0]
            return ((z - reference) ** 2 * gain ** 2).sum(axis=1)
        self.assertTrue(np.all(loss(fixed) <= loss(raw)))
        self.assertLess(loss(fixed).sum(), loss(raw).sum())
        np.testing.assert_array_equal(raw, protect_rows(x, raw, gain, []))
        for b in (1, 3):
            np.testing.assert_array_equal(fixed[:, b*18:(b+1)*18], raw[:, b*18:(b+1)*18])
        self.assertEqual(tensor_type("output.weight", (128, 128)), Q.Q4_0)
        self.assertEqual(tensor_type("blk.0.time_mix_output.weight", (128, 128)), Q.Q8_0)

    def test_reject_ambiguous_or_unsafe_output_arguments(self):
        for arguments in [
            ['--chunk-rows', '-1'],
            ['--outtypes', 'bf16', 'bf16'],
            ['--outtypes', 'bf16', 'auto'],
            ['--outtypes', 'bf16', 'q8_0', '--outfile', 'shared.gguf'],
        ]:
            with patch('sys.argv', ['convert', 'model.pth', 'vocab.txt', *arguments]), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                parse_args()

    def test_q8_reference_and_input_preservation(self):
        rng = np.random.default_rng(42)
        fixtures = [np.zeros((4, 32), np.float32), rng.standard_normal((257, 768), dtype=np.float32)]
        ties = np.tile(np.arange(-15.5, 16.5, dtype=np.float32), (3, 1))
        ties[0] = np.nextafter(ties[0], np.float32(-np.inf))
        ties[2] = np.nextafter(ties[2], np.float32(np.inf))
        fixtures.append(ties)
        for fixture in fixtures:
            for dtype in [torch.float32, torch.bfloat16]:
                tensor = torch.tensor(fixture, dtype=dtype)
                before = tensor.clone()
                expected = gguf.quants.quantize(tensor.float().numpy(), gguf.GGMLQuantizationType.Q8_0)
                for rows in [1, 64, 256, 1024]:
                    actual = quantize_tensor(tensor, gguf.GGMLQuantizationType.Q8_0, rows)
                    np.testing.assert_array_equal(expected, actual)
                    self.assertTrue(torch.equal(tensor, before))

    def test_transpose_bf16_and_fallbacks(self):
        tensor = torch.arange(32 * 64, dtype=torch.float32).reshape(32, 64).to(torch.bfloat16).T
        for qtype in [gguf.GGMLQuantizationType.Q8_0, gguf.GGMLQuantizationType.BF16, gguf.GGMLQuantizationType.F16, gguf.GGMLQuantizationType.F32]:
            expected = gguf.quants.quantize(tensor.float().numpy(), qtype)
            np.testing.assert_array_equal(expected, quantize_tensor(tensor, qtype, 7))
        with self.assertRaises(ValueError):
            quantize_tensor(tensor, gguf.GGMLQuantizationType.Q8_0, -1)
        with self.assertRaises(RuntimeError):
            quantize_tensor(tensor, gguf.GGMLQuantizationType.Q8_0, 7, lambda *args: 0)


if __name__ == '__main__':
    unittest.main()
