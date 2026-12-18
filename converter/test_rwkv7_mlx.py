import unittest
import torch

from convert_rwkv7_mlx import matrix_profile, select, source_key


class ConverterTest(unittest.TestCase):
    def test_mapping(self):
        cases = {
            "model.layers.0.pre_norm.bias": ("blocks.0.ln0.bias", False),
            "model.layers.1.attn.a_lora.lora.2.bias": ("blocks.1.att.a0", False),
            "model.layers.3.attn.w_lora.lora.0.weight": ("blocks.3.att.w1", True),
            "model.layers.8.attn.g_lora.lora.2.weight": ("blocks.8.att.g2", True),
            "model.layers.7.attn.r_proj.weight": ("blocks.7.att.receptance.weight", False),
            "model.layers.7.attn.g_norm.bias": ("blocks.7.att.ln_x.bias", False),
            "model.layers.31.ffn.x_k": ("blocks.31.ffn.x_k", False),
            "lm_head.weight": ("head.weight", False),
        }
        for key, expect in cases.items():
            with self.subTest(key=key):
                self.assertEqual(source_key(key), expect)

    def test_budget(self):
        items = {"c": dict(gain=2, extra_bytes=4), "b": dict(gain=2, extra_bytes=4),
                 "a": dict(gain=8, extra_bytes=10), "d": dict(gain=-1, extra_bytes=1)}
        self.assertEqual(select(items, 0), [])
        self.assertEqual(select(items, 7), ["b"])
        self.assertEqual(select(items, 15), ["a", "b"])
        self.assertEqual(select(items, 20), ["a", "b", "c"])

    def test_calibration(self):
        gen = torch.Generator().manual_seed(5)
        t = torch.randn(128, 128, generator=gen, dtype=torch.bfloat16)
        for width in (4, 5):
            p = matrix_profile(t, width)
            self.assertEqual(p["extra_bytes"], t.numel() * (6-width) // 8)
            self.assertGreater(p["relative_l2"], p["promoted_l2"])
            self.assertGreater(p["gain"], 0)
            self.assertEqual(len(set(p["worst_input_channels"])), 8)
            self.assertEqual(matrix_profile(t, width), p)
        with self.assertRaises(ValueError):
            matrix_profile(torch.zeros_like(t), 4)


if __name__ == "__main__":
    unittest.main()
