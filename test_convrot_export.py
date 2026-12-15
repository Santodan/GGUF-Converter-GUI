import json
from pathlib import Path
import tempfile
import unittest

try:
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    import convrot_export as exporter
except ImportError:
    exporter = None


@unittest.skipIf(exporter is None, "optional torch/safetensors not installed")
class ConvRotTests(unittest.TestCase):
    def test_rotation_contract_and_linear_invariance(self):
        torch.manual_seed(7)
        h = exporter.rotation()
        torch.testing.assert_close(h, h.T)
        torch.testing.assert_close(h @ h.T, torch.eye(256))
        x, w = torch.randn(2, 256), torch.randn(3, 256)
        torch.testing.assert_close((x @ h) @ (w @ h).T, x @ w.T, atol=1e-4, rtol=1e-4)

    def test_quantization_scale_range_packing_and_error(self):
        torch.manual_seed(8)
        w = torch.randn(3, 512)
        w[0].zero_()
        h = exporter.rotation()
        rotated = (w.reshape(-1, 256) @ h).reshape(w.shape)
        for bits in (4, 8):
            with self.subTest(bits=bits):
                q, scale = exporter.quantize(w, bits)
                self.assertEqual(q.dtype, torch.int8)
                self.assertEqual(tuple(q.shape), (3, 256 if bits == 4 else 512))
                self.assertEqual(tuple(scale.shape), (3, 1))
                if bits == 4:
                    packed = q.to(torch.int16)
                    lo, hi = packed & 15, (packed >> 4) & 15
                    signed = lambda a: torch.where(a >= 8, a - 16, a)
                    decoded = torch.stack((signed(lo), signed(hi)), dim=-1).reshape(3, 512)
                else:
                    decoded = q
                restored = decoded.float() * scale
                self.assertTrue(((restored - rotated).abs() <= scale * 0.501 + 1e-6).all())
                self.assertTrue((restored[0] == 0).all())

    def test_checkpoint_schema_preservation_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            src = Path(directory) / "original.safetensors"
            original = {"layers.0.proj.qkv.weight": torch.randn(4, 256).bfloat16(),
                        "video_embedder.weight": torch.randn(4, 256).bfloat16(),
                        "layers.0.norm.weight": torch.ones(4)}
            save_file(original, str(src), metadata={"architecture": "MOSS"})
            source_bytes = src.read_bytes()
            for kind, format_name in exporter.FORMATS.items():
                dst = Path(directory) / f"model-{kind}.safetensors"
                exporter.export(src, dst, kind)
                with safe_open(str(dst), framework="pt") as result:
                    prefix = "layers.0.proj.qkv."
                    conf = json.loads(bytes(result.get_tensor(prefix + "comfy_quant").tolist()))
                    self.assertEqual(conf["format"], format_name)
                    self.assertTrue(conf["convrot"])
                    self.assertEqual(conf["convrot_groupsize"], 256)
                    self.assertEqual(result.get_tensor(prefix + "weight_scale").shape, (4, 1))
                    self.assertEqual(result.get_tensor(prefix + "weight").shape,
                                     (4, 128 if kind == "INT4_CONVROT" else 256))
                    torch.testing.assert_close(result.get_tensor("video_embedder.weight"),
                                               original["video_embedder.weight"])
                    self.assertEqual(result.metadata()["architecture"], "MOSS")
                output_bytes = dst.read_bytes()
                with self.assertRaisesRegex(ValueError, "exists"):
                    exporter.export(src, dst, kind)
                self.assertEqual(dst.read_bytes(), output_bytes)
            self.assertEqual(src.read_bytes(), source_bytes)

    def test_reject_quantized_no_eligible_and_nonfinite(self):
        with tempfile.TemporaryDirectory() as directory:
            src, dst = Path(directory) / "source.safetensors", Path(directory) / "out.safetensors"
            for tensors in [
                {"layers.0.proj.qkv.weight": torch.ones(2, 256).to(torch.int8)},
                {"layers.0.proj.qkv.weight": torch.ones(2, 256),
                 "layers.0.proj.qkv.weight_scale": torch.ones(2)},
                {"embedding.weight": torch.ones(2, 256)},
                {"layers.0.proj.qkv.weight": torch.full((2, 256), float("nan"))},
            ]:
                save_file(tensors, str(src))
                with self.assertRaises(ValueError):
                    exporter.export(src, dst, "INT8_CONVROT")
                self.assertFalse(dst.exists())


if __name__ == "__main__":
    unittest.main()
