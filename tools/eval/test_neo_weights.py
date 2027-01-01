"""Portable sidecar checks plus opt-in Metal integration checks with installed models."""
import gc
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

from neo_weights import header, load


class NeoWeightsTests(unittest.TestCase):
    def test_header(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.inkx"
            data = bytearray(4528)
            struct.pack_into("<8sQQ", data, 0, b"INKX0006", 1000, 128)
            struct.pack_into("<I", data, 4440, 5)
            struct.pack_into("<24H", data, 4448, *([128] * 24))
            for gu, down, k in [(100, 100, 4), (125, 125, 4), (100, 125, 4), (100, 100, 8)]:
                struct.pack_into("<4I", data, 4496, k, 3, gu, down)
                path.write_bytes(data)
                if gu == down and k == 4:
                    self.assertEqual(header(path)["code"], gu)
                else:
                    with self.assertRaises(ValueError):
                        header(path)
            path.write_bytes(data[:1024])
            with self.assertRaises(ValueError):
                header(path)

    @unittest.skipUnless(os.getenv("INK_TEST_NEO_WEIGHTS"), "requires Metal and both local Neo models")
    def test_engine_agreement(self):
        import numpy as np
        import omlx.patches.inkling2 as i2
        i2.apply_inkling2_patch()
        import mlx.core as mx
        from train_mlx_lora import default_mlx_model_dir, REPO_ROOT

        folder = Path(os.getenv("INK_MODELS_DIR") or REPO_ROOT / "models")
        for code in (100, 125):
            gguf = folder / f"Inkling-2-Mini-Full-X{code}-k4.gguf"
            model, tok, info = load(gguf, default_mlx_model_dir())
            self.assertEqual(info["model"], f"X{code}")
            ids = tok.encode("def factorial(n):\n    if n <= 1:\n        return 1\n"
                             "    return n * factorial(n - 1)\n\nprint(factorial(5))\n")
            scores = np.array(model(mx.array([ids]))[0].astype(mx.float32))[:, :200000]
            del model
            gc.collect()
            mx.clear_cache()
            with tempfile.TemporaryDirectory() as tmp:
                dump = Path(tmp) / "logits"
                env = dict(os.environ)
                env.pop("INK_SIDECAR", None)
                subprocess.run([REPO_ROOT / ".build/release/ink-tool", "eval", gguf, "--dense", "s2",
                                "--ctx", "2048", "--tokens", ",".join(map(str, ids)), "--dump", dump,
                                "--prefill"], check=True, env=env, stdout=subprocess.DEVNULL)
                expected = np.fromfile(dump, "f").reshape(len(ids), -1)[:, :200000]
            self.assertGreater(np.corrcoef(scores.ravel(), expected.ravel())[0, 1], .95)
            self.assertGreater(np.mean(scores.argmax(1) == expected.argmax(1)), .8)
