import unittest
from pathlib import Path

import numpy as np
from tq15_codec import TrellisCodec, fwht128_mx

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.muse_glimmer import Model, ModelArgs
from glimmer_server import GlimmerTokenizer, HadamardProjection, rotate128, pack, quantize_projections, server
from types import SimpleNamespace
from glimmer_student import Adapted, PostNorm, unpack
from glimmer_neo import budget, refit, select


class GlimmerTest(unittest.TestCase):
    def test_qat_recovery(self):
        import json
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from glimmer_student import recovery_layers, install_qat
        for bad in ("", "0-4", "-1", "2-1", "0,,2"):
            with self.assertRaises(ValueError):
                recovery_layers(bad, 4)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "config.json").write_text(json.dumps(dict(
                revision=root.name, layers=4, version=1, bits=2, group=64)))
            for i in range(4):
                (root / f"layer_{i:02d}.safetensors").touch()
            for bits in (3, 16):
                model = Model(ModelArgs(hidden_size=256, intermediate_size=256,
                    num_hidden_layers=4, num_attention_heads=4, head_dim=64,
                    num_key_value_heads=2, vocab_size=128, sliding_window=4))
                model.set_dtype(mx.bfloat16)
                with patch("glimmer_student.load_qat_layer") as load:
                    install_qat(model, root, root, recover="0,2-3", precision=bits)
                    self.assertEqual([c.args[-1] for c in load.call_args_list], [1])
                for i in (0, 2, 3):
                    for proj in (model.layers[i].self_attn.q_proj, model.layers[i].mlp.up_proj):
                        if bits == 3:
                            self.assertEqual((proj.bits, proj.group_size), (3, 64))
                        else:
                            self.assertEqual(proj.weight.dtype, mx.bfloat16)

    def test_bash_prefill(self):
        header = "<|start|>assistant"
        base = SimpleNamespace(apply_chat_template=lambda *a, **kw: header)
        bash = {"type": "function", "function": {"name": "bash"}}
        def render(enabled=True, role="user", tools=(bash,), generate=True):
            tok = GlimmerTokenizer(base, start_bash=enabled)
            return tok.apply_chat_template([{"role": role}], tools=tools,
                                           tokenize=False, add_generation_prompt=generate)
        self.assertEqual(render(), header + " to=bash<|message|>")
        self.assertEqual(render(False), header)
        self.assertEqual(render(role="tool"), header)
        self.assertEqual(render(tools=()), header)
        self.assertEqual(render(generate=False), header)

    def test_streamed_recipients(self):
        tok = GlimmerTokenizer(SimpleNamespace(
            _think_start=None, _structural_markers=(),
            _tool_call_start="<atem:function_calls>", _tool_call_end="</atem:function_calls>",
            apply_chat_template=lambda **kwargs: []))
        tok.apply_chat_template(tools=[{"type":"function","function":{"name":"bash"}}])
        sm = server.TextStateMachine.from_tokenizer(tok)
        sep = "<|eom|><|start|>assistant "
        raw = sep.join(["to=self<|message|>hidden", "to=commentary<|message|>Checking.",
                        "to=bash<|message|><atem:function_calls>one</atem:function_calls>",
                        "to=bash<|message|><atem:function_calls>two</atem:function_calls>"])
        for width in (1, 7, len(raw)):
            reader = sm.reader()
            result = server.TextStateMachine.Delta()
            for i in range(0, len(raw), width):
                result += reader.feed(raw[i:i+width])
            result += reader.finish("")
            self.assertEqual(result.content, "Checking.")
            self.assertEqual(result.reasoning, "hidden")
            self.assertEqual(result.tool_calls, ("one", "two"))
        self.assertEqual(sm.reader().finish(" to=user<|message|>Done").content, "Done")

    def test_grouped_head_selection(self):
        x = mx.array([[1., 1., 3., 3., 2., 2., 1., 1.]])
        keep = select(x, mx.ones((4, 8)), groups=2, keep=2, width=2)
        self.assertEqual(keep.tolist(), [2, 3, 4, 5])

    def test_ridge_recovers_correlated_channels(self):
        x = mx.array([[1., 2.], [2., 4.], [-1., -2.]])
        w = mx.array([[1., 1.]])
        fit = refit(x, w, mx.array([0]), .01)
        self.assertAlmostEqual(fit.item(), 3., delta=.01)

    def test_neo_budget(self):
        b = budget(ModelArgs(), 12, 3840, 4096)
        self.assertEqual(b["kv"], 130)
        self.assertAlmostEqual(b["remaining"], 199.11, places=2)
        self.assertLess(budget(ModelArgs(), 32, 19968, 4096)["remaining"], 0)

    def test_tq15_budget_and_packing(self):
        a = ModelArgs()
        b = budget(a, 12, 3840, 4096, "tq15")
        self.assertAlmostEqual(b["remaining"], 459.01, places=2)
        mixed = budget(a, 12, 3840, 4096, "mixed")
        self.assertEqual(mixed["ffn"], b["ffn"])
        self.assertEqual(mixed["attention"], budget(a, 12, 3840, 4096)["attention"])
        codec = TrellisCodec.load_lut(Path(__file__).resolve().parents[3] / "tools/luts/tq15_L9.npz")
        w = mx.random.normal((2, a.hidden_size))
        rotated = fwht128_mx(w).reshape(-1, 128)
        decoded, scales, bits = codec.encode_tq15_blocks_mx(rotated)
        self.assertEqual(scales.nbytes + bits.nbytes, 26 * rotated.shape[0])
        ref = codec.unpack_blocks_tq15(np.array(scales), np.array(bits))
        np.testing.assert_allclose(np.array(decoded), ref, atol=1e-6)

        actual = unpack(bits.reshape(2, -1, 6), scales.reshape(2, -1),
                        mx.array(codec.full_lut_f32))
        expected = fwht128_mx(decoded.reshape(w.shape)).astype(mx.bfloat16)
        self.assertTrue(mx.array_equal(actual, expected).item())

    def test_colab_adapter(self):
        layer = nn.Linear(4, 3, bias=False)
        layer.weight = mx.zeros((3, 4), dtype=mx.bfloat16)
        x = mx.ones((1, 4), dtype=mx.bfloat16)
        out = Adapted(layer, mx.ones((2, 4)), mx.ones((3, 2)))(x)
        self.assertEqual(out.tolist(), [[8., 8., 8.]])
        norm = nn.RMSNorm(3)
        norm.weight = mx.zeros((3,))
        scaled = PostNorm(norm, mx.array([.5, 0., -.5]))(out)
        self.assertEqual(scaled.tolist(), [[1.5, 1., .5]])

    def test_tq125(self):
        a = ModelArgs()
        b = budget(a, 16, 5760, 4096, "tq125")
        self.assertAlmostEqual(b["remaining"], 216.73, places=2)
        codec = TrellisCodec.load_lut(Path(__file__).resolve().parents[3] / "tools/luts/tq125_L10.npz")
        self.assertEqual((codec.L, codec.K_bits, codec.V_weights), (10, 5, 4))
        self.assertEqual(codec.base_lut.nbytes, 4096)
        w = mx.random.normal((2, a.hidden_size))
        q = codec.fake_quant_matrix_mx(w)
        self.assertEqual(q.shape, w.shape)
        self.assertLess(mx.mean((w-q)**2).item(), .4)

    def test_distill_ignores_unselected_positions(self):
        from glimmer_distill import match
        s = mx.ones((1, 2, 2))
        t = mx.array([[[1.2, .9], [100., -20.]]])
        mask = mx.array([[[1.], [0.]]])
        actual = match(s, t, mask, strength=1.)
        np.testing.assert_allclose(np.array(actual), [1.1, .95], atol=1e-5)

    def test_replay_curriculum(self):
        from glimmer_traces import reference, DEV, exercises
        train, audit = set(), set()
        for i in range(10):
            tasks = exercises(i)
            train.update(tasks["train"])
            audit.update(tasks["audit"])
            for spec in tasks["train"].values():
                messages = reference(*spec)
                self.assertEqual(messages[-1]["role"], "assistant")
                for call, result in zip(messages[1:-1:2], messages[2:-1:2]):
                    self.assertEqual(call["tool_calls"][0]["id"], result["tool_call_id"])
        self.assertTrue(DEV <= train)
        self.assertFalse(train & audit)

    def test_bf16_pruning_control(self):
        import json
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from glimmer_student import install_pruned
        args = ModelArgs(hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                         num_attention_heads=4, head_dim=16, num_key_value_heads=2,
                         vocab_size=128, sliding_window=4)
        att = mx.concatenate([mx.arange(16), mx.arange(32, 48)])
        ff = mx.arange(0, 128, 2)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = dict(heads=2, ff=64, data="fixture", ridge=.05)
            (root / "report.json").write_text(json.dumps(dict(
                snapshot="fixture", config=cfg, tasks=[])))
            mx.save_safetensors(str(root / "indices.safetensors"),
                {f"{i}.{k}": idx for i in range(4) for k, idx in [("att", att), ("ff", ff)]})
            for ridge in (False, True):
                model = Model(args)
                model.set_dtype(mx.bfloat16)
                ids = mx.array([[1, 2, 3]])
                first = model.layers[0]
                q = first.self_attn.q_proj.weight[att]
                down = first.mlp.down_proj.weight[:, ff]
                with patch("glimmer_neo.calibration_examples", return_value=(ids, None, [])):
                    install_pruned(model, None, root, ridge, Path("fixture"))
                self.assertTrue(mx.array_equal(q, first.self_attn.q_proj.weight).item())
                self.assertEqual(mx.array_equal(down, first.mlp.down_proj.weight).item(), not ridge)
                self.assertEqual(first.mlp.down_proj.weight.dtype, mx.bfloat16)
                self.assertTrue(mx.isfinite(model(ids, cache=model.make_cache())).all().item())

    def test_hadamard_projection(self):
        x = mx.random.normal((2, 3, 256))
        linear = nn.Linear(256, 64, bias=False)
        from tq15_codec import fwht128_np
        np.testing.assert_allclose(np.array(rotate128(x)), fwht128_np(np.array(x)), atol=1e-5)
        self.assertTrue(mx.allclose(rotate128(rotate128(x)), x, atol=1e-5).item())
        with mx.stream(mx.cpu):
            ref = linear(x)
            linear.weight = rotate128(linear.weight)
            self.assertTrue(mx.allclose(HadamardProjection(linear)(x), ref, atol=1e-5).item())
        model = Model(ModelArgs(hidden_size=256, intermediate_size=512,
            num_hidden_layers=4, num_attention_heads=4, head_dim=64,
            num_key_value_heads=2, vocab_size=128, sliding_window=4))
        model.set_dtype(mx.bfloat16)
        weight = model.layers[0].self_attn.q_proj.weight
        quantize_projections(model, 2, hadamard=True)
        proj = model.layers[0].self_attn.q_proj
        expected = mx.quantize(rotate128(weight), group_size=64, bits=2)
        self.assertTrue(mx.array_equal(proj.projection.weight, expected[0]).item())
        self.assertEqual(sum(isinstance(m, HadamardProjection) for _, m in model.named_modules()), 32)
        cache = model.make_cache()
        for ids in ([1, 2, 3], [4]):
            self.assertTrue(mx.isfinite(model(mx.array([ids]), cache=cache)).all().item())

    def test_full_width_precision_sweep(self):
        for bits, ff, group in ((4,4,64), (3,3,64), (2,2,64), (2,2,32), (3,2,64), (2,3,64)):
            with self.subTest(bits=bits, ff=ff, group=group):
                model = Model(ModelArgs(hidden_size=256, intermediate_size=256,
                    num_hidden_layers=4, num_attention_heads=4, head_dim=64,
                    num_key_value_heads=2, vocab_size=128, sliding_window=4))
                model.set_dtype(mx.bfloat16)
                embedding, head = model.model.embed_tokens.weight, model.lm_head.weight
                quantize_projections(model, bits, group, ff)
                for layer in model.layers:
                    self.assertEqual(layer.self_attn.q_proj.bits, bits)
                    self.assertEqual(layer.mlp.down_proj.bits, ff)
                    self.assertEqual(layer.mlp.up_proj.group_size, group)
                self.assertIs(model.model.embed_tokens.weight, embedding)
                self.assertIs(model.lm_head.weight, head)
                cache = model.make_cache()
                for tokens in ([1, 2, 3], [4]):
                    logits = model(mx.array([tokens]), cache=cache)
                    self.assertTrue(mx.isfinite(logits).all().item())

    def test_pack(self):
        for bits in (None, 4):
            with self.subTest(bits=bits):
                mx.random.seed(42)
                model = Model(ModelArgs(hidden_size=64, intermediate_size=128,
                    num_hidden_layers=4, num_attention_heads=4, head_dim=16,
                    num_key_value_heads=2, vocab_size=128, sliding_window=4))
                if bits:
                    nn.quantize(model, bits=bits, group_size=32)
                def run():
                    cache = model.make_cache()
                    return [model(mx.array([ids]), cache=cache)
                            for ids in ([1, 2, 3, 4], [5], [6])]
                ref = run()
                mx.eval(ref)
                pack(model)
                self.assertEqual(model.layers[0].mlp.gu.weight.shape[0], 256)
                for a, b in zip(ref, run()):
                    self.assertTrue(mx.allclose(a, b, atol=1e-5).item())


if __name__ == "__main__":
    unittest.main()
