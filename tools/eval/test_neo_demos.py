import unittest

from neo_demos import INK, generate
from train_mlx_lora import SPECIAL_NAMES, encode_ink_trajectory


class DemoTests(unittest.TestCase):
    def test_mask_preserves_context(self):
        class Tokenizer:
            def encode(self, text, **kwargs):
                return list(text.encode())

        ids = {key: 256 + i for i, key in enumerate(SPECIAL_NAMES)}
        prefix = [{"role": "assistant", "train": False, "reasoning_content": "read",
                   "tool_calls": [{"function": {"name": "read_file", "arguments": '{"path":"a"}'}}]},
                  {"role": "tool", "name": "read_file", "content": "data"}]
        tokens, mask = encode_ink_trajectory(Tokenizer(), ids, prefix)
        self.assertFalse(any(mask))
        full, weights = encode_ink_trajectory(Tokenizer(), ids, prefix + [{"role": "assistant", "content": "done"}])
        self.assertEqual(full[:len(tokens)], tokens)
        self.assertEqual(weights[:len(tokens)], mask)
        self.assertTrue(any(weights[len(tokens):]))

    @unittest.skipUnless(INK.exists(), "requires release ink")
    def test_demonstrations(self):
        rows = list(generate())
        self.assertTrue(rows)
        for row in rows:
            messages = row["messages"]
            recovery = row["metadata"]["recovery"]
            self.assertIn(row["metadata"]["split"], {"train1", "train2", "train3"})
            self.assertEqual(sum("Repeated action" in m.get("content", "") for m in messages), int(recovery))
            self.assertEqual(messages[-1]["role"], "assistant")
            self.assertTrue(messages[-1].get("train", True))
            for i, m in enumerate(messages):
                if "Repeated action" in m.get("content", ""):
                    self.assertFalse(messages[i-1]["train"])
                    self.assertTrue(messages[i+1].get("train", True))
                    self.assertIn(messages[i+1]["tool_calls"][0]["function"]["name"], {"edit_file", "write_file"})

    def test_offline_repeat_counts(self):
        from compare_progress import repeats
        def read(value):
            return dict(name="read_file", code='{"path":"a"}', value=value)
        calls = [read("one"), read("two"), read("two"), read("three"), read("two"), read("three")]
        self.assertEqual(repeats({"turns": [{"tool_results": calls}]}), (2, 2))

    def test_probe_controls(self):
        from probe_read_loops import cases
        def call(name):
            return {"role": "assistant", "tool_calls": [{"id": name, "function": {
                "name": name, "arguments": '{"path":"a"}'}}]}
        trace = {"turns": [], "full_messages": [call(name) for name in
                 ("read_file", "read_file", "edit_file", "read_file")]}
        self.assertEqual([c[0] for c in cases(trace)], ["first", "repeat", "verify"])
