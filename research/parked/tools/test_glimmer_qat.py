"""CPU-only fixtures for the standalone L4 block trainer and packed export."""
import json
import tempfile
import unittest
from pathlib import Path
import torch
import numpy as np
from safetensors.torch import save_file, load_file
from glimmer_qat import (Source, QATBlock, PROJECTIONS, windows, restore, final_scores,
                         run_blocks, grid, codes)


class QATTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        torch.set_num_threads(1)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        cfg = dict(head_dim=16,layer_rope_theta=[500000.,0],sliding_window=128,
                   rms_norm_eps=1e-5,post_norm_eps=1e-8,qk_scale_factor=3.87,
                   final_logit_softcapping=20.,output_multiplier=.196,num_hidden_layers=2)
        tensors = {"model.language_model.embed_tokens.weight":torch.randn(128,64).bfloat16(),
                   "model.language_model.norm.weight":torch.ones(64).bfloat16(),
                   "lm_head.weight":torch.randn(128,64).bfloat16()}
        for i in range(2):
            prefix = f"model.language_model.layers.{i}."
            for key in PROJECTIONS:
                rows = 32 if key in ("self_attn.k_proj","self_attn.v_proj") else 64
                tensors[prefix+key+".weight"] = (torch.randn(rows,64)*.1).bfloat16()
            for key in ("input","post_attention","pre_feedforward","post_feedforward"):
                tensors[prefix+key+"_layernorm.weight"] = torch.zeros(64).bfloat16()
        save_file(tensors,self.root/"fixture.safetensors")
        (self.root/"config.json").write_text(json.dumps(dict(text_config=cfg)))
        (self.root/"model.safetensors.index.json").write_text(json.dumps(
            dict(weight_map=dict.fromkeys(tensors,"fixture.safetensors"))))
        self.src = Source(lambda k:self.root/k,"cpu")
        self.ids = torch.randint(0,128,(6,16))
        self.cfg = dict(train=4,steps=4,layers=2,seed=719,lr=.001,grid_lr=.0002,eval_every=2)

    def test_mixed_data(self):
        import hashlib
        from glimmer_qat import mixed_windows
        from pack_glimmer_mixed import policy
        split, trial = policy()
        self.assertEqual(len(split["evaluation"]),12)
        self.assertTrue({"finqa-intc-2013-f80e5946-v2","format-code-task-000510"}
                        <= set(split["evaluation"]))
        self.assertEqual(len(set(sum(split.values(),[]))),len(trial["tasks"]))
        archive = Path(__file__).resolve().parents[3]/"training_data/glimmer_qat_mixed_v1.zip"
        if not archive.is_file():
            self.skipTest("Local mixed data not built")
        digest = hashlib.sha256(archive.read_bytes()).hexdigest()
        with self.assertRaises(ValueError):
            mixed_windows(archive,"wrong",4,2,128)
        for train,dev,width in ((4,2,128),(32,8,256),(512,64,256)):
            ids,mask,held,held_mask = mixed_windows(archive,digest,train,dev,width)
            self.assertEqual(ids.shape,(train,width))
            self.assertEqual(held.shape,(dev,width))
            self.assertTrue(mask[:,1:].any(1).all() and held_mask[:,1:].any(1).all())
        import io, zipfile
        with zipfile.ZipFile(archive) as z:
            for name in ("train","dev"):
                with np.load(io.BytesIO(z.read("data/"+name+".npz"))) as data:
                    used = set(data["task"][data["rollout"]>=0])
                    self.assertTrue(used <= set(split[name]))

    def test_windows(self):
        p = self.root/"samples.npz"
        np.savez(p,ids=np.arange(96),mask=np.arange(96)%32==14,offsets=[0,32,64,96])
        ids,mask = windows(p,3,12,1)
        self.assertTrue(mask[:,1:].any(-1).all())
        self.assertTrue((ids[:,0]//32 == ids[:,-1]//32).all())
        self.assertEqual(len(torch.unique(ids[:,0]//32)),3)

    def test_gradients_and_export(self):
        teacher = self.src.teacher(0)
        model = QATBlock(teacher)
        x = self.src.embed(self.ids[:1])
        y = model(x)
        (y.float()-teacher(x).float()).square().mean().backward()
        for p in model.parameters():
            self.assertTrue(torch.isfinite(p.grad).all() and p.grad.abs().sum()>0)
        packed = model.export()
        torch.testing.assert_close(restore(teacher,packed)(x),y,rtol=0,atol=0)
        w = torch.zeros(2,64)
        self.assertTrue(torch.isfinite(grid(w)[0]).all())
        self.assertEqual(codes(w,*grid(w)).sum(),0)

    def test_resume(self):
        run = self.root/"resume"
        run_blocks(self.src,self.ids,self.cfg,run,stop_after=1)
        stamp = (run/"layer_00.safetensors").stat().st_mtime_ns
        (run/"layer_01.partial").write_bytes(b"interrupted")
        history, states = run_blocks(self.src,self.ids,self.cfg,run)
        self.assertEqual(stamp,(run/"layer_00.safetensors").stat().st_mtime_ns)
        ref, expected = run_blocks(self.src,self.ids,self.cfg,self.root/"fresh")
        self.assertEqual(history,ref)
        self.assertTrue(all(row["best"]<=row["baseline"] for row in history))
        for a,b in zip(states,expected):
            torch.testing.assert_close(a,b,atol=0,rtol=0)
        dev = self.ids[4:]
        scores = final_scores(self.src,states,dev,torch.ones_like(dev,dtype=torch.bool))
        self.assertEqual(scores["positions"],30)
        self.assertEqual(scores["metrics"]["teacher"]["agreement"],1.)
        with self.assertRaises(ValueError):
            run_blocks(self.src,self.ids,dict(self.cfg,seed=2),run)


if __name__=="__main__":
    unittest.main()
