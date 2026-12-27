"""Run the Colab training loop on a small CPU fixture without a model download."""
import tempfile
import unittest
from pathlib import Path
import torch
from torch import nn
from glimmer_colab import Block, Weights, make_cache, train, grouped_loss, read_split
from safetensors.torch import load_file, save_file


class Tiny(Weights):
    def __init__(self):
        self.device = "cpu"
        self.cfg = dict(head_dim=8,layer_rope_theta=[500000.,0],sliding_window=128,
                        rms_norm_eps=1e-5,post_norm_eps=1e-8,qk_scale_factor=3.87,
                        final_logit_softcapping=20.,output_multiplier=.196,num_hidden_layers=2)
        self.embedding = torch.randn(64,32).bfloat16()
        self.head = torch.randn(64,32).bfloat16()
        self.final = torch.ones(32).bfloat16()
        self.layers = [self.make(i) for i in range(2)]

    def make(self,i,rank=0):
        shapes = {"self_attn."+k+"_proj":(16 if k in ("k","v") else 32,32)
                  for k in ("q","k","v","o","gate")}
        shapes.update({"mlp.gate_proj":(48,32),"mlp.up_proj":(48,32),"mlp.down_proj":(32,48)})
        w = {k+".weight":(torch.randn(*v)*.1).bfloat16() for k,v in shapes.items()}
        for n in ("input","post_attention","pre_feedforward","post_feedforward"):
            w[n+"_layernorm.weight"] = torch.zeros(32).bfloat16()
        return Block(w,self.cfg,i,rank)

    def teacher(self,i):
        return self.layers[i]


class ColabTest(unittest.TestCase):
    def test_grouped_kl(self):
        z = torch.randn(4,50)
        p,i = z.log_softmax(-1).topk(8,dim=-1)
        self.assertAlmostEqual(grouped_loss(z,i[:,0],i,p,0.)[0].item(),0.,places=5)

    def test_l4_profile(self):
        from glimmer_colab import label_shard, evaluate_row
        torch.manual_seed(9)
        rows = [(torch.randint(0,64,(n,)),torch.arange(n)>3) for n in (9,75)]
        w = Tiny()
        with tempfile.TemporaryDirectory() as tmp:
            w.root = Path(tmp)
            tensors = {"model.language_model.embed_tokens.weight": w.embedding,
                       "model.language_model.norm.weight": w.final, "lm_head.weight": w.head}
            w.index = dict.fromkeys(tensors, "tiny.safetensors")
            save_file(tensors,w.root/"tiny.safetensors")
            w.shared()
            ref = label_shard(w,rows,8,2)
            w.shared(low_vram=True)
            self.assertEqual(w.embedding.device.type,"cpu")
            self.assertEqual(w.logit_chunk,32)
            actual = label_shard(w,rows,8,1)
            for (i,p),(j,q) in zip(ref,actual):
                torch.testing.assert_close(i,j)
                torch.testing.assert_close(p,q)
            stats,count = evaluate_row(w,w.layers,(*rows[1],*actual[1]),.15,False)
            self.assertEqual(count,71)
            self.assertAlmostEqual(stats[1].item()/count,0.,places=4)

    def test_resume(self):
        torch.set_num_threads(1)
        torch.manual_seed(33)
        w = Tiny()
        rows = [(torch.randint(0,64,(n,)),torch.arange(n)>3) for n in (7,11,12,16,72)]
        cfg = dict(seed=1,lr=.001,ce_weight=.15,train_size=len(rows),epochs=1,eval_every=1,
                   save_every=1,accum=2)
        def model():
            torch.manual_seed(10)
            return nn.ModuleList([w.make(i,2) for i in range(2)])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = make_cache(w,rows,root/"train",k=8,shard=3,teacher_batch=2)
            dev = make_cache(w,rows[:1],root/"dev",k=8)
            expected = model()
            train(w,expected,paths,dev,root/"one",cfg)
            train(w,model(),paths,dev,root/"two",cfg,stop_after=1)
            actual = model()
            train(w,actual,paths,dev,root/"two",cfg)
            for a,b in zip(expected.parameters(),actual.parameters()):
                torch.testing.assert_close(a,b,atol=0,rtol=0)
            self.assertGreater(actual[0].adapters["mlp_down_proj_B"].abs().max().item(),0)
            assert len(load_file(root/"two"/"best.safetensors")) == 12


if __name__=="__main__":
    unittest.main()
