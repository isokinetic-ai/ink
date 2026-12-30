"""Load deployed Full-X100/X125 k4 GGUF + INKX0006 weights for frozen-base LoRA.

MLX supplies autograd. Only the tokenizer and architecture config come from the
HF directory. Expand the deployed weights once, never requantize the experts.
"""
from __future__ import annotations

import json
from pathlib import Path
import struct


def header(path):
    with path.open("rb") as stream:
        data = stream.read(4528)
    if len(data) != 4528 or data[:8] != b"INKX0006":
        raise ValueError("Expected INKX0006 Neo sidecar")
    dense, = struct.unpack_from("<I", data, 4440)
    counts = struct.unpack_from("<24H", data, 4448)
    top, fmt, gu, down = struct.unpack_from("<4I", data, 4496)
    if (dense, top, fmt) != (5, 4, 3) or gu != down or gu not in (100, 125) or set(counts) != {128}:
        raise ValueError("Expected full 128-expert S2 X100/X125 k4 weights")
    size, offset = struct.unpack_from("<QQ", data, 8)
    return dict(code=gu, gguf_size=size, down=offset, tag=data[4520:].hex(),
                layers=struct.unpack_from("<24Q", data, 216),
                strides=struct.unpack_from("<24Q", data, 408),
                dense=struct.unpack_from("<216Q", data, 984),
                sizes=struct.unpack_from("<216Q", data, 2712))


def expert_kernel(mx, code, down):
    # The circular code expands to two independent signs per weight (see
    # xor_trellis/check.py). Keep both planes packed for gather_qmm's VJP.
    blocks = 9 if down else 18
    masks = [807, 530] if code == 100 else [58, 936, 516, 710, 778, 958, 493, 664]
    source = """
    constexpr uint B=BLOCKS, V=VALUES, N=128/V, K=V==1?1:5, NW=N/32;
    constexpr uint D=((B+3)/4)*16, U=D+B*K*NW*16, E=576*U+B*128;
    constexpr uint masks[]={MASKS};
    uint tid=thread_position_in_grid.x, block=tid/8;
    uint row=block/B%2304, sb=block%B, e=block/(B*2304);
    uint r=DOWN ? row%4 : (row%2)*2+(row%4)/2;
    device const uchar *base=raw+e*E, *u=base+row/4*U;
    device const uint *w=(device const uint *)(u+D)+sb*K*NW*4+r;
    if(tid%8==0) scale[block]=bfloat(exp2(float(u[sb*4+r])/16.f-12.f));
    uint a=0,b=0;
    for(uint j=0;j<16;j++){
        uint col=(tid%8)*16+j, v=col%V, t=col/V, state=0;
        for(uint i=0;i<10;i++){
            uint s=(t+N-i/K)%N;
            state|=((w[((i%K)*NW+s%NW)*4]>>(s/NW))&1)<<i;
        }
        a|=(popcount(state&masks[2*v])&1u)<<(2*j);
        b|=(popcount(state&masks[2*v+1])&1u)<<(2*j);
        if(row==0) inv[(e*B+sb)*128+col]=bfloat(exp2(float(base[576*U+sb*128+col])/63.75f-2.f));
    }
    high[tid]=a;
    low[tid]=b;
    """
    source = (source.replace("BLOCKS", str(blocks)).replace("VALUES", "1" if code == 100 else "4")
              .replace("MASKS", ",".join(map(str, masks))).replace("DOWN", str(int(down))))
    return mx.fast.metal_kernel(name=f"neo_unpack_{code}_{blocks}", input_names=["raw"],
                                output_names=["high", "low", "scale", "inv"], source=source)


def experts(mx, buf, info, layer, down, count=128):
    import numpy as np
    cols = 1152 if down else 2304
    blocks = cols // 128
    size = 576 * (((blocks + 3)//4)*16 + blocks * (64 if info["code"] == 100 else 80)) + cols
    start = info["layers"][layer] + (info["down"] if down else 0)
    packed = np.ndarray((count, size), dtype="u1", buffer=buf, offset=start,
                        strides=(info["strides"][layer], 1))
    kernel = expert_kernel(mx, info["code"], down)
    shape = (count, 2304, cols//16)
    return kernel(inputs=[mx.array(packed.copy())], grid=(count*2304*cols//16, 1, 1),
                  threadgroup=(256, 1, 1), output_shapes=[shape, shape, (count, 2304, blocks), (count, cols)],
                  output_dtypes=[mx.uint32, mx.uint32, mx.bfloat16, mx.bfloat16])


def project(mx, x, idx, sorted_indices, high, low, scale, inv):
    # Move inverse column scaling and orthonormal FWHT onto activations so
    # neither the reference nor the backward pass needs a full expert matrix.
    scaled = x * inv[idx][..., None, :]
    rotated = mx.hadamard_transform(scaled.reshape(-1, 128)).reshape(scaled.shape)
    def plane(w):
        return mx.gather_qmm(rotated, w, scale * 2, -scale, rhs_indices=idx,
                             group_size=128, bits=2, sorted_indices=sorted_indices)
    return plane(high) * .86 + plane(low) * .48


def dense(mx, buf, info, layer, attn):
    import numpy as np
    from tq15_codec import fwht128_mx
    unit = np.dtype([("d", "<f2", 4), ("b", "<u2", (16, 4))])
    names = (["in_proj"] * 6 + ["o_proj"] if attn.sliding else
             "q_proj k_proj v_proj q_proj q_proj q_proj o_proj k_proj v_proj".split())
    parts = {}
    for j, name in enumerate(names):
        n = layer * 9 + j
        pos = info["dense"][n]
        rows = (3072, 1024, 1024, 384, 3072, 24, 2304, 32, 32)[j]
        cols = 3072 if j == 6 else 2304
        if info["sizes"][n] != cols * 4 + rows // 4 * (cols // 128) * unit.itemsize:
            raise ValueError(f"Unexpected S2 dimensions at {layer}/{j}")
        inv = np.frombuffer(buf, "<f4", cols, pos)
        u = np.frombuffer(buf, unit, rows//4*(cols//128), pos+cols*4).reshape(rows//4, -1)
        w = u["b"].transpose(0, 3, 1, 2).reshape(rows, -1, 16)
        q = ((w[..., None] >> (2*np.arange(8, dtype=np.uint16))) & 3).reshape(rows, -1, 128)
        scale = mx.array(u["d"].transpose(0, 2, 1).reshape(rows, -1, 1))
        rotated = (mx.array(q).astype(mx.float32)*2-3)*scale
        weight = fwht128_mx(rotated.reshape(rows, cols)) * mx.array(inv)
        parts.setdefault(name, []).append(weight.astype(mx.bfloat16))
    for name, weights in parts.items():
        getattr(attn, name).weight = mx.concatenate(weights)


def load(gguf, config_dir):
    import mlx.core as mx
    import mlx.nn as nn
    import numpy as np
    from omlx.patches.inkling2.model import Model, ModelArgs
    from tokenizers import Tokenizer
    from train_dflash2 import load_gguf_tensor, parse_gguf_header

    class FrozenExperts(nn.Module):
        def __init__(self, weight):
            super().__init__()
            self.high, self.low, self.scale, self.inv = weight

        def post_scale(self, idx):
            return None

        def __call__(self, x, idx, sorted_indices):
            return project(mx, x, idx, sorted_indices, self.high, self.low, self.scale, self.inv)

    sidecar = Path(str(gguf) + ".inkx")
    info = header(sidecar)
    if info["gguf_size"] != gguf.stat().st_size:
        raise ValueError("GGUF size does not match Neo sidecar")
    buf = np.memmap(sidecar, "u1", "r")
    cfg = json.loads((config_dir / "config.json").read_text())["text_config"]
    if (cfg["hidden_size"], cfg["num_hidden_layers"], cfg["vocab_size"]) != (2304, 24, 201024):
        raise ValueError("Expected Inkling-2-Mini architecture")
    tokenizer = Tokenizer.from_file(str(config_dir / "tokenizer.json"))
    class Tokens:
        convert_tokens_to_ids = staticmethod(tokenizer.token_to_id)

        @staticmethod
        def encode(text, add_special_tokens=False):
            return tokenizer.encode(text, add_special_tokens=add_special_tokens).ids

    model = Model(ModelArgs(text_config=cfg))
    offset, tensors = parse_gguf_header(gguf)
    mx.set_cache_limit(2 << 30)
    with gguf.open("rb") as stream:
        def read(name):
            return mx.array(load_gguf_tensor(stream, offset, tensors[name]))

        text = model.model
        text.embed.weight = read("token_embd.weight").astype(mx.bfloat16)
        text.embed_norm.weight = read("token_embd_norm.weight")
        text.final_input.query = read("output_res_query.weight")[None]
        text.norm.weight = read("output_norm.weight")
        model.lm_head.weight = read("output.weight").astype(mx.bfloat16)
        mx.eval(text.embed.weight, model.lm_head.weight)

        for i, layer in enumerate(model.layers):
            def get(name):
                return read(f"blk.{i}.{name}.weight")

            a = layer.attn
            dense(mx, buf, info, i, a)
            a.q_scale = get("attn_q_clip")
            a.r_scale = get("attn_rel_clip")
            a.rel_proj = get("attn_rel_bias").T
            if a.sliding:
                layer.attn_norm.weight = get("attn_norm")
                a.k_conv, a.v_conv = get("attn_k_conv"), get("attn_v_conv")
            else:
                for key in "qkv":
                    getattr(layer, key + "_input_norm").weight = get(f"attn_{key}_inp_norm")
                # Dynamic convolution stores taps newest first.
                a.k_static = get("attn_k_conv").T[::-1]
                a.v_static = get("attn_v_conv").T[::-1]
            if i:
                layer.attn_input.query = get("attn_res_query").reshape(-1, 2304)
            layer.mlp_input.query = get("ffn_res_query")[None]
            layer.mlp_norm.weight = get("ffn_norm")
            layer.attn_conv = get("attn_post_conv")
            layer.mlp_conv = get("ffn_post_conv")
            if hasattr(layer, "loop_message"):
                layer.loop_message.query = get("loop_msg_query")
                downs, gains = [], []
                for key in ("q", "k", "v", "ffn"):
                    prefix = f"loop_{key}_ctrl_"
                    downs.append(get(prefix + "down").T.reshape(2, 2304, 64))
                    gains.append(mx.concatenate([get(prefix + n).T for n in ("gain", "forget")], axis=1))
                layer.loop_down = mx.stack(downs)
                layer.loop_gain_forget = mx.stack(gains)
            layer.mlp.router_weight = get("ffn_gate_inp")
            layer.mlp.router_bias = read(f"blk.{i}.exp_probs_b.bias")
            layer.mlp.top_k = 4
            layer.mlp.experts.w13 = FrozenExperts(experts(mx, buf, info, i, False))
            layer.mlp.experts.w2 = FrozenExperts(experts(mx, buf, info, i, True))
            layer._pre_compiled, layer._post_compiled = layer._pre, layer._post
            mx.eval(layer.parameters())
            if i % 6 == 5:
                print(f"[neo] X{info['code']} loaded {i+1}/24 layers", flush=True)
    mx.clear_cache()
    return model, Tokens(), dict(gguf=str(gguf.resolve()), model=f"X{info['code']}", tag=info["tag"])
