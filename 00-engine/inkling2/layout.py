"""Validate the Mini text layout in GGUF disk order before GPU allocation."""
import sys

def check(meta, tensors):
    if meta["general.architecture"] != "inkling2_loop" or meta["tokenizer.ggml.pre"] != "inkling2":
        raise ValueError("Expected inkling2_loop with Inkling 2 BPE")
    for key, expected in {"block_count":24, "embedding_length":2304, "expert_count":128,
                          "expert_used_count":8, "expert_feed_forward_length":1152,
                          "loop.start":6, "loop.end":18, "loop.count":3, "loop.gate_rank":64,
                          "attn_res.block_size":6}.items():
        got = meta["inkling2_loop." + key]
        if got != expected and got != [expected]*24:
            raise ValueError(f"{key}: {got} != {expected}")
    for i in range(24):
        prefix = f"blk.{i}."
        dims = {"attn_q":(2304,3072), "attn_k":(2304,1024), "attn_v":(2304,1024),
                "ffn_gate_inp":(2304,128), "ffn_gate_up_exps":(2304,2304,128),
                "ffn_down_exps":(1152,2304,128)}
        if 6 <= i < 18:
            dims["loop_msg_query"] = (2304,4)
            for c in ("q","k","v","ffn"):
                for op, shape in [("down",(4608,64)),("gain",(64,2304)),("forget",(64,2304))]:
                    dims[f"loop_{c}_ctrl_{op}"] = shape
        for name, shape in dims.items():
            key = prefix + name + ".weight"
            if tensors.get(key) != shape:
                raise ValueError(f"{key}: {tensors.get(key)} != {shape}")
        bias = prefix + "exp_probs_b.bias"
        if bias in tensors and tensors[bias] != (128,):
            raise ValueError(bias)

if __name__ == "__main__":
    from gguf import GGUFReader
    r = GGUFReader(sys.argv[1])
    meta = {k:v.contents() for k,v in r.fields.items()
            if k.startswith("inkling2_loop.") or k in ("general.architecture","tokenizer.ggml.pre")}
    check(meta, {t.name:tuple(t.shape) for t in r.tensors})
    print("Mini layout validated.", len(r.tensors), "tensors. Router and expert storage:")
    for t in r.tensors:
        if t.name.startswith("blk.0.ffn_"):
            print(t.name, t.tensor_type.name, t.shape.tolist(), t.data_offset)
