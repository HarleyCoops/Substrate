"""Offline BF16 shim smoke check using the pinned converter's host dependencies.

Use a staged tokenizer. The fixture contains just the tensors needed to test
expert stacking, hash routing and metadata. It cannot generate text.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--llama-cpp", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.llama_cpp.resolve() / "gguf-py"))
    import gguf

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for name in ("generation_config.json", "tokenizer_config.json", "tokenizer.json"):
            shutil.copyfile(args.tokenizer / name, root / name)
        cfg = json.loads((args.tokenizer / "config.json").read_text())
        cfg.pop("quantization_config", None)
        cfg.update(num_hidden_layers=1, num_hash_layers=1, n_routed_experts=2,
                   num_experts_per_tok=1, num_nextn_predict_layers=0,
                   layer_types=["sliding_attention"], compress_ratios=[0],
                   hidden_size=128, moe_intermediate_size=64)
        (root / "config.json").write_text(json.dumps(cfg))
        tensors = {
            "layers.0.ffn.gate.tid2eid": torch.zeros((cfg["vocab_size"], 1), dtype=torch.int32),
            "norm.weight": torch.ones(128, dtype=torch.float32),
        }
        for eid in range(2):
            for proj in ("w1", "w2", "w3"):
                shape = (128, 64) if proj == "w2" else (64, 128)
                name = f"layers.0.ffn.experts.{eid}.{proj}.weight"
                tensors[name] = torch.full(shape, float(eid + 1), dtype=torch.bfloat16)
        save_file(tensors, str(root / "model.safetensors"))

        out = root / "test.gguf"
        subprocess.run([
            sys.executable, str(ROOT / "store/convert_intellect4.py"), "--hf-dir", str(root),
            "--llama-cpp", str(args.llama_cpp), "--bf16-out", str(out),
        ], check=True, env={**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"})
        result = gguf.GGUFReader(out)
        by_name = {t.name: t for t in result.tensors}
        assert by_name["blk.0.ffn_gate_tid2eid.weight"].tensor_type.name == "I32"
        assert by_name["output_norm.weight"].tensor_type.name == "F32"
        assert result.fields["deepseek4.rope.scaling.factor"].contents() == 16.0
        assert result.fields["deepseek4.rope.freq_base"].contents() == 10000.0
        for proj in ("gate", "up", "down"):
            tensor = by_name[f"blk.0.ffn_{proj}_exps.weight"]
            assert tensor.tensor_type.name == "BF16"
            assert list(tensor.shape) == ([64, 128, 2] if proj == "down" else [128, 64, 2])
            raw = tensor.data.view(np.uint16).reshape(2, -1)
            # BF16 encodings of 1.0 and 2.0. Distinct weights also catch expert reordering.
            np.testing.assert_array_equal(raw[0], 0x3F80)
            np.testing.assert_array_equal(raw[1], 0x4000)
    print("PASS pinned converter BF16 expert stacking, hash routing and RoPE metadata")


if __name__ == "__main__":
    main()
