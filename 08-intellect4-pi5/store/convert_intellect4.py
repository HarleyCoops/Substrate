"""Gate 2 reference converter driver for PrimeIntellect/INTELLECT-4(-BF16) -> oracle GGUF.

Runs on a large conversion workstation (not the Raspberry Pi). Wraps pinned upstream
llama.cpp (165d8a2fefaffe02335ca2c98a225c6b1158b04a) convert_hf_to_gguf.py so that:
1. PrimeIntellect/INTELLECT-4-BF16 (pure BF16 routed experts without .scale) and
   PrimeIntellect/INTELLECT-4 (ModelOpt F8_E4M3 .weight + UE8M0 .weight_scale 1x32 blocks)
   both stream one (layer, projection) at a time into a BF16/Q8_0 intermediate GGUF.
2. transformers 5.x nested rope_parameters["compress"] YaRN fields and rope_parameters["main"]
   base theta populate the expected GGUF metadata keys cleanly.
3. Optional --oracle-out with --imatrix runs llama-quantize with the I4-IQ1S-Q8 mixed-precision recipe
   (IQ1_S on gate/up experts, IQ2_XXS on down experts, F32 on compressor positions and
   hyper-connections, Q8_0 on shared projections)
   to produce the exact reference oracle GGUF consumed by store/pack.py.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

I4_QUANT_TENSOR_TYPES: tuple[str, ...] = (
    # The pinned quantizer selects the first matching rule. attention.S loads
    # compressor APE rows directly with 4-byte strides, without dtype dispatch.
    r"^blk\.\d+\.(attn|indexer)_compressor_ape\.weight$=f32",
    r"^blk\.\d+\.hc_(attn|ffn)_fn\.weight$=f32",
    r"^output_hc_fn\.weight$=f32",
    r"blk\.\d+\.ffn_gate_exps\.weight=iq1_s",
    r"blk\.\d+\.ffn_up_exps\.weight=iq1_s",
    r"blk\.\d+\.ffn_down_exps\.weight=iq2_xxs",
    r"token_embd\.weight=q8_0",
    r"output\.weight=q8_0",
    r"blk\.\d+\.attn_.*\.weight=q8_0",
    r"blk\.\d+\.indexer.*\.weight=q8_0",
    r"blk\.\d+\.ffn_.*shexp\.weight=q8_0",
    r"blk\.\d+\.ffn_gate_inp\.weight=q8_0",
)


def load_pinned_convert_module(llama_cpp_dir: Path) -> Any:
    gguf_py = llama_cpp_dir / "gguf-py"
    if gguf_py.is_dir() and str(gguf_py) not in sys.path:
        sys.path.insert(0, str(gguf_py))
    if str(llama_cpp_dir) not in sys.path:
        sys.path.insert(0, str(llama_cpp_dir))

    script_path = llama_cpp_dir / "convert_hf_to_gguf.py"
    if not script_path.is_file():
        raise FileNotFoundError(f"convert_hf_to_gguf.py not found in {llama_cpp_dir}")

    spec = importlib.util.spec_from_file_location("pinned_convert_hf_to_gguf", script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load module spec from {script_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def install_intellect4_shim(llama_cpp_dir: Path) -> Any:
    """Install a DeepseekV4Model subclass shim handling INTELLECT-4-BF16 and INTELLECT-4 MXFP8."""
    conv_mod = load_pinned_convert_module(llama_cpp_dir)
    from conversion import deepseek as ds_mod  # type: ignore[import-not-found]
    import gguf  # type: ignore[import-not-found]
    import numpy as np
    import torch

    BaseDSV4 = ds_mod.DeepseekV4Model
    LazyTorchTensor = ds_mod.LazyTorchTensor

    class Intellect4Model(BaseDSV4):  # type: ignore[misc,valid-type]
        # The pinned converter validates this property on each subclass itself.
        model_arch = BaseDSV4.model_arch

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            saved_ftype = kwargs.get("ftype")
            super().__init__(*args, **kwargs)
            if saved_ftype is not None:
                self.ftype = saved_ftype

            # Map transformers 5.x nested rope_parameters["compress"] / ["main"] into GGUF rope fields.
            rope_params = self.hparams.get("rope_parameters")
            if isinstance(rope_params, dict):
                main_rp = rope_params.get("main", {})
                comp_rp = rope_params.get("compress", {})
                if isinstance(main_rp, dict) and "rope_theta" in main_rp:
                    self.hparams.setdefault("rope_theta", main_rp["rope_theta"])
                if isinstance(comp_rp, dict) and comp_rp.get("rope_type"):
                    merged = dict(comp_rp)
                    if isinstance(main_rp, dict) and "rope_theta" in main_rp:
                        merged["rope_theta"] = main_rp["rope_theta"]
                    self.rope_parameters.update(merged)

        def dequant_model(self) -> None:
            # First run upstream 128x128 .scale FP8 handler if any exist.
            super().dequant_model()

            # Also handle ModelOpt 1x32 UE8M0 .weight_scale tensors in PrimeIntellect/INTELLECT-4.
            fp8_dtypes = self._float8_dtypes()
            to_delete: list[str] = []

            def dequant_mxfp8_1x32(weight: Any, scale: Any) -> Any:
                out_f, in_f = weight.shape
                scale_f = self._e8m0_to_float(scale)
                if scale_f.ndim == 2 and scale_f.shape[1] * 32 >= in_f:
                    scale_f = scale_f.repeat_interleave(32, dim=1)[:, :in_f]
                if scale_f.ndim == 2 and scale_f.shape[0] < out_f:
                    rep = (out_f + scale_f.shape[0] - 1) // scale_f.shape[0]
                    scale_f = scale_f.repeat_interleave(rep, dim=0)[:out_f]
                return (weight.float() * scale_f).to(torch.bfloat16)

            for name in list(self.model_tensors.keys()):
                if not name.endswith(".weight_scale"):
                    continue
                if ".ffn.experts." in name:
                    # Routed expert .weight_scale is streamed per-(bid, proj) in _write_mxfp4_expert_tensor.
                    continue
                w_name = name[: -len(".weight_scale")] + ".weight"
                if w_name not in self.model_tensors:
                    continue
                w_gen = self.model_tensors[w_name]
                s_gen = self.model_tensors[name]
                if w_gen().dtype not in fp8_dtypes:
                    continue
                self.model_tensors[w_name] = lambda w=w_gen, s=s_gen: dequant_mxfp8_1x32(w(), s())
                self._dsv4_bf16_tensors.add(w_name)
                to_delete.append(name)

            for name in to_delete:
                del self.model_tensors[name]

        def _write_mxfp4_expert_tensor(self, bid: int, proj: str, tensor_key: Any) -> list[str]:
            probe_mxfp4_scale = f"layers.{bid}.ffn.experts.0.{proj}.scale"
            if probe_mxfp4_scale in self.model_tensors:
                return super()._write_mxfp4_expert_tensor(bid, proj, tensor_key)

            n_experts = int(self.hparams["n_routed_experts"])
            consumed: list[str] = []
            stacked: np.ndarray | None = None

            for eid in range(n_experts):
                w_name = f"layers.{bid}.ffn.experts.{eid}.{proj}.weight"
                ws_name = f"layers.{bid}.ffn.experts.{eid}.{proj}.weight_scale"
                if w_name not in self.model_tensors:
                    raise KeyError(f"Missing routed expert tensor {w_name}")
                w_t = LazyTorchTensor.to_eager(self.model_tensors[w_name]())
                consumed.append(w_name)

                if ws_name in self.model_tensors:
                    s_t = LazyTorchTensor.to_eager(self.model_tensors[ws_name]())
                    s_f = self._e8m0_to_float(s_t)
                    in_f = w_t.shape[1]
                    s_f = s_f.repeat_interleave(32, dim=1)[:, :in_f]
                    w_bf16 = (w_t.float() * s_f).to(torch.bfloat16)
                    consumed.append(ws_name)
                else:
                    w_bf16 = w_t.to(torch.bfloat16)

                raw_u16 = w_bf16.contiguous().view(torch.uint16).cpu().numpy()
                raw_bytes = raw_u16.view(np.uint8).reshape(raw_u16.shape[0], raw_u16.shape[1] * 2)
                if stacked is None:
                    stacked = np.empty((n_experts, *raw_bytes.shape), dtype=np.uint8)
                stacked[eid] = raw_bytes

            assert stacked is not None
            new_name = self.format_tensor_name(tensor_key, bid)
            self.gguf_writer.add_tensor(new_name, stacked, raw_dtype=gguf.GGMLQuantizationType.BF16)
            return consumed

        def prepare_tensors(self) -> None:
            probe = "layers.0.ffn.experts.0.w1.scale"
            if probe in self.model_tensors:
                super().prepare_tensors()
            else:
                super(BaseDSV4, self).prepare_tensors()

    conv_mod.ModelBase._model_classes[conv_mod.ModelType.TEXT]["DeepseekV4ForCausalLM"] = Intellect4Model
    return conv_mod


def build_quantize_command(
    quantize_bin: Path,
    src_gguf: Path,
    dst_gguf: Path,
    imatrix: Path | None = None,
    threads: int = 16,
) -> list[str]:
    cmd = [str(quantize_bin)]
    if imatrix is not None:
        cmd.extend(["--imatrix", str(imatrix)])
    for rule in I4_QUANT_TENSOR_TYPES:
        cmd.extend(["--tensor-type", rule])
    cmd.extend([str(src_gguf), str(dst_gguf), "IQ1_S", str(threads)])
    return cmd


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert PrimeIntellect/INTELLECT-4(-BF16) to the I4-IQ1S-Q8 oracle GGUF.")
    parser.add_argument("--hf-dir", type=Path, required=True, help="Local Hugging Face checkpoint directory")
    parser.add_argument("--llama-cpp", type=Path, required=True, help="Path to pinned llama.cpp source tree")
    parser.add_argument("--bf16-out", type=Path, required=True, help="Intermediate BF16 GGUF output path")
    parser.add_argument("--oracle-out", type=Path, default=None, help="Quantized I4-IQ1S-Q8 oracle GGUF output path")
    parser.add_argument("--quantize-bin", type=Path, default=None, help="Path to built llama-quantize binary")
    parser.add_argument("--imatrix", type=Path, default=None, help="Calibration matrix required for IQ1_S/IQ2_XXS")
    parser.add_argument("--threads", type=int, default=16, help="Quantization worker thread count")
    parser.add_argument("--dry-run", action="store_true", help="Print conversion and quantization plan as JSON without running")
    args = parser.parse_args()

    plan: dict[str, Any] = {
        "hf_dir": str(args.hf_dir),
        "llama_cpp": str(args.llama_cpp),
        "bf16_out": str(args.bf16_out),
        "oracle_out": str(args.oracle_out) if args.oracle_out else None,
        "quantize_command": (
            build_quantize_command(
                args.quantize_bin or Path("llama-quantize"),
                args.bf16_out,
                args.oracle_out,
                args.imatrix,
                args.threads,
            )
            if args.oracle_out
            else None
        ),
    }
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return 0

    if args.oracle_out is not None:
        if args.quantize_bin is None or not args.quantize_bin.is_file():
            parser.error("--quantize-bin must be an existing file when --oracle-out is set")
        if args.imatrix is None or not args.imatrix.is_file():
            parser.error("--imatrix must supply calibration data for IQ1_S/IQ2_XXS")
    conv_mod = install_intellect4_shim(args.llama_cpp.resolve())
    sys.argv = [
        "convert_hf_to_gguf.py",
        str(args.hf_dir.resolve()),
        "--outfile",
        str(args.bf16_out.resolve()),
        "--outtype",
        "bf16",
    ]
    conv_mod.main()

    if args.oracle_out is not None:
        qcmd = build_quantize_command(
            args.quantize_bin.resolve(),
            args.bf16_out.resolve(),
            args.oracle_out.resolve(),
            args.imatrix.resolve() if args.imatrix else None,
            args.threads,
        )
        subprocess.run(qcmd, check=True)

    print(json.dumps({"status": "ok", **plan}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
