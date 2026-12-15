"""CPU-only, experimental Comfy/sd.cpp ConvRot safetensors exporter.

Implements the public regular-Hadamard/row-scale checkpoint contract:
https://github.com/leejet/stable-diffusion.cpp/blob/master/docs/guides/int8_convrot.md
Reference format investigation: patientx/ComfyUI-INT8-Fast-ROCM at 6b28bf6.
No custom-node/runtime code is imported or vendored.
"""
import argparse
import json
from pathlib import Path
import re

import torch
from safetensors import safe_open
from safetensors.torch import save_file

FORMATS = {"INT8_CONVROT": "int8_tensorwise", "INT4_CONVROT": "convrot_w4a4"}


def rotation():
    # Normalized regular H4: all +1 except the anti-diagonal, then Kronecker H256.
    h4 = (torch.ones(4, 4) - 2 * torch.eye(4).flip(1)) / 2
    h = h4
    for _ in range(3):
        h = torch.kron(h, h4)
    return h


def eligible(name, shape):
    """Conservative common linear names only; leave unknown/embedding paths alone."""
    if len(shape) != 2 or not all(shape) or shape[1] % 256 or not name.endswith(".weight"):
        return False
    lower = name.lower()
    if any(part in lower for part in (
        "embed", "norm", "modulation", "time_", "timestep", "final_", "head.",
        "vae.", "first_stage_model.", "text_encoder", "cond_stage_model.",
        "clip_l.", "clip_g.", "clip.", "t5xxl.", "llm.",
    )):
        return False
    return bool(re.search(
        r"(?:^|\.)(?:proj|qkv|attn|attention|ffn|mlp|feed_forward|to_q|to_k|to_v|"
        r"to_out|q_proj|k_proj|v_proj|o_proj|out_proj|gate_proj|up_proj|down_proj|"
        r"fc1|fc2|linear1|linear2)(?:[._]|$)", lower))


def quantize(weight, bits, h=None):
    if bits not in (4, 8):
        raise ValueError("Only packed INT4 and INT8 are supported.")
    if weight.ndim != 2 or weight.shape[1] % 256:
        raise ValueError("ConvRot input width must be divisible by 256.")
    h = rotation() if h is None else h
    rows, width = weight.shape
    packed_width = width // 2 if bits == 4 else width
    output = torch.empty((rows, packed_width), dtype=torch.int8)
    scales = torch.empty((rows, 1), dtype=torch.float32)
    limit = 7 if bits == 4 else 127
    # Bound floating-point temporaries rather than expanding the whole matrix.
    chunk_rows = max(1, (16 * 1024 * 1024) // (width * 4))
    for start in range(0, rows, chunk_rows):
        block = weight[start:start + chunk_rows].float()
        if not torch.isfinite(block).all():
            raise ValueError("Non-finite source weights are not supported.")
        rotated = (block.reshape(-1, 256) @ h).reshape(block.shape)
        if not torch.isfinite(rotated).all():
            raise ValueError("Rotation produced non-finite weights.")
        scale = rotated.abs().amax(dim=1, keepdim=True) / limit
        scale = torch.where(scale > 0, scale, torch.ones_like(scale))
        q = (rotated / scale).round().clamp(-limit, limit).to(torch.int8)
        if bits == 4:
            # Signed two's-complement nibbles: even columns low, odd columns high.
            q = ((q[:, 0::2].to(torch.int16) & 15) |
                 ((q[:, 1::2].to(torch.int16) & 15) << 4)).to(torch.int8)
        output[start:start + block.shape[0]] = q
        scales[start:start + block.shape[0]] = scale
    return output, scales


def export(source, destination, kind):
    source, destination = Path(source), Path(destination)
    if kind not in FORMATS:
        raise ValueError("Unknown ConvRot format.")
    if source.suffix.lower() != ".safetensors":
        raise ValueError("ConvRot requires an original floating-point safetensors checkpoint.")
    if source.resolve() == destination.resolve() or destination.exists():
        raise ValueError("Output already exists or is the source; nothing was overwritten.")
    if destination.suffix.lower() != ".safetensors":
        raise ValueError("ConvRot output must be safetensors, not GGUF.")
    output, count = {}, 0
    h = rotation()
    with safe_open(str(source), framework="pt", device="cpu") as checkpoint:
        names = list(checkpoint.keys())
        # Refuse prequantized/scaled inputs: casting these would silently corrupt them.
        markers = ("comfy_quant", "weight_scale", "scale_weight", "scale_inv", "quant_state")
        if any(any(marker in name.lower() for marker in markers) for name in names):
            raise ValueError("Already quantized/scaled checkpoints are unsupported. Use original BF16/F16/F32.")
        for name in names:
            view = checkpoint.get_slice(name)
            if view.get_dtype() not in ("F32", "F16", "BF16") and name.endswith(".weight"):
                raise ValueError(f"{name}: use original BF16/F16/F32 weights, not prequantized input.")
        metadata = dict(checkpoint.metadata() or {})
        for index, name in enumerate(names):
            tensor = checkpoint.get_tensor(name)
            if eligible(name, tuple(tensor.shape)):
                q, scale = quantize(tensor, 4 if kind == "INT4_CONVROT" else 8, h)
                prefix = name[:-len("weight")]
                config = {"format": FORMATS[kind], "convrot": True,
                          "convrot_groupsize": 256, "per_row": True}
                if kind == "INT4_CONVROT":
                    config["linear_dtype"] = "int4"
                output[name] = q
                output[prefix + "weight_scale"] = scale
                output[prefix + "comfy_quant"] = torch.tensor(
                    list(json.dumps(config).encode("utf-8")), dtype=torch.uint8)
                count += 1
            else:
                output[name] = tensor
            print(f"\r[ConvRot] {index + 1}/{len(names)} tensors · {count} linear weights quantized",
                  end="", flush=True)
    print()
    if not count:
        raise ValueError("No eligible common linear weights found; no output was written.")
    metadata["model_workshop_convrot"] = json.dumps({
        "format": FORMATS[kind], "groupsize": 256, "policy": "conservative-linear-v1",
        "experimental": True, "quantized_layers": count})
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive claim prevents overwriting an output created since the preflight.
    claimed = False
    try:
        with destination.open("xb"):
            claimed = True
        save_file(output, str(destination), metadata=metadata)
    except BaseException:
        if claimed:
            destination.unlink(missing_ok=True)
        raise
    print(f"Saved {kind}: {destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", required=True)
    parser.add_argument("--dst", required=True)
    parser.add_argument("--format", required=True, choices=FORMATS)
    args = parser.parse_args()
    export(args.src, args.dst, args.format)
