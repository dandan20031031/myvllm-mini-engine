"""Shard loader for Qwen3.6 GPTQ-INT4 text checkpoints.

Routed experts are converted to the library INT4 layout and stored on the host
through :class:`ExpertOffloadManager`; every other text weight is loaded as BF16.
Vision tensors are skipped and the BF16 MTP branch is opt-in. Conversion goes
through :func:`mini_engine.ops.dandan_from_gptq`.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors import safe_open

from ..ops import dandan_from_gptq, resolve_ops
from .expert_offload import ExpertOffloadManager
from .native_qwen36 import NativeQwen36, Qwen36Config
from .qwen36_mtp import Qwen36MTP

_TEXT_PREFIX = "model.language_model."
_EXPERT_MARKER = ".mlp.experts."


def _skip(key):
    return key.startswith("mtp.") or key.startswith("model.visual.")


def _expert_base(layer, expert):
    return f"{_TEXT_PREFIX}layers.{layer}.mlp.experts.{expert}"


def _convert_projection(get, base, group_size, zeros_offset):
    return dandan_from_gptq(
        get(base + ".qweight"), get(base + ".scales"), get(base + ".qzeros"),
        group_size=group_size, g_idx=get(base + ".g_idx"), zeros_offset=zeros_offset,
    )


def _load_mtp(cfg, ops, keys, get, *, device, dtype):
    with torch.device("meta"):
        predictor = Qwen36MTP(cfg, ops)
    state = {}
    expert_keys = {key for key in keys if _EXPERT_MARKER in key}
    for key in keys:
        if key not in expert_keys:
            state[key.removeprefix("mtp.")] = get(key).to(device=device, dtype=dtype)
    experts = "layers.0.mlp.experts."
    hidden, intermediate, count = cfg.hidden_size, cfg.moe_intermediate_size, cfg.num_experts
    gate_up = torch.empty((count, 2 * intermediate, hidden), device=device, dtype=dtype)
    down = torch.empty((count, hidden, intermediate), device=device, dtype=dtype)
    for expert in range(count):
        base = f"mtp.{experts}{expert}"
        for projection, dst in (("gate_proj", gate_up[expert, :intermediate]),
                                ("up_proj", gate_up[expert, intermediate:]), ("down_proj", down[expert])):
            key = f"{base}.{projection}.weight"
            if key not in expert_keys:
                raise ValueError(f"missing BF16 MTP expert projection: {key}")
            expert_keys.remove(key)
            weight = get(key)
            if weight.shape != dst.shape or weight.dtype != dtype:
                raise ValueError(f"unexpected BF16 MTP projection format: {key}")
            dst.copy_(weight)
    if expert_keys:
        raise ValueError(f"unexpected MTP expert tensor: {min(expert_keys)}")
    state[experts + "gate_up_proj"] = gate_up
    state[experts + "down_proj"] = down
    predictor.load_state_dict(state, strict=True, assign=True)
    return predictor.eval()


def load_qwen36_gptq(path, *, device, expert_slots, group_size=128, zeros_offset=None,
                     ops_backend=None, dtype=torch.bfloat16, profile_experts=False, staging_batch_size=16,
                     enable_mtp=False, resident_expert_layers=(), overlap_expert_decode=False):
    """Load a GPTQ-INT4 Qwen3.6 checkpoint into a graph plus an expert offload manager."""
    path = Path(path)
    config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    cfg = Qwen36Config.from_hf(config)
    quant = json.loads((path / "quantize_config.json").read_text(encoding="utf-8"))
    if quant.get("bits") != 4 or quant.get("desc_act", False):
        raise ValueError("loader requires 4-bit desc_act=False GPTQ experts")
    if quant.get("group_size", group_size) != group_size:
        raise ValueError("group_size does not match the checkpoint quantize_config")
    if dtype != torch.bfloat16:
        raise ValueError("Qwen3.6 GPTQ requires BF16 activations")
    if any(quant.get(name, "gptq") != "gptq" for name in ("quant_method", "method")):
        raise ValueError("Qwen3.6 loader requires GPTQ quantization")
    formats = {quant[name] for name in ("checkpoint_format", "format") if name in quant}
    if len(formats) > 1 or formats - {"gptq", "gptq_v2"}:
        raise ValueError("Qwen3.6 loader supports GPTQ and GPTQ v2 checkpoint formats")
    # Older metadata omits the format. Keep its historical legacy GPTQ default
    # and allow callers that know the encoding to specify the offset explicitly.
    expected_offset = 0 if "gptq_v2" in formats else 1
    if zeros_offset is None:
        zeros_offset = expected_offset
    elif zeros_offset not in (0, 1) or (formats and zeros_offset != expected_offset):
        raise ValueError("zeros_offset does not match the GPTQ checkpoint format")

    weight_map = json.loads((path / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    mtp_keys = []
    if enable_mtp:
        text = config.get("text_config", config)
        if text.get("mtp_num_hidden_layers") != 1 or text.get("mtp_use_dedicated_embeddings", False):
            raise ValueError("MTP requires one prediction layer with shared token embeddings")
        mtp_keys = [key for key in weight_map if key.startswith("mtp.")]
        if not mtp_keys:
            raise ValueError("checkpoint index contains no MTP weights")
        missing = sorted({weight_map[key] for key in mtp_keys if not (path / weight_map[key]).is_file()})
        if missing:
            raise FileNotFoundError(f"missing MTP checkpoint shards under {path}: {', '.join(missing)}")
    impl = resolve_ops(ops_backend)
    shards = {weight_map[key] for key in weight_map if not _skip(key)}
    shards.update(weight_map[key] for key in mtp_keys)
    handles = {shard: safe_open(str(path / shard), framework="pt") for shard in sorted(shards)}

    def get(key):
        return handles[weight_map[key]].get_tensor(key)

    mtp = _load_mtp(cfg, impl, mtp_keys, get, device=device, dtype=dtype) if enable_mtp else None
    num_layers = len(cfg.layer_types)
    manager = ExpertOffloadManager(
        impl, num_layers=num_layers, num_experts=cfg.num_experts, hidden_size=cfg.hidden_size,
        intermediate_size=cfg.moe_intermediate_size, group_size=group_size,
        num_slots=expert_slots, device=device, profile=profile_experts, staging_batch_size=staging_batch_size,
        resident_layers=resident_expert_layers, overlap_decode=overlap_expert_decode,
    )

    for layer in range(num_layers):
        for expert in range(cfg.num_experts):
            base = _expert_base(layer, expert)
            gate = _convert_projection(get, base + ".gate_proj", group_size, zeros_offset)
            up = _convert_projection(get, base + ".up_proj", group_size, zeros_offset)
            down = _convert_projection(get, base + ".down_proj", group_size, zeros_offset)
            gate_up = tuple(torch.cat((gate[i], up[i]), dim=0).contiguous() for i in range(3))
            manager.set_expert(layer, expert, gate_up=gate_up, down=down)

    state = {}
    for key in weight_map:
        if _skip(key) or _EXPERT_MARKER in key:
            continue
        if key.startswith(_TEXT_PREFIX):
            mapped = "model." + key[len(_TEXT_PREFIX):]
        elif key == "lm_head.weight":
            mapped = key
        else:
            raise ValueError(f"unexpected checkpoint tensor: {key}")
        state[mapped] = get(key).to(dtype)

    with torch.device("meta"):
        model = NativeQwen36(cfg, ops_backend=ops_backend, expert_manager=manager)
    model.load_state_dict(state, strict=True, assign=True)
    model.to(device=device, dtype=dtype).eval()
    model.mtp = mtp
    manager.preload_resident_layers()
    return model, manager
