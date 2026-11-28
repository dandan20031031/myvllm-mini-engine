"""Qwen3.6 graph with INT4 offloaded experts matches full-resident and dense-equivalent."""

import pytest
import torch

from dandan_ops import pack_int4
from mini_engine import ops
from mini_engine.model import NativeQwen36, Qwen36Config
from mini_engine.model.expert_offload import ExpertOffloadManager

GROUP = 64


def text_config():
    return dict(
        model_type="qwen3_5_moe_text", vocab_size=113, hidden_size=128, num_hidden_layers=4,
        layer_types=["linear_attention"] * 3 + ["full_attention"],
        num_attention_heads=4, num_key_value_heads=2, head_dim=64,
        linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=64,
        linear_value_head_dim=64, linear_conv_kernel_dim=4,
        num_experts=8, num_experts_per_tok=2, moe_intermediate_size=64,
        shared_expert_intermediate_size=64, max_position_embeddings=64,
        rope_parameters={"rope_type": "default", "rope_theta": 10_000_000,
                         "partial_rotary_factor": 0.25, "mrope_section": [4, 2, 2]},
    )


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    return request.param


def quantize(weight, group=GROUP):
    n, k = weight.shape
    w = weight.float()
    scales = torch.empty(n, k // group)
    zeros = torch.empty(n, k // group, dtype=torch.int32)
    q = torch.empty(n, k, dtype=torch.uint8)
    for g in range(k // group):
        block = w[:, g * group:(g + 1) * group]
        lo = block.min(dim=1).values
        scale = ((block.max(dim=1).values - lo) / 15).clamp(min=1e-8)
        zero = torch.round(-lo / scale).clamp(0, 15)
        scales[:, g] = scale
        zeros[:, g] = zero.to(torch.int32)
        q[:, g * group:(g + 1) * group] = torch.round(
            block / scale.unsqueeze(1) + zero.unsqueeze(1)).clamp(0, 15).to(torch.uint8)
    return pack_int4(q), scales, zeros


def expert_state(model):
    return [(layer.mlp.experts.gate_up_proj.detach(), layer.mlp.experts.down_proj.detach())
            for layer in model.model.layers]


def non_expert_state(model):
    return {k: v for k, v in model.state_dict().items() if "mlp.experts." not in k}


def build_int4_model(cfg, device, manager, source):
    model = NativeQwen36(cfg, expert_manager=manager).to(device=device, dtype=torch.bfloat16).eval()
    model.load_state_dict(non_expert_state(source), strict=True)
    return model


def test_int4_graph_offload_matches_full_resident(device):
    torch.manual_seed(11)
    cfg = Qwen36Config.from_hf(text_config())
    impl = ops.DandanOps()
    dense = NativeQwen36(cfg).to(device=device, dtype=torch.bfloat16).eval()
    with torch.no_grad():
        dense.model.embed_tokens.weight.mul_(30.0)
    states = expert_state(dense)
    num_layers, num_experts = len(states), cfg.num_experts

    def make_manager(num_slots, *, overlap_decode=False):
        manager = ExpertOffloadManager(impl, num_layers=num_layers, num_experts=num_experts,
                                       hidden_size=cfg.hidden_size,
                                       intermediate_size=cfg.moe_intermediate_size,
                                       group_size=GROUP, num_slots=num_slots, device=device,
                                       overlap_decode=overlap_decode)
        for layer, (gate_up, down) in enumerate(states):
            for eid in range(num_experts):
                gu = quantize(gate_up[eid].cpu())
                dn = quantize(down[eid].cpu())
                manager.set_expert(layer, eid, gate_up=gu, down=dn)
        return manager

    full = make_manager(num_experts, overlap_decode=device == "cuda")
    offload = make_manager(3)
    model_full = build_int4_model(cfg, device, full, dense)
    model_off = build_int4_model(cfg, device, offload, dense)

    # Dense model whose experts are the dequantized INT4 weights: same effective
    # weights as the INT4 path, computed with BF16 grouped GEMM.
    effective = NativeQwen36(cfg).to(device=device, dtype=torch.bfloat16).eval()
    effective.load_state_dict(dense.state_dict(), strict=True)
    with torch.no_grad():
        for layer, (gate_up, down) in enumerate(states):
            for eid in range(num_experts):
                gu = quantize(gate_up[eid].cpu())
                dn = quantize(down[eid].cpu())
                effective.model.layers[layer].mlp.experts.gate_up_proj[eid].copy_(
                    impl.dequantize_int4(*gu, cfg.hidden_size, group_size=GROUP).to(torch.bfloat16))
                effective.model.layers[layer].mlp.experts.down_proj[eid].copy_(
                    impl.dequantize_int4(*dn, cfg.moe_intermediate_size, group_size=GROUP).to(torch.bfloat16))

    cache_f = model_full.create_cache(8, 4)
    cache_o = model_off.create_cache(8, 4)
    cache_e = effective.create_cache(8, 4)
    ids = torch.tensor([4, 3, 7, 2, 1, 5, 9], device=device)
    with torch.inference_mode():
        out_full = model_full(ids, cache_f, [0, 1, 2], 0)
        out_off = model_off(ids, cache_o, [0, 1, 2], 0)
        out_eff = effective(ids, cache_e, [0, 1, 2], 0)
    torch.testing.assert_close(out_off, out_full, atol=0, rtol=0)
    torch.testing.assert_close(out_full, out_eff, atol=0.02, rtol=0.02)
    assert offload.misses > 0

    if device == "cuda":
        from mini_engine.engine.hybrid_cuda_graph import HybridDecodeGraphManager

        # A two-row graph with one live request exercises the pinned route
        # handoff without treating the padding row as an LRU access.
        cache_f = model_full.create_cache(8, 4, num_state_slots=3)
        with torch.inference_mode():
            model_full(ids, cache_f, [0, 1, 2], 0)
            graphs = HybridDecodeGraphManager(model_full, cache_f, batch_sizes=(2,), block_buckets=(3,))
            graph = graphs.capture(1, 3, padding_block_ids=[6, 7], warmup=0)
            for token, position in ((9, 7), (7, 8)):
                actual = graph.replay_metadata([token], [position], [[0, 1, 2]], state_slots=[0])
                expected = model_off(torch.tensor([token], device=device), cache_o, [0, 1, 2], position)
                torch.testing.assert_close(actual, expected, atol=0.02, rtol=0.02)
            assert graph.replay_count == 2

    full.close()
    offload.close()
