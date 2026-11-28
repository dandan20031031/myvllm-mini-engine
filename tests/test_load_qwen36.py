"""Loader round-trips a synthetic GPTQ checkpoint (RAM-safe) and skips vision/MTP."""

import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from dandan_ops import pack_int4
from mini_engine import ops
from mini_engine.engine import GenerationRequest, RequestState
from mini_engine.model import NativeQwen36, NativeQwen36Runner, Qwen36Config
from mini_engine.model.load_qwen36 import load_qwen36_gptq
from mini_engine.model.qwen36_mtp import Qwen36MTP

GROUP = 32


def text_config():
    return dict(
        model_type="qwen3_5_moe_text", vocab_size=64, hidden_size=64, num_hidden_layers=4,
        layer_types=["linear_attention"] * 3 + ["full_attention"],
        num_attention_heads=2, num_key_value_heads=1, head_dim=64,
        linear_num_key_heads=1, linear_num_value_heads=2, linear_key_head_dim=64,
        linear_value_head_dim=64, linear_conv_kernel_dim=4,
        num_experts=4, num_experts_per_tok=2, moe_intermediate_size=32,
        shared_expert_intermediate_size=32, max_position_embeddings=64,
        rope_parameters={"rope_type": "default", "rope_theta": 10_000_000,
                         "partial_rotary_factor": 0.25, "mrope_section": [4, 2, 2]},
    )


def sym_quantize(weight, group=GROUP):
    n, k = weight.shape
    w = weight.float()
    scales = torch.empty(n, k // group)
    zeros = torch.full((n, k // group), 8, dtype=torch.int32)
    q = torch.empty(n, k, dtype=torch.uint8)
    for g in range(k // group):
        block = w[:, g * group:(g + 1) * group]
        scale = (block.abs().max(dim=1).values / 7).clamp(min=1e-8)
        scales[:, g] = scale
        q[:, g * group:(g + 1) * group] = torch.round(
            block / scale.unsqueeze(1) + 8).clamp(0, 15).to(torch.uint8)
    return pack_int4(q), scales, zeros


def to_gptq(weight, group=GROUP, zeros_offset=1):
    packed, scales, zeros = sym_quantize(weight, group)
    n, k = weight.shape
    qweight = packed.t().contiguous()
    scales_g = scales.t().contiguous()
    z = (zeros.t() - zeros_offset).to(torch.int32)
    padded = ((n + 7) // 8) * 8
    zp = torch.nn.functional.pad(z, (0, padded - n))
    qzeros = torch.zeros(z.shape[0], padded // 8, dtype=torch.int32)
    for nib in range(8):
        qzeros |= zp[:, nib::8] << (4 * nib)
    g_idx = torch.arange(k, dtype=torch.int32) // group
    return {"qweight": qweight, "scales": scales_g, "qzeros": qzeros, "g_idx": g_idx}


def write_checkpoint(path, cfg, dense, *, checkpoint_format="gptq"):
    tensors = {}
    for key, value in dense.state_dict().items():
        if ".mlp.experts." in key:
            continue
        mapped = "model.language_model." + key[len("model."):] if key.startswith("model.") else key
        tensors[mapped] = value.detach().clone()
    for layer in range(len(cfg.layer_types)):
        experts = dense.model.layers[layer].mlp.experts
        for eid in range(cfg.num_experts):
            for proj, weight in (("gate_proj", experts.gate_up_proj[eid][:cfg.moe_intermediate_size]),
                                 ("up_proj", experts.gate_up_proj[eid][cfg.moe_intermediate_size:]),
                                 ("down_proj", experts.down_proj[eid])):
                base = f"model.language_model.layers.{layer}.mlp.experts.{eid}.{proj}"
                zeros_offset = 0 if checkpoint_format == "gptq_v2" else 1
                for suffix, tensor in to_gptq(weight, zeros_offset=zeros_offset).items():
                    tensors[f"{base}.{suffix}"] = tensor
    tensors["mtp.layers.0.mlp.experts.0.gate_proj.weight"] = torch.zeros(4, 4)
    tensors["model.visual.blocks.0.attn.proj.weight"] = torch.zeros(4, 4)

    keys = sorted(tensors)
    mid = len(keys) // 2
    shards = {"model-00001-of-00002.safetensors": keys[:mid],
              "model-00002-of-00002.safetensors": keys[mid:]}
    weight_map = {}
    for shard, shard_keys in shards.items():
        save_file({k: tensors[k] for k in shard_keys}, str(path / shard))
        weight_map.update({k: shard for k in shard_keys})
    (path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    (path / "config.json").write_text(json.dumps({"model_type": "qwen3_5_moe", "text_config": text_config()}))
    (path / "quantize_config.json").write_text(json.dumps(
        {"bits": 4, "group_size": GROUP, "desc_act": False, "sym": True,
         "quant_method": "gptq", "checkpoint_format": checkpoint_format}))


@pytest.mark.parametrize("checkpoint_format", ["gptq", "gptq_v2"])
def test_loader_roundtrip_and_skip(tmp_path, checkpoint_format):
    torch.manual_seed(9)
    cfg = Qwen36Config.from_hf(text_config())
    dense = NativeQwen36(cfg).to(dtype=torch.bfloat16).eval()
    write_checkpoint(tmp_path, cfg, dense, checkpoint_format=checkpoint_format)

    model, manager = load_qwen36_gptq(tmp_path, device="cpu", expert_slots=2, group_size=GROUP)
    assert manager.num_layers == len(cfg.layer_types)
    assert manager.num_experts == cfg.num_experts
    assert manager.host["gu_zeros"].unique().tolist() == [8]

    impl = ops.DandanOps()
    effective = NativeQwen36(cfg).to(dtype=torch.bfloat16).eval()
    effective.load_state_dict(dense.state_dict(), strict=True)
    with torch.no_grad():
        for layer in range(len(cfg.layer_types)):
            for eid in range(cfg.num_experts):
                gu = manager.host["gu_packed"][layer, eid], manager.host["gu_scales"][layer, eid], manager.host["gu_zeros"][layer, eid]
                dn = manager.host["dn_packed"][layer, eid], manager.host["dn_scales"][layer, eid], manager.host["dn_zeros"][layer, eid]
                effective.model.layers[layer].mlp.experts.gate_up_proj[eid].copy_(
                    impl.dequantize_int4(*gu, cfg.hidden_size, group_size=GROUP).to(torch.bfloat16))
                effective.model.layers[layer].mlp.experts.down_proj[eid].copy_(
                    impl.dequantize_int4(*dn, cfg.moe_intermediate_size, group_size=GROUP).to(torch.bfloat16))

    cache_m = model.create_cache(8, 4)
    cache_e = effective.create_cache(8, 4)
    ids = torch.tensor([4, 3, 7, 2, 1, 5, 9])
    with torch.inference_mode():
        out_loaded = model(ids, cache_m, [0, 1, 2], 0)
        out_effective = effective(ids, cache_e, [0, 1, 2], 0)
    torch.testing.assert_close(out_loaded, out_effective, atol=0.02, rtol=0.02)
    manager.close()


def test_loader_rejects_unknown_format_before_opening_shards(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps(text_config()))
    (tmp_path / "quantize_config.json").write_text(json.dumps(
        {"bits": 4, "group_size": GROUP, "desc_act": False, "checkpoint_format": "marlin"}))
    with pytest.raises(ValueError, match="checkpoint formats"):
        load_qwen36_gptq(tmp_path, device="cpu", expert_slots=2, group_size=GROUP)


@pytest.mark.parametrize("device,resident_layers", [("cpu", ()), ("cuda", ()), ("cuda", (0, 1, 3))])
def test_mtp_shard_and_generation(tmp_path, monkeypatch, device, resident_layers):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.manual_seed(9)
    raw = dict(text_config(), mtp_num_hidden_layers=1)
    cfg = Qwen36Config.from_hf(raw)
    target = NativeQwen36(cfg).to(dtype=torch.bfloat16).eval()
    predictor = Qwen36MTP(cfg, target.ops).to(dtype=torch.bfloat16).eval()
    write_checkpoint(tmp_path, cfg, target)
    (tmp_path / "config.json").write_text(json.dumps(raw))
    mtp_state = {"mtp." + key: value for key, value in predictor.state_dict().items()
                 if ".mlp.experts." not in key}
    experts = predictor.layers[0].mlp.experts
    for i in range(cfg.num_experts):
        gate, up = experts.gate_up_proj[i].chunk(2)
        for name, weight in (("gate", gate), ("up", up), ("down", experts.down_proj[i])):
            mtp_state[f"mtp.layers.0.mlp.experts.{i}.{name}_proj.weight"] = weight.contiguous().clone()
    index_path = tmp_path / "model.safetensors.index.json"
    index = json.loads(index_path.read_text())
    index["weight_map"].update(dict.fromkeys(mtp_state, "mtp.safetensors"))
    index_path.write_text(json.dumps(index))
    with pytest.raises(FileNotFoundError, match="mtp.safetensors"):
        load_qwen36_gptq(tmp_path, device=device, expert_slots=3, group_size=GROUP, enable_mtp=True)
    save_file(mtp_state, str(tmp_path / "mtp.safetensors"))
    model, experts = load_qwen36_gptq(tmp_path, device=device, expert_slots=3, group_size=GROUP, enable_mtp=True,
                                    resident_expert_layers=resident_layers)
    for key, value in predictor.state_dict().items():
        torch.testing.assert_close(model.mtp.state_dict()[key].cpu(), value, atol=0, rtol=0)
    tokenizer = SimpleNamespace(eos_token_id=None, decode=lambda tokens, **kwargs: str(tokens),
                                apply_chat_template=lambda *a, **kw: torch.tensor([[2, 3, 4]]))
    runner = NativeQwen36Runner(model, tokenizer, num_blocks=8, block_size=4)
    try:
        tokens = torch.tensor([2, 3, 4, 5, 6, 7])
        cache = model.create_cache(8, 4)
        _, hidden = model(tokens, cache, [0, 1], return_hidden=True)
        mtp_cache = model.mtp.create_cache(cache)
        whole = model.mtp(tokens[1:], hidden[:-1], 0, [0, 1], mtp_cache, model)
        split_cache = model.mtp.create_cache(cache)
        model.mtp(tokens[1:-2], hidden[:-3], 0, [0], split_cache, model)
        model.mtp(tokens[-2:-1], hidden[-3:-2], 3, [0], split_cache, model)
        split = model.mtp(tokens[-1:], hidden[-2:-1], 4, [0, 1], split_cache, model)
        torch.testing.assert_close(split, whole, atol=0.015, rtol=0.03)
        reference = runner.generate_incremental("test", 7)
        forward = model.mtp.forward
        proposals = []

        def force_accept_and_reject(tokens, hidden, position, blocks, cache, target):
            logits = forward(tokens, hidden, position, blocks, cache, target)
            offset = position + len(tokens) - 3
            assert len(tokens) == hidden.shape[0]
            assert tokens[-1] == reference.token_ids[offset]
            proposals.append((position, len(tokens)))
            draft = reference.token_ids[offset + 1]
            if offset == 0:
                draft = (draft + 1) % cfg.vocab_size
            logits.fill_(-1)
            logits[..., draft] = 1
            return logits

        monkeypatch.setattr(model.mtp, "forward", force_accept_and_reject)
        for use_graph in ([False, False, True, True] if device == "cuda" else [False, False]):
            proposals.clear()
            experts.clear_residency()
            experts.reset_stats()
            result = runner.generate_speculative("test", 7, use_cuda_graph=use_graph)
            assert result.token_ids == reference.token_ids
            assert proposals == [(0, 3), (3, 1), (4, 2)]
            assert result.stats["rejection_rounds"] == result.stats["rollback_tokens"] == 1
            assert result.stats["accepted_tokens"] == result.stats["bonus_tokens"] == 2
            assert result.stats["target_forward_calls"] == 5
            if use_graph:
                assert result.stats["verification_graph_replays"] == 3
            if device == "cuda":
                assert experts.routing_readbacks == 5 * (len(cfg.layer_types) - len(resident_layers))
            assert runner.block_manager.free_blocks == (6 if use_graph else 8)
        if device == "cuda":
            buckets = runner.chat_graph_status()["mtp_verification"]
            assert len(buckets) == 1 and buckets[0]["replays"] == 6
            captured = next(iter(runner._mtp_graph_manager.buckets.values()))
            assert len(captured.segments) == len(cfg.layer_types) - len(resident_layers)
    finally:
        runner.close()


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_hybrid_runner_batches_and_reuses_aborted_slot(tmp_path, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.manual_seed(9)
    cfg = Qwen36Config.from_hf(text_config())
    dense = NativeQwen36(cfg).to(dtype=torch.bfloat16).eval()
    write_checkpoint(tmp_path, cfg, dense)
    model, manager = load_qwen36_gptq(tmp_path, device=device, expert_slots=3, group_size=GROUP)
    runner = NativeQwen36Runner(model, SimpleNamespace(eos_token_id=None), num_blocks=8, block_size=4)

    def standalone(prompt, budget):
        ids = torch.tensor(prompt)
        cache = model.create_cache(8, 4)
        logits = model(ids, cache, [0, 1, 2], logits_rows=[len(prompt) - 1])
        result = []
        for position in range(len(prompt), len(prompt) + budget):
            result.append(int(model.ops.sample(logits).item()))
            if len(result) < budget:
                logits = model(torch.tensor(result[-1:]), cache, [0, 1, 2], position=position)
        return result

    batch = runner.create_batch_runtime(num_state_slots=2, prefill_chunk_size=2,
                                        max_num_batched_tokens=8)
    a = GenerationRequest("a", [2, 3, 4, 5, 6], max_new_tokens=5)
    b = GenerationRequest("b", [7, 8, 9], max_new_tokens=5)
    c = GenerationRequest("c", [10, 11], max_new_tokens=3)
    try:
        with pytest.raises(RuntimeError, match="active hybrid batch runtime"):
            runner.create_batch_runtime()
        batch.scheduler.add_request(a)
        assert not batch.step()
        batch.scheduler.add_request(b)
        batch.scheduler.add_request(c)
        assert not batch.step()
        assert c.state == RequestState.WAITING
        assert set(batch.step()) == {"a", "b"}
        assert set(batch.step()) == {"a", "b"}
        slot = batch.kv_cache.state_slots([a])[0]
        batch.abort("a")
        assert a.state == RequestState.ABORTED
        assert not torch.count_nonzero(batch.cache.recurrent[:, slot])
        assert set(batch.step()) == {"b", "c"}
        assert batch.kv_cache.state_slots([c])[0] == slot
        for _ in range(8):
            if not (batch.scheduler.running or batch.scheduler.waiting):
                break
            batch.step()
        assert b.state == c.state == RequestState.FINISHED
        assert b.output_token_ids == standalone(b.prompt_token_ids, b.max_new_tokens)
        assert c.output_token_ids == standalone(c.prompt_token_ids, c.max_new_tokens)
        assert batch.scheduler.block_manager.free_blocks == 8
    finally:
        runner.close()
    assert batch.closed and batch.cache is None and not manager.host


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("resident_layers", [(), (0, 1, 3), (0, 1, 2, 3)])
def test_hybrid_decode_graph_reuses_buckets_with_dynamic_expert_routes(tmp_path, monkeypatch, resident_layers):
    torch.manual_seed(9)
    cfg = Qwen36Config.from_hf(text_config())
    write_checkpoint(tmp_path, cfg, NativeQwen36(cfg).to(dtype=torch.bfloat16).eval())
    model, experts = load_qwen36_gptq(tmp_path, device="cuda", expert_slots=3, group_size=GROUP,
                                     resident_expert_layers=resident_layers)
    tokenizer = SimpleNamespace(eos_token_id=None, decode=lambda tokens, **kw: str(tokens),
                                apply_chat_template=lambda *a, **kw: torch.tensor([[2, 3, 4]]))
    runner = NativeQwen36Runner(model, tokenizer, num_blocks=16, block_size=4)
    route_calls = []
    original_run = experts.run

    def record_route(layer, x, ids, weights):
        if not experts.is_layer_resident(layer):
            route_calls.append((layer, ids.tolist()))
        return original_run(layer, x, ids, weights)

    monkeypatch.setattr(experts, "run", record_route)
    try:
        baseline = runner.generate_incremental("test", 10)
        route_calls.clear()
        experts.clear_residency()
        experts.reset_stats()
        for _ in range(2):
            actual = runner.generate_incremental("test", 10, use_cuda_graph=True)
            assert actual.token_ids == baseline.token_ids
        status = runner.chat_graph_status()
        assert status["capture_count"] == 1
        assert status["captured_buckets"] == [{"batch_size": 1, "max_blocks": 4, "replays": 18}]
        if not resident_layers:
            assert len({tuple(ids[0]) for layer, ids in route_calls if layer == 0}) > 1
        assert experts.routing_readbacks == 20 * (len(cfg.layer_types) - len(resident_layers))
        captured = next(iter(runner.chat_graph_manager.buckets.values()))
        assert len(captured.segments) == len(cfg.layer_types) - len(resident_layers)
        assert runner.block_manager.free_blocks == 15

        results = []
        for graph in (False, True):
            batch = runner.create_batch_runtime(num_state_slots=3, prefill_chunk_size=2, use_cuda_graph=graph,
                                                graph_batch_sizes=(1, 2, 4), graph_block_buckets=(1, 2, 4))
            allocator = batch.scheduler.block_manager
            manager = batch.graph_manager
            requests = [GenerationRequest("a", [1, 3, 4], max_new_tokens=7),
                        GenerationRequest("b", [2, 3, 4, 6], max_new_tokens=6),
                        GenerationRequest("c", [3, 3, 4, 6, 8], max_new_tokens=5)]
            try:
                for request in requests:
                    batch.scheduler.add_request(request)
                for _ in range(16):
                    if all(request.is_finished for request in requests):
                        break
                    batch.step()
                assert all(request.state == RequestState.FINISHED for request in requests)
                results.append([request.output_token_ids for request in requests])
                if graph:
                    assert any(shape.batch_size == 4 for shape in manager.buckets)
                    assert len(manager.buckets) <= 4
                    assert batch.cache.num_state_slots == 3
                    assert allocator.free_blocks == 12
            finally:
                batch.close()
            assert allocator.free_blocks == 16
        assert results[0] == results[1]
    finally:
        runner.close()
    assert runner.block_manager.free_blocks == 16
