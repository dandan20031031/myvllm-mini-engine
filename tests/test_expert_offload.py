"""Full-resident vs CPU-offloaded INT4 routed experts share one numeric path."""

import pytest
import torch

from dandan_ops import pack_int4
from mini_engine import ops
from mini_engine.model.expert_offload import ExpertOffloadManager

HIDDEN, INTER, GROUP, EXPERTS, LAYERS = 16, 8, 8, 6, 2


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    return request.param


def make_expert(n, k):
    q = torch.randint(0, 16, (n, k), dtype=torch.uint8)
    packed = pack_int4(q)
    scales = torch.rand(n, (k + GROUP - 1) // GROUP) * 0.02 + 0.005
    zeros = torch.randint(0, 16, (n, (k + GROUP - 1) // GROUP), dtype=torch.int32)
    return packed, scales, zeros


def build_weights():
    torch.manual_seed(5)
    return {layer: [(make_expert(2 * INTER, HIDDEN), make_expert(HIDDEN, INTER))
                    for _ in range(EXPERTS)] for layer in range(LAYERS)}


def fill(manager, weights):
    for layer, experts in weights.items():
        for eid, (gate_up, down) in enumerate(experts):
            manager.set_expert(layer, eid, gate_up=gate_up, down=down)


def make_manager(device, num_slots, weights, *, staging_batch_size=16, overlap_decode=False):
    manager = ExpertOffloadManager(ops.DandanOps(), num_layers=LAYERS, num_experts=EXPERTS,
                                   hidden_size=HIDDEN, intermediate_size=INTER, group_size=GROUP,
                                   num_slots=num_slots, device=device, staging_batch_size=staging_batch_size,
                                   overlap_decode=overlap_decode)
    fill(manager, weights)
    return manager


def dequant_reference(x, ids, weights, routing_weights, layer, impl):
    tokens, top_k = ids.shape
    experts = weights[layer]
    packed, offsets, gather_idx = impl.moe_permute(x, ids, EXPERTS)
    bounds = offsets.tolist()
    projected = torch.empty(tokens * top_k, HIDDEN, dtype=x.dtype, device=x.device)
    for eid, (gate_up, down) in enumerate(experts):
        lo, hi = bounds[eid], bounds[eid + 1]
        if hi == lo:
            continue
        wgu = impl.dequantize_int4(*(t.to(x.device) for t in gate_up), HIDDEN, group_size=GROUP)
        gu = (packed[lo:hi].float() @ wgu.t()).to(x.dtype)
        gate, up = gu.chunk(2, dim=-1)
        activation = impl.silu_and_mul(gate, up)
        wdn = impl.dequantize_int4(*(t.to(x.device) for t in down), INTER, group_size=GROUP)
        projected[lo:hi] = (activation.float() @ wdn.t()).to(x.dtype)
    return impl.moe_combine(projected, routing_weights.float(), gather_idx, top_k)


def routing(tokens, top_k, pattern, device):
    if pattern == "spread":
        ids = (torch.arange(tokens, device=device).unsqueeze(1)
               + torch.arange(top_k, device=device)) % EXPERTS
    elif pattern == "hot":
        ids = torch.zeros(tokens, top_k, dtype=torch.long, device=device)
        ids[:, 0] = 1
        ids[:, 1] = 3
    else:
        ids = torch.randint(0, EXPERTS, (tokens, top_k), device=device)
    weights = torch.rand(tokens, top_k, device=device)
    weights = weights / weights.sum(-1, keepdim=True)
    return ids, weights


@pytest.mark.parametrize("tokens,top_k,pattern", [(1, 2, "hot"), (4, 2, "spread"),
                                                  (7, 3, "random"), (16, 4, "spread")])
def test_offload_matches_full_resident_and_reference(device, tokens, top_k, pattern):
    weights = build_weights()
    impl = ops.DandanOps()
    full = make_manager(device, EXPERTS, weights)
    offload = make_manager(device, 2, weights)
    x = torch.randn(tokens, HIDDEN, dtype=torch.bfloat16, device=device)
    ids, routing_weights = routing(tokens, top_k, pattern, device)
    layer = 1
    out_full = full.run(layer, x, ids, routing_weights)
    out_off = offload.run(layer, x, ids, routing_weights)
    torch.testing.assert_close(out_off, out_full, atol=0, rtol=0)
    ref = dequant_reference(x, ids, weights, routing_weights, layer, impl)
    torch.testing.assert_close(out_full, ref, atol=0.02, rtol=0.02)
    active = int(torch.unique(ids).numel())
    if active > 2:
        assert offload.rounds >= 1
    assert offload.misses >= active
    full.close()
    offload.close()


def test_slot_reuse_hits_and_cold_miss(device):
    weights = build_weights()
    manager = make_manager(device, EXPERTS, weights)
    x = torch.randn(2, HIDDEN, dtype=torch.bfloat16, device=device)
    ids = torch.tensor([[1, 3], [1, 3]], device=device)
    w = torch.tensor([[0.5, 0.5], [0.5, 0.5]], device=device)
    manager.run(0, x, ids, w)
    cold = manager.misses
    assert cold == 2 and manager.hits == 0
    out1 = manager.run(0, x, ids, w)
    assert manager.hits == 2 and manager.misses == cold
    out2 = manager.run(0, x, ids, w)
    torch.testing.assert_close(out1, out2, atol=0, rtol=0)
    manager.close()


def test_eviction_across_layers_and_close(device):
    weights = build_weights()
    manager = make_manager(device, 2, weights)
    x = torch.randn(3, HIDDEN, dtype=torch.bfloat16, device=device)
    ids = torch.tensor([[0, 1], [2, 3], [4, 5]], device=device)
    w = torch.full((3, 2), 0.5, device=device)
    a = manager.run(0, x, ids, w)
    b = manager.run(1, x, ids, w)
    assert manager.misses >= 6
    manager.close()
    assert not manager.host and not manager.slot and manager._staging is None
    assert manager._device_staging is None
    manager.close()
    with pytest.raises(RuntimeError, match="closed"):
        manager.run(0, x, ids, w)


def test_round_preserves_experts_needed_later(device):
    weights = build_weights()
    manager = make_manager(device, 2, weights)
    full = make_manager(device, EXPERTS, weights)
    x = torch.randn(1, HIDDEN, dtype=torch.bfloat16, device=device)
    weights = torch.full((1, 2), 0.5, device=device)
    try:
        manager.run(0, x, torch.tensor([[1, 2]], device=device), weights)
        manager.reset_stats()
        ids = torch.tensor([[0, 1]], device=device)
        actual = manager.run(0, x, ids, weights)
        expected = full.run(0, x, ids, weights)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        assert (manager.hits, manager.misses) == (1, 1)
    finally:
        manager.close()
        full.close()


def test_retry_reuses_slots_after_partial_staging_failure(device, monkeypatch):
    weights = build_weights()
    manager = make_manager(device, EXPERTS, weights, staging_batch_size=2)
    full = make_manager(device, EXPERTS, weights)
    x = torch.randn(4, HIDDEN, dtype=torch.bfloat16, device=device)
    ids, routing_weights = routing(4, 2, "spread", device)
    original = manager._fill_slots

    def fail_second_transfer(layer, pending, scatter_slots):
        if pending[0][0] == 2:
            raise RuntimeError("injected staging failure")
        original(layer, pending, scatter_slots)

    try:
        with monkeypatch.context() as patch:
            patch.setattr(manager, "_fill_slots", fail_second_transfer)
            with pytest.raises(RuntimeError, match="injected staging failure"):
                manager.run(0, x, ids, routing_weights)
        actual = manager.run(0, x, ids, routing_weights)
        expected = full.run(0, x, ids, routing_weights)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        assert len(manager.resident) == 5
        assert len(manager._free_slots) == 1
    finally:
        manager.close()
        full.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_batched_staging_matches_individual_transfers():
    device = "cuda"
    weights = build_weights()
    serial = make_manager(device, 3, weights, staging_batch_size=1)
    batched = make_manager(device, 3, weights, staging_batch_size=2)
    x = torch.randn(4, HIDDEN, dtype=torch.bfloat16, device=device)
    routing_weights = torch.full((4, 2), 0.5, device=device)
    try:
        for layer, routes in ((0, [[0, 2], [3, 5], [0, 5], [2, 3]]),
                              (0, [[0, 1], [2, 4], [1, 2], [0, 4]]),
                              (1, [[0, 2], [3, 5], [0, 5], [2, 3]])):
            ids = torch.tensor(routes, device=device)
            expected = serial.run(layer, x, ids, routing_weights)
            actual = batched.run(layer, x, ids, routing_weights)
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        assert serial.hits == batched.hits and serial.misses == batched.misses
        assert serial.h2d_bytes == batched.h2d_bytes
    finally:
        serial.close()
        batched.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_overlapped_decode_preserves_rows_and_lru_after_prefill_and_eviction():
    weights = build_weights()
    reference = make_manager("cuda", 4, weights)
    overlapped = make_manager("cuda", 4, weights, overlap_decode=True)
    x = torch.randn(2, HIDDEN, dtype=torch.bfloat16, device="cuda")
    routing_weights = torch.tensor([[0.25, 0.75], [0.5, 0.5]], device="cuda")
    try:
        schedule = ((0, [[1, 0], [1, 0]], False),
                    (0, [[0, 2], [1, 3]], True),
                    (0, [[3, 1], [1, 0]], True),
                    (1, [[1, 4], [2, 4]], True),
                    (0, [[1, 0], [5, 2]], True))
        for layer, routes, parallel in schedule:
            ids = torch.tensor(routes, device=x.device)
            expected = reference.run(layer, x, ids, routing_weights)
            if parallel:
                actual, independent = overlapped.run(layer, x, ids, routing_weights, independent=lambda: x + 1)
                torch.testing.assert_close(independent, x + 1, atol=0, rtol=0)
            else:
                actual = overlapped.run(layer, x, ids, routing_weights)
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            assert overlapped.resident == reference.resident
            assert overlapped.lru == reference.lru
        assert (overlapped.hits, overlapped.misses, overlapped.h2d_bytes) == (
            reference.hits, reference.misses, reference.h2d_bytes)
    finally:
        overlapped.close()
        reference.close()
