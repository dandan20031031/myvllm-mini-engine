"""CUDA validation of the dandan_ops-only engine path."""

import pytest
import torch

import dandan_ops
from mini_engine.engine.request import GenerationRequest
from mini_engine.model import NativeQwen3, NativeQwen3Runner, Qwen3Config

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA is required for the dandan_ops path"
)

DTYPE = torch.float16


def config(**kwargs):
    return Qwen3Config(71, 64, 128, 2, 4, 2, 64, max_position_embeddings=128, **kwargs)


def test_components_match_the_torch_backend():
    torch.manual_seed(11)
    x = torch.randn(4, 64, device="cuda", dtype=DTYPE)
    weight = torch.randn(64, 64, device="cuda", dtype=DTYPE)
    torch.testing.assert_close(dandan_ops.gemm(x, weight, weight_transposed=True),
                               dandan_ops.gemm(x, weight, weight_transposed=True, backend="torch"),
                               atol=0.02, rtol=0.02)
    q = torch.randn(1, 4, 5, 64, device="cuda", dtype=DTYPE)
    k = torch.randn(1, 2, 9, 64, device="cuda", dtype=DTYPE)
    v = torch.randn(1, 2, 9, 64, device="cuda", dtype=DTYPE)
    torch.testing.assert_close(dandan_ops.flash_attention(q, k, v, causal=True, query_start=4),
                               dandan_ops.flash_attention(q, k, v, causal=True, query_start=4,
                                                          backend="torch"),
                               atol=0.03, rtol=0.03)


def test_engine_prefill_decode_and_batch_on_cuda():
    torch.manual_seed(12)
    model = NativeQwen3(config()).cuda().to(DTYPE).eval()
    cache = model.create_cache(16, 4)
    ids = torch.tensor([3, 8, 11, 5, 9], device="cuda", dtype=torch.long)
    blocks = [6, 1, 4, 0]
    with torch.inference_mode():
        logits = model(ids, cache, blocks)
        assert torch.isfinite(logits).all()
        token = logits[-1].argmax().view(1)
        for position in range(5, 8):
            step = model(token, cache, blocks, position=position)
            assert torch.isfinite(step).all()
            token = step[-1].argmax().view(1)
        tables = torch.tensor([[6], [4]], device="cuda", dtype=torch.long)
        positions = torch.tensor([3, 2], device="cuda", dtype=torch.long)
        from mini_engine.engine.batch import PrefillBatch
        batch_cache = model.create_cache(16, 4)
        batch = PrefillBatch.from_sequences([[1, 2, 3], [4, 5]], [[6], [4]], [0, 0],
                                            block_size=4, num_blocks=16, device="cuda")
        model.forward_prefill_batch(batch, batch_cache)
        result = model.forward_decode_batch(torch.tensor([7, 9], device="cuda"), batch_cache,
                                            tables, positions)
        assert torch.isfinite(result).all()


def test_engine_cuda_graph_bucket_replays_with_dandan_plans():
    torch.manual_seed(13)
    model = NativeQwen3(config()).cuda().to(DTYPE).eval()
    runner = NativeQwen3Runner(model, None, num_blocks=16, block_size=4, eos_token_ids=[])
    runtime = runner.create_batch_runtime(
        use_cuda_graph=True, graph_batch_sizes=(1, 2), graph_block_buckets=(2, 4),
        enable_prefix_cache=False, prefill_chunk_size=4,
    )
    try:
        runtime.scheduler.add_request(GenerationRequest("g", [1, 2, 3], max_new_tokens=4))
        outputs = []
        for _ in range(5):
            step = runtime.step()
            outputs.extend(step.values())
        assert len(outputs) >= 4
        assert all(0 <= token < model.config.vocab_size for token in outputs)
    finally:
        runtime.close()
        runner.close()
    assert runner.block_manager.used_blocks == 0
