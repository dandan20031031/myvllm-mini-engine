"""Qwen3.6 text graph and hybrid cache tests with small, synthetic weights."""

import pytest
import torch

from mini_engine.engine.batch import PrefillBatch
from mini_engine.model import NativeQwen36, Qwen36Config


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


def test_mixed_cache_chunked_prefill_and_reordered_decode(device):
    torch.manual_seed(12)
    cfg = Qwen36Config.from_hf({"model_type": "qwen3_5_moe", "text_config": text_config()})
    model = NativeQwen36(cfg).to(device=device, dtype=torch.bfloat16).eval()
    single_a = model.create_cache(8, 4)
    single_b = model.create_cache(8, 4)
    mixed = model.create_cache(8, 4, num_state_slots=2)
    assert mixed.kv.shape.num_layers == 1
    assert mixed.recurrent.shape == (3, 2, 4, 64, 64)
    assert mixed.recurrent.dtype == torch.float32
    assert mixed.conv.dtype == torch.bfloat16
    a, b = torch.tensor([2, 3, 4, 5, 6, 7]), torch.tensor([8, 9, 10, 11])
    a_prompt = model(a[:-1], single_a, [0, 1])
    b_prompt = model(b[:-1], single_b, [0, 1])
    batch = PrefillBatch.from_sequences([a[:2], b[:-1]], [[0, 1], [2, 3]], [0, 0],
                                        block_size=4, num_blocks=8, device=device)
    first = model.forward_prefill_batch(batch, mixed, state_slots=[0, 1], logits_rows=[1, 4])
    suffix = model(a[2:-1], mixed, [0, 1], 2)
    torch.testing.assert_close(first, torch.stack((a_prompt[1], b_prompt[-1])), atol=0.015, rtol=0.03)
    torch.testing.assert_close(suffix, a_prompt[2:], atol=0.015, rtol=0.03)
    step = model.forward_decode_batch(torch.stack((b[-1], a[-1])), mixed,
                                      [[2, 3], [0, 1]], [3, 5], state_slots=[1, 0])
    expected = torch.cat((model(b[-1:], single_b, [0, 1], 3),
                          model(a[-1:], single_a, [0, 1], 5)))
    torch.testing.assert_close(step, expected, atol=0.015, rtol=0.03)
    for slot, single in enumerate((single_a, single_b)):
        torch.testing.assert_close(mixed.recurrent[:, slot], single.recurrent[:, 0], atol=0.003, rtol=0.04)
    with pytest.raises(ValueError, match="reset before reuse"):
        model(a[:1], mixed, [0, 1])
    mixed.reset([0])
    torch.testing.assert_close(model(a[:2], mixed, [0, 1]), a_prompt[:2], atol=0.015, rtol=0.03)
    torch.testing.assert_close(mixed.conv[:, 1], single_b.conv[:, 0], atol=0.015, rtol=0.03)


def test_hybrid_state_slot_owns_written_kv_pages(device):
    model = NativeQwen36(Qwen36Config.from_hf(text_config())).to(device=device, dtype=torch.bfloat16)
    cache = model.create_cache(8, 4, num_state_slots=2)
    tokens = torch.tensor([2, 3, 4, 5])
    model(tokens, cache, [0], state_slot=0)
    with pytest.raises(ValueError, match="already owned"):
        model(tokens, cache, [0], state_slot=1)
    model(tokens, cache, [1], state_slot=1)
    with pytest.raises(ValueError, match="previously written page"):
        model.forward_decode_batch(torch.tensor([6, 7]), cache, [[1, 2], [0, 3]], [4, 4],
                                   state_slots=[0, 1])
    result = model.forward_decode_batch(torch.tensor([7, 6]), cache, [[1, 3], [0, 2]], [4, 4],
                                        state_slots=[1, 0])
    assert result.shape == (2, model.config.vocab_size)
    cache.reset([0])
    assert model(tokens, cache, [0], state_slot=0).shape[0] == len(tokens)


def test_mtp_rejection_restores_gdn_and_releases_written_page(device):
    torch.manual_seed(42)
    model = NativeQwen36(Qwen36Config.from_hf(text_config())).to(device=device, dtype=torch.bfloat16)
    actual, expected = model.create_cache(8, 4), model.create_cache(8, 4)
    prompt = torch.tensor([2, 3, 4])
    model(prompt, actual, [0])
    model(prompt, expected, [0])
    checkpoint = actual.verification_checkpoint(0)
    projection_rows = []
    hook = model.lm_head.register_forward_pre_hook(lambda _, inputs: projection_rows.append(inputs[0].shape[0]))
    try:
        verified = model(torch.tensor([5, 6]), actual, [0, 1], 3, verification_state=checkpoint)
    finally:
        hook.remove()
    assert projection_rows == [1, 1]
    pending = model(torch.tensor([5]), expected, [0], 3)
    actual.reject_lookahead(0, 4, checkpoint)
    torch.testing.assert_close(verified[:1], pending, atol=0.015, rtol=0.03)
    torch.testing.assert_close(actual.conv, expected.conv, atol=0.015, rtol=0.03)
    torch.testing.assert_close(actual.recurrent, expected.recurrent, atol=0.003, rtol=0.04)
    # Reuse a different physical page for the correction after rejection.
    correction = torch.tensor([7])
    torch.testing.assert_close(model(correction, actual, [0, 2], 4),
                               model(correction, expected, [0, 2], 4), atol=0.015, rtol=0.03)


def test_teacher_forced_against_hf(device):
    hf = pytest.importorskip("transformers.models.qwen3_5_moe")
    torch.manual_seed(21)
    values = text_config()
    values.pop("model_type")
    cfg = hf.Qwen3_5MoeTextConfig(**values, attn_implementation="eager")
    ref = hf.Qwen3_5MoeForCausalLM(cfg).to(device=device, dtype=torch.bfloat16).eval()
    # Random init leaves the residual stream at RMS ~0.02, so the full-attention
    # RMSNorm magnifies benign FP32/BF16 rounding ~25x into a false logits mismatch.
    # Scale embeddings to a realistic residual magnitude; the gates stay unchanged.
    with torch.no_grad():
        ref.model.embed_tokens.weight.mul_(30.0)
    model = NativeQwen36.from_hf_model(ref)
    cache = model.create_cache(8, 4)
    ids = torch.tensor([4, 3, 7, 2, 1, 5, 9, 7, 8], device=device)
    past = None
    with torch.inference_mode():
        for start, end in ((0, 7), (7, 8), (8, 9)):
            output = ref(input_ids=ids[None, start:end], past_key_values=past, use_cache=True)
            past = output.past_key_values
            actual = model(ids[start:end], cache, [0, 1, 2], start)
            torch.testing.assert_close(actual, output.logits[0], atol=0.008, rtol=0.02)
            for layer in range(3):
                conv = past.layers[layer].conv_states[0][..., -3:]
                recurrent = past.layers[layer].recurrent_states[0]
                torch.testing.assert_close(cache.conv[layer], conv, atol=0.005, rtol=0.02)
                torch.testing.assert_close(cache.recurrent[layer], recurrent.float(), atol=0.0001, rtol=0.02)
        key, value = cache.kv.gather(0, [0, 1, 2], 9)
        torch.testing.assert_close(key, past.layers[3].keys[0].transpose(0, 1), atol=0.026, rtol=0.02)
        torch.testing.assert_close(value, past.layers[3].values[0].transpose(0, 1), atol=0.006, rtol=0.02)
