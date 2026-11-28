"""The engine has one operator implementation: dandan_ops."""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from mini_engine import ops
from mini_engine.engine.request import GenerationRequest
from mini_engine.model import NativeQwen3, NativeQwen3Runner, Qwen3Config

ROOT = Path(__file__).resolve().parents[1]


def tiny_model(**kwargs):
    return NativeQwen3(Qwen3Config(17, 16, 32, 1, 2, 1, 8), **kwargs)


def test_dense_config_loads_transformers_default_rope_parameters():
    config = SimpleNamespace(
        model_type="qwen3", hidden_act="silu", vocab_size=17, hidden_size=16,
        intermediate_size=32, num_hidden_layers=1, num_attention_heads=2,
        num_key_value_heads=1, rope_parameters={"rope_type": "default", "rope_theta": 47_000.0},
    )
    assert Qwen3Config.from_hf(config).rope_theta == 47_000.0

    config.rope_parameters = None
    config.rope_theta = 83_000.0
    assert Qwen3Config.from_hf(config).rope_theta == 83_000.0

    config.rope_scaling = {"type": "linear", "factor": 2.0}
    with pytest.raises(ValueError, match="scaled RoPE"):
        Qwen3Config.from_hf(config)


def test_only_the_ops_module_imports_the_compute_library():
    offenders = []
    for path in (ROOT / "mini_engine").rglob("*.py"):
        if path.name == "ops.py":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import) and any(alias.name == "dandan_ops" for alias in node.names):
                offenders.append((path, node.lineno))
            elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                  and node.func.attr == "import_module" and node.args
                  and isinstance(node.args[0], ast.Constant) and node.args[0].value == "dandan_ops"):
                offenders.append((path, node.lineno))
    assert offenders == []


def test_model_layers_do_not_call_torch_mathematics_directly():
    forbidden = {"matmul", "mm", "bmm", "softmax", "einsum"}
    offenders = []
    for path in (ROOT / "mini_engine" / "model").glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr in forbidden):
                offenders.append((path.name, node.lineno, node.func.attr))
    assert offenders == []


def test_model_resolves_the_only_operator_implementation():
    model = tiny_model()
    assert model.ops.name == "dandan"
    assert model.backend_report()["ops_backend"] == "dandan"
    assert ops.resolve_ops("auto").name == "dandan"


def test_reference_operators_were_removed():
    with pytest.raises(ValueError, match="removed"):
        ops.resolve_ops("ref")


def test_missing_operator_names_the_required_contract(monkeypatch):
    monkeypatch.setattr(ops, "require_dandan_ops",
                        lambda: SimpleNamespace(gemm=lambda *args, **kwargs: None))
    with pytest.raises(ops.MissingOperator, match="rms_norm"):
        ops.DandanOps().rms_norm(torch.zeros(2, 4), torch.ones(4), 1e-6)


def test_linear_and_norm_match_torch_on_cpu():
    x = torch.randn(3, 8)
    weight = torch.randn(8)
    impl = ops.DandanOps()
    torch.testing.assert_close(impl.rms_norm(x, weight, 1e-6),
                               x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6) * weight)
    gate, up = torch.randn(3, 8), torch.randn(3, 8)
    torch.testing.assert_close(impl.silu_and_mul(gate, up), torch.nn.functional.silu(gate) * up)
    linear = impl.make_linear(8, 4, bias=False)
    with torch.inference_mode():
        torch.testing.assert_close(linear(x), x @ linear.weight.t(), atol=1e-5, rtol=1e-5)


def test_int4_moe_operators_match_dequantized_reference():
    from dandan_ops import pack_int4
    torch.manual_seed(3)
    impl = ops.DandanOps()
    experts, slots, tokens, top_k, group = 4, 3, 5, 2, 8
    hidden, inter = 16, 8

    def make(n, k):
        q = torch.randint(0, 16, (n, k), dtype=torch.uint8)
        packed = pack_int4(q)
        scales = torch.rand(n, (k + group - 1) // group) * 0.01 + 0.001
        zeros = torch.randint(0, 16, (n, (k + group - 1) // group), dtype=torch.int32)
        return packed, scales, zeros

    gate_up = [make(2 * inter, hidden) for _ in range(experts)]
    cache = tuple(torch.stack([gate_up[e][i] for e in range(slots)]) for i in range(3))
    offsets = torch.tensor([0, 2, 3, 5], dtype=torch.int32)
    rows = int(offsets[-1])
    x = torch.randn(rows, hidden, dtype=torch.bfloat16)
    slot_map = torch.tensor([0, 1, 2], dtype=torch.int32)
    out = impl.grouped_gemm_w4a16(x, *cache, offsets, slot_map, group_size=group)
    ref = torch.empty(rows, 2 * inter, dtype=torch.bfloat16)
    for e, (lo, hi) in enumerate(((0, 2), (2, 3), (3, 5))):
        weight = impl.dequantize_int4(cache[0][e], cache[1][e], cache[2][e], hidden, group_size=group)
        ref[lo:hi] = (x[lo:hi].float() @ weight.t()).to(torch.bfloat16)
    torch.testing.assert_close(out, ref, atol=0, rtol=0)

    ids = torch.tensor([[0, 1], [1, 2], [0, 2], [2, 0], [1, 0]], dtype=torch.int64)
    weights = torch.rand(tokens, top_k)
    packed, perm_offsets, gather_idx = impl.moe_permute(torch.randn(tokens, hidden, dtype=torch.bfloat16), ids, 3)
    projected = torch.randn(tokens * top_k, hidden, dtype=torch.bfloat16)
    combined = impl.moe_combine(projected, weights, gather_idx, top_k)
    rows = projected.index_select(0, gather_idx.view(tokens, top_k).reshape(-1).long())
    rows = rows.view(tokens, top_k, hidden)
    expected = (rows.float() * weights.float().unsqueeze(-1)).sum(1).to(torch.bfloat16)
    torch.testing.assert_close(combined, expected, atol=0, rtol=0)


def test_runtime_samples_through_the_model_ops():
    torch.manual_seed(7)
    model = NativeQwen3(Qwen3Config(23, 16, 32, 1, 2, 1, 8, max_position_embeddings=64))
    runner = NativeQwen3Runner(model, None, num_blocks=16, block_size=4, eos_token_ids=[])
    runtime = runner.create_batch_runtime(enable_prefix_cache=False)
    calls = []
    original = runtime.ops.sample
    runtime.ops.sample = lambda logits, *args, **kwargs: (calls.append(1), original(logits, *args, **kwargs))[1]
    try:
        runtime.scheduler.add_request(GenerationRequest("ops", [1, 2, 3], max_new_tokens=1))
        runtime.step()
        assert calls and runtime.ops is model.ops
    finally:
        runtime.close()
        runner.close()
