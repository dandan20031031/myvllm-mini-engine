"""The engine's only operator boundary: everything runs through dandan_ops.

Model graphs, the scheduler and the KV cache contain no numeric kernels.  All
layer mathematics is delegated to :mod:`dandan_ops`; the library also owns the
CPU/torch reference routes (``backend='torch'``), so the engine keeps no
fallback implementation of its own.

KV scatter is the one exception by contract: dandan_ops explicitly leaves page
ownership and writes to the engine, so :class:`~mini_engine.cache.KVCachePool`
performs the slot scatter.
"""

from __future__ import annotations

import importlib
from functools import lru_cache
from pathlib import Path

import torch
from torch import nn

DANDAN = "dandan"
AUTO = "auto"

__all__ = [
    "AUTO", "DANDAN", "DandanLinear", "DandanOps",
    "FusedLinear", "MissingOperator", "Ops", "OpsError", "dandan_gemm",
    "dependency_report", "make_linear", "missing_dense_ops", "require_dandan_capability",
    "require_dandan_ops", "resolve_ops", "validate_dandan_runtime",
]


class OpsError(RuntimeError):
    """Raised when the compute library cannot satisfy an engine request."""


class MissingOperator(OpsError):
    """The library is installed but does not expose a required operator yet."""


# Contract name -> accepted dandan_ops attributes, and the signature the engine
# calls.  Aliases let the library rename an operator without an engine change.
_ALIASES = {
    "linear": ("gemm",),
    "embedding": ("embedding", "embedding_lookup"),
    "rms_norm": ("rms_norm", "rmsnorm"),
    "residual_add": ("residual_add", "add"),
    "residual_rms_norm": ("residual_rms_norm", "fused_add_rms_norm"),
    "silu_and_mul": ("silu_and_mul", "swiglu"),
    "rope": ("rope", "apply_rope"),
    "attention_prefill_dense": ("flash_attention",),
    "attention_prefill_varlen": ("flash_attention_varlen",),
    "attention_decode_paged": ("paged_attention",),
    "sample": ("sample", "sampling"),
}

_SIGNATURES = {
    "linear": "gemm(x, weight, weight_transposed=True, backend='auto') -> [tokens, out]",
    "embedding": "embedding(weight, ids) -> [tokens, hidden]",
    "rms_norm": "rms_norm(x, weight, eps) -> [tokens, hidden]",
    "residual_add": "residual_add(x, residual) -> [tokens, hidden]",
    "residual_rms_norm": "residual_rms_norm(x, residual, weight, eps) -> (norm, summed)",
    "silu_and_mul": "silu_and_mul(gate, up) -> [tokens, hidden]",
    "rope": "rope(q, k, cos[T,rot/2], sin[T,rot/2]) -> (q, k)",
    "attention_prefill_dense": ("flash_attention(q[1,Hq,T,D], k[1,Hkv,S,D], v, causal=True, "
                                "query_start=0, backend='cuda')"),
    "attention_prefill_varlen": ("flash_attention_varlen(q[Tq,Hq,D], k[Tk,Hkv,D], v, plan) -> "
                                 "[Tq,Hq,D]; plan from prepare_varlen_attention"),
    "attention_decode_paged": ("paged_attention(q[B,Hq,D], key_cache, value_cache, plan) -> "
                               "[B,Hq,D]; plan from prepare_paged_attention"),
    "sample": "sample(logits, temperature, top_k, top_p) -> [batch] int64",
}

DENSE_CONTRACTS = tuple(_ALIASES)

_HYBRID_SIGNATURES = {
    "rms_norm_zero_centered": "(x, weight, eps) -> normalized",
    "rms_norm_gated": "(x, gate, weight, eps) -> normalized",
    "sigmoid_mul": "(x, gate) -> gated",
    "moe_router_topk": "(logits[T,E], top_k) -> (expert_ids, routing_weights)",
    "moe_ffn": "(x, gate_up_weight, down_weight, expert_ids, routing_weights) -> [T,K]",
    "moe_permute": "(x[T,K], expert_ids[T,k], num_experts) -> (packed, offsets[E+1], gather_idx)",
    "moe_combine": "(projected, weights[T,k] fp32, gather_idx, top_k, shared=None) -> [T,K]",
    "grouped_gemm_w4a16": "(x, packed_cache[S,N,K/8], scales, zeros, expert_offsets[E+1], "
                          "slot_map[E], group_size) -> [T,N]",
    "dequantize_int4": "(packed[N,K/8], scales[N,K/g], zeros[N,K/g], original_k, group_size) -> fp32 [N,K]",
    "gdn_causal_conv": "(qkv[T,C], weight[C,K], cu_seqlens) -> [T,C]",
    "gdn_chunk_prefill": "(q, k, v, b, a, A_log, dt_bias, ssm_state) -> output; updates state",
    "gdn_conv_update": "(qkv[B,C], conv_state, weight[C,K]) -> [B,C]; updates state",
    "gdn_recurrent": "(q, k, v, b, a, A_log, dt_bias, ssm_state) -> output; updates state",
}
_ALIASES.update({name: (name,) for name in _HYBRID_SIGNATURES})
_SIGNATURES.update(_HYBRID_SIGNATURES)


@lru_cache(maxsize=1)
def require_dandan_ops():
    """Import and validate the installed compute library once."""
    try:
        module = importlib.import_module("dandan_ops")
    except (ImportError, OSError) as exc:
        raise ImportError(
            "dandan_ops is not installed for this Python/PyTorch/CUDA environment"
        ) from exc
    if not callable(getattr(module, "gemm", None)):
        raise ImportError("incompatible dandan_ops API: gemm is required")
    # Importing dandan_ops validates its own Python/native binary pairing.
    return module


def validate_dandan_runtime(device, dtype):
    """Gate CUDA execution: FP16/BF16, SM80 or newer. The CPU path uses the library's torch route."""
    if torch.device(device).type != "cuda" or dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("dandan backend requires a CUDA device and FP16/BF16 weights/activations")
    if not torch.cuda.is_available():
        raise ValueError("dandan backend requires an available CUDA device")
    if torch.cuda.get_device_capability(device)[0] < 8:
        raise ValueError("dandan backend requires SM80 or newer")
    return require_dandan_capability("dense", cuda=True)


def require_dandan_capability(capability, *, cuda=True):
    ops = require_dandan_ops()
    python_names, cuda_names = {
        "dense": ((), ("hgemm", "embedding", "rope", "rms_norm_lowp", "residual_rms_norm",
                        "residual_add", "silu_and_mul", "sample")),
        "prefill": (("flash_attention",), ("flash_inference",)),
        "varlen": (("flash_attention_varlen", "prepare_varlen_attention"), ("flash_varlen",)),
        "decode": (("paged_attention", "prepare_paged_attention"), ("paged_decode",)),
        "int4": (("pack_int4", "QuantizedLinear"), ("w4a16_gemv", "w4a16_dequant")),
        "qwen36": (tuple(_HYBRID_SIGNATURES), (
            "rms_norm_zero_centered", "rms_norm_gated", "sigmoid_mul", "moe_router_topk",
            "moe_permute", "moe_combine", "grouped_gemm", "grouped_w4a16_gemv",
            "gdn_causal_conv", "gdn_conv_update", "gdn_recurrent",
        )),
    }[capability]
    if capability == "dense":
        adapter = DandanOps()
        for contract in DENSE_CONTRACTS:
            adapter._op(contract)
    for name in python_names:
        if not callable(getattr(ops, name, None)):
            raise ImportError(f"dandan_ops is missing {name}; install a compatible library")
    if cuda:
        missing = [name for name in cuda_names if not hasattr(torch.ops.dandan_ops, name)]
        if missing:
            raise ImportError(f"dandan_ops binary is missing {', '.join(missing)}; rebuild the extension")
    return ops


def dependency_report():
    """Fingerprint the installed library; called outside measured decode."""
    import hashlib

    ops = require_dandan_ops()
    root = Path(ops.__file__).resolve().parent
    files = (sorted(root.rglob("*.py")) + sorted(root.rglob("*.json"))
             + sorted(root.glob("_C*.pyd")) + sorted(root.glob("_C*.so")))
    digest = hashlib.sha256()
    for file in files:
        digest.update(file.relative_to(root).as_posix().encode())
        with file.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    namespace = torch.ops.dandan_ops
    version = getattr(namespace, "dandan_ops_contract_version", None)
    if version is None:
        version = getattr(namespace, "w4a16_contract_version", None)
    return {"module": str(root), "contract_version": version() if version else None, "sha256": digest.hexdigest(),
            "torch": torch.__version__, "torch_cuda": torch.version.cuda}


def missing_dense_ops():
    """Return the dense contracts the installed library still has to provide."""
    try:
        module = require_dandan_ops()
    except ImportError:
        return list(DENSE_CONTRACTS)
    return [contract for contract in DENSE_CONTRACTS
            if not any(callable(getattr(module, name, None)) for name in _ALIASES[contract])]


def dandan_gemm(x, weight, bias=None):
    """Linear entry point shared by projections and the LM head."""
    module = require_dandan_ops()
    output = module.gemm(x, weight, weight_transposed=True, backend="auto")
    return output if bias is None else output + bias


def dandan_from_gptq(qweight, scales, qzeros, *, group_size=128, g_idx=None, zeros_offset=0):
    """Convert GPTQ tensors to library INT4 storage, validating g_idx engine-side.

    A desc_act=False checkpoint stores g_idx = arange(K)//group_size (contiguous
    groups), but the library converter only accepts an identity permutation. The
    engine verifies the contiguous pattern here and drops g_idx before calling
    from_gptq; a non-contiguous g_idx (true desc_act) is rejected.
    """
    module = require_dandan_ops()
    if g_idx is not None:
        k = qweight.shape[0] * 8
        expected = torch.arange(k, device=g_idx.device, dtype=g_idx.dtype) // group_size
        if not torch.equal(g_idx.to(expected.dtype), expected):
            raise ValueError("desc_act (non-contiguous g_idx) is not supported; use a desc_act=False checkpoint")
    return module.from_gptq(qweight, scales, qzeros, group_size=group_size,
                            g_idx=None, zeros_offset=zeros_offset)


def make_linear(in_features, out_features, *, bias, backend=None):
    """Compatibility helper: the engine has exactly one Linear implementation."""
    return DandanLinear(in_features, out_features, bias=bias)


class DandanLinear(nn.Linear):
    """Keep ``[out, in]`` nn.Linear weights; call dandan_ops.gemm on forward."""

    def __init__(self, in_features, out_features, *, bias=False):
        super().__init__(in_features, out_features, bias=bias)

    def forward(self, x):
        if x.ndim < 1 or x.shape[-1] != self.in_features:
            raise ValueError("input feature dimension does not match Linear")
        if torch.is_grad_enabled() and (x.requires_grad or self.weight.requires_grad):
            raise ValueError("dandan Linear is inference-only; use torch.inference_mode()")
        flat = x.reshape(-1, self.in_features)
        output = dandan_gemm(flat, self.weight, self.bias)
        return output.reshape(*x.shape[:-1], self.out_features)


class FusedLinear(nn.Module):
    """Concatenated projections (QKV, Gate/Up) with one GEMM."""

    def __init__(self, in_features, out_features, *, bias=False, device=None, dtype=None):
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.weight = nn.Parameter(torch.empty(out_features, in_features, device=device, dtype=dtype))
        self.bias = nn.Parameter(torch.empty(out_features, device=device, dtype=dtype)) if bias else None
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight, a=5**0.5)
        if self.bias is not None:
            bound = self.in_features ** -0.5
            nn.init.uniform_(self.bias, -bound, bound)

    @classmethod
    def from_linears(cls, linears):
        linears = tuple(linears)
        if not linears:
            raise ValueError("at least one Linear module is required")
        if any(not isinstance(linear, nn.Linear) for linear in linears):
            raise TypeError("fused projections require nn.Linear-compatible modules")
        in_features = linears[0].in_features
        if any(linear.in_features != in_features for linear in linears):
            raise ValueError("fused projections must share in_features")
        has_bias = linears[0].bias is not None
        if any((linear.bias is not None) != has_bias for linear in linears):
            raise ValueError("fused projections must agree on bias presence")
        weight = torch.cat([linear.weight.detach() for linear in linears], dim=0).contiguous()
        bias = None
        if has_bias:
            bias = torch.cat([linear.bias.detach() for linear in linears], dim=0).contiguous()
        fused = cls(in_features, weight.shape[0], bias=has_bias,
                    device=weight.device, dtype=weight.dtype)
        with torch.no_grad():
            fused.weight.copy_(weight)
            if bias is not None:
                fused.bias.copy_(bias)
        return fused

    def forward(self, x):
        if x.shape[-1] != self.in_features:
            raise ValueError("input feature dimension does not match fused Linear")
        flat = x.reshape(-1, self.in_features)
        output = dandan_gemm(flat, self.weight, self.bias)
        return output.reshape(*x.shape[:-1], self.out_features)


class Ops:
    """Operator surface consumed by models, runtime and graph buckets."""

    name = DANDAN

    def make_linear(self, in_features, out_features, *, bias):
        return DandanLinear(in_features, out_features, bias=bias)

    def make_fused(self, linears):
        return FusedLinear.from_linears(linears)

    def prepare_decode(self, cache, block_tables, lengths, *, max_context=None):
        """Prepare paged-decode metadata; dandan_ops overrides this."""

    def kv_write(self, cache, layer, block_ids, offset, key, value):
        # dandan_ops leaves page ownership and writes to the engine.
        cache.write(layer, block_ids, offset, key, value)

    def kv_write_slots(self, cache, layer, slots, key, value):
        cache.write_slots(layer, slots, key, value)

    def kv_write_batch(self, cache, layer, block_tables, positions, key, value):
        cache.write_batch(layer, block_tables, positions, key, value)

    def report(self):
        return {"ops_backend": self.name}


class DandanOps(Ops):
    """The only compute implementation."""

    name = DANDAN

    def _op(self, contract):
        module = require_dandan_ops()
        for name in _ALIASES[contract]:
            value = getattr(module, name, None)
            if callable(value):
                return value
        raise MissingOperator(
            f"dandan_ops is missing '{contract}'. Expected one of {_ALIASES[contract]}; "
            f"signature: {_SIGNATURES[contract]}"
        )

    def rms_norm(self, x, weight, eps):
        return self._op("rms_norm")(x, weight, eps)

    def residual_add(self, x, residual):
        return self._op("residual_add")(x, residual)

    def residual_rms_norm(self, x, residual, weight, eps):
        return self._op("residual_rms_norm")(x, residual, weight, eps)

    def silu_and_mul(self, gate, up):
        return self._op("silu_and_mul")(gate, up)

    def embedding(self, weight, ids):
        return self._op("embedding")(weight, ids)

    def rope(self, q, k, cos, sin, *, layout, rotary_dim=None):
        if cos.ndim == 3:
            cos, sin = cos.squeeze(1), sin.squeeze(1)
        op = self._op("rope")
        if rotary_dim is None:
            return op(q, k, cos, sin, backend="auto")
        return op(q, k, cos, sin, rotary_dim=rotary_dim, backend="auto")

    def rms_norm_zero_centered(self, x, weight, eps):
        return self._op("rms_norm_zero_centered")(x, weight, eps)

    def rms_norm_gated(self, x, gate, weight, eps):
        return self._op("rms_norm_gated")(x, gate, weight, eps)

    def sigmoid_mul(self, x, gate):
        return self._op("sigmoid_mul")(x, gate.expand_as(x))

    def moe_router_topk(self, logits, top_k):
        return self._op("moe_router_topk")(logits, top_k)

    def moe_ffn(self, x, gate_up, down, expert_ids, routing_weights):
        return self._op("moe_ffn")(x, gate_up, down, expert_ids, routing_weights)

    def moe_permute(self, x, expert_ids, num_experts):
        return self._op("moe_permute")(x, expert_ids, num_experts, backend="auto")

    def moe_combine(self, projected, weights, gather_idx, top_k, *, shared=None):
        return self._op("moe_combine")(projected, weights, gather_idx, top_k,
                                       shared=shared, backend="auto")

    def grouped_gemm_w4a16(self, x, packed_cache, scales, zeros, expert_offsets, slot_map,
                           *, group_size=128):
        return self._op("grouped_gemm_w4a16")(x, packed_cache, scales, zeros, expert_offsets,
                                              slot_map, group_size=group_size, backend="auto")

    def dequantize_int4(self, packed, scales, zeros, original_k, *, group_size=128):
        return self._op("dequantize_int4")(packed, scales, zeros, original_k, group_size)

    def gdn_causal_conv(self, qkv, weight, cu_seqlens):
        return self._op("gdn_causal_conv")(qkv, weight, cu_seqlens)

    def gdn_chunk_prefill(self, q, k, v, b, a, A_log, dt_bias, ssm_state):
        return self._op("gdn_chunk_prefill")(q, k, v, b, a, A_log, dt_bias, ssm_state)

    def gdn_conv_update(self, qkv, conv_state, weight):
        return self._op("gdn_conv_update")(qkv, conv_state, weight)

    def gdn_recurrent(self, q, k, v, b, a, A_log, dt_bias, ssm_state):
        return self._op("gdn_recurrent")(q, k, v, b, a, A_log, dt_bias, ssm_state)

    def prepare_decode(self, cache, block_tables, lengths, *, max_context=None):
        module = require_dandan_ops()
        rows = block_tables.tolist() if torch.is_tensor(block_tables) else [list(row) for row in block_tables]
        if not rows:
            raise ValueError("paged decode requires at least one row")
        width = max(len(row) for row in rows)
        padded = [list(row) + [-1] * (width - len(row)) for row in rows]
        lengths = [int(value) for value in lengths]
        key = (cache.device, len(rows), width, cache.shape.num_blocks, cache.shape.block_size,
               max_context)
        plan = getattr(cache, "attention_plan", None)
        if plan is None or getattr(cache, "_decode_plan_key", None) != key:
            plan = module.prepare_paged_attention(
                padded, lengths, num_blocks=cache.shape.num_blocks,
                block_size=cache.shape.block_size, device=cache.device,
                max_context=max_context or width * cache.shape.block_size,
            )
            cache.attention_plan = plan
            cache._decode_plan_key = key
        else:
            plan.update(padded, lengths)

    def attention_prefill_dense(self, q, k, v, *, query_start):
        return self._op("attention_prefill_dense")(q, k, v, causal=True,
                                                   query_start=query_start, backend="auto")

    def attention_prefill_batch(self, q, k, v, cache, layer, batch):
        module = require_dandan_ops()
        keys, values, q_lengths, kv_lengths = [], [], [], []
        for index, (start, length) in enumerate(zip(batch.starts, batch.query_lengths)):
            left, right = batch.query_offsets[index:index + 2]
            if start:
                chunk_k, chunk_v = cache.gather(layer, batch.block_ids[index], start + length)
            else:
                chunk_k, chunk_v = k[left:right], v[left:right]
            keys.append(chunk_k)
            values.append(chunk_v)
            q_lengths.append(length)
            kv_lengths.append(start + length)
        plan = module.prepare_varlen_attention(q_lengths, kv_lengths, batch.starts,
                                               device=q.device)
        key, value = (keys[0], values[0]) if len(keys) == 1 else (torch.cat(keys), torch.cat(values))
        return self._op("attention_prefill_varlen")(
            q, key, value, plan, causal=True, backend="auto",
        )

    def attention_decode(self, q, cache, layer, block_tables, lengths):
        plan = getattr(cache, "attention_plan", None)
        if plan is None:
            raise RuntimeError("paged attention plan is missing; call ops.prepare_decode first")
        return self._op("attention_decode_paged")(q, cache.key[layer], cache.value[layer],
                                                  plan, backend="auto")

    def sample(self, logits, temperature=0.0, top_k=0, top_p=1.0):
        return self._op("sample")(logits, temperature=temperature, top_k=top_k, top_p=top_p,
                                  backend="auto")

    def report(self):
        report = {"ops_backend": self.name}
        try:
            report["dandan_ops"] = dependency_report()
        except ImportError as exc:  # pragma: no cover - reported by the caller
            report["dandan_ops"] = {"error": str(exc)}
        report["missing_operators"] = missing_dense_ops()
        return report


def resolve_ops(ops_backend=None):
    """Return the dandan implementation; the engine keeps no reference operators."""
    if ops_backend == "ref":
        raise ValueError("the engine reference operators were removed; use dandan_ops")
    if ops_backend not in (None, AUTO, DANDAN):
        raise ValueError("ops backend must be auto or dandan")
    require_dandan_ops()
    return DandanOps()
