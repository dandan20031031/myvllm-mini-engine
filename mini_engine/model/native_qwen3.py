"""Dense Qwen3 with packed prefill, paged KV and a single operator boundary.

HuggingFace is used only for loading configuration, weights and tokenizer.
No Transformers model forward or past_key_values is used here.  Every numeric
layer operation is delegated to :mod:`mini_engine.ops`; this file contains the
model graph, shapes and validation only.
"""

from dataclasses import dataclass

import torch
from torch import nn

from ..cache import KVCachePool
from ..ops import resolve_ops


@dataclass(frozen=True)
class Qwen3Config:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1000000.0
    max_position_embeddings: int = 32768
    attention_bias: bool = False
    tie_word_embeddings: bool = True

    def __post_init__(self):
        for name in ("vocab_size", "hidden_size", "intermediate_size", "num_hidden_layers",
                     "num_attention_heads", "num_key_value_heads", "head_dim", "max_position_embeddings"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.num_attention_heads % self.num_key_value_heads or self.head_dim % 2:
            raise ValueError("Qwen3 requires divisible GQA heads and an even head_dim")

    @classmethod
    def from_hf(cls, config):
        if config.model_type != "qwen3":
            raise ValueError("only dense Qwen3 is currently supported")
        if config.hidden_act != "silu":
            raise ValueError("only SiLU MLP is currently supported")
        rope = getattr(config, "rope_parameters", None) or getattr(config, "rope_scaling", None) or {}
        if rope.get("rope_type", rope.get("type", "default")) != "default":
            raise ValueError("scaled RoPE is not implemented")
        if getattr(config, "use_sliding_window", False) or "sliding_attention" in getattr(config, "layer_types", []):
            raise ValueError("sliding-window attention is not implemented")
        values = {name: getattr(config, name) for name in cls.__dataclass_fields__ if hasattr(config, name)}
        values["rope_theta"] = rope.get("rope_theta", getattr(config, "rope_theta", cls.rope_theta))
        values["head_dim"] = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        return cls(**values)


class RMSNorm(nn.Module):
    def __init__(self, size, eps, ops):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size))
        self.eps = eps
        self.ops = ops

    def forward(self, x):
        return self.ops.rms_norm(x, self.weight, self.eps)


class Attention(nn.Module):
    def __init__(self, config, ops):
        super().__init__()
        self.config = config
        self.ops = ops
        self.q_proj = ops.make_linear(config.hidden_size, config.num_attention_heads * config.head_dim,
                                      bias=config.attention_bias)
        self.k_proj = ops.make_linear(config.hidden_size, config.num_key_value_heads * config.head_dim,
                                      bias=config.attention_bias)
        self.v_proj = ops.make_linear(config.hidden_size, config.num_key_value_heads * config.head_dim,
                                      bias=config.attention_bias)
        self.o_proj = ops.make_linear(config.num_attention_heads * config.head_dim, config.hidden_size,
                                      bias=config.attention_bias)
        self.q_norm = RMSNorm(config.head_dim, config.rms_norm_eps, ops)
        self.k_norm = RMSNorm(config.head_dim, config.rms_norm_eps, ops)
        self.qkv_proj = None

    @property
    def projection_fused(self):
        return self.qkv_proj is not None

    def fuse_qkv(self):
        """Replace Q/K/V projections with one concatenated matmul."""
        if self.qkv_proj is not None:
            return False
        self.qkv_proj = self.ops.make_fused((self.q_proj, self.k_proj, self.v_proj))
        del self.q_proj
        del self.k_proj
        del self.v_proj
        return True

    def _project_qkv(self, x):
        cfg = self.config
        if self.qkv_proj is None:
            q = self.q_proj(x).view(x.shape[0], cfg.num_attention_heads, cfg.head_dim)
            k = self.k_proj(x).view(x.shape[0], cfg.num_key_value_heads, cfg.head_dim)
            v = self.v_proj(x).view(x.shape[0], cfg.num_key_value_heads, cfg.head_dim)
            return q, k, v
        q_size = cfg.num_attention_heads * cfg.head_dim
        k_size = cfg.num_key_value_heads * cfg.head_dim
        qkv = self.qkv_proj(x)
        q_raw, k_raw, v_raw = qkv.split((q_size, k_size, k_size), dim=-1)
        return (
            q_raw.contiguous().view(x.shape[0], cfg.num_attention_heads, cfg.head_dim),
            k_raw.contiguous().view(x.shape[0], cfg.num_key_value_heads, cfg.head_dim),
            v_raw.contiguous().view(x.shape[0], cfg.num_key_value_heads, cfg.head_dim),
        )

    def forward(self, x, cos, sin, cache, block_ids, position, layer, *, prefill_batch=None):
        if prefill_batch is not None:
            return self._forward_prefill_batch(x, cos, sin, cache, prefill_batch, layer)
        length = x.shape[0]
        q, k, v = self._project_qkv(x)
        q = self.q_norm(q)
        k = self.k_norm(k)
        q, k = self.ops.rope(q, k, cos, sin, layout="single")
        self.ops.kv_write(cache, layer, block_ids, position, k, v)
        if position == 0 or length > 1:
            if position > 0:
                # Only multi-token suffix prefill/verification gathers KV.
                # One-token decode continues to read physical pages directly.
                k, v = cache.gather(layer, block_ids, position + length)
            output = self.ops.attention_prefill_dense(
                q.transpose(0, 1).unsqueeze(0), k.transpose(0, 1).unsqueeze(0),
                v.transpose(0, 1).unsqueeze(0), query_start=position,
            ).squeeze(0).transpose(0, 1)
        else:
            table = torch.as_tensor([block_ids], device=x.device, dtype=torch.long)
            lengths = torch.tensor([position + 1], device=x.device, dtype=torch.long)
            output = self.ops.attention_decode(q, cache, layer, table, lengths)
        return self.o_proj(output.reshape(length, -1))

    def _forward_prefill_batch(self, x, cos, sin, cache, batch, layer):
        q, k, v = self._project_qkv(x)
        q = self.q_norm(q)
        k = self.k_norm(k)
        q, k = self.ops.rope(q, k, cos, sin, layout="batch")
        self.ops.kv_write_slots(cache, layer, batch.slot_mapping, k, v)
        output = self.ops.attention_prefill_batch(q, k, v, cache, layer, batch)
        return self.o_proj(output.reshape(x.shape[0], -1))

    def forward_decode_batch(self, x, cos, sin, cache, block_tables, positions, layer):
        batch = x.shape[0]
        q, k, v = self._project_qkv(x)
        q = self.q_norm(q)
        k = self.k_norm(k)
        q, k = self.ops.rope(q, k, cos, sin, layout="batch")
        self.ops.kv_write_batch(cache, layer, block_tables, positions, k, v)
        output = self.ops.attention_decode(q, cache, layer, block_tables, positions + 1)
        return self.o_proj(output.reshape(batch, -1))


class MLP(nn.Module):
    def __init__(self, config, ops):
        super().__init__()
        self.ops = ops
        self.gate_proj = ops.make_linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = ops.make_linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = ops.make_linear(config.intermediate_size, config.hidden_size, bias=False)
        self.gate_up_proj = None

    @property
    def projection_fused(self):
        return self.gate_up_proj is not None

    def fuse_gate_up(self):
        """Replace Gate and Up projections with one concatenated matmul."""
        if self.gate_up_proj is not None:
            return False
        self.gate_up_proj = self.ops.make_fused((self.gate_proj, self.up_proj))
        del self.gate_proj
        del self.up_proj
        return True

    def forward(self, x):
        if self.gate_up_proj is None:
            gate, up = self.gate_proj(x), self.up_proj(x)
        else:
            fused = self.gate_up_proj(x)
            # The two halves of a chunk are strided views; SiluAndMul wants
            # contiguous inputs.
            gate, up = (part.contiguous() for part in fused.chunk(2, dim=-1))
        return self.down_proj(self.ops.silu_and_mul(gate, up))


class DecoderLayer(nn.Module):
    def __init__(self, config, ops):
        super().__init__()
        self.ops = ops
        self.self_attn = Attention(config, ops)
        self.mlp = MLP(config, ops)
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps, ops)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps, ops)

    def forward(self, x, *args, prefill_batch=None):
        attention = self.self_attn(self.input_layernorm(x), *args, prefill_batch=prefill_batch)
        normalized, summed = self.ops.residual_rms_norm(
            attention, x, self.post_attention_layernorm.weight,
            self.post_attention_layernorm.eps,
        )
        return self.ops.residual_add(summed, self.mlp(normalized))

    def forward_decode_batch(self, x, cos, sin, cache, block_tables, positions, layer):
        attention = self.self_attn.forward_decode_batch(
            self.input_layernorm(x), cos, sin, cache, block_tables, positions, layer
        )
        normalized, summed = self.ops.residual_rms_norm(
            attention, x, self.post_attention_layernorm.weight,
            self.post_attention_layernorm.eps,
        )
        return self.ops.residual_add(summed, self.mlp(normalized))


class Qwen3Backbone(nn.Module):
    def __init__(self, config, ops):
        super().__init__()
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([DecoderLayer(config, ops) for _ in range(config.num_hidden_layers)])
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps, ops)


class NativeQwen3(nn.Module):
    def __init__(self, config: Qwen3Config, *, ops_backend=None, sampling_backend="torch"):
        super().__init__()
        self.config = config
        if sampling_backend not in {"torch", "cuda"}:
            raise ValueError("sampling backend must be torch or cuda")
        self.sampling_backend = sampling_backend
        self.ops = resolve_ops(ops_backend)
        self.quantization_report = None
        self.projection_fusion_enabled = False
        self.model = Qwen3Backbone(config, self.ops)
        self.lm_head = self.ops.make_linear(config.hidden_size, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

    @classmethod
    def from_hf_model(cls, reference, *, ops_backend=None, sampling_backend="torch"):
        config = Qwen3Config.from_hf(reference.config)
        # Reuse loaded storage instead of allocating a second weight copy.
        with torch.device("meta"):
            model = cls(config, ops_backend=ops_backend, sampling_backend=sampling_backend)
        model.load_state_dict(reference.state_dict(), strict=True, assign=True)
        return model.eval()

    def backend_report(self):
        report = {"ops_backend": self.ops.name,
                  "projection_fusion": self.projection_fusion_enabled,
                  "quantization": self.quantization_report}
        report.update({key: value for key, value in self.ops.report().items()
                       if key not in report})
        return report

    def enable_projection_fusion(self):
        """Fuse QKV and Gate/Up projections after HF weights are loaded.

        Quantized reference modules intentionally remain unfused for now so
        their per-format packing and state reports stay explicit.
        """
        if self.quantization_report is not None:
            raise ValueError("projection fusion is only available before quantization")
        changed = 0
        for layer in self.model.layers:
            changed += int(layer.self_attn.fuse_qkv())
            changed += int(layer.mlp.fuse_gate_up())
        self.projection_fusion_enabled = True
        return changed

    def create_cache(self, num_blocks, block_size):
        weight = self.model.embed_tokens.weight
        cfg = self.config
        return KVCachePool(cfg.num_hidden_layers, num_blocks, block_size, cfg.num_key_value_heads,
                           cfg.head_dim, dtype=weight.dtype, device=weight.device)

    def _rope_inputs(self, positions, device, dtype):
        cfg = self.config
        inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, cfg.head_dim, 2, device=device).float() / cfg.head_dim))
        angles = positions[:, None] * inv_freq[None, :]
        return angles.cos().to(dtype), angles.sin().to(dtype)

    @torch.inference_mode()
    def forward(self, input_ids, cache, block_ids=None, position=0, *, prefill_batch=None, logits_rows=None):
        """Unpadded prompt/suffix, or one paged decode token at any position.

        The caller must allocate/grow block_ids before calling. Position is the
        number of tokens already written, not the number of sampled outputs.
        """
        if not isinstance(input_ids, torch.Tensor) or input_ids.ndim != 1 or input_ids.numel() == 0 or input_ids.dtype != torch.long:
            raise ValueError("input_ids must be a nonempty 1D int64 tensor")
        if not isinstance(position, int) or isinstance(position, bool) or position < 0:
            raise ValueError("position must be a nonnegative integer")
        if prefill_batch is None and position + input_ids.numel() > self.config.max_position_embeddings:
            raise ValueError("request exceeds model context limit")
        cfg, shape = self.config, cache.shape
        if (shape.num_layers, shape.num_kv_heads, shape.head_dim) != (cfg.num_hidden_layers, cfg.num_key_value_heads, cfg.head_dim):
            raise ValueError("KV cache architecture mismatch")
        weight = self.model.embed_tokens.weight
        if cache.device != weight.device or cache.dtype != weight.dtype:
            raise ValueError("cache must match model device and dtype")
        if prefill_batch is not None or logits_rows is not None or position == 0 or input_ids.numel() > 1:
            from ..engine.batch import PrefillBatch

            if prefill_batch is None:
                if block_ids is None:
                    raise ValueError("prefill requires a block table")
                prefill_batch = PrefillBatch.from_sequences([input_ids], [block_ids], [position],
                    block_size=shape.block_size, num_blocks=shape.num_blocks, device=weight.device)
            elif not isinstance(prefill_batch, PrefillBatch) or input_ids is not prefill_batch.input_ids:
                raise ValueError("packed forward requires its PrefillBatch input_ids")
            return self._forward_prefill_batch(prefill_batch, cache, logits_rows=logits_rows)
        x = self.ops.embedding(weight, input_ids.to(weight.device))
        positions = torch.arange(position, position + x.shape[0], device=x.device).float()
        cos, sin = self._rope_inputs(positions, x.device, x.dtype)
        cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
        if x.shape[0] == 1 and position > 0 and block_ids is not None:
            # Single-token decode reads paged KV directly.
            self.ops.prepare_decode(cache, [list(block_ids)], [position + 1])
        for index, layer in enumerate(self.model.layers):
            x = layer(x, cos, sin, cache, block_ids, position, index)
        return self.lm_head(self.model.norm(x))

    def forward_prefill_batch(self, batch, cache, *, logits_rows=None):
        """Run packed query chunks while preserving Module forward hooks.

        The operator implementation decides whether packed queries read paged
        history directly (dandan) or fall back to per-request dense attention
        (reference), while projections and MLP stay packed.
        """
        from ..engine.batch import PrefillBatch

        if not isinstance(batch, PrefillBatch):
            raise ValueError("batch must be a PrefillBatch")
        return self(batch.input_ids, cache, prefill_batch=batch, logits_rows=logits_rows)

    def _forward_prefill_batch(self, batch, cache, *, logits_rows):
        cfg, weight = self.config, self.model.embed_tokens.weight
        batch.validate(block_size=cache.shape.block_size, num_blocks=cache.shape.num_blocks,
            device=weight.device, max_position_embeddings=cfg.max_position_embeddings, vocab_size=cfg.vocab_size)
        rows = None
        if logits_rows is not None:
            from ..engine.batch import _integers

            row_values = _integers(logits_rows, "logits_rows")
            if any(row < 0 or row >= batch.num_tokens for row in row_values):
                raise ValueError("logits_rows index is outside the packed query range")
            rows = torch.tensor(row_values, device=weight.device, dtype=torch.int64)
        x = self.ops.embedding(weight, batch.input_ids)
        cos, sin = self._rope_inputs(batch.positions.to(dtype=torch.float32), x.device, x.dtype)
        for index, layer in enumerate(self.model.layers):
            x = layer(x, cos, sin, cache, None, 0, index, prefill_batch=batch)
        if rows is not None:
            if rows.numel() == 0:
                return weight.new_empty((0, cfg.vocab_size))
            x = x.index_select(0, rows)
        return self.lm_head(self.model.norm(x))

    @torch.inference_mode()
    def forward_decode_batch(self, input_ids, cache, block_tables, positions):
        """Decode one token per request using one batched model step."""
        if input_ids.ndim != 1 or input_ids.dtype != torch.long or input_ids.numel() == 0:
            raise ValueError("input_ids must be a nonempty 1D int64 batch")
        if positions.ndim != 1 or positions.shape != input_ids.shape or positions.dtype != torch.long:
            raise ValueError("positions must be int64 with one value per request")
        if block_tables.ndim != 2 or block_tables.shape[0] != input_ids.shape[0]:
            raise ValueError("block_tables must be [batch, max_blocks]")
        # GPU-to-CPU metadata checks are useful on the public eager path but
        # are illegal during CUDA Graph capture. The graph bucket owns fixed
        # trusted buffers, so defer this validation until replay is complete.
        # This check is intentionally kept in Python because it is a cheap
        # local status query in PyTorch's CUDA wrapper. Avoid any tensor
        # reduction or `.item()` while capture is active.
        capturing = bool(input_ids.is_cuda and torch.cuda.is_current_stream_capturing())
        if not capturing and (bool((positions < 0).any()) or bool((positions + 1 > self.config.max_position_embeddings).any())):
            raise ValueError("decode positions exceed model context")
        cfg, shape = self.config, cache.shape
        if (shape.num_layers, shape.num_kv_heads, shape.head_dim) != (cfg.num_hidden_layers, cfg.num_key_value_heads, cfg.head_dim):
            raise ValueError("KV cache architecture mismatch")
        weight = self.model.embed_tokens.weight
        if cache.device != weight.device or cache.dtype != weight.dtype:
            raise ValueError("cache must match model device and dtype")
        x = self.ops.embedding(weight, input_ids.to(weight.device))
        if not capturing:
            # Paged-decode plans take validated CPU metadata; during capture the
            # graph bucket prepared a fixed plan outside the capture region.
            self.ops.prepare_decode(cache, block_tables, positions + 1)
        cos, sin = self._rope_inputs(positions.to(device=x.device, dtype=torch.float32), x.device, x.dtype)
        for index, layer in enumerate(self.model.layers):
            x = layer.forward_decode_batch(x, cos, sin, cache, block_tables, positions, index)
        return self.lm_head(self.model.norm(x))
