"""Text graph for Qwen3.6-35B-A3B and smaller models with the same topology."""

from collections.abc import Mapping
from dataclasses import dataclass, fields

import torch
from torch import nn

from ..cache.hybrid import HybridCache
from ..engine.batch import PrefillBatch, _integers
from ..ops import require_dandan_capability, resolve_ops, validate_dandan_runtime


@dataclass(frozen=True)
class Qwen36Config:
    vocab_size: int
    hidden_size: int
    layer_types: tuple[str, ...]
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    linear_num_key_heads: int
    linear_num_value_heads: int
    linear_key_head_dim: int
    linear_value_head_dim: int
    linear_conv_kernel_dim: int
    num_experts: int
    num_experts_per_tok: int
    moe_intermediate_size: int
    shared_expert_intermediate_size: int
    max_position_embeddings: int
    rope_theta: float = 10_000_000.0
    partial_rotary_factor: float = 0.25
    rms_norm_eps: float = 1e-6
    attention_bias: bool = False
    tie_word_embeddings: bool = False

    def __post_init__(self):
        object.__setattr__(self, "layer_types", tuple(self.layer_types))
        if set(self.layer_types) != {"linear_attention", "full_attention"}:
            raise ValueError("Qwen3.6 requires both GDN and full attention layers")
        sizes = [field.name for field in fields(self) if field.type is int]
        if any(type(getattr(self, name)) is not int or getattr(self, name) <= 0 for name in sizes):
            raise ValueError("Qwen3.6 dimensions and capacities must be positive integers")
        if self.num_attention_heads % self.num_key_value_heads or self.head_dim not in (64, 128, 256):
            raise ValueError("unsupported Qwen3.6 full attention geometry")
        if (self.linear_num_value_heads % self.linear_num_key_heads
                or self.linear_key_head_dim != self.linear_value_head_dim
                or self.linear_key_head_dim not in (64, 128)):
            raise ValueError("unsupported Qwen3.6 GDN head geometry")
        if self.linear_conv_kernel_dim < 2 or self.num_experts_per_tok > self.num_experts:
            raise ValueError("invalid Qwen3.6 convolution or expert geometry")
        if not 0 < self.partial_rotary_factor <= 1 or not 0 < self.rotary_dim <= self.head_dim or self.rotary_dim % 2:
            raise ValueError("rotary dimension must be positive, even and within the head")
        if self.rope_theta <= 0 or self.rms_norm_eps <= 0:
            raise ValueError("RoPE theta and norm epsilon must be positive")

    @classmethod
    def from_hf(cls, config):
        """Read a checkpoint's full config or its extracted text configuration."""
        raw = config if isinstance(config, Mapping) else config.to_dict()
        if raw.get("model_type") == "qwen3_5_moe":
            raw = raw.get("text_config", {})
        if raw.get("model_type") != "qwen3_5_moe_text":
            raise ValueError("expected a qwen3_5_moe text configuration")
        if raw.get("hidden_act", "silu") != "silu" or not raw.get("attn_output_gate", True):
            raise ValueError("Qwen3.6 graph requires SiLU and gated full attention")
        rope = raw.get("rope_parameters") or {}
        if rope.get("rope_type", "default") != "default":
            raise ValueError("Qwen3.6 text graph supports default partial RoPE")
        values = {field.name: raw[field.name] for field in fields(cls) if field.name in raw}
        values.update({key: rope[key] for key in ("rope_theta", "partial_rotary_factor") if key in rope})
        result = cls(**values)
        if raw.get("num_hidden_layers", len(result.layer_types)) != len(result.layer_types):
            raise ValueError("layer_types length does not match num_hidden_layers")
        return result

    @property
    def rotary_dim(self):
        return int(self.head_dim * self.partial_rotary_factor)

    @property
    def conv_dim(self):
        return (2 * self.linear_num_key_heads * self.linear_key_head_dim
                + self.linear_num_value_heads * self.linear_value_head_dim)


class ZeroCenteredNorm(nn.Module):
    def __init__(self, size, eps, ops):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(size))
        self.eps = eps
        self.ops = ops

    def forward(self, x):
        return self.ops.rms_norm_zero_centered(x, self.weight, self.eps)


class GatedNorm(nn.Module):
    def __init__(self, size, eps, ops):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size))
        self.eps = eps
        self.ops = ops

    def forward(self, x, gate):
        return self.ops.rms_norm_gated(x, gate, self.weight, self.eps)


class GatedAttention(nn.Module):
    def __init__(self, cfg, ops):
        super().__init__()
        self.cfg, self.ops = cfg, ops
        query_size = cfg.num_attention_heads * cfg.head_dim
        kv_size = cfg.num_key_value_heads * cfg.head_dim
        self.q_proj = ops.make_linear(cfg.hidden_size, 2 * query_size, bias=cfg.attention_bias)
        self.k_proj = ops.make_linear(cfg.hidden_size, kv_size, bias=cfg.attention_bias)
        self.v_proj = ops.make_linear(cfg.hidden_size, kv_size, bias=cfg.attention_bias)
        self.o_proj = ops.make_linear(query_size, cfg.hidden_size, bias=cfg.attention_bias)
        self.q_norm = ZeroCenteredNorm(cfg.head_dim, cfg.rms_norm_eps, ops)
        self.k_norm = ZeroCenteredNorm(cfg.head_dim, cfg.rms_norm_eps, ops)

    def forward(self, x, cache, layer, batch, cos, sin, *, decode):
        cfg = self.cfg
        # Checkpoint packs each head's Q immediately before that head's gate.
        q, gate = self.q_proj(x).reshape(-1, cfg.num_attention_heads, 2 * cfg.head_dim).chunk(2, dim=-1)
        k = self.k_proj(x).reshape(-1, cfg.num_key_value_heads, cfg.head_dim)
        v = self.v_proj(x).reshape_as(k)
        q, k = self.ops.rope(self.q_norm(q), self.k_norm(k), cos, sin,
                             layout="batch", rotary_dim=cfg.rotary_dim)
        self.ops.kv_write_slots(cache, layer, batch.slot_mapping, k, v)
        if decode:
            output = self.ops.attention_decode(q, cache, layer, batch.block_tables, batch.context_lens)
        else:
            output = self.ops.attention_prefill_batch(q, k, v, cache, layer, batch)
        return self.o_proj(self.ops.sigmoid_mul(output, gate).reshape(x.shape[0], -1))


class GatedDeltaNet(nn.Module):
    def __init__(self, cfg, ops):
        super().__init__()
        self.cfg, self.ops = cfg, ops
        hv, dv = cfg.linear_num_value_heads, cfg.linear_value_head_dim
        self.key_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim
        self.value_dim = hv * dv
        self.in_proj_qkv = ops.make_linear(cfg.hidden_size, cfg.conv_dim, bias=False)
        self.in_proj_z = ops.make_linear(cfg.hidden_size, self.value_dim, bias=False)
        self.in_proj_b = ops.make_linear(cfg.hidden_size, hv, bias=False)
        self.in_proj_a = ops.make_linear(cfg.hidden_size, hv, bias=False)
        self.out_proj = ops.make_linear(self.value_dim, cfg.hidden_size, bias=False)
        self.conv1d = nn.Conv1d(cfg.conv_dim, cfg.conv_dim, cfg.linear_conv_kernel_dim,
                                groups=cfg.conv_dim, bias=False)
        self.A_log = nn.Parameter(torch.zeros(hv, dtype=torch.float32))
        self.dt_bias = nn.Parameter(torch.ones(hv, dtype=torch.float32))
        self.norm = GatedNorm(dv, cfg.rms_norm_eps, ops)

    def _split_qkv(self, qkv):
        cfg = self.cfg
        q, k, v = qkv.split((self.key_dim, self.key_dim, self.value_dim), dim=-1)
        return (
            q.reshape(-1, cfg.linear_num_key_heads, cfg.linear_key_head_dim),
            k.reshape(-1, cfg.linear_num_key_heads, cfg.linear_key_head_dim),
            v.reshape(-1, cfg.linear_num_value_heads, cfg.linear_value_head_dim),
        )

    def _prefill(self, qkv, b, a, conv, recurrent, batch, slots):
        weight = self.conv1d.weight.squeeze(1)
        history_size = self.cfg.linear_conv_kernel_dim - 1
        outputs = []
        for index, slot in enumerate(slots):
            left, right = batch.query_offsets[index:index + 2]
            # The causal kernel already zero-pads a new sequence.
            history = history_size if batch.starts[index] else 0
            raw = qkv[left:right]
            if history:
                raw = torch.cat((conv[slot].transpose(0, 1), raw), dim=0)
            bounds = torch.tensor([0, raw.shape[0]], dtype=torch.int32, device=raw.device)
            convolved = self.ops.gdn_causal_conv(raw, weight, bounds)[history:]
            tail = raw[-history_size:]
            if tail.shape[0] < history_size:
                conv[slot].zero_()
            conv[slot, :, -tail.shape[0]:].copy_(tail.transpose(0, 1))
            q, k, v = self._split_qkv(convolved)
            output = self.ops.gdn_chunk_prefill(
                q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0),
                b[left:right].unsqueeze(0), a[left:right].unsqueeze(0),
                self.A_log, self.dt_bias, recurrent[slot:slot + 1],
            )
            outputs.append(output.squeeze(0))
        return torch.cat(outputs)

    def _decode_rows(self, qkv, b, a, conv, recurrent):
        q, k, v = self._split_qkv(self.ops.gdn_conv_update(qkv, conv, self.conv1d.weight.squeeze(1)))
        return self.ops.gdn_recurrent(q, k, v, b, a, self.A_log, self.dt_bias, recurrent)

    def _decode(self, qkv, b, a, conv, recurrent, slots, *, checkpoint=None):
        # A one-request slice shares storage. For arbitrary batch order gather
        # contiguous states once and write back after the two in-place calls.
        if isinstance(slots, slice):
            conv_rows, recurrent_rows = conv[slots], recurrent[slots]
        else:
            conv_rows = conv.index_select(0, slots)
            recurrent_rows = recurrent.index_select(0, slots)
        if checkpoint is None:
            output = self._decode_rows(qkv, b, a, conv_rows, recurrent_rows)
        else:
            # Both verification tokens advance the same request state in order.
            first = self._decode_rows(qkv[:1], b[:1], a[:1], conv_rows, recurrent_rows)
            conv_checkpoint, recurrent_checkpoint = checkpoint
            conv_checkpoint.copy_(conv_rows[0])
            recurrent_checkpoint.copy_(recurrent_rows[0])
            second = self._decode_rows(qkv[1:], b[1:], a[1:], conv_rows, recurrent_rows)
            output = torch.cat((first, second))
        if not isinstance(slots, slice):
            conv.index_copy_(0, slots, conv_rows)
            recurrent.index_copy_(0, slots, recurrent_rows)
        return output

    def forward(self, x, conv, recurrent, batch, slots, *, decode, checkpoint=None):
        qkv, b, a = self.in_proj_qkv(x), self.in_proj_b(x), self.in_proj_a(x)
        if decode or checkpoint is not None:
            output = self._decode(qkv, b, a, conv, recurrent, slots, checkpoint=checkpoint)
        else:
            output = self._prefill(qkv, b, a, conv, recurrent, batch, slots)
        output = self.norm(output, self.in_proj_z(x).reshape_as(output))
        return self.out_proj(output.reshape(x.shape[0], -1))


class RoutedExperts(nn.Module):
    def __init__(self, cfg, ops, *, manager=None, layer_index=0):
        super().__init__()
        self.ops = ops
        self.manager = manager
        self.layer_index = layer_index
        if manager is None:
            count, hidden, intermediate = cfg.num_experts, cfg.hidden_size, cfg.moe_intermediate_size
            self.gate_up_proj = nn.Parameter(torch.empty(count, 2 * intermediate, hidden))
            self.down_proj = nn.Parameter(torch.empty(count, hidden, intermediate))
            nn.init.normal_(self.gate_up_proj, std=0.02)
            nn.init.normal_(self.down_proj, std=0.02)

    def forward(self, x, ids, weights, *, independent=None):
        if self.manager is not None:
            if independent is not None:
                return self.manager.run(self.layer_index, x, ids, weights, independent=independent)
            return self.manager.run(self.layer_index, x, ids, weights)
        return self.ops.moe_ffn(x, self.gate_up_proj, self.down_proj, ids, weights)

    def can_overlap_decode(self, routes):
        return self.manager is not None and self.manager.can_overlap_decode(self.layer_index, routes)

    @property
    def fully_resident(self):
        return self.manager is not None and self.manager.is_layer_resident(self.layer_index)


class SharedExpert(nn.Module):
    def __init__(self, cfg, ops):
        super().__init__()
        self.ops = ops
        hidden, intermediate = cfg.hidden_size, cfg.shared_expert_intermediate_size
        self.gate_proj = ops.make_linear(hidden, intermediate, bias=False)
        self.up_proj = ops.make_linear(hidden, intermediate, bias=False)
        self.down_proj = ops.make_linear(intermediate, hidden, bias=False)

    def forward(self, x):
        return self.down_proj(self.ops.silu_and_mul(self.gate_proj(x), self.up_proj(x)))


class SparseMoE(nn.Module):
    def __init__(self, cfg, ops, *, manager=None, layer_index=0):
        super().__init__()
        self.ops, self.top_k = ops, cfg.num_experts_per_tok
        self.gate = ops.make_linear(cfg.hidden_size, cfg.num_experts, bias=False)
        self.experts = RoutedExperts(cfg, ops, manager=manager, layer_index=layer_index)
        self.shared_expert = SharedExpert(cfg, ops)
        self.shared_expert_gate = ops.make_linear(cfg.hidden_size, 1, bias=False)

    def forward(self, x, *, decode=False):
        ids, weights = self.route(x)
        if decode and self.experts.can_overlap_decode(ids.numel()):
            routed, shared = self.experts(x, ids, weights, independent=lambda: self.shared(x))
        else:
            routed, shared = self.experts(x, ids, weights), self.shared(x)
        return self.ops.residual_add(routed, shared)

    def route(self, x):
        return self.ops.moe_router_topk(self.gate(x), self.top_k)

    def shared(self, x):
        return self.ops.sigmoid_mul(self.shared_expert(x), self.shared_expert_gate(x))


class DecoderLayer(nn.Module):
    def __init__(self, cfg, ops, layer_type, cache_index, *, manager=None, moe_index=0):
        super().__init__()
        self.ops = ops
        self.cache_index = cache_index
        self.is_gdn = layer_type == "linear_attention"
        if self.is_gdn:
            self.linear_attn = GatedDeltaNet(cfg, ops)
        else:
            self.self_attn = GatedAttention(cfg, ops)
        self.input_layernorm = ZeroCenteredNorm(cfg.hidden_size, cfg.rms_norm_eps, ops)
        self.post_attention_layernorm = ZeroCenteredNorm(cfg.hidden_size, cfg.rms_norm_eps, ops)
        self.mlp = SparseMoE(cfg, ops, manager=manager, layer_index=moe_index)

    def attend(self, x, cache, batch, slots, cos, sin, *, decode, verification_state=None):
        normalized = self.input_layernorm(x)
        index = self.cache_index
        if self.is_gdn:
            checkpoint = None if verification_state is None else (verification_state[0][index],
                                                                  verification_state[1][index])
            mixed = self.linear_attn(normalized, cache.conv[index], cache.recurrent[index],
                                     batch, slots, decode=decode, checkpoint=checkpoint)
        else:
            mixed = self.self_attn(normalized, cache.kv, index, batch, cos, sin,
                                   decode=decode or verification_state is not None)
        return self.ops.residual_add(x, mixed)

    def forward(self, x, cache, batch, slots, cos, sin, *, decode, verification_state=None):
        x = self.attend(x, cache, batch, slots, cos, sin, decode=decode, verification_state=verification_state)
        expert_output = self.mlp(self.post_attention_layernorm(x), decode=decode or verification_state is not None)
        return self.ops.residual_add(x, expert_output)


class Qwen36Backbone(nn.Module):
    def __init__(self, cfg, ops, *, manager=None):
        super().__init__()
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        indices = {"linear_attention": 0, "full_attention": 0}
        layers = []
        for moe_index, layer_type in enumerate(cfg.layer_types):
            layers.append(DecoderLayer(cfg, ops, layer_type, indices[layer_type],
                                       manager=manager, moe_index=moe_index))
            indices[layer_type] += 1
        self.layers = nn.ModuleList(layers)
        self.norm = ZeroCenteredNorm(cfg.hidden_size, cfg.rms_norm_eps, ops)


def text_rope(cfg, positions, dtype):
    # All three mRoPE position axes coincide for pure text.
    inv_freq = 1.0 / (cfg.rope_theta ** (
        torch.arange(0, cfg.rotary_dim, 2, device=positions.device, dtype=torch.float32) / cfg.rotary_dim
    ))
    angles = positions[:, None].float() * inv_freq[None, :]
    return angles.cos().to(dtype), angles.sin().to(dtype)


class NativeQwen36(nn.Module):
    """BF16 eager text graph with explicit ownership of request state slots."""

    def __init__(self, config: Qwen36Config, *, ops_backend=None, expert_manager=None):
        super().__init__()
        self.config = config
        self.ops = resolve_ops(ops_backend)
        require_dandan_capability("qwen36", cuda=False)
        self.expert_manager = expert_manager
        self.mtp = None
        self.model = Qwen36Backbone(config, self.ops, manager=expert_manager)
        self.lm_head = self.ops.make_linear(config.hidden_size, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

    @classmethod
    def from_hf_model(cls, reference, *, ops_backend=None):
        """Reuse an already-loaded BF16 HF model's text weights for comparison."""
        config = Qwen36Config.from_hf(reference.config)
        backbone = getattr(reference.model, "language_model", reference.model)
        with torch.device("meta"):
            model = cls(config, ops_backend=ops_backend)
        model.model.load_state_dict(backbone.state_dict(), strict=True, assign=True)
        model.lm_head.load_state_dict(reference.lm_head.state_dict(), strict=True, assign=True)
        if config.tie_word_embeddings:
            model.lm_head.weight = model.model.embed_tokens.weight
        return model.eval()

    def create_cache(self, num_blocks, block_size, *, num_state_slots=1):
        weight = self.model.embed_tokens.weight
        if weight.dtype != torch.bfloat16:
            raise ValueError("Qwen3.6 eager graph requires BF16 weights and activations")
        if weight.is_cuda:
            validate_dandan_runtime(weight.device, weight.dtype)
        else:
            require_dandan_capability("dense", cuda=False)
        for mode in ("qwen36", "varlen", "decode"):
            require_dandan_capability(mode, cuda=weight.is_cuda)
        return HybridCache(self.config, num_blocks, block_size, num_state_slots,
                           device=weight.device, dtype=weight.dtype)

    def _make_batch(self, cache, sequences, tables, starts):
        return PrefillBatch.from_sequences(
            sequences, tables, starts, block_size=cache.kv.shape.block_size,
            num_blocks=cache.kv.shape.num_blocks, device=cache.kv.device,
        )

    def verification_logits(self, hidden):
        # The large vocabulary projection dispatches by row count. Use the
        # B=1 route for each row so BF16 ties resolve as in greedy decode.
        return torch.cat([self.lm_head(row) for row in hidden.split(1)])

    @torch.inference_mode()
    def forward(self, input_ids, cache, block_ids, position=0, *, state_slot=0, logits_rows=None,
                return_hidden=False, verification_state=None):
        if not isinstance(input_ids, torch.Tensor) or input_ids.ndim != 1 or input_ids.dtype != torch.long:
            raise ValueError("input_ids must be a 1D int64 tensor")
        if verification_state is not None and (position <= 0 or input_ids.numel() != 2):
            raise ValueError("MTP verification requires one pending token and one draft after prefill")
        batch = self._make_batch(cache, [input_ids], [block_ids], [position])
        return self._run(batch, cache, [state_slot], logits_rows,
                         decode=position > 0 and input_ids.numel() == 1,
                         return_hidden=return_hidden, verification_state=verification_state)

    @torch.inference_mode()
    def forward_prefill_batch(self, batch, cache, *, state_slots, logits_rows=None):
        return self._run(batch, cache, state_slots, logits_rows, decode=False)

    @torch.inference_mode()
    def forward_decode_batch(self, input_ids, cache, block_tables, positions, *, state_slots):
        if not isinstance(input_ids, torch.Tensor) or input_ids.ndim != 1 or input_ids.dtype != torch.long:
            raise ValueError("input_ids must be a 1D int64 tensor")
        sequences = [(token,) for token in input_ids.tolist()]
        batch = self._make_batch(cache, sequences, block_tables, positions)
        return self._run(batch, cache, state_slots, None, decode=True)

    def _run(self, batch, cache, state_slots, logits_rows, *, decode, return_hidden=False,
             verification_state=None):
        cfg = self.config
        weight = self.model.embed_tokens.weight
        if not isinstance(batch, PrefillBatch):
            raise ValueError("batch must be a PrefillBatch")
        if cache.config != cfg or cache.kv.device != weight.device or cache.kv.dtype != weight.dtype:
            raise ValueError("hybrid cache must match model configuration, device and dtype")
        batch.validate(block_size=cache.kv.shape.block_size, num_blocks=cache.kv.shape.num_blocks,
                       device=weight.device, max_position_embeddings=cfg.max_position_embeddings,
                       vocab_size=cfg.vocab_size)
        if logits_rows is not None:
            logits_rows = _integers(logits_rows, "logits_rows")
            if any(not 0 <= row < batch.num_tokens for row in logits_rows):
                raise ValueError("logits_rows index is outside the packed query range")
        ends = tuple(start + length for start, length in zip(batch.starts, batch.query_lengths))
        if decode:
            self.ops.prepare_decode(cache.kv, batch.block_ids, ends)
        elif verification_state is not None:
            # Each query reads the same physical pages through its own causal
            # length, using the same attention operator as ordinary decode.
            pages = batch.block_ids[0]
            self.ops.prepare_decode(cache.kv, (pages, pages), (ends[0] - 1, ends[0]))
        state_slots = cache.begin(state_slots, batch.starts, ends, batch.block_ids)
        slots = state_slots
        if decode or verification_state is not None:
            slots = (slice(state_slots[0], state_slots[0] + 1) if len(state_slots) == 1
                     else torch.tensor(state_slots, device=weight.device, dtype=torch.long))
        x = self.ops.embedding(weight, batch.input_ids)
        cos, sin = text_rope(cfg, batch.positions, x.dtype)
        for layer in self.model.layers:
            x = layer(x, cache, batch, slots, cos, sin, decode=decode, verification_state=verification_state)
        hidden = self.model.norm(x) if return_hidden else None
        if return_hidden:
            x = hidden
        if logits_rows is not None:
            x = x.index_select(0, torch.tensor(logits_rows, device=x.device, dtype=torch.long))
        if not return_hidden and x.shape[0]:
            x = self.model.norm(x)
        if not x.shape[0]:
            logits = x.new_empty((0, cfg.vocab_size))
        elif verification_state is not None:
            logits = self.verification_logits(x)
        else:
            logits = self.lm_head(x)
        cache.finish(state_slots, ends)
        return (logits, hidden) if return_hidden else logits
