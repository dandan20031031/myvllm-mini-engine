"""Single-layer Qwen3.6 MTP predictor with its own paged attention cache."""

import torch
from torch import nn

from ..cache.kv_cache import KVCachePool
from ..engine.batch import PrefillBatch
from .native_qwen36 import DecoderLayer, ZeroCenteredNorm, text_rope


class Qwen36MTP(nn.Module):
    def __init__(self, config, ops):
        super().__init__()
        self.config, self.ops = config, ops
        hidden, eps = config.hidden_size, config.rms_norm_eps
        self.pre_fc_norm_embedding = ZeroCenteredNorm(hidden, eps, ops)
        self.pre_fc_norm_hidden = ZeroCenteredNorm(hidden, eps, ops)
        self.fc = ops.make_linear(2 * hidden, hidden, bias=False)
        self.layers = nn.ModuleList([DecoderLayer(config, ops, "full_attention", 0)])
        self.norm = ZeroCenteredNorm(hidden, eps, ops)

    def create_cache(self, target_cache):
        shape = target_cache.kv.shape
        return KVCachePool(1, shape.num_blocks, shape.block_size, shape.num_kv_heads, shape.head_dim,
                           device=target_cache.device, dtype=target_cache.kv.dtype)

    @torch.inference_mode()
    def forward(self, tokens, hidden, position, blocks, cache, target):
        # At MTP position i pair target hidden[i] with the known token[i + 1].
        batch = PrefillBatch.from_sequences([tokens], [blocks], [position],
                                           block_size=cache.shape.block_size,
                                           num_blocks=cache.shape.num_blocks, device=cache.device)
        embedding = self.ops.embedding(target.model.embed_tokens.weight, batch.input_ids)
        x = self.fc(torch.cat((self.pre_fc_norm_embedding(embedding), self.pre_fc_norm_hidden(hidden)), dim=-1))
        cos, sin = text_rope(self.config, batch.positions, x.dtype)
        decode = position > 0 and batch.num_tokens == 1
        if decode:
            self.ops.prepare_decode(cache, batch.block_ids, (position + 1,))
        layer = self.layers[0]
        attention = layer.self_attn(layer.input_layernorm(x), cache, 0, batch, cos, sin, decode=decode)
        # Only the last row drafts a token. Earlier rows only populate KV;
        # the attention is the sole component with cross-position state.
        x = self.ops.residual_add(x[-1:], attention[-1:])
        x = self.ops.residual_add(x, layer.mlp(layer.post_attention_layernorm(x)))
        return target.lm_head(self.norm(x))
