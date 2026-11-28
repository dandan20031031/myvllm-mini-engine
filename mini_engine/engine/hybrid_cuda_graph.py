"""Bucketed hybrid decode with eager routed expert offload between graphs."""

from copy import copy
from types import SimpleNamespace

import torch

from .cuda_graph import DecodeGraphBucket, DecodeGraphManager


class HybridDecodeGraphBucket(DecodeGraphBucket):
    def __init__(self, model, cache, shape, scratch_slots, *, padding_block_ids, capture_sampling, verify_mtp=False):
        # Each bucket keeps its own fixed-address paged plan, including while
        # eager decode and other buckets use the same physical KV tensors.
        kv = copy(cache.kv)
        kv.attention_plan = None
        super().__init__(model, kv, shape.batch_size, shape.max_blocks,
                         padding_block_ids=padding_block_ids, capture_sampling=capture_sampling)
        self.hybrid_cache = cache
        self.graph_cache = SimpleNamespace(kv=kv, conv=cache.conv, recurrent=cache.recurrent)
        self.scratch_slots = scratch_slots[:shape.batch_size]
        self.routed = cache.conv.new_zeros((shape.batch_size, model.config.hidden_size))
        self._host_slots = torch.empty((2, shape.batch_size), dtype=torch.long, pin_memory=True)
        self._device_slots = torch.empty_like(self._host_slots, device=self.device)
        self.state_slots, kv_slots = self._device_slots.unbind(0)
        self.batch = SimpleNamespace(slot_mapping=kv_slots, block_tables=self.block_tables, context_lens=None)
        self.segments = ()
        self.replay_count = 0
        self.capture_ms = 0.0
        self.hidden = None
        self._route_stream = self._route_host = None
        self.verification_state = cache.verification_checkpoint(0) if verify_mtp else None

    def _stage(self, tokens, positions, rows, slots):
        changed = self._stage_metadata(tokens, positions, rows)
        active = len(tokens)
        block_size = self.cache.shape.block_size
        for i in range(self.shape.batch_size):
            if i < active:
                position = positions[i]
                self._host_slots[0, i] = slots[i]
                self._host_slots[1, i] = rows[i][position // block_size] * block_size + position % block_size
            else:
                self._host_slots[0, i] = self.scratch_slots[i]
                self._host_slots[1, i] = self._padding_host_ids[i] * block_size
        self._prepare_plan(self.host_block_tables.tolist(),
                           [p + 1 for p in positions] + [1] * (self.shape.batch_size - active))
        self._token_metadata.copy_(self._host_token_metadata, non_blocking=True)
        self._device_slots.copy_(self._host_slots, non_blocking=True)
        if changed:
            self.block_tables.copy_(self.host_block_tables, non_blocking=True)
        self._metadata_h2d_done.record(torch.cuda.current_stream(self.device))
        self._metadata_h2d_pending = True

    def _merge(self, prepared):
        residual, _, _, _, shared = prepared
        return self.ops.residual_add(residual, self.ops.residual_add(self.routed, shared))

    def _start_segment(self, resident_layers, previous, rotary):
        if previous is None:
            from ..model.native_qwen36 import text_rope

            x = self.ops.embedding(self.model.model.embed_tokens.weight, self.input_ids)
            rotary = text_rope(self.model.config, self.positions, x.dtype)
        else:
            x = self._merge(previous)
        verify = self.verification_state is not None
        slots = self.state_slots[:1] if verify else self.state_slots
        for layer in resident_layers:
            x = layer(x, self.graph_cache, self.batch, slots, *rotary, decode=not verify,
                      verification_state=self.verification_state)
        return x, rotary

    def _prepare_offload(self, layer, x, rotary):
        verify = self.verification_state is not None
        state_slots = self.state_slots[:1] if verify else self.state_slots
        residual = layer.attend(x, self.graph_cache, self.batch, state_slots, *rotary,
                                decode=not verify, verification_state=self.verification_state)
        expert_input = layer.post_attention_layernorm(residual)
        ids, weights = layer.mlp.route(expert_input)
        return residual, expert_input, ids, weights

    def _capture_hits(self, mlp, x, ids, ready):
        experts = mlp.experts
        manager = experts.manager
        routes, slots = manager.lookup_decode_slots(experts.layer_index, ids)
        compute = torch.cuda.current_stream(self.device)
        self._route_stream.wait_stream(compute)
        with torch.cuda.stream(self._route_stream):
            self._route_host.copy_(routes, non_blocking=True)
            ready.record()
        rows, projected = manager.project_decode_hits(x, mlp.top_k, slots)
        shared = mlp.shared(x)
        compute.wait_stream(self._route_stream)
        return shared, (rows, projected, ready)

    def _output(self, x):
        hidden = self.model.model.norm(x)
        if self.verification_state is not None:
            logits = self.model.verification_logits(hidden)
            return logits, logits.argmax(dim=-1), hidden
        logits = self.model.lm_head(hidden)
        sampled = self.ops.sample(logits, 0.0, 0, 1.0) if self.capture_sampling else None
        return logits, sampled, None

    @torch.inference_mode()
    def capture(self, *, warmup=1):
        if self.captured:
            return
        if warmup < 0 or self._padding_host_ids is None:
            raise ValueError("hybrid graph capture requires scratch pages and nonnegative warmup")
        with torch.cuda.device(self.device):
            self._execution_stream()
            if self.verification_state is None:
                self._stage([], [], [], [])
            else:
                width = (2 + self.cache.shape.block_size - 1) // self.cache.shape.block_size
                pages = self._padding_host_ids[:width]
                self._stage([0, 0], [0, 1], [pages, pages], self.scratch_slots * 2)
            layers = tuple(self.model.model.layers)
            # Only offloaded layers suspend replay for CPU slot management.
            # Consecutive resident layers execute with the next Graph segment.
            groups = []
            start = 0
            for index, layer in enumerate(layers):
                if not layer.mlp.experts.fully_resident:
                    groups.append((layers[start:index], layer))
                    start = index + 1
            tail = layers[start:]
            for _ in range(warmup):
                prepared = rotary = None
                for resident, layer in groups:
                    x, rotary = self._start_segment(resident, prepared, rotary)
                    setup = self._prepare_offload(layer, x, rotary)
                    prepared = (*setup, layer.mlp.shared(setup[1]))
                x, _ = self._start_segment(tail, prepared, rotary)
                self._output(x)
            # These segments always replay in capture order on one worker.
            # A private pool per bucket permits reuse between its segments.
            pool = torch.cuda.graph_pool_handle()
            prepared = rotary = None
            segments = []
            for resident, layer in groups:
                graph = torch.cuda.CUDAGraph()
                routes = self.shape.batch_size * layer.mlp.top_k
                overlap = layer.mlp.experts.can_overlap_decode(routes)
                if overlap and self._route_stream is None:
                    self._route_stream = torch.cuda.Stream(device=self.device)
                    self._route_host = torch.empty(routes, dtype=torch.int32, pin_memory=True)
                ready = torch.cuda.Event(external=True) if overlap else None
                with torch.cuda.graph(graph, pool=pool):
                    x, rotary = self._start_segment(resident, prepared, rotary)
                    setup = self._prepare_offload(layer, x, rotary)
                    if ready is None:
                        shared, hit_state = layer.mlp.shared(setup[1]), None
                    else:
                        shared, hit_state = self._capture_hits(layer.mlp, setup[1], setup[2], ready)
                    prepared = (*setup, shared)
                segments.append((graph, layer.mlp.experts, prepared, hit_state))
            output = torch.cuda.CUDAGraph()
            with torch.cuda.graph(output, pool=pool):
                x, _ = self._start_segment(tail, prepared, rotary)
                logits, sampled, hidden = self._output(x)
            self.segments = tuple(segments)
            self.logits, self.sampled_token_ids, self.hidden = logits, sampled, hidden
            self.graph = output

    def replay(self, *args, **kwargs):
        raise ValueError("hybrid decode requires replay_metadata with request state slots")

    def _validate_rows(self, tokens, positions, block_tables):
        if not self.captured:
            raise RuntimeError("hybrid graph bucket has not been captured")
        active = self.validate_metadata(tokens, positions, block_tables,
                                        batch_size=self.shape.batch_size, max_blocks=self.shape.max_blocks)
        self._validate_metadata_limits(tokens, positions, block_tables)
        scratch_pages = set(self._padding_host_ids)
        for row in block_tables:
            pages = [page for page in row if page >= 0]
            if scratch_pages.intersection(pages) or len(set(pages)) != len(pages):
                raise ValueError("active block tables require distinct request pages outside graph scratch")
        return active

    def _replay_segments(self, active):
        for graph, experts, (_, x, ids, weights, _), hit_state in self.segments:
            if hit_state is not None:
                experts.manager.prepare_slot_table()
            graph.replay()
            if hit_state is not None:
                rows, projected, ready = hit_state
                row_count = active * ids.shape[1]
                routed = experts.manager.finish_decode(experts.layer_index, rows[:row_count],
                                                        projected[:row_count], weights[:active],
                                                        self._route_host, ready)
            else:
                routed = experts(x[:active], ids[:active], weights[:active])
            self.routed[:active].copy_(routed)
        self.graph.replay()
        self.replay_count += 1

    @torch.inference_mode()
    def replay_metadata(self, tokens, positions, block_tables, *, state_slots, sample=False):
        if self.verification_state is not None:
            raise ValueError("MTP verification uses verify instead of replay_metadata")
        if sample and not self.capture_sampling:
            raise ValueError("sample=True requires captured sampling")
        active = self._validate_rows(tokens, positions, block_tables)
        ends = [position + 1 for position in positions]
        self._execution_stream()
        slots = self.hybrid_cache.begin(state_slots, positions, ends, block_tables)
        self._stage(tokens, positions, block_tables, slots)
        self._replay_segments(active)
        self.hybrid_cache.finish(slots, ends)
        return self.sampled_token_ids[:active] if sample else self.logits[:active]

    @torch.inference_mode()
    def verify(self, tokens, position, block_ids):
        """Verify two consecutive positions with one request's GDN slot."""
        if self.verification_state is None or len(tokens) != 2:
            raise ValueError("MTP graph verification requires one pending token and one draft")
        positions = [position, position + 1]
        tables = [block_ids, block_ids]
        self._validate_rows(tokens, positions, tables)
        self._execution_stream()
        slots = self.hybrid_cache.begin((0,), (position,), (position + 2,), (block_ids,))
        self._stage(tokens, positions, tables, slots * 2)
        self._replay_segments(2)
        self.hybrid_cache.finish(slots, (position + 2,))
        return self.sampled_token_ids, self.hidden, self.verification_state

    def retire(self):
        self.graph = self.logits = self.sampled_token_ids = self.hidden = None
        self.verification_state = None
        self.segments = ()
        self._route_stream = self._route_host = None


class HybridDecodeGraphManager(DecodeGraphManager):
    def __init__(self, model, cache, *, batch_sizes, block_buckets, max_cached_buckets=4, verify_mtp=False):
        if cache.device.type != "cuda":
            raise ValueError("hybrid CUDA Graph requires a CUDA cache")
        if max_cached_buckets <= 0:
            raise ValueError("max_cached_buckets must be positive")
        super().__init__(model, cache, batch_sizes=batch_sizes, block_buckets=block_buckets,
                         capture_sampling=True)
        if verify_mtp and self.batch_sizes != (2,):
            raise ValueError("MTP verification graph requires a two-position bucket")
        self.verify_mtp = verify_mtp
        self.scratch_slots = cache.reserve_graph_slots(1 if verify_mtp else max(self.batch_sizes))
        self.max_cached_buckets = max_cached_buckets

    def _new_bucket(self, shape, padding_block_ids):
        return HybridDecodeGraphBucket(self.model, self.cache, shape, self.scratch_slots,
                                       padding_block_ids=padding_block_ids, capture_sampling=self.capture_sampling,
                                       verify_mtp=self.verify_mtp)

    def get(self, batch_size, max_blocks, *, padding_block_ids=None):
        shape = self.shape_for(batch_size, max_blocks)
        if shape not in self.buckets and len(self.buckets) == self.max_cached_buckets:
            torch.cuda.synchronize(self.cache.device)
            self.buckets.pop(next(iter(self.buckets))).retire()
        bucket = super().get(batch_size, max_blocks, padding_block_ids=padding_block_ids)
        self.buckets[shape] = self.buckets.pop(shape)
        return bucket
