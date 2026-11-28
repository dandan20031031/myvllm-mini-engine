"""INT4 routed experts with fixed GPU layers and a bounded LRU slot cache.

Expert weights live on the host packed in the library INT4 layout, keyed by
``(layer_id, expert_id)``. A small set of GPU slots holds the experts a layer
currently routes to; misses are staged through pinned host buffers and copied
on a dedicated stream. When a layer activates more experts than there are
slots, the packed rows are processed in rounds and combined once. All numeric
work goes through the operator surface; this module only owns storage, slot
residency and copy/compute ordering.

Small decode batches can look up and project resident experts in CUDA Graph
segments while a compact routing record is copied to the host for misses.
"""

from __future__ import annotations

from collections import OrderedDict, deque
from contextlib import contextmanager
from time import perf_counter

import torch


class ExpertOffloadManager:
    def __init__(self, ops, *, num_layers, num_experts, hidden_size, intermediate_size,
                 group_size=128, num_slots, device, profile=False, staging_batch_size=16,
                 resident_layers=(), overlap_decode=False):
        if num_slots <= 0 or num_experts <= 0 or num_layers <= 0:
            raise ValueError("expert, layer and slot counts must be positive")
        if group_size <= 0 or group_size % 8:
            raise ValueError("group_size must be a positive multiple of 8")
        if type(staging_batch_size) is not int or staging_batch_size <= 0:
            raise ValueError("staging_batch_size must be a positive integer")
        self.ops = ops
        self.num_layers = int(num_layers)
        self.num_experts = int(num_experts)
        self.hidden = int(hidden_size)
        self.inter = int(intermediate_size)
        self.group_size = int(group_size)
        self.num_slots = int(num_slots)
        self.staging_batch_size = min(staging_batch_size, self.num_slots, self.num_experts)
        self.device = torch.device(device)
        self.cuda = self.device.type == "cuda"
        # Keep the padded hit projection bounded to small decode batches.
        self._overlap_rows = min(self.num_slots, 32) if overlap_decode and self.cuda else 0
        layers = tuple(resident_layers)
        if any(type(layer) is not int or not 0 <= layer < self.num_layers for layer in layers):
            raise ValueError("resident expert layers must be valid zero-based layer indices")
        if len(layers) != len(set(layers)):
            raise ValueError("resident expert layers must be distinct")
        if layers and not self.cuda:
            raise ValueError("resident expert layers require CUDA")
        self.resident_layers = tuple(sorted(layers))
        self.resident_expert_slots = len(layers) * self.num_experts
        self._fixed_layer_starts = {layer: self.num_slots + index * self.num_experts
                                    for index, layer in enumerate(self.resident_layers)}
        self._fixed_slot_maps = {}
        h8, i8 = (self.hidden + 7) // 8, (self.inter + 7) // 8
        hg, ig = (self.hidden + group_size - 1) // group_size, (self.inter + group_size - 1) // group_size
        self._shapes = {
            "gu_packed": (2 * self.inter, h8), "gu_scales": (2 * self.inter, hg),
            "gu_zeros": (2 * self.inter, hg), "dn_packed": (self.hidden, i8),
            "dn_scales": (self.hidden, ig), "dn_zeros": (self.hidden, ig),
        }
        dtypes = {"gu_packed": torch.int32, "gu_scales": torch.float32, "gu_zeros": torch.int32,
                  "dn_packed": torch.int32, "dn_scales": torch.float32, "dn_zeros": torch.int32}
        self._components = {}
        row_words = 0
        for name, shape in self._shapes.items():
            words = shape[0] * shape[1]
            self._components[name] = (row_words, words, dtypes[name], shape)
            row_words += words
        # Keep all six components of an expert together for one host gather
        # and one DMA. Typed views preserve the slot-kernel weight layout.
        self._host_weights = torch.empty((self.num_layers, self.num_experts, row_words), dtype=torch.int32, device="cpu")
        self.host = self._weight_views(self._host_weights)
        # The LRU owns the first num_slots rows. Fixed layer weights occupy
        # a separate, immutable range in the same kernel-compatible tensors.
        total_slots = self.num_slots + self.resident_expert_slots
        self._empty_slot = total_slots
        allocated_slots = total_slots + bool(self._overlap_rows)
        self.slot = {name: torch.empty((allocated_slots,) + shape, dtype=dtypes[name],
                                       device=self.device)
                     for name, shape in self._shapes.items()}
        if self._overlap_rows:
            for tensor in self.slot.values():
                tensor[self._empty_slot].zero_()
        self._expert_bytes = row_words * self._host_weights.element_size()
        self.slot_owner = [None] * self.num_slots
        self._free_slots = deque(range(self.num_slots))
        self.resident = {}
        self.lru = OrderedDict()
        self.profile = profile
        self.reset_stats()
        self._staging = None
        self._device_staging = None
        self._round_host = self._round_device = self._round_host_ready = None
        if self.cuda:
            shape = (self.staging_batch_size, row_words)
            self._staging = tuple((torch.empty(shape, dtype=torch.int32, device="cpu", pin_memory=True), torch.cuda.Event())
                                  for _ in range(2))
            self._staging_index = 0
            self._device_staging = torch.empty(shape, dtype=torch.int32, device=self.device)
            self._device_views = self._weight_views(self._device_staging)
            # Per round: slot map (int32), offsets (int32), one alignment word,
            # and the miss slots for index_copy_ (int64).
            words = 4 * min(self.num_slots, self.num_experts) + 2
            self._round_host = torch.empty(words, dtype=torch.int32, device="cpu", pin_memory=True)
            self._round_device = torch.empty(words, dtype=torch.int32, device=self.device)
            self._round_host_ready = torch.cuda.Event()
            self.copy_stream = torch.cuda.Stream(device=self.device)
            self.copy_event = torch.cuda.Event()
            self.compute_event = torch.cuda.Event()
            self.copy_event.record(self.copy_stream)
            self.compute_event.record(torch.cuda.current_stream(self.device))
        if self._overlap_rows:
            self._slot_table = torch.empty(self.num_layers * self.num_experts, dtype=torch.int32,
                                           device=self.device)
            self._slot_table_dirty = True
            self._route_host = torch.empty(self._overlap_rows, dtype=torch.int32, pin_memory=True)
            self._route_gpu_ready = torch.cuda.Event()
            self._route_host_ready = torch.cuda.Event()
            self._route_rows = torch.arange(self._overlap_rows + 1, dtype=torch.int32, device=self.device)
            # Miss destinations and row indices (int64), per-row slots (int32),
            # then eviction + fill updates to the slot table (int64 / int32).
            words = 11 * self._overlap_rows + 1
            self._miss_host = torch.empty(words, dtype=torch.int32, pin_memory=True)
            self._miss_device = torch.empty_like(self._miss_host, device=self.device)
        self._closed = False

    def _weight_views(self, packed):
        return {name: packed.narrow(-1, offset, words).view(dtype).unflatten(-1, shape)
                for name, (offset, words, dtype, shape) in self._components.items()}

    def set_expert(self, layer, expert, *, gate_up, down):
        """Store one expert's packed INT4 tensors (packed, scales, zeros) on the host."""
        if self._closed:
            raise RuntimeError("expert offload manager is closed")
        if not (0 <= layer < self.num_layers and 0 <= expert < self.num_experts):
            raise ValueError("layer or expert index out of range")
        if layer in self._fixed_slot_maps:
            raise RuntimeError("resident expert weights are fixed after preload")
        for prefix, tensors in (("gu", gate_up), ("dn", down)):
            for suffix, tensor in zip(("packed", "scales", "zeros"), tensors):
                name = f"{prefix}_{suffix}"
                expected = self._shapes[name]
                dtype = self.host[name].dtype
                if tuple(tensor.shape) != expected or tensor.dtype != dtype:
                    raise ValueError(f"{name} must be {expected} {dtype}")
                self.host[name][layer, expert].copy_(tensor)

    def preload_resident_layers(self):
        """Upload the configured layers once after loading the CPU weights."""
        if self._closed:
            raise RuntimeError("expert offload manager is closed")
        for layer, first in self._fixed_layer_starts.items():
            if layer in self._fixed_slot_maps:
                continue
            for lo in range(0, self.num_experts, self.staging_batch_size):
                hi = min(lo + self.staging_batch_size, self.num_experts)
                for name, tensor in self.slot.items():
                    tensor[first + lo:first + hi].copy_(self.host[name][layer, lo:hi].contiguous())
            self._fixed_slot_maps[layer] = torch.arange(first, first + self.num_experts,
                                                        dtype=torch.int32, device=self.device)
        if self._fixed_slot_maps:
            torch.cuda.synchronize(self.device)

    def is_layer_resident(self, layer):
        return layer in self._fixed_layer_starts

    def can_overlap_decode(self, layer, rows):
        return 0 < rows <= self._overlap_rows and not self.is_layer_resident(layer)

    def _touch(self, slot):
        self.lru.move_to_end(slot)

    def _pick_victim(self, reserved):
        if self._free_slots:
            return self._free_slots.popleft()
        return next(slot for slot in self.lru if slot not in reserved)

    def _stage_round_metadata(self, slot_map, offsets, pending):
        count = len(slot_map)
        scatter_start = 2 * count + 2
        end = scatter_start + 2 * len(pending)
        with self._time_host("round_metadata_ms"):
            self._round_host_ready.synchronize()
            host = self._round_host
            host[:count].copy_(torch.tensor(slot_map, dtype=torch.int32, device="cpu"))
            host[count:scatter_start].copy_(torch.tensor([*offsets, 0], dtype=torch.int32, device="cpu"))
            if pending:
                host[scatter_start:end].view(torch.int64).copy_(
                    torch.tensor([slot for _, slot in pending], dtype=torch.int64, device="cpu"))
            self.copy_stream.wait_event(self.compute_event)
            with torch.cuda.stream(self.copy_stream):
                try:
                    self._round_device[:end].copy_(host[:end], non_blocking=True)
                finally:
                    self._round_host_ready.record(self.copy_stream)
        return (self._round_device[:count], self._round_device[count:scatter_start - 1],
                self._round_device[scatter_start:end].view(torch.int64))

    def _fill_slots(self, layer, pending, scatter_slots):
        if not self.cuda:
            for expert, slot in pending:
                for name in self._shapes:
                    self.slot[name][slot].copy_(self.host[name][layer, expert])
            return
        count = len(pending)
        staging, host_ready = self._staging[self._staging_index]
        self._staging_index ^= 1
        with self._time_host("staging_wait_ms"):
            host_ready.synchronize()
        with self._time_host("cpu_staging_ms"):
            if count == 1:
                staging[0].copy_(self._host_weights[layer, pending[0][0]])
            else:
                experts = torch.tensor([expert for expert, _ in pending], dtype=torch.long, device="cpu")
                torch.index_select(self._host_weights[layer], 0, experts, out=staging[:count])
        with torch.cuda.stream(self.copy_stream):
            try:
                with self._time_cuda("h2d_ms"):
                    self._device_staging[:count].copy_(staging[:count], non_blocking=True)
            finally:
                host_ready.record(self.copy_stream)
            if count == 1:
                slot = pending[0][1]
                for name, source in self._device_views.items():
                    self.slot[name][slot].copy_(source[0])
            else:
                for name, source in self._device_views.items():
                    self.slot[name].index_copy_(0, scatter_slots, source[:count])
        self.h2d_bytes += self._expert_bytes * count

    def _reserve_slots(self, layer, experts):
        reserved = {self.resident[(layer, expert)] for expert in experts if (layer, expert) in self.resident}
        pending, slot_map, evicted = [], [], []
        for expert in experts:
            slot = self.resident.get((layer, expert))
            if slot is None:
                slot = self._pick_victim(reserved)
                old = self.slot_owner[slot]
                if old is not None:
                    evicted.append(old)
                    del self.resident[old]
                    del self.lru[slot]
                    self.slot_owner[slot] = None
                reserved.add(slot)
                pending.append((expert, slot))
            else:
                self.hits += 1
            slot_map.append(slot)
        return slot_map, pending, evicted

    def _load_pending(self, layer, pending, scatter_slots):
        for start in range(0, len(pending), self.staging_batch_size):
            transfers = pending[start:start + self.staging_batch_size]
            scatter = scatter_slots[start:start + len(transfers)] if self.cuda else None
            self._fill_slots(layer, transfers, scatter)
            for expert, slot in transfers:
                key = (layer, expert)
                self.slot_owner[slot] = key
                self.resident[key] = slot
                self.lru[slot] = key
            self.misses += len(transfers)

    def _release_unfilled(self, pending):
        for _, slot in pending:
            if self.slot_owner[slot] is None:
                self._free_slots.append(slot)

    def _prepare_round(self, layer, experts, offsets):
        slot_map, pending, _ = self._reserve_slots(layer, experts)
        try:
            if self.cuda:
                device_slots, device_offsets, scatter_slots = self._stage_round_metadata(slot_map, offsets, pending)
            else:
                device_slots = torch.tensor(slot_map, dtype=torch.int32, device=self.device)
                device_offsets = torch.tensor(offsets, dtype=torch.int32, device=self.device)
                scatter_slots = None
            self._load_pending(layer, pending, scatter_slots)
        except BaseException:
            self._release_unfilled(pending)
            raise
        finally:
            # The GEMVs consume metadata and weights on the compute stream.
            # The next metadata H2D waits for their compute_event before reuse.
            if self.cuda:
                self.copy_event.record(self.copy_stream)
        for slot in slot_map:
            self._touch(slot)
        return device_slots, device_offsets

    def run(self, layer, x, expert_ids, routing_weights, *, independent=None):
        """Routed INT4 SwiGLU for one layer; returns BF16 [tokens, hidden]."""
        if self._closed:
            raise RuntimeError("expert offload manager is closed")
        tokens, top_k = expert_ids.shape
        if independent is not None:
            if x.dtype != torch.bfloat16 or not self.can_overlap_decode(layer, tokens * top_k):
                raise ValueError("overlapping expert dispatch requires a supported BF16 decode batch")
            return self._run_overlapped(layer, x, expert_ids, routing_weights, independent)
        if tokens == 0:
            return x
        if self.is_layer_resident(layer):
            slot_map = self._fixed_slot_maps.get(layer)
            if slot_map is None:
                raise RuntimeError("preload resident expert weights before generation")
            packed, offsets, gather_idx = self.ops.moe_permute(x, expert_ids, self.num_experts)
            projected = self._project_experts(packed, offsets, slot_map)
            return self.ops.moe_combine(projected, routing_weights.float(), gather_idx, top_k)
        if self._overlap_rows:
            self._slot_table_dirty = True
        with self._time_host("routing_metadata_ms"):
            packed, offsets, gather_idx = self.ops.moe_permute(x, expert_ids, self.num_experts)
            bounds = offsets.tolist()
            self.routing_readbacks += int(self.cuda)
            active_ids = [expert for expert in range(self.num_experts) if bounds[expert + 1] > bounds[expert]]
        projected = torch.empty(tokens * top_k, self.hidden, dtype=x.dtype, device=x.device)
        for start in range(0, len(active_ids), self.num_slots):
            experts = active_ids[start:start + self.num_slots]
            row_lo, row_hi = bounds[experts[0]], bounds[experts[-1] + 1]
            self.rounds += 1
            offsets = [0] + [bounds[expert + 1] - row_lo for expert in experts]
            slot_map, round_offsets = self._prepare_round(layer, experts, offsets)
            rows = packed[row_lo:row_hi]
            if self.cuda:
                torch.cuda.current_stream(self.device).wait_event(self.copy_event)
            try:
                with self._time_cuda("expert_compute_ms"):
                    projected[row_lo:row_hi] = self._project_experts(rows, round_offsets, slot_map)
            finally:
                if self.cuda:
                    self.compute_event.record(torch.cuda.current_stream(self.device))
        return self.ops.moe_combine(projected, routing_weights.float(), gather_idx, top_k)

    def prepare_slot_table(self):
        # The prefill/large-batch path still manages residency on the host.
        # Rebuild once when returning from it, then keep the GPU table updated
        # with only the evictions and fills of each small decode call.
        if not self._slot_table_dirty:
            return
        table = torch.full((self.num_layers * self.num_experts,), -1, dtype=torch.int32, device="cpu",
                           pin_memory=True)
        entries = [layer * self.num_experts + expert for layer, expert in self.resident]
        if entries:
            table[entries] = torch.tensor(list(self.resident.values()), dtype=torch.int32)
        self._slot_table.copy_(table, non_blocking=True)
        self._slot_table_dirty = False

    def _stage_miss_metadata(self, layer, pending, evicted, missing_rows, row_slots):
        destinations = [slot for _, slot in pending]
        invalidated = [old_layer * self.num_experts + expert for old_layer, expert in evicted]
        updated = [layer * self.num_experts + expert for expert, _ in pending]
        with self._time_host("round_metadata_ms"):
            cursor = 0
            buffers = []
            for values, dtype in ((destinations, torch.int64), (missing_rows, torch.int64),
                                  (invalidated + updated, torch.int64), (row_slots, torch.int32),
                                  ([-1] * len(evicted) + destinations, torch.int32)):
                end = cursor + len(values) * (2 if dtype == torch.int64 else 1)
                self._miss_host[cursor:end].view(dtype).numpy()[:] = values
                buffers.append(self._miss_device[cursor:end].view(dtype))
                cursor = end
            self._miss_device[:cursor].copy_(self._miss_host[:cursor], non_blocking=True)
        return buffers

    def lookup_decode_slots(self, layer, expert_ids):
        ids = expert_ids.reshape(-1).to(torch.int32)
        slots = self._slot_table.view(self.num_layers, self.num_experts)[layer].index_select(0, ids)
        hit = slots >= 0
        # Include hits for the host LRU, using one signed ID per route.
        # Expert offsets and lookup results never travel through the host.
        routes = torch.where(hit, ids, ids.bitwise_not())
        # Grouped W4A16 requires a valid slot for every row. Misses use a
        # zero slot here and are overwritten before the weighted combine.
        return routes, torch.where(hit, slots, self._empty_slot)

    def project_decode_hits(self, x, top_k, slots):
        row_count = slots.numel()
        rows = x[:, None, :].expand(-1, top_k, -1).reshape(row_count, self.hidden)
        projected = self._project_experts(rows, self._route_rows[:row_count + 1], slots)
        return rows, projected

    def _run_overlapped(self, layer, x, expert_ids, routing_weights, independent):
        tokens, top_k = expert_ids.shape
        row_count = tokens * top_k
        stream = torch.cuda.current_stream(self.device)
        self.prepare_slot_table()
        with self._time_host("routing_metadata_ms"):
            routes, slots = self.lookup_decode_slots(layer, expert_ids)
            self._route_gpu_ready.record(stream)
            with torch.cuda.stream(self.copy_stream):
                self.copy_stream.wait_event(self._route_gpu_ready)
                self._route_host[:row_count].copy_(routes, non_blocking=True)
                self._route_host_ready.record(self.copy_stream)
            routes.record_stream(self.copy_stream)

        side_output = independent()
        with self._time_cuda("expert_compute_ms"):
            rows, projected = self.project_decode_hits(x, top_k, slots)
        output = self.finish_decode(layer, rows, projected, routing_weights,
                                    self._route_host, self._route_host_ready)
        return output, side_output

    def finish_decode(self, layer, rows, projected, routing_weights, host_routes, route_ready):
        row_count = routing_weights.numel()
        offsets = self._route_rows[:row_count + 1]
        stream = torch.cuda.current_stream(self.device)
        self.routing_readbacks += 1
        with self._time_host("routing_metadata_ms"):
            route_ready.synchronize()
            routes = host_routes[:row_count].tolist()
            experts = sorted({route if route >= 0 else ~route for route in routes})
            slot_map, pending, evicted = self._reserve_slots(layer, experts)
        self.rounds += 1
        if pending:
            by_expert = dict(pending)
            missing_rows = [row for row, route in enumerate(routes) if route < 0]
            row_slots = [by_expert[~routes[row]] for row in missing_rows]
            try:
                with torch.cuda.stream(self.copy_stream):
                    # _reserve_slots excludes all live hits from eviction, so
                    # these writes can run alongside the hit projection.
                    scatter, indices, keys, miss_slots, updated = self._stage_miss_metadata(
                        layer, pending, evicted, missing_rows, row_slots)
                    self._load_pending(layer, pending, scatter)
                    self._slot_table.index_copy_(0, keys, updated)
            except BaseException:
                self._slot_table_dirty = True
                self._release_unfilled(pending)
                raise
            finally:
                self.copy_event.record(self.copy_stream)
                stream.wait_event(self.copy_event)
            with self._time_cuda("expert_compute_ms"):
                missed = self._project_experts(rows.index_select(0, indices),
                                               offsets[:len(missing_rows) + 1], miss_slots)
                projected.index_copy_(0, indices, missed)
        for slot in slot_map:
            self._touch(slot)
        self.compute_event.record(stream)
        top_k = routing_weights.shape[1]
        return self.ops.moe_combine(projected, routing_weights.float(), offsets[:-1], top_k)

    def _project_experts(self, rows, offsets, slot_map):
        gate_up = self.ops.grouped_gemm_w4a16(
            rows, self.slot["gu_packed"], self.slot["gu_scales"], self.slot["gu_zeros"],
            offsets, slot_map, group_size=self.group_size)
        gate, up = gate_up.chunk(2, dim=-1)
        activation = self.ops.silu_and_mul(gate, up)
        return self.ops.grouped_gemm_w4a16(
            activation, self.slot["dn_packed"], self.slot["dn_scales"], self.slot["dn_zeros"],
            offsets, slot_map, group_size=self.group_size)

    @contextmanager
    def _time_host(self, name):
        if not self.profile:
            yield
            return
        start = perf_counter()
        try:
            yield
        finally:
            self._timings[name] += (perf_counter() - start) * 1000

    @contextmanager
    def _time_cuda(self, name):
        if not (self.profile and self.cuda):
            yield
            return
        stream = torch.cuda.current_stream(self.device)
        start = stream.record_event(torch.cuda.Event(enable_timing=True))
        try:
            yield
        finally:
            end = stream.record_event(torch.cuda.Event(enable_timing=True))
            self._timing_events.append((name, start, end))

    def reset_stats(self):
        self.hits = self.misses = self.h2d_bytes = self.rounds = self.routing_readbacks = 0
        self._timings = dict.fromkeys(("routing_metadata_ms", "round_metadata_ms", "staging_wait_ms",
                                      "cpu_staging_ms", "h2d_ms", "expert_compute_ms"), 0.0)
        self._timing_events = []

    def stats(self):
        stats = {"hits": self.hits, "misses": self.misses, "h2d_bytes": self.h2d_bytes,
                 "rounds": self.rounds, "num_slots": self.num_slots, "staging_batch_size": self.staging_batch_size,
                 "routing_readbacks": self.routing_readbacks, "resident_layers": list(self.resident_layers),
                 "resident_expert_slots": self.resident_expert_slots}
        if self.profile:
            if self._timing_events:
                torch.cuda.synchronize(self.device)
                for name, start, end in self._timing_events:
                    self._timings[name] += start.elapsed_time(end)
                self._timing_events.clear()
            stats["timing"] = self._timings.copy()
        return stats

    def clear_residency(self):
        """Invalidate cached experts after all queued GPU users have finished."""
        if self._closed:
            raise RuntimeError("expert offload manager is closed")
        if self.cuda:
            torch.cuda.synchronize(self.device)
        if self._overlap_rows:
            self._slot_table_dirty = True
        self.resident.clear()
        self.lru.clear()
        self.slot_owner = [None] * self.num_slots
        self._free_slots = deque(range(self.num_slots))

    def close(self):
        if self._closed:
            return
        self.clear_residency()
        if self.cuda:
            self.copy_stream = self.copy_event = self.compute_event = None
        self._timing_events.clear()
        self.host.clear()
        self._host_weights = None
        self._fixed_slot_maps.clear()
        self.slot.clear()
        self._staging = None
        self._device_staging = None
        self._device_views = {}
        self._round_host = self._round_device = self._round_host_ready = None
        if self._overlap_rows:
            self._slot_table = self._route_rows = self._route_host = None
            self._route_gpu_ready = self._route_host_ready = None
            self._miss_host = self._miss_device = None
        self._closed = True
