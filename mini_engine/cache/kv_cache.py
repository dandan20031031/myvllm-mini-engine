"""Physical KV tensors; page ownership is managed by BlockManager.

KV scatter is cache data movement owned by the engine: the compute library
(dandan_ops) explicitly leaves allocation, ownership and writes to the engine.
The copy uses slot indices into the flattened page tensor, so no custom CUDA
kernel is required and the layout stays ``[layer, page, block_size, kv_head,
head_dim]``.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class KVCacheShape:
    num_layers: int
    num_blocks: int
    block_size: int
    num_kv_heads: int
    head_dim: int


class KVCachePool:
    """Preallocated key/value tensors indexed by physical block id."""

    def __init__(
        self,
        num_layers: int,
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_dim: int,
        *,
        dtype: torch.dtype = torch.bfloat16,
        device: str | torch.device = "cpu",
    ):
        values = (num_layers, num_blocks, block_size, num_kv_heads, head_dim)
        if any(value <= 0 for value in values):
            raise ValueError("all KV cache dimensions must be positive")
        self.shape = KVCacheShape(*values)
        self.dtype = dtype
        self.device = torch.device(device)
        self.key = torch.empty(values, dtype=dtype, device=self.device)
        self.value = torch.empty_like(self.key)
        # Optional compute-library metadata (paged decode plan), managed by ops.
        self.attention_plan = None

    @property
    def numel(self) -> int:
        return self.key.numel() * 2

    @property
    def memory_bytes(self) -> int:
        return self.numel * self.key.element_size()

    def _capturing(self) -> bool:
        # Device-to-host metadata checks are illegal inside CUDA Graph capture.
        return self.device.type == "cuda" and torch.cuda.is_current_stream_capturing()

    def _block_ids(self, block_ids):
        ids = torch.as_tensor(block_ids, dtype=torch.long, device=self.device).flatten()
        if not self._capturing() and ids.numel() and bool(((ids < 0) | (ids >= self.shape.num_blocks)).any()):
            raise IndexError("physical block id out of range")
        return ids

    def clear(self, block_ids: list[int] | tuple[int, ...] | None = None) -> None:
        """Zero all blocks or only blocks returned to the allocator."""
        if block_ids is None:
            self.key.zero_()
            self.value.zero_()
            return
        if not block_ids:
            return
        ids = self._block_ids(block_ids)
        self.key.index_fill_(1, ids, 0)
        self.value.index_fill_(1, ids, 0)

    def _flat(self, layer):
        shape = self.shape
        return (self.key[layer].view(-1, shape.num_kv_heads, shape.head_dim),
                self.value[layer].view(-1, shape.num_kv_heads, shape.head_dim))

    def _slots(self, block_ids, token_offset, count):
        block_size = self.shape.block_size
        ids = self._block_ids(block_ids)
        positions = torch.arange(token_offset, token_offset + count, device=self.device)
        pages = positions // block_size
        if not self._capturing() and positions.numel() and int(pages[-1]) >= ids.numel():
            raise ValueError("write exceeds supplied block table capacity")
        return ids[pages] * block_size + positions % block_size

    def _check_inputs(self, layer, key, value):
        if key.shape != value.shape or key.ndim != 3:
            raise ValueError("key and value must both have shape [tokens, kv_heads, head_dim]")
        shape = self.shape
        if key.shape[1:] != (shape.num_kv_heads, shape.head_dim):
            raise ValueError("KV tensor shape does not match cache configuration")
        if layer < 0 or layer >= shape.num_layers:
            raise IndexError("layer out of range")
        if key.device != self.device or value.device != self.device:
            raise ValueError("KV tensors must be on the cache device")
        if key.dtype != self.dtype or value.dtype != self.dtype:
            raise ValueError("KV tensors must match cache dtype")

    def write_slots(self, layer, slots, key, value) -> None:
        """Scatter K/V rows into flattened physical slots."""
        self._check_inputs(layer, key, value)
        slots = torch.as_tensor(slots, dtype=torch.long, device=self.device).flatten()
        if slots.numel() != key.shape[0]:
            raise ValueError("slot count must match the number of KV rows")
        k_flat, v_flat = self._flat(layer)
        k_flat.index_copy_(0, slots, key)
        v_flat.index_copy_(0, slots, value)

    def write(self, layer, block_ids, token_offset, key, value) -> None:
        """Write a contiguous logical token range into a physical block table."""
        if token_offset < 0:
            raise ValueError("token_offset cannot be negative")
        self.write_slots(layer, self._slots(block_ids, token_offset, key.shape[0]), key, value)

    def write_cuda(self, layer, block_ids, token_offset, key, value, *, validate=True) -> None:
        """Compatibility alias; the slot scatter works on CPU and CUDA."""
        self.write(layer, block_ids, token_offset, key, value)

    def write_batch(self, layer, block_tables, positions, key, value) -> None:
        """One decode row per request: scatter each row's next KV entry."""
        tables = torch.as_tensor(block_tables, dtype=torch.long, device=self.device)
        if tables.ndim != 2 or tables.shape[0] != key.shape[0]:
            raise ValueError("block_tables must be [batch, max_blocks] with one row per KV row")
        self._check_inputs(layer, key, value)
        positions = torch.as_tensor(positions, dtype=torch.long, device=self.device).flatten()
        if positions.numel() != key.shape[0]:
            raise ValueError("positions must have one value per KV row")
        block_size = self.shape.block_size
        pages = positions // block_size
        if not self._capturing():
            if bool((positions < 0).any()) or bool((pages >= tables.shape[1]).any()):
                raise ValueError("position must be nonnegative and fit the block table width")
        rows = torch.arange(tables.shape[0], device=self.device)
        slots = tables[rows, pages] * block_size + positions % block_size
        self.write_slots(layer, slots, key, value)

    def gather(self, layer, block_ids, token_count: int):
        """Gather the logical prefix represented by a block table."""
        if token_count < 0:
            raise ValueError("token_count cannot be negative")
        if layer < 0 or layer >= self.shape.num_layers:
            raise IndexError("layer out of range")
        ids = self._block_ids(block_ids)
        if token_count > ids.numel() * self.shape.block_size:
            raise ValueError("token_count exceeds supplied block table capacity")
        if token_count == 0:
            empty_shape = (0, self.shape.num_kv_heads, self.shape.head_dim)
            return (torch.empty(empty_shape, dtype=self.dtype, device=self.device),) * 2
        return self._gather_blocks(layer, ids, token_count)

    def _gather_prefill(self, layer, batch, row):
        """Read the validated device page table created for this prefill batch."""
        token_count = batch.starts[row] + batch.query_lengths[row]
        used_pages = (token_count + batch.block_size - 1) // batch.block_size
        return self._gather_blocks(layer, batch.block_tables[row, :used_pages], token_count)

    def _gather_blocks(self, layer, ids, token_count):
        key = self.key[layer, ids].flatten(0, 1)[:token_count]
        value = self.value[layer, ids].flatten(0, 1)[:token_count]
        return key, value
