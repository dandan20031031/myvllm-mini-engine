"""Paged attention and request-scoped Gated DeltaNet state."""

import torch

from ..engine.batch import _integers
from .kv_cache import KVCachePool


class HybridCache:
    """Fixed request slots with exclusive ownership of their written KV pages."""

    def __init__(self, config, num_blocks, block_size, num_state_slots, *, device, dtype):
        if type(num_state_slots) is not int or num_state_slots <= 0:
            raise ValueError("num_state_slots must be a positive integer")
        self.config = config
        self.kv = KVCachePool(
            config.layer_types.count("full_attention"), num_blocks, block_size,
            config.num_key_value_heads, config.head_dim, device=device, dtype=dtype,
        )
        num_gdn = config.layer_types.count("linear_attention")
        self.conv = torch.zeros(
            num_gdn, num_state_slots, config.conv_dim, config.linear_conv_kernel_dim - 1,
            dtype=dtype, device=device,
        )
        self.recurrent = torch.zeros(
            num_gdn, num_state_slots, config.linear_num_value_heads,
            config.linear_key_head_dim, config.linear_value_head_dim,
            dtype=torch.float32, device=device,
        )
        self._positions = [0] * num_state_slots
        self._used_pages = [()] * num_state_slots

    @property
    def device(self):
        return self.kv.device

    @property
    def num_state_slots(self):
        return len(self._positions)

    def reserve_graph_slots(self, count):
        """Append scratch slots once, before any graph captures this storage."""
        reserved = self.conv.shape[1] - self.num_state_slots
        if reserved < count:
            if reserved:
                raise ValueError("cannot resize an existing graph state pool")
            conv = torch.cat((self.conv, self.conv.new_zeros((self.conv.shape[0], count, *self.conv.shape[2:]))), dim=1)
            recurrent = torch.cat((self.recurrent, self.recurrent.new_zeros(
                (self.recurrent.shape[0], count, *self.recurrent.shape[2:]))), dim=1)
            self.conv, self.recurrent = conv, recurrent
        return tuple(range(self.num_state_slots, self.num_state_slots + count))

    def _check_slots(self, slots):
        slots = _integers(slots, "state_slots")
        if len(set(slots)) != len(slots) or any(not 0 <= slot < len(self._positions) for slot in slots):
            raise ValueError("state slots must be distinct and in range")
        return slots

    @torch.inference_mode()
    def reset(self, slots):
        """Reset finished, cancelled or failed requests before reusing their slots."""
        for slot in self._check_slots(slots):
            self.conv[:, slot].zero_()
            self.recurrent[:, slot].zero_()
            self._positions[slot] = 0
            self._used_pages[slot] = ()

    def begin(self, slots, starts, ends, block_tables):
        slots = self._check_slots(slots)
        if len(slots) != len(starts):
            raise ValueError("expected one state slot per request")
        if any(self._positions[slot] != start for slot, start in zip(slots, starts)):
            raise ValueError("state slot does not match the request position; reset before reuse")
        block_size = self.kv.shape.block_size
        new_pages = [tuple(table[:(end + block_size - 1) // block_size])
                     for end, table in zip(ends, block_tables)]
        owners = {page: slot for slot, pages in enumerate(self._used_pages) for page in pages}
        for slot, pages in zip(slots, new_pages):
            old_pages = self._used_pages[slot]
            if pages[:len(old_pages)] != old_pages:
                raise ValueError("state slot KV page table changed for a previously written page")
            for page in pages:
                if owners.setdefault(page, slot) != slot:
                    raise ValueError("KV page is already owned by another state slot")
        # A failed model step can leave some layers updated. Such a slot must
        # be reset before the next request or any retry from the beginning.
        for slot, pages in zip(slots, new_pages):
            self._positions[slot] = None
            self._used_pages[slot] = pages
        return slots

    def finish(self, slots, ends):
        for slot, end in zip(slots, ends):
            self._positions[slot] = end

    def verification_checkpoint(self, slot):
        """Allocate scratch for the GDN state after the pending token."""
        return torch.empty_like(self.conv[:, slot]), torch.empty_like(self.recurrent[:, slot])

    def reject_lookahead(self, slot, position, checkpoint):
        """Roll back one verified draft while keeping the pending token."""
        if self._positions[slot] != position + 1:
            raise ValueError("verification rollback must discard exactly one token")
        conv, recurrent = checkpoint
        self.conv[:, slot].copy_(conv)
        self.recurrent[:, slot].copy_(recurrent)
        block_size = self.kv.shape.block_size
        self._used_pages[slot] = self._used_pages[slot][:(position + block_size - 1) // block_size]
        self._positions[slot] = position
