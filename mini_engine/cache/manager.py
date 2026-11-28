"""KV capacity policy; the only cache surface the scheduler is allowed to use.

The cache layer keeps three responsibilities apart:

* :class:`BlockManager` owns physical pages and their reference counts;
* :class:`PrefixCache` indexes immutable complete-token pages;
* :class:`KVCacheManager` decides prefix hits, reservation checks, slot
  allocation/growth, eviction and release.

``mini_engine.engine.scheduler`` depends on this policy façade plus the
sequence state, never on page tables or prefix entries.  ``KVCacheManager``
updates a request's block table itself, so no executor or scheduler code has
to write ``request.block_ids`` directly.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from .block_manager import BlockManager
from .prefix_cache import PrefixCache


@dataclass(frozen=True)
class PrefixMatch:
    """Immutable result of a prefix lookup, mirroring vLLM's computed blocks."""

    token_key: tuple[int, ...]
    block_ids: tuple[int, ...]
    next_logits: object | None = None

    @property
    def num_tokens(self) -> int:
        return len(self.token_key)


class KVCacheManager:
    """Policy layer over one physical allocator and one prefix index.

    A caller-supplied ``prefix_cache`` is adopted rather than copied so its
    entries keep their original owner; it must use the same block manager,
    otherwise shared page ids could address pages this manager cannot free.
    """

    def __init__(self, block_manager, *, prefix_cache=None, enable_prefix_cache=True):
        if not isinstance(block_manager, BlockManager):
            raise TypeError("block_manager must be a BlockManager")
        if prefix_cache is not None and prefix_cache.block_manager is not block_manager:
            raise ValueError("prefix cache must belong to the same block manager")
        self.block_manager = block_manager
        self.prefix_cache = prefix_cache if prefix_cache is not None else PrefixCache(block_manager)
        self.enable_prefix_cache = bool(enable_prefix_cache)

    @property
    def block_size(self) -> int:
        return self.block_manager.block_size

    @property
    def num_blocks(self) -> int:
        return self.block_manager.num_blocks

    @property
    def free_blocks(self) -> int:
        return self.block_manager.free_blocks

    @property
    def used_blocks(self) -> int:
        return self.block_manager.used_blocks

    @property
    def capacity(self) -> int:
        return self.block_manager.free_blocks

    def blocks_required(self, token_count: int) -> int:
        return self.block_manager.blocks_required(token_count)

    def has_free_request_slot(self) -> bool:
        return True

    def configure(self, *, prefix_cache=None, enable_prefix_cache=True) -> None:
        """Attach a session's prefix cache and enable/disable lookups."""
        if prefix_cache is not None:
            if prefix_cache.block_manager is not self.block_manager:
                raise ValueError("prefix cache must belong to the same block manager")
            self.prefix_cache = prefix_cache
        self.enable_prefix_cache = bool(enable_prefix_cache)

    def get_computed_blocks(self, request) -> PrefixMatch | None:
        """Resolve the longest complete-block prefix and record it on ``request``.

        Called again immediately before admission: an earlier admission may
        have evicted the entry a waiting request saw first.
        """
        request.clear_prefix()
        if not self.enable_prefix_cache:
            return None
        entry = self.prefix_cache.lookup(request.prompt_token_ids)
        if entry is not None and len(entry.token_key) == request.prompt_len and entry.next_logits is None:
            # Recomputing the final token would write a shared complete page.
            # Use a shorter valid prefix (or private recomputation) instead.
            entry = self.prefix_cache.lookup(request.prompt_token_ids[:-1])
        if entry is None:
            return None
        request.set_prefix(entry.token_key, entry.block_ids, entry.next_logits)
        return PrefixMatch(tuple(entry.token_key), tuple(entry.block_ids), entry.next_logits)

    def allocate_slots(self, request, num_tokens: int) -> list[int]:
        """Make the request's page table cover ``num_tokens`` logical tokens.

        The first call attaches cached prefix pages and allocates the rest;
        later calls only grow.  The request's block table is updated here.
        """
        if self.block_manager.owns(request.request_id):
            return self.grow_slots(request, num_tokens)
        prefix = list(request.prefix_block_ids)
        blocks = self.block_manager.allocate_with_prefix(
            request.request_id, request.prefix_len, prefix,
        )
        blocks = self.block_manager.grow(request.request_id, num_tokens)
        request.set_block_table(blocks)
        return blocks

    def grow_slots(self, request, num_tokens: int) -> list[int]:
        blocks = self.block_manager.grow(request.request_id, num_tokens)
        request.set_block_table(blocks)
        return blocks

    def truncate(self, request, keep_tokens: int) -> list[int]:
        blocks = self.block_manager.truncate(request.request_id, keep_tokens)
        request.set_block_table(blocks)
        return blocks

    def ensure_free(self, count: int, protected_keys=()) -> bool:
        """Return whether ``count`` pages fit, evicting cached entries first."""
        if self.block_manager.free_blocks >= count:
            return True
        return self.evict(count, protected_keys=protected_keys)

    def evict(self, minimum_free: int, protected_keys=()) -> bool:
        """Drop LRU prefix pins; live request references are never released."""
        if not self.enable_prefix_cache:
            return self.block_manager.free_blocks >= minimum_free
        return self.prefix_cache.evict_until_free(minimum_free, protected_keys=protected_keys)

    def insert_prefix(self, tokens, block_ids, *, next_logits=None, logits_position=None):
        if not self.enable_prefix_cache:
            return None
        return self.prefix_cache.insert(tokens, block_ids,
                                        next_logits=next_logits, logits_position=logits_position)

    def free(self, request_id: str) -> None:
        self.block_manager.release(request_id)

    def clear_prefix_cache(self) -> None:
        self.prefix_cache.clear()

    def table(self, request_id: str):
        return self.block_manager.table(request_id)


class HybridCacheManager(KVCacheManager):
    """Reserve a GDN slot and KV pages together for each admitted request."""

    def __init__(self, block_manager, cache):
        super().__init__(block_manager, enable_prefix_cache=False)
        self.cache = cache
        self._free_slots = deque(range(cache.num_state_slots))
        self._request_slots = {}

    def configure(self, *, prefix_cache=None, enable_prefix_cache=False):
        if prefix_cache is not None or enable_prefix_cache:
            raise ValueError("hybrid batching does not support prefix caching")
        super().configure(enable_prefix_cache=False)

    def has_free_request_slot(self):
        return bool(self._free_slots)

    def state_slots(self, requests):
        return [self._request_slots[request.request_id] for request in requests]

    def allocate_slots(self, request, num_tokens):
        request_id = request.request_id
        if request_id in self._request_slots:
            return super().allocate_slots(request, num_tokens)
        if not self._free_slots:
            raise MemoryError("no GDN state slot is available")
        try:
            blocks = super().allocate_slots(request, num_tokens)
        except BaseException:
            self.block_manager.release(request_id)
            request.set_block_table(())
            raise
        self._request_slots[request_id] = self._free_slots.popleft()
        return blocks

    def free(self, request_id):
        slot = self._request_slots.get(request_id)
        if slot is not None:
            self.cache.reset([slot])
            del self._request_slots[request_id]
            self._free_slots.append(slot)
        super().free(request_id)
