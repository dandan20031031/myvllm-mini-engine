"""Decode-priority scheduling with bounded prompt chunks and KV reservations.

The scheduler talks to exactly two collaborators:

* :class:`~mini_engine.engine.request.GenerationRequest` - sequence state,
  token history and the KV block-table handle;
* :class:`~mini_engine.cache.manager.KVCacheManager` - prefix matches,
  reservation checks, page growth and release.

Physical pages, prefix entries and device tensors stay in ``mini_engine.cache``;
model execution, sampling and CUDA graphs stay in ``mini_engine.engine.runtime``.
Changing admission or batching policy therefore touches this file alone.
"""

from collections import deque
from dataclasses import dataclass

from ..cache.manager import KVCacheManager
from .request import GenerationRequest, RequestState


@dataclass(frozen=True)
class SchedulerOutput:
    """Work for one execution tick: prefill chunks and decode rows.

    Prefill entries expose their chunk through
    ``GenerationRequest.prefill_start/end`` (``num_scheduled_tokens``); decode
    entries are one-token continuations.  The runtime executes decode first and
    spends the remaining token budget on prefill.
    """

    prefill: tuple[GenerationRequest, ...]
    decode: tuple[GenerationRequest, ...]


class Scheduler:
    """Reserve worst-case growth virtually; allocate physical pages on demand.

    A reservation prevents newly admitted prompts consuming pages needed by
    existing streams. Cached pages can be evicted through the KV manager;
    request references remain untouched. Execute returned work before the
    next tick, and abort requests whose execution fails.
    """

    def __init__(self, kv_cache, max_num_batched_tokens: int = 4096,
                 prefill_chunk_size: int | None = None):
        if max_num_batched_tokens <= 0:
            raise ValueError("max_num_batched_tokens must be positive")
        if prefill_chunk_size is not None and prefill_chunk_size <= 0:
            raise ValueError("prefill_chunk_size must be positive or None")
        # A bare BlockManager keeps the small experiment/test entry point
        # working; the policy layer is created lazily around it.
        self.kv_cache = kv_cache if isinstance(kv_cache, KVCacheManager) else KVCacheManager(kv_cache)
        self.max_num_batched_tokens = max_num_batched_tokens
        self.prefill_chunk_size = prefill_chunk_size
        self.waiting: deque[GenerationRequest] = deque()
        self.running: dict[str, GenerationRequest] = {}

    @property
    def block_manager(self):
        """Physical page allocator, for diagnostics and experiments only."""
        return self.kv_cache.block_manager

    def add_request(self, request: GenerationRequest) -> None:
        if request.request_id in self.running or any(r.request_id == request.request_id for r in self.waiting):
            raise ValueError(f"duplicate request id: {request.request_id}")
        if request.state is not RequestState.WAITING or not request.prompt_token_ids or request.max_new_tokens <= 0:
            raise ValueError("new requests require a nonempty prompt and positive output budget")
        if self.kv_cache.blocks_required(request.max_cache_tokens) > self.kv_cache.num_blocks:
            raise MemoryError("request prompt and output budget exceed physical KV capacity")
        self.waiting.append(request)

    def abort(self, request_id: str) -> None:
        request = self.running.get(request_id)
        if request is None:
            request = next((r for r in self.waiting if r.request_id == request_id), None)
        if request is not None:
            self.kv_cache.free(request_id)
            if self.running.pop(request_id, None) is None:
                self.waiting.remove(request)
            request.mark_aborted()

    def _pending_growth(self) -> int:
        return sum(max(0, self.kv_cache.blocks_required(r.max_cache_tokens) - len(r.block_ids))
                   for r in self.running.values() if not r.is_finished)

    def _schedule_prefill(self, request: GenerationRequest, budget: int) -> int:
        remaining = request.prompt_len - request.num_computed_tokens
        if remaining and budget <= 0:
            return 0
        size = min(remaining, budget, self.prefill_chunk_size or self.max_num_batched_tokens)
        request.begin_prefill(request.num_computed_tokens, size)
        self.kv_cache.allocate_slots(request, request.num_computed_tokens)
        return size

    def schedule(self) -> SchedulerOutput:
        prefill, decode = [], []
        budget = self.max_num_batched_tokens
        ready = [r for r in self.running.values() if not r.is_finished and r.num_computed_tokens == r.prompt_len]
        for request in ready[:budget]:
            target = max(request.prompt_len, request.total_len)
            needed = self.kv_cache.blocks_required(target) - len(request.block_ids)
            if not self.kv_cache.ensure_free(max(needed, 0)):
                raise MemoryError("reserved decode KV pages are unavailable")
            self.kv_cache.grow_slots(request, target)
            decode.append(request)
            budget -= 1
            self.running.pop(request.request_id)
            self.running[request.request_id] = request

        for request in list(self.running.values()):
            if request in decode or request.is_finished or request.num_computed_tokens >= request.prompt_len:
                continue
            if budget <= 0:
                break
            used = self._schedule_prefill(request, budget)
            prefill.append(request)
            budget -= used

        for request in list(self.waiting):
            if request.is_finished:
                self.waiting.remove(request)
                continue
            if not self.kv_cache.has_free_request_slot():
                break
            # Refresh immediately before admission: evicting another entry
            # can invalidate earlier metadata of a waiting request.
            self.kv_cache.get_computed_blocks(request)
            remaining = request.prompt_len - request.prefix_len
            if remaining and budget <= 0:
                continue
            full_blocks = self.kv_cache.blocks_required(request.max_cache_tokens)
            admission_need = self._pending_growth() + full_blocks - len(request.prefix_block_ids)
            protected = (request.prefix_cache_key,) if request.prefix_cache_key is not None else ()
            if not self.kv_cache.ensure_free(admission_need, protected_keys=protected):
                if not self.running:
                    self.abort(request.request_id)
                    raise MemoryError("request output budget exceeds KV capacity after reserved/scratch pages")
                continue
            request.reset_computed_tokens(request.prefix_len)
            try:
                used = self._schedule_prefill(request, budget)
            except BaseException:
                self.abort(request.request_id)
                raise
            self.waiting.remove(request)
            request.mark_running()
            self.running[request.request_id] = request
            prefill.append(request)
            budget -= used
        return SchedulerOutput(tuple(prefill), tuple(decode))

    def on_token(self, request: GenerationRequest, token_id: int, finished: bool = False) -> None:
        request.append_token(token_id)
        if finished or request.generated_tokens >= request.max_new_tokens:
            request.finish("stop" if finished else "length")
            self.running.pop(request.request_id, None)
            self.kv_cache.free(request.request_id)
            return
        needed = self.kv_cache.blocks_required(request.total_len) - len(request.block_ids)
        if not self.kv_cache.ensure_free(max(0, needed)):
            self.abort(request.request_id)
            raise MemoryError("reserved generation KV pages are unavailable")
        self.kv_cache.grow_slots(request, request.total_len)
