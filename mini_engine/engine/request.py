"""Sequence state: token history, lifecycle and the KV block-table handle.

This module is deliberately free of cache, scheduler and model imports.  Both
the scheduler and the execution runtime mutate a request only through the
methods below; in particular the physical block table is written by
``KVCacheManager`` via :meth:`GenerationRequest.set_block_table`.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class RequestState(str, Enum):
    WAITING = "waiting"
    RUNNING = "running"
    FINISHED = "finished"
    ABORTED = "aborted"


@dataclass
class GenerationRequest:
    """A single sequence and its derived counters.

    ``prefill_cursor`` counts tokens already scheduled for forward execution.
    ``prefill_start``/``prefill_end`` describe the chunk of the *current*
    tick, which is how the runtime receives its work.
    """

    request_id: str
    prompt_token_ids: list[int]
    max_new_tokens: int = 128
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 0
    state: RequestState = RequestState.WAITING
    output_token_ids: list[int] = field(default_factory=list)
    block_ids: list[int] = field(default_factory=list)
    generated_tokens: int = 0
    finished_reason: Optional[str] = None
    prefix_len: int = 0
    prefix_cache_key: Optional[tuple[int, ...]] = None
    prefix_block_ids: list[int] = field(default_factory=list)
    # Prompt ranges scheduled on the current tick. Cursor advances when the
    # range is reserved; a failed executor aborts the request and releases it.
    prefill_cursor: int = 0
    prefill_start: int = 0
    prefill_end: int = 0
    prefix_next_logits: object | None = field(default=None, repr=False)

    @property
    def prompt_len(self) -> int:
        return len(self.prompt_token_ids)

    @property
    def total_len(self) -> int:
        return self.prompt_len + self.generated_tokens

    @property
    def max_cache_tokens(self) -> int:
        # The last emitted token never needs a forward/KV write.
        return self.prompt_len + self.max_new_tokens - 1

    @property
    def is_finished(self) -> bool:
        return self.state in (RequestState.FINISHED, RequestState.ABORTED)

    # ``Sequence``-style accessors. Keep names explicit so the scheduler and
    # executor never have to know which raw fields back them.

    @property
    def num_computed_tokens(self) -> int:
        """Prompt tokens already forwarded (a prefix hit starts here)."""
        return self.prefill_cursor

    @property
    def num_scheduled_tokens(self) -> int:
        """Prompt tokens assigned to the current execution tick."""
        return max(0, self.prefill_end - self.prefill_start)

    @property
    def block_table(self) -> tuple[int, ...]:
        return tuple(self.block_ids)

    def begin_prefill(self, start: int, size: int) -> None:
        if start < 0 or size < 0 or start + size > self.prompt_len:
            raise ValueError("prefill chunk must stay within the prompt")
        self.prefill_start = start
        self.prefill_end = start + size
        self.prefill_cursor = self.prefill_end

    def reset_computed_tokens(self, count: int) -> None:
        if count < 0 or count > self.prompt_len:
            raise ValueError("computed token count must stay within the prompt")
        self.prefill_cursor = count

    def set_block_table(self, block_ids) -> None:
        """Owned physical pages; only the KV manager should call this."""
        self.block_ids = list(block_ids)

    def set_prefix(self, token_key, block_ids, next_logits=None) -> None:
        self.prefix_cache_key = tuple(token_key)
        self.prefix_block_ids = list(block_ids)
        self.prefix_len = len(token_key)
        self.prefix_next_logits = next_logits

    def clear_prefix(self) -> None:
        self.prefix_cache_key = None
        self.prefix_block_ids = []
        self.prefix_len = 0
        self.prefix_next_logits = None

    def mark_running(self) -> None:
        if self.state is not RequestState.WAITING:
            raise ValueError(f"cannot start a {self.state.value} request")
        self.state = RequestState.RUNNING

    def append_token(self, token_id: int) -> None:
        self.output_token_ids.append(int(token_id))
        self.generated_tokens += 1

    def finish(self, reason: str = "stop") -> None:
        self.state = RequestState.FINISHED
        self.finished_reason = reason

    def mark_aborted(self, reason: str = "aborted") -> None:
        self.state = RequestState.ABORTED
        self.finished_reason = reason
