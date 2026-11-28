"""KVCacheManager is the single KV policy surface used by the scheduler."""

import pytest

from mini_engine.cache import BlockManager, KVCacheManager
from mini_engine.engine.request import GenerationRequest, RequestState
from mini_engine.engine.scheduler import Scheduler


def make_manager(blocks=8, block_size=4, **kwargs):
    return KVCacheManager(BlockManager(blocks, block_size), **kwargs)


def test_prefix_lookup_records_the_match_on_the_sequence():
    manager = make_manager()
    seed = manager.block_manager.allocate("seed", 4)
    manager.insert_prefix([1, 2, 3, 4], seed)
    request = GenerationRequest("hit", [1, 2, 3, 4, 5], max_new_tokens=2)

    match = manager.get_computed_blocks(request)

    assert match is not None
    assert match.num_tokens == 4 and match.block_ids == tuple(seed)
    assert request.prefix_len == 4
    assert request.prefix_cache_key == (1, 2, 3, 4)
    assert request.prefix_block_ids == seed


def test_disabling_prefix_lookups_keeps_the_index_untouched():
    manager = make_manager()
    seed = manager.block_manager.allocate("seed", 4)
    manager.insert_prefix([1, 2, 3, 4], seed)

    manager.configure(enable_prefix_cache=False)
    request = GenerationRequest("miss", [1, 2, 3, 4], max_new_tokens=1)

    assert manager.get_computed_blocks(request) is None
    assert request.prefix_len == 0
    assert len(manager.prefix_cache) == 1  # entries survive a policy switch


def test_allocate_slots_attaches_prefix_pages_and_grows_the_table():
    manager = make_manager()
    seed = manager.block_manager.allocate("seed", 4)
    manager.insert_prefix([1, 2, 3, 4], seed)
    request = GenerationRequest("req", [1, 2, 3, 4, 5, 6, 7, 8], max_new_tokens=1)
    manager.get_computed_blocks(request)
    request.reset_computed_tokens(request.prefix_len)
    request.begin_prefill(request.num_computed_tokens, 4)

    blocks = manager.allocate_slots(request, request.num_computed_tokens)

    assert blocks[0] == seed[0] and len(blocks) == 2
    assert request.block_ids == blocks and request.block_table == tuple(blocks)
    assert manager.block_manager.refcount(seed[0]) == 3  # seed owner + cache pin + request
    manager.free(request.request_id)
    manager.block_manager.release("seed")
    manager.clear_prefix_cache()
    assert manager.free_blocks == manager.num_blocks


def test_ensure_free_evicts_cache_pins_but_never_live_pages():
    manager = make_manager(blocks=2)
    live = manager.block_manager.allocate("live", 4)
    manager.insert_prefix([1, 2, 3, 4], live)
    manager.block_manager.allocate("other", 4)

    assert not manager.ensure_free(1)
    assert len(manager.prefix_cache) == 0
    assert manager.block_manager.refcount(live[0]) == 1
    assert manager.used_blocks == 2


def test_manager_rejects_a_prefix_index_from_another_allocator():
    other = make_manager(blocks=2)
    with pytest.raises(ValueError, match="same block manager"):
        make_manager(blocks=4, prefix_cache=other.prefix_cache)


def test_scheduler_drives_sequences_and_pages_through_the_manager():
    manager = make_manager(blocks=4)
    scheduler = Scheduler(manager, max_num_batched_tokens=8)
    request = GenerationRequest("a", [1, 2, 3, 4, 5], max_new_tokens=2)
    scheduler.add_request(request)

    first = scheduler.schedule()

    assert first.prefill == (request,) and not first.decode
    assert request.state is RequestState.RUNNING
    assert request.num_scheduled_tokens == 5
    assert request.num_computed_tokens == 5
    assert manager.block_manager.owns("a")

    second = scheduler.schedule()
    assert second.decode == (request,) and not second.prefill
    scheduler.on_token(request, 9)
    scheduler.on_token(request, 10)
    assert request.is_finished and request.finished_reason == "length"
    assert not manager.block_manager.owns("a")
    assert manager.free_blocks == manager.num_blocks
