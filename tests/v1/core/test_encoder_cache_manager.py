# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace

import pytest
import torch

from vllm.config import ECEventsConfig
from vllm.distributed.ec_transfer.ec_events import (
    AllECCleared,
    ECRemoved,
    ECStored,
)
from vllm.multimodal.inputs import MultiModalFeatureSpec, PlaceholderRange
from vllm.v1.core.encoder_cache_manager import (
    EncoderCacheManager,
    EncoderDecoderCacheManager,
    compute_mm_encoder_budget,
)

pytestmark = pytest.mark.cpu_test


# ------------------ Mock Classes ------------------ #
class MockRequest:
    def __init__(self, request_id, mm_hashes, token_counts):
        self.request_id = request_id
        self._token_counts = token_counts
        self.mm_features = []
        for i, mm_hash in enumerate(mm_hashes):
            feature = MultiModalFeatureSpec(
                data=None,
                modality="image",
                identifier=mm_hash,
                mm_position=PlaceholderRange(offset=0, length=self._token_counts[i]),
            )
            self.mm_features.append(feature)

    def get_num_encoder_embeds(self, input_id: int) -> int:
        return self._token_counts[input_id]


# ------------------ Unit Tests ------------------ #
def test_basic_allocate_and_reuse():
    cache = EncoderCacheManager(cache_size=10)
    req = MockRequest("r1", ["imgA"], [4])

    assert not cache.check_and_update_cache(req, 0)
    assert cache.can_allocate(req, 0, int(1e9), 0)

    cache.allocate(req, 0)

    assert cache.check_and_update_cache(req, 0)
    assert "r1" in cache.cached["imgA"]
    assert cache.request_cached_ids["r1"] == {0}
    assert cache.num_free_slots == 6

    # Free twice to bring refcount to 0.
    cache.free_encoder_input(req, 0)
    cache.free_encoder_input(req, 0)

    assert not cache.cached["imgA"]
    assert "r1" not in cache.request_cached_ids
    assert "imgA" in cache.freeable
    assert cache.num_freeable_slots == 10
    assert cache.num_free_slots == 6


def test_freeing_decreases_refcount_and_moves_to_freeable():
    manager = EncoderCacheManager(cache_size=10)
    req = MockRequest("req2", ["img3"], [5])

    assert manager.can_allocate(req, 0, int(1e9), 0)
    manager.allocate(req, 0)

    assert len(manager.cached["img3"]) == 1
    assert manager.request_cached_ids["req2"] == {0}

    manager.free_encoder_input(req, 0)

    assert not manager.cached["img3"]
    assert "req2" not in manager.request_cached_ids
    assert "img3" in manager.freeable
    assert manager.num_freeable_slots == 10


def test_free_request_frees_all_inputs():
    manager = EncoderCacheManager(cache_size=10)
    req = MockRequest("req3", ["a", "b"], [2, 3])

    assert manager.can_allocate(req, 0, int(1e9), 0)
    manager.allocate(req, 0)

    assert manager.can_allocate(req, 1, int(1e9), 0)
    manager.allocate(req, 1)

    assert len(manager.cached["a"]) == 1
    assert len(manager.cached["b"]) == 1
    assert manager.request_cached_ids["req3"] == {0, 1}

    manager.free(req)

    assert not manager.cached["a"]
    assert not manager.cached["b"]
    assert "req3" not in manager.request_cached_ids
    assert "a" in manager.freeable
    assert "b" in manager.freeable
    assert manager.num_freeable_slots == 10


def test_eviction_when_cache_is_full():
    manager = EncoderCacheManager(cache_size=10)

    req1 = MockRequest("req1", ["x"], [6])
    req2 = MockRequest("req2", ["y"], [5])

    assert manager.can_allocate(req1, 0, int(1e9), 0)
    manager.allocate(req1, 0)
    manager.free_encoder_input(req1, 0)

    assert manager.can_allocate(req2, 0, int(1e9), 0)
    manager.allocate(req2, 0)

    # 'x' should have been evicted.
    assert "x" not in manager.cached
    assert "x" not in manager.num_embeds_by_hash
    assert "req1" not in manager.request_cached_ids
    assert "x" in manager.get_freed_mm_hashes()


def test_get_cached_input_ids():
    manager = EncoderCacheManager(cache_size=10)
    req = MockRequest("reqX", ["m", "n", "o"], [2, 4, 3])

    assert manager.can_allocate(req, 0, int(1e9), 0)
    manager.allocate(req, 0)

    assert manager.can_allocate(req, 2, int(1e9), 0)
    manager.allocate(req, 2)

    cached_ids = manager.get_cached_input_ids(req)
    assert cached_ids == {0, 2}


def test_has_cache_restores_from_freeable():
    manager = EncoderCacheManager(cache_size=10)
    req = MockRequest("reqY", ["imgZ"], [4])

    assert manager.can_allocate(req, 0, int(1e9), 0)
    manager.allocate(req, 0)

    manager.free_encoder_input(req, 0)

    # Should restore from freeable.
    assert manager.check_and_update_cache(req, 0)
    assert len(manager.cached["imgZ"]) == 1
    assert manager.request_cached_ids["reqY"] == {0}
    assert "imgZ" not in manager.freeable
    assert manager.num_freeable_slots == 6


def test_get_freed_mm_hashes_clears_freed_list():
    manager = EncoderCacheManager(cache_size=10)
    req1 = MockRequest("reqA", ["a"], [5])
    req2 = MockRequest("reqB", ["b"], [6])

    assert manager.can_allocate(req1, 0, int(1e9), 0)
    manager.allocate(req1, 0)
    manager.free_encoder_input(req1, 0)

    # Should trigger eviction of 'a'.
    assert manager.can_allocate(req2, 0, int(1e9), 0)
    manager.allocate(req2, 0)

    freed = manager.get_freed_mm_hashes()
    assert "a" in freed
    assert manager.get_freed_mm_hashes() == []


def test_referencing_a_freeable_entry_protects_it_from_eviction():
    """A waiting request can hold an entry it is not scheduled for yet.

    Entries with no referent are evictable. A request that is deferred (e.g.
    by an EC connector waiting on another item) still needs the items it
    already has, and a connector that hands out one transfer per request
    cannot always produce the same item a second time.
    """
    manager = EncoderCacheManager(cache_size=10)
    owner = MockRequest("owner", ["a"], [5])
    waiter = MockRequest("waiter", ["a"], [5])
    newcomer = MockRequest("newcomer", ["b"], [6])

    manager.allocate(owner, 0)
    manager.free_encoder_input(owner, 0)
    assert "a" in manager.freeable

    # The waiting request references it; it is no longer reclaimable.
    assert manager.check_and_update_cache(waiter, 0)
    assert "a" not in manager.freeable

    # 'b' no longer fits, and 'a' must not be taken away to make room.
    assert not manager.can_allocate(newcomer, 0, int(1e9), 0)
    assert "a" in manager.cached
    assert manager.get_freed_mm_hashes() == []

    # Once the waiter is done with it, the entry is reclaimable again.
    manager.free_encoder_input(waiter, 0)
    assert manager.can_allocate(newcomer, 0, int(1e9), 0)
    assert manager.get_freed_mm_hashes() == ["a"]


def test_reallocated_hash_is_not_reported_as_freed():
    manager = EncoderCacheManager(cache_size=8)
    req_a = MockRequest("reqA", ["a"], [4])
    req_b = MockRequest("reqB", ["b"], [4])
    req_c = MockRequest("reqC", ["c"], [4])

    manager.allocate(req_a, 0)
    manager.allocate(req_b, 0)
    manager.free(req_a)
    manager.free(req_b)

    assert manager.can_allocate(req_c, 0, int(1e9), 0)
    manager.allocate(req_c, 0)
    assert manager.can_allocate(req_a, 0, int(1e9), 0)
    manager.allocate(req_a, 0)

    assert manager.get_freed_mm_hashes() == ["b"]


def test_schedule_request_multi_images_respect_space_limit():
    manager = EncoderCacheManager(cache_size=10)
    req = MockRequest("reqA", ["a", "b"], [5, 6])
    compute_budget = 100

    num_tokens_to_schedule = 0
    assert manager.can_allocate(req, 0, compute_budget, num_tokens_to_schedule)
    num_tokens_to_schedule += req.get_num_encoder_embeds(0)
    compute_budget -= req.get_num_encoder_embeds(0)

    assert not manager.can_allocate(req, 1, compute_budget, num_tokens_to_schedule)


def test_schedule_request_multi_images_respect_compute_limit():
    manager = EncoderCacheManager(cache_size=100)
    req = MockRequest("reqA", ["a", "b"], [5, 6])
    compute_budget = 10
    num_tokens_to_schedule = 0
    assert manager.can_allocate(req, 0, compute_budget, num_tokens_to_schedule)
    num_tokens_to_schedule += req.get_num_encoder_embeds(0)
    compute_budget -= req.get_num_encoder_embeds(0)

    assert not manager.can_allocate(req, 1, compute_budget, num_tokens_to_schedule)


def test_encoder_cache_with_is_embed_mask():
    class MockRequestWithMask(MockRequest):
        def get_num_encoder_embeds(self, input_id: int) -> int:
            return self.mm_features[input_id].mm_position.get_num_embeds()

    is_embed = torch.zeros(100, dtype=torch.bool)
    is_embed[torch.tensor([5, 15, 25, 35, 45, 55, 65, 75])] = True

    request = MockRequestWithMask("r1", ["img1"], [100])
    request.mm_features[0] = MultiModalFeatureSpec(
        data=None,
        modality="image",
        identifier="img1",
        mm_position=PlaceholderRange(offset=0, length=100, is_embed=is_embed),
    )

    manager = EncoderCacheManager(cache_size=100)
    manager.allocate(request, 0)

    assert manager.num_free_slots == 92
    assert "img1" in manager.cached
    assert manager.request_cached_ids["r1"] == {0}

    old_size = 100
    new_size = request.mm_features[0].mm_position.get_num_embeds()
    assert new_size == 8
    savings_ratio = old_size / new_size
    assert savings_ratio == 12.5


def test_encoder_cache_tracks_embedding_count_by_identifier():
    class MockRequestWithMask(MockRequest):
        def get_num_encoder_embeds(self, input_id: int) -> int:
            return self.mm_features[input_id].mm_position.get_num_embeds()

    is_embed = torch.tensor([False, True, True, False, True, False])
    request = MockRequestWithMask("owner", ["img1"], [len(is_embed)])
    request.mm_features[0] = MultiModalFeatureSpec(
        data=None,
        modality="image",
        identifier="img1",
        mm_position=PlaceholderRange(offset=0, length=6, is_embed=is_embed),
    )

    manager = EncoderCacheManager(cache_size=10)
    manager.allocate(request, 0)
    assert manager.get_cached_num_encoder_embeds(request, 0) == 3

    manager.free(request)
    assert manager.get_cached_num_encoder_embeds(request, 0) == 3

    manager.reset()
    assert manager.get_cached_num_encoder_embeds(request, 0) is None


def test_encoder_cache_mask_based_retrieval():
    class MockRequestWithMask(MockRequest):
        def get_num_encoder_embeds(self, input_id: int) -> int:
            return self.mm_features[input_id].mm_position.get_num_embeds()

    is_embed = torch.tensor(
        [False, False, True, True, False, True, True, True, False, False]
    )

    request = MockRequestWithMask("r1", ["img1"], [10])
    request.mm_features[0] = MultiModalFeatureSpec(
        data=None,
        modality="image",
        identifier="img1",
        mm_position=PlaceholderRange(offset=0, length=10, is_embed=is_embed),
    )

    manager = EncoderCacheManager(cache_size=50)
    manager.allocate(request, 0)

    assert request.mm_features[0].mm_position.get_num_embeds() == 5

    start_idx = 2
    end_idx = 8
    num_embeds_before = is_embed[:start_idx].sum().item()
    num_embeds_in_range = is_embed[start_idx:end_idx].sum().item()

    assert num_embeds_before == 0
    assert num_embeds_in_range == 5

    start_idx = 0
    end_idx = 5
    num_embeds_before = is_embed[:start_idx].sum().item() if start_idx > 0 else 0
    num_embeds_in_range = is_embed[start_idx:end_idx].sum().item()

    assert num_embeds_before == 0
    assert num_embeds_in_range == 2


def test_reset_clears_all_state():
    """Test that reset() clears all cached entries and restores capacity."""
    manager = EncoderCacheManager(cache_size=20)

    req1 = MockRequest("req1", ["img1", "img2"], [5, 3])
    req2 = MockRequest("req2", ["img3"], [4])

    manager.allocate(req1, 0)
    manager.allocate(req1, 1)
    manager.allocate(req2, 0)
    manager.free_encoder_input(req1, 0)

    req3 = MockRequest("req3", ["img4"], [10])
    manager.free_encoder_input(req1, 1)
    manager.free_encoder_input(req2, 0)
    manager.can_allocate(req3, 0, int(1e9), 0)
    manager.allocate(req3, 0)

    assert len(manager.cached) > 0
    assert manager.num_free_slots < 20

    manager.reset()

    assert len(manager.cached) == 0
    assert len(manager.num_embeds_by_hash) == 0
    assert len(manager.request_cached_ids) == 0
    assert len(manager.freeable) == 0
    assert len(manager.freed) == 0
    assert manager.num_free_slots == 20
    assert manager.num_freeable_slots == 20


def test_reset_allows_fresh_allocations():
    manager = EncoderCacheManager(cache_size=10)

    req1 = MockRequest("req1", ["img1"], [10])
    manager.allocate(req1, 0)
    assert manager.num_free_slots == 0

    manager.reset()

    req2 = MockRequest("req2", ["img2"], [8])
    assert manager.can_allocate(req2, 0, int(1e9), 0)
    manager.allocate(req2, 0)

    assert manager.num_free_slots == 2
    assert "img2" in manager.cached
    assert "img1" not in manager.cached
    assert manager.request_cached_ids["req2"] == {0}
    assert "req1" not in manager.request_cached_ids


def test_free_request_with_duplicate_mm_hashes():
    """Freeing a request whose two inputs share the same mm_hash must fully
    clean up request_cached_ids. After the first free_encoder_input call,
    cached[mm_hash] becomes empty; the second call must still remove the
    remaining input_id from request_cached_ids."""
    manager = EncoderCacheManager(cache_size=20)

    req = MockRequest("r1", ["imgA", "imgA"], [4, 4])

    manager.allocate(req, 0)
    # input 1 has the same hash, so it's already cached.
    assert manager.check_and_update_cache(req, 1)
    assert manager.request_cached_ids["r1"] == {0, 1}

    manager.free(req)
    assert "r1" not in manager.request_cached_ids


def test_duplicate_mm_hash_stays_referenced_until_last_free():
    """`cached` holds one reference per request, not per position, so freeing
    the first of two occurrences must not release the entry."""
    manager = EncoderCacheManager(cache_size=20)
    req = MockRequest("r1", ["imgA", "imgA"], [4, 4])

    manager.allocate(req, 0)
    assert manager.check_and_update_cache(req, 1)

    manager.free_encoder_input(req, 0)
    assert manager.cached["imgA"] == {"r1"}
    assert "imgA" not in manager.freeable
    assert manager.num_freeable_slots == 16

    manager.free_encoder_input(req, 1)
    assert not manager.cached["imgA"]
    assert manager.freeable["imgA"] == 4
    assert manager.num_freeable_slots == 20


def test_duplicate_mm_hash_is_not_evicted_before_last_use():
    """An item repeated within one request (an image carried across
    conversation turns) must not become reclaimable capacity while a later
    occurrence still has to be spliced in, or the encoder recomputes it."""
    manager = EncoderCacheManager(cache_size=8)
    req = MockRequest("r1", ["imgA", "imgA"], [4, 4])
    other = MockRequest("r2", ["imgB"], [8])

    manager.allocate(req, 0)
    assert manager.check_and_update_cache(req, 1)
    manager.free_encoder_input(req, 0)

    assert not manager.can_allocate(other, 0, int(1e9), 0)
    assert manager.check_and_update_cache(req, 1)
    assert manager.get_freed_mm_hashes() == []


def test_many_inputs_release_each_hash_at_its_last_occurrence():
    """A request with many items, one repeated, releases every entry exactly
    once its last cached occurrence is freed."""
    num_items = 64
    hashes = [f"img{i}" for i in range(num_items)] + ["img0"]
    manager = EncoderCacheManager(cache_size=num_items)
    req = MockRequest("r1", hashes, [1] * len(hashes))

    for i in range(num_items):
        manager.allocate(req, i)
    assert manager.check_and_update_cache(req, num_items)

    manager.free_encoder_input(req, 0)
    assert "img0" not in manager.freeable
    for i in range(1, num_items):
        manager.free_encoder_input(req, i)
        assert manager.freeable[f"img{i}"] == 1

    manager.free_encoder_input(req, num_items)
    assert manager.freeable["img0"] == 1
    assert manager.num_freeable_slots == num_items
    assert "r1" not in manager.request_cached_ids
    assert "r1" not in manager.request_hash_refs


def test_encoder_decoder_cache_manager_reset():
    manager = EncoderDecoderCacheManager(cache_size=20)

    req1 = MockRequest("req1", ["img1"], [5])
    req2 = MockRequest("req2", ["img2"], [3])

    manager.allocate(req1, 0)
    manager.allocate(req2, 0)
    manager.free(req1)
    manager.get_freed_mm_hashes()

    assert manager.num_free_slots < 20

    manager.reset()

    assert len(manager.allocated) == 0
    assert len(manager.to_free) == 0
    assert manager.num_free_slots == 20


def test_encoder_decoder_cache_manager_reset_allows_fresh_allocations():
    manager = EncoderDecoderCacheManager(cache_size=10)

    req1 = MockRequest("req1", ["img1"], [10])
    manager.allocate(req1, 0)
    assert manager.num_free_slots == 0

    manager.reset()

    req2 = MockRequest("req2", ["img2"], [8])
    assert manager.can_allocate(req2, 0, int(1e9), 0)
    manager.allocate(req2, 0)

    assert manager.num_free_slots == 2
    assert "img2" in manager.allocated


# ------------------ encoder_cache_size configuration ------------------ #
def _scheduler_config(**kwargs):
    from vllm.config.scheduler import SchedulerConfig

    return SchedulerConfig(max_model_len=16384, is_encoder_decoder=False, **kwargs)


def test_encoder_cache_size_defaults_to_max_num_batched_tokens():
    config = _scheduler_config(max_num_batched_tokens=16384)
    assert config.encoder_cache_size == 16384

    compute_budget, cache_size = compute_mm_encoder_budget(config, {"image": 2048})
    assert (compute_budget, cache_size) == (16384, 16384)


def test_encoder_cache_size_is_independent_of_the_compute_budget():
    config = _scheduler_config(max_num_batched_tokens=16384, encoder_cache_size=65536)

    compute_budget, cache_size = compute_mm_encoder_budget(config, {"image": 2048})
    # The per-step compute budget must not move with the cache capacity.
    assert compute_budget == 16384
    assert cache_size == 65536


def test_encoder_cache_size_is_floored_to_the_largest_item():
    config = _scheduler_config(max_num_batched_tokens=16384, encoder_cache_size=100)

    _, cache_size = compute_mm_encoder_budget(config, {"image": 2048, "video": 512})
    # Otherwise a single item could never be admitted.
    assert cache_size == 2048


def test_encoder_cache_size_rejects_non_positive_values():
    with pytest.raises(ValueError):
        _scheduler_config(max_num_batched_tokens=16384, encoder_cache_size=0)


def test_capacity_decides_whether_reuse_survives_another_request():
    """One item's encoder output is reusable by a later request only while it fits."""
    req_a = MockRequest("r1", ["imgA"], [4])
    req_b = MockRequest("r2", ["imgB"], [4])
    req_a_again = MockRequest("r3", ["imgA"], [4])

    # Room for both items: imgA survives imgB and the third request reuses it.
    roomy = EncoderCacheManager(cache_size=8)
    for req in (req_a, req_b):
        assert roomy.can_allocate(req, 0, int(1e9), 0)
        roomy.allocate(req, 0)
        roomy.free_encoder_input(req, 0)
    assert roomy.check_and_update_cache(req_a_again, 0)

    # Room for one: admitting imgB evicts imgA, so the third request must re-encode.
    tight = EncoderCacheManager(cache_size=4)
    tight.allocate(req_a, 0)
    tight.free_encoder_input(req_a, 0)
    assert tight.can_allocate(req_b, 0, int(1e9), 0)
    tight.allocate(req_b, 0)
    tight.free_encoder_input(req_b, 0)
    assert not tight.check_and_update_cache(req_a_again, 0)


def test_events_disabled_by_default():
    manager = EncoderCacheManager(cache_size=10)
    req = MockRequest("req1", ["img1"], [4])

    assert manager.can_allocate(req, 0, int(1e9), 0)
    manager.allocate(req, 0)

    assert manager.take_events() == []


def test_events_report_gpu_store_and_eviction():
    manager = EncoderCacheManager(cache_size=4, enable_events=True)
    req = MockRequest("req1", ["img1"], [4])

    assert manager.can_allocate(req, 0, int(1e9), 0)
    manager.allocate(req, 0)

    assert manager.take_events() == [ECStored(mm_hashes=["img1"], medium="GPU")]
    assert manager.take_events() == []

    # Drop the only reference so the entry becomes reclaimable.
    manager.free_encoder_input(req, 0)
    assert not manager.cached["img1"]

    # No free slot is left, so allocating evicts "img1" first.
    req2 = MockRequest("req2", ["img2"], [4])
    assert manager.can_allocate(req2, 0, int(1e9), 0)
    manager.allocate(req2, 0)

    assert manager.take_events() == [
        ECRemoved(mm_hashes=["img1"], medium="GPU"),
        ECStored(mm_hashes=["img2"], medium="GPU"),
    ]


def test_evict_unreferenced_skips_referenced_and_unknown_entries():
    manager = EncoderCacheManager(cache_size=10, enable_events=True)
    req = MockRequest("req1", ["unused", "used"], [4, 3])
    for input_id in (0, 1):
        assert manager.can_allocate(req, input_id, int(1e9), 0)
        manager.allocate(req, input_id)
    manager.free_encoder_input(req, 0)
    manager.take_events()

    for _ in range(2):
        manager.evict_unreferenced(["unused", "used", "unknown"])

    assert manager.cached == {"used": {"req1"}}
    assert (manager.num_free_slots, manager.num_freeable_slots) == (7, 7)
    assert manager.get_freed_mm_hashes() == ["unused"]
    assert manager.take_events() == [ECRemoved(mm_hashes=["unused"], medium="GPU")]


def test_evict_unreferenced_leaves_encoder_decoder_entries_to_the_next_step():
    manager = EncoderDecoderCacheManager(cache_size=10)
    manager.allocate(MockRequest("req1", ["audio"], [4]), 0)

    manager.evict_unreferenced(["audio"])

    assert manager.get_freed_mm_hashes() == []
    assert manager.get_freed_mm_hashes() == ["audio"]


def test_events_report_full_clear():
    manager = EncoderCacheManager(cache_size=10, enable_events=True)
    req = MockRequest("req1", ["img1"], [4])

    assert manager.can_allocate(req, 0, int(1e9), 0)
    manager.allocate(req, 0)

    manager.reset()

    assert manager.take_events() == [AllECCleared()]


class LegacyCacheManager(EncoderCacheManager):
    """A custom manager whose constructor only accepts `cache_size`."""

    def __init__(self, cache_size: int):
        super().__init__(cache_size=cache_size)


@pytest.mark.parametrize("enable_events", [True, False])
def test_create_manager_keeps_custom_constructor_compatible(enable_events):
    vllm_config = SimpleNamespace(
        ec_events_config=ECEventsConfig(enable_ec_cache_events=enable_events)
    )

    manager = LegacyCacheManager.create_manager(cache_size=4, vllm_config=vllm_config)
    req = MockRequest("req1", ["img1"], [4])
    assert manager.can_allocate(req, 0, int(1e9), 0)
    manager.allocate(req, 0)

    expected = [ECStored(mm_hashes=["img1"], medium="GPU")] if enable_events else []
    assert manager.take_events() == expected


@pytest.mark.parametrize("success", [True, False])
def test_reservation_is_hidden_until_completion(success):
    from tests.v1.core.utils import create_requests

    owner, other = create_requests(
        num_requests=2,
        num_tokens=4,
        mm_hashes_list=[["image"], ["image"]],
        mm_positions=[[PlaceholderRange(offset=0, length=4)] for _ in range(2)],
    )
    manager = EncoderCacheManager(4, enable_events=True)
    assert manager.can_allocate(owner, 0, 4, 0)
    manager.reserve(owner, 0)
    assert manager.num_free_slots == manager.num_freeable_slots == 0
    assert manager.get_cached_num_encoder_embeds(other, 0) is None
    assert not manager.check_and_update_cache(other, 0)
    assert not manager.can_allocate(other, 0, 4, 0)
    assert not manager.take_events()

    if success:
        manager.cache_output(owner, 0)
        assert manager.num_free_slots == manager.num_freeable_slots == 0
        assert manager.get_cached_num_encoder_embeds(other, 0) == 4
        assert manager.check_and_update_cache(other, 0)
        assert manager.take_events() == [ECStored(["image"], "GPU")]
        manager.cache_output(owner, 0)
        assert not manager.take_events()
    else:
        assert manager.try_rollback_allocations(owner, [0])
        assert manager.num_free_slots == manager.num_freeable_slots == 4
        assert manager.get_cached_num_encoder_embeds(other, 0) is None
        assert not manager.take_events()
        assert manager.can_allocate(other, 0, 4, 0)
        manager.allocate(other, 0)
        assert manager.num_free_slots == 0
        assert manager.get_cached_num_encoder_embeds(other, 0) == 4

    manager.free(owner)
    manager.free(other)
    assert manager.num_freeable_slots == 4


@pytest.mark.parametrize("success", [True, False])
def test_shared_loads_keep_io_holds_until_siblings_settle(success):
    """Cancellation cannot free in-flight loads or another request's result."""
    from tests.v1.core.utils import create_requests

    owner, peer = create_requests(
        num_requests=2,
        num_tokens=12,
        mm_hashes_list=[["a", "b"], ["a"]],
        mm_positions=[
            [
                PlaceholderRange(offset=0, length=2),
                PlaceholderRange(offset=2, length=3),
            ],
            [PlaceholderRange(offset=0, length=2)],
        ],
        req_ids=["owner", "peer"],
    )
    manager = EncoderCacheManager(10, enable_events=True)
    owning = manager.reserve_loads(owner, [0, 1])
    sharing = manager.reserve_loads(peer, [0])
    assert owning is not None and sharing is not None
    assert manager.num_free_slots == manager.num_freeable_slots == 5
    assert not manager.request_cached_ids
    assert not manager.check_and_update_cache(owner, 0)
    assert manager.get_cached_num_encoder_embeds(owner, 0, include_pending=True) == 2
    manager.free(owner)
    if not success:
        manager.free(peer)
    owning["a"](success)
    sharing["a"](success)
    assert manager.num_freeable_slots == 5
    assert set(manager.request_cached_ids) <= {"owner", "peer"}
    owning["b"](success)
    assert set(manager.request_cached_ids) == ({"peer"} if success else set())
    assert len(manager.take_events()) == (2 if success else 0)
    manager.free(owner)
    manager.free(peer)
    assert manager.num_freeable_slots == 10
    assert manager.num_free_slots == (5 if success else 10)
    if success:
        assert manager.get_cached_num_encoder_embeds(owner, 0) == 2
    else:
        assert (
            manager.get_cached_num_encoder_embeds(owner, 0, include_pending=True)
            is None
        )
    assert not manager.get_freed_mm_hashes()


def test_load_group_pins_existing_targets_before_eviction():
    """Admitting a new sibling must not evict a group's already-ready target."""
    from tests.v1.core.utils import create_requests

    (request,) = create_requests(
        num_requests=1,
        num_tokens=12,
        mm_hashes_list=[["new", "ready", "victim"]],
        mm_positions=[
            [
                PlaceholderRange(offset=0, length=2),
                PlaceholderRange(offset=2, length=2),
                PlaceholderRange(offset=4, length=2),
            ]
        ],
    )
    manager = EncoderCacheManager(4)
    manager.allocate(request, 1)
    manager.allocate(request, 2)
    manager.free(request)
    releases = manager.reserve_loads(request, [0, 1])
    assert releases is not None
    assert manager.get_freed_mm_hashes() == ["victim"]
    assert manager.get_cached_num_encoder_embeds(request, 1) == 2
    assert manager.num_free_slots == manager.num_freeable_slots == 0
    releases["ready"](True)
    manager.free_encoder_input(request, 1)
    assert manager.num_freeable_slots == 0
    releases["new"](False)
    assert manager.num_free_slots == 2
    assert manager.num_freeable_slots == 4
    assert (
        manager.get_cached_num_encoder_embeds(request, 0, include_pending=True) is None
    )
    assert manager.get_cached_num_encoder_embeds(request, 1) == 2


@pytest.mark.parametrize("reset", [False, True])
def test_late_load_completion_does_not_restore_cancelled_request(reset):
    """A cancelled load cannot attach references to a resumed or reset request."""
    from tests.v1.core.utils import create_requests

    (request,) = create_requests(
        num_requests=1,
        num_tokens=12,
        mm_hashes_list=[["a"]],
        mm_positions=[[PlaceholderRange(offset=0, length=2)]],
    )
    manager = EncoderCacheManager(4, enable_events=True)
    old = manager.reserve_loads(request, [0])
    assert old is not None
    manager.free(request)
    if reset:
        manager.reset()
        manager.take_events()
    current = manager.reserve_loads(request, [0])
    assert current is not None
    old["a"](True)
    assert not manager.get_cached_input_ids(request)
    assert manager.num_freeable_slots == 2
    current["a"](True)
    assert manager.get_cached_input_ids(request) == {0}
    assert manager.num_free_slots == manager.num_freeable_slots == 2
    assert len(manager.take_events()) == 1
    manager.free(request)
    assert manager.num_freeable_slots == 4


def test_connector_reserves_cache_without_async_loader(tmp_path):
    """Custom loading can reserve capacity and roll back through the Base API."""
    from tests.config_utils import create_test_vllm_config
    from tests.v1.core.utils import create_requests
    from vllm.config import ECTransferConfig
    from vllm.distributed.ec_transfer.ec_connector.base import ECConnectorRole
    from vllm.distributed.ec_transfer.ec_connector.example.connector import (
        ECExampleConnector,
    )

    config = create_test_vllm_config(
        ec_transfer_config=ECTransferConfig(
            ec_connector="ECExampleConnector",
            ec_role="ec_consumer",
            ec_connector_extra_config={"shared_storage_path": str(tmp_path)},
        )
    )
    connector = ECExampleConnector(config, ECConnectorRole.SCHEDULER)
    (request,) = create_requests(
        num_requests=1,
        num_tokens=8,
        mm_hashes_list=[["a", "b"]],
        mm_positions=[[PlaceholderRange(0, 2), PlaceholderRange(2, 2)]],
    )
    manager = EncoderCacheManager(2)
    connector.bind_encoder_cache_reservation(manager.reserve_loads)
    assert connector.get_async_load_scheduler() is None
    callbacks = connector.reserve_encoder_cache(request, [0])
    assert callbacks is not None and manager.num_free_slots == 0
    assert manager.get_cached_num_encoder_embeds(request, 0) is None
    assert connector.reserve_encoder_cache(request, [1]) is None
    callbacks["a"](False)
    assert manager.num_free_slots == manager.num_freeable_slots == 2
    callbacks = connector.reserve_encoder_cache(request, [1])
    assert callbacks is not None
    callbacks["b"](True)
    assert manager.get_cached_num_encoder_embeds(request, 1) == 2
    manager.free(request)
    assert manager.num_freeable_slots == 2


def test_default_load_selection_defers_existence_checks_to_worker():
    """Worker-confirmed hits/misses share reservations and do not retry misses."""
    import threading
    import time

    from tests.v1.core.utils import create_requests
    from vllm.distributed.ec_transfer.ec_connector.async_loading import (
        ECAsyncLoadScheduler,
        ECAsyncLoadWorker,
    )

    owner, peer = create_requests(
        num_requests=2,
        num_tokens=8,
        mm_hashes_list=[["a", "missing"], ["a"]],
        mm_positions=[
            [PlaceholderRange(0, 2), PlaceholderRange(2, 2)],
            [PlaceholderRange(0, 2)],
        ],
    )
    manager = EncoderCacheManager(4)
    coordinator = ECAsyncLoadScheduler()
    coordinator.bind_encoder_cache_query(manager.get_cached_num_encoder_embeds)
    values = {"a": torch.arange(4).reshape(2, 2)}
    entered, finish = threading.Event(), threading.Event()
    reads = []
    caller = threading.get_ident()

    class MemoryWorker(ECAsyncLoadWorker):
        def load(self, load, device):
            reads.append((load, threading.get_ident()))
            entered.set()
            assert finish.wait(5)
            return (load, values[load].to(device)) if load in values else False

    worker = MemoryWorker()
    cache = {}
    try:
        assert not coordinator.prepare(owner, [0, 1], reserve=manager.reserve_loads)
        assert not coordinator.prepare(
            peer, [], blocked_input_id=0, reserve=manager.reserve_loads
        )
        assert not reads and manager.num_free_slots == 0
        assert manager.get_cached_num_encoder_embeds(owner, 0) is None
        jobs = coordinator.take_loads()
        assert {job.identifier for job in jobs} == {"a", "missing"}
        for job in jobs:
            worker.submit(job.load_id, job.identifier, "cpu")
        assert entered.wait(5)
        assert worker.progress(cache) == ({}, set())
        finish.set()
        results = {}
        deadline = time.monotonic() + 5
        while len(results) < len(jobs):
            assert time.monotonic() < deadline
            failed, ready = worker.progress(cache)
            results.update(failed)
            results.update(dict.fromkeys(ready, True))
        assert {job.identifier: results[job.load_id] for job in jobs} == {
            "a": True,
            "missing": False,
        }
        assert sorted(key for key, _ in reads) == ["a", "missing"]
        assert all(thread != caller for _, thread in reads)
        assert coordinator.complete(results) == {"a"}
        assert set(cache) == {"a"} and torch.equal(cache["a"], values["a"])
        assert manager.num_free_slots == 2
        assert manager.get_cached_num_encoder_embeds(peer, 0) == 2
        assert coordinator.prepare(owner, [0, 1], reserve=manager.reserve_loads)
        assert not coordinator.take_loads()
        manager.free(owner)
        manager.free(peer)
        assert manager.num_freeable_slots == 4
        worker.submit("reset", "a", "cpu")
        worker.reset()
        assert worker.progress(cache) == ({}, set())
    finally:
        finish.set()
        worker.shutdown()


@pytest.fixture
def generic_async_connector(tmp_path):
    from tests.config_utils import create_test_vllm_config
    from tests.v1.core.utils import create_requests
    from vllm.config import ECTransferConfig
    from vllm.distributed.ec_transfer.ec_connector.async_loading import (
        ECAsyncLoadScheduler,
    )
    from vllm.distributed.ec_transfer.ec_connector.base import (
        ECConnectorBase,
        ECConnectorRole,
    )
    from vllm.distributed.ec_transfer.ec_connector.example.connector import (
        ECExampleConnector,
    )

    class MemoryLoads(ECAsyncLoadScheduler):
        def __init__(self):
            super().__init__()
            self.queries = []

        def select_loads(self, identifiers):
            self.queries.append(set(identifiers))
            return set(identifiers) & {"a"}

    class AsyncExampleConnector(ECExampleConnector):
        def __init__(self, config):
            super().__init__(config, ECConnectorRole.SCHEDULER)
            self.loads = MemoryLoads()

        def get_async_load_scheduler(self):
            return self.loads

        def request_finished(self, request):
            return ECConnectorBase.request_finished(self, request)

    config = create_test_vllm_config(
        ec_transfer_config=ECTransferConfig(
            ec_connector="ECExampleConnector",
            ec_role="ec_both",
            ec_connector_extra_config={"shared_storage_path": str(tmp_path)},
        )
    )
    connector = AsyncExampleConnector(config)
    manager = EncoderCacheManager(8, enable_events=True)
    connector.bind_encoder_cache_query(manager.get_cached_num_encoder_embeds)
    connector.bind_encoder_cache_reservation(manager.reserve_loads)
    owner, peer = create_requests(
        num_requests=2,
        num_tokens=12,
        mm_hashes_list=[["a"], ["a"]],
        mm_positions=[[PlaceholderRange(offset=0, length=2)] for _ in range(2)],
        req_ids=["owner", "peer"],
    )
    return connector, manager, owner, peer


@pytest.mark.parametrize(
    "outcome",
    [
        "resume-owner",
        "cancel-all",
        "cancel-queued",
    ],
)
def test_generic_async_loading_through_base_connector(generic_async_connector, outcome):
    """Shared loads survive owner resumption and release cancelled waiters safely."""
    connector, manager, owner, peer = generic_async_connector
    loads = connector.get_async_load_scheduler()
    assert connector.prepare_encoder_inputs(owner, [], blocked_input_id=0)
    assert not loads.queries
    assert not connector.prepare_encoder_inputs(owner, [0])
    assert connector.has_pending_push_work()
    assert not connector.prepare_encoder_inputs(peer, [], blocked_input_id=0)
    assert loads.queries == [{"a"}]
    assert manager.num_free_slots == manager.num_freeable_slots == 6
    if outcome == "cancel-queued":
        connector.request_finished(owner)
        manager.free(owner)
        connector.request_finished(peer)
        manager.free(peer)
        assert not loads.take_loads() and not loads.has_pending()
        assert manager.num_free_slots == manager.num_freeable_slots == 8
        return
    [load] = loads.take_loads()
    assert load.identifier == "a" and not loads.take_loads()
    connector.request_finished(owner)
    manager.free(owner)
    if outcome == "resume-owner":
        assert not connector.prepare_encoder_inputs(owner, [0])
        assert not loads.take_loads()
    else:
        connector.request_finished(peer)
        manager.free(peer)
    assert manager.num_freeable_slots == 6
    assert loads.complete({load.load_id: True}) == {"a"}
    assert not loads.has_pending()
    assert not connector.has_pending_push_work()
    assert len(manager.take_events()) == 1
    assert set(manager.request_cached_ids) == (
        {"owner", "peer"} if outcome == "resume-owner" else set()
    )
    assert connector.prepare_encoder_inputs(owner, [0])
    assert loads.queries == [{"a"}]
    manager.free(owner)
    manager.free(peer)
    assert manager.num_freeable_slots == 8
    assert manager.num_free_slots == 6


def test_generic_async_reset_ignores_old_completion(generic_async_connector):
    """A delayed completion report cannot publish a post-reset reservation."""
    connector, manager, request, _ = generic_async_connector
    loads = connector.get_async_load_scheduler()
    assert not connector.prepare_encoder_inputs(request, [0])
    [old] = loads.take_loads()
    manager.reset()
    connector.reset()
    assert not connector.prepare_encoder_inputs(request, [0])
    [current] = loads.take_loads()
    assert current.load_id != old.load_id
    assert not loads.complete({old.load_id: True})
    assert manager.get_cached_num_encoder_embeds(request, 0) is None
    assert connector.has_pending_push_work()
    assert loads.complete({current.load_id: True}) == {"a"}
    assert manager.get_cached_num_encoder_embeds(request, 0) == 2
    manager.free(request)
    assert manager.num_freeable_slots == 8


def test_reserve_loads_tracks_all_positions_with_duplicate_mm_hash():
    """Repeated mm_hash items in one request must register every position."""
    from tests.v1.core.utils import create_requests

    (request,) = create_requests(
        num_requests=1,
        num_tokens=16,
        mm_hashes_list=[["img", "img"]],
        mm_positions=[[PlaceholderRange(0, 4), PlaceholderRange(6, 4)]],
    )
    manager = EncoderCacheManager(8)

    callbacks = manager.reserve_loads(request, [0, 1])
    assert callbacks is not None
    assert set(callbacks) == {"img"}
    callbacks["img"](True)

    assert manager.get_cached_input_ids(request) == {0, 1}
    assert manager.request_hash_refs[request.request_id] == {"img": 2}
    assert manager.num_free_slots == 4
    assert manager.num_freeable_slots == 4

    # Freeing the first occurrence must keep the entry pinned for position 1.
    manager.free_encoder_input(request, 0)
    assert manager.get_cached_input_ids(request) == {1}
    assert "img" not in manager.freeable
    assert manager.num_freeable_slots == 4

    # Freeing the final occurrence releases the entry to freeable.
    manager.free_encoder_input(request, 1)
    assert not manager.get_cached_input_ids(request)
    assert "img" in manager.freeable
    assert manager.num_freeable_slots == 8


def test_reserve_loads_rejects_mismatched_embed_counts_for_duplicate_mm_hash():
    """Conflicting embed counts under one identifier must reject reservation."""
    request = MockRequest("req-mismatch", ["img", "img"], [4, 2])
    manager = EncoderCacheManager(8)

    assert manager.reserve_loads(request, [0, 1]) is None
    assert manager.num_free_slots == 8
    assert manager.num_freeable_slots == 8
    assert not manager._pending
    assert not manager._load_holds


def test_async_load_scheduler_preserves_duplicate_mm_hash_positions():
    """ECAsyncLoadScheduler.prepare passes all positions sharing an mm_hash."""
    from tests.v1.core.utils import create_requests
    from vllm.distributed.ec_transfer.ec_connector.async_loading import (
        ECAsyncLoadScheduler,
    )

    (request,) = create_requests(
        num_requests=1,
        num_tokens=16,
        mm_hashes_list=[["img", "img"]],
        mm_positions=[[PlaceholderRange(0, 4), PlaceholderRange(6, 4)]],
    )
    manager = EncoderCacheManager(8)
    scheduler = ECAsyncLoadScheduler()
    scheduler.bind_encoder_cache_query(manager.get_cached_num_encoder_embeds)

    assert not scheduler.prepare(request, [0, 1], reserve=manager.reserve_loads)
    [load] = scheduler.take_loads()
    assert load.identifier == "img"
    assert scheduler.complete({load.load_id: True}) == {"img"}

    assert manager.get_cached_input_ids(request) == {0, 1}
    assert manager.request_hash_refs[request.request_id] == {"img": 2}

    manager.free_encoder_input(request, 0)
    assert "img" not in manager.freeable
    assert manager.num_freeable_slots == 4

    manager.free_encoder_input(request, 1)
    assert "img" in manager.freeable
    assert manager.num_freeable_slots == 8
