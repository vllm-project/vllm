# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import gc
import hashlib
import weakref
from dataclasses import replace
from functools import partial
from types import MethodType, SimpleNamespace

import msgspec
import pytest
import torch

from tests.v1.kv_connector.unit.offloading_connector.utils import (
    create_worker_offload_region,
    make_kv_cache_group,
    release_worker_region_on_shutdown,
)
from tests.v1.kv_connector.unit.utils import as_single_stage, create_vllm_config
from tests.v1.kv_offload.conftest import make_offloading_config
from vllm import SamplingParams
from vllm.config import KVEventsConfig, KVTransferConfig
from vllm.distributed.kv_events import (
    MEDIUM_CPU,
    MEDIUM_STORAGE,
    AllBlocksCleared,
    BlockRemoved,
    BlockStored,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.config import (
    build_offloading_config,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler.events import (
    OffloadingEventGroupSpec,
    OffloadingEventsTracker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler.scheduler import (  # noqa: E501
    OffloadingConnectorScheduler,
    _LookupProbe,
    _TailCandidate,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler.state import (  # noqa: E501
    GroupOffloadConfig,
)
from vllm.lora.request import LoRARequest
from vllm.multimodal.inputs import MultiModalFeatureSpec, PlaceholderRange
from vllm.utils.hashing import sha256
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    get_request_block_hasher,
    init_none_hash,
    maybe_convert_block_hash,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    MambaManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheSpecKind,
)
from vllm.v1.kv_offload.base import (
    Locality,
    LookupResult,
    Medium,
    OffloadingEvent,
    OffloadingKVEventsConfig,
    OffloadKey,
    ReqContext,
    StoreTrigger,
    make_offload_key,
)
from vllm.v1.kv_offload.cpu.manager import CPUOffloadingManager
from vllm.v1.kv_offload.cpu.spec import CPUOffloadingSpec
from vllm.v1.kv_offload.fs.spec import FSOffloadingSpec
from vllm.v1.kv_offload.tiering.spec import TieringOffloadingSpec
from vllm.v1.request import Request

_CPU_MEDIUM = Medium.CPU
_FULL_ATTENTION_EVENT_SPEC = OffloadingEventGroupSpec(
    kv_cache_spec_kind=KVCacheSpecKind.FULL_ATTENTION.value,
    kv_cache_spec_sliding_window=None,
)
_MAMBA_EVENT_SPEC = OffloadingEventGroupSpec(
    kv_cache_spec_kind=KVCacheSpecKind.MAMBA.value,
    kv_cache_spec_sliding_window=None,
)


def _tracker(
    *,
    enable_kv_cache_events: bool = True,
    self_describing_kv_events: bool = True,
) -> OffloadingEventsTracker:
    return OffloadingEventsTracker(
        OffloadingKVEventsConfig(
            enable_kv_cache_events=enable_kv_cache_events,
            self_describing_kv_events=self_describing_kv_events,
        )
    )


def _hash(i: int) -> BlockHash:
    return BlockHash(str(i).encode())


def _wire_hash(block_hash: BlockHash):
    return maybe_convert_block_hash(block_hash)


def _request(*, block_hashes: list[BlockHash], token_count: int, req_id: str = "req"):
    return Request(
        request_id=req_id,
        prompt_token_ids=list(range(1, token_count + 1)),
        sampling_params=SamplingParams(max_tokens=1),
        pooling_params=None,
        block_hashes=block_hashes,
    )


def _group_config(
    *,
    group_idx: int = 0,
    block_size: int = 4,
    blocks_per_chunk: int = 1,
    tokens_per_hash: int | None = None,
    sliding_window_size_in_chunks: int | None = None,
    mamba: bool = False,
) -> GroupOffloadConfig:
    if tokens_per_hash is None:
        tokens_per_hash = block_size
    tokens_per_chunk = block_size * blocks_per_chunk
    assert tokens_per_chunk % tokens_per_hash == 0
    if mamba:
        # A recurrent group: one state per chunk, offloaded in align mode.
        manager_config = MambaManager.config(enable_prefix_caching=True)
        sliding_window_size_in_chunks = 1
        event_spec = _MAMBA_EVENT_SPEC
    elif sliding_window_size_in_chunks is not None:
        window = sliding_window_size_in_chunks * tokens_per_chunk
        manager_config = SlidingWindowManager.config(sliding_window=window)
        event_spec = OffloadingEventGroupSpec(
            KVCacheSpecKind.SLIDING_WINDOW.value, window
        )
    else:
        manager_config = FullAttentionManager.config()
        event_spec = _FULL_ATTENTION_EVENT_SPEC
    return GroupOffloadConfig(
        group_idx=group_idx,
        tokens_per_block=block_size,
        tokens_per_chunk=tokens_per_chunk,
        hashes_per_chunk=tokens_per_chunk // tokens_per_hash,
        sliding_window_size_in_chunks=sliding_window_size_in_chunks,
        block_size=block_size,
        manager_config=manager_config,
        kv_event_group_spec=event_spec,
        requires_cow_source=mamba,
    )


def _record_chunks(
    tracker: OffloadingEventsTracker,
    req,
    group_config: GroupOffloadConfig,
    num_chunks: int,
) -> list[OffloadKey]:
    keys: list[OffloadKey] = []
    hbf = group_config.hashes_per_chunk
    for chunk_idx in range(num_chunks):
        tail_hash = req.block_hashes[(chunk_idx + 1) * hbf - 1]
        assert tail_hash is not None
        key = make_offload_key(tail_hash, group_config.group_idx)
        tracker.record_store(req, group_config, chunk_idx, key)
        keys.append(key)
    return keys


def _record_lookup_chunks(
    tracker: OffloadingEventsTracker,
    req,
    group_config: GroupOffloadConfig,
    num_chunks: int,
) -> list[OffloadKey]:
    keys: list[OffloadKey] = []
    hbf = group_config.hashes_per_chunk
    for chunk_idx in range(num_chunks):
        tail_hash = req.block_hashes[(chunk_idx + 1) * hbf - 1]
        assert tail_hash is not None
        key = make_offload_key(tail_hash, group_config.group_idx)
        tracker.record_lookup(
            req,
            group_config,
            chunk_idx,
            key,
        )
        keys.append(key)
    return keys


def _stored_event(
    keys: list[OffloadKey],
    medium: Medium = _CPU_MEDIUM,
    locality: Locality | None = None,
    ownership: str | None = None,
    removal_expected: bool = False,
    req_id: str | None = None,
    positions: list[int | None] | None = None,
) -> OffloadingEvent:
    return OffloadingEvent(
        keys=keys,
        medium=medium,
        removed=False,
        locality=locality,
        ownership=ownership,
        removal_expected=removal_expected,
        req_id=req_id,
        positions=positions,
    )


def _removed_event(
    keys: list[OffloadKey],
    medium: Medium = _CPU_MEDIUM,
    locality: Locality | None = None,
    ownership: str | None = None,
) -> OffloadingEvent:
    return OffloadingEvent(
        keys=keys,
        medium=medium,
        removed=True,
        locality=locality,
        ownership=ownership,
    )


def _lookup_chunk() -> tuple[
    OffloadingEventsTracker, Request, GroupOffloadConfig, OffloadKey
]:
    tracker = _tracker()
    req = _request(block_hashes=[_hash(0)], token_count=4)
    group_config = _group_config()
    key = _record_lookup_chunks(
        tracker,
        req,
        group_config,
        num_chunks=1,
    )[0]
    return tracker, req, group_config, key


def test_take_events_forwards_locality_to_rich_store():
    tracker = _tracker()
    req = _request(block_hashes=[_hash(0)], token_count=4)
    key = _record_chunks(tracker, req, _group_config(), num_chunks=1)[0]

    events = list(
        tracker.take_events(
            [_stored_event([key], locality=Locality.LOCAL, medium=Medium.STORAGE)]
        )
    )

    assert len(events) == 1
    assert isinstance(events[0], BlockStored)
    assert events[0].token_ids == [1, 2, 3, 4]
    assert events[0].block_size == 4
    assert events[0].locality == "LOCAL"


def test_take_events_forwards_locality_to_placeholder_store():
    tracker = _tracker(self_describing_kv_events=False)
    req = _request(block_hashes=[_hash(0)], token_count=4)
    key = _record_chunks(tracker, req, _group_config(), num_chunks=1)[0]

    events = list(
        tracker.take_events(
            [_stored_event([key], locality=Locality.REMOTE, medium=Medium.STORAGE)]
        )
    )

    assert len(events) == 1
    assert isinstance(events[0], BlockStored)
    assert events[0].block_size == 0
    assert events[0].locality == "REMOTE"


@pytest.mark.parametrize(
    "kind,window", [("mamba", None), ("sliding_window", 16), (None, None)]
)
@pytest.mark.parametrize("reset", [False, True])
@pytest.mark.parametrize("self_describing", [False, True])
def test_placeholder_group_classification_survives_reset(
    kind, window, reset, self_describing
):
    tracker = OffloadingEventsTracker(
        OffloadingKVEventsConfig(True, self_describing),
        {0: OffloadingEventGroupSpec(kind, window)},
    )
    if reset:
        tracker.reset()
    key = make_offload_key(_hash(0), 0)
    # A removal can arrive before any store metadata is available.
    removed, stored = tracker.take_events(
        [_removed_event([key], ownership="kvcr"), _stored_event([key])]
    )
    assert (stored.block_size, stored.token_ids) == (0, [])
    assert (stored.kv_cache_spec_kind, stored.kv_cache_spec_sliding_window) == (
        (kind, window) if self_describing else (None, None)
    )
    # Removals stay group_idx + hash only; consumers classify from the store.
    assert removed.ownership == "kvcr"
    assert not hasattr(removed, "kv_cache_spec_kind")


def test_partial_tail_event_describes_hash_aligned_physical_block_prefix():
    tracker = _tracker()
    group_config = _group_config(block_size=16, blocks_per_chunk=1)._replace(
        hashes_per_chunk=4
    )
    req = _request(block_hashes=[_hash(i) for i in range(8)], token_count=32)
    key = make_offload_key(req.block_hashes[6], group_config.group_idx)

    tracker.record_partial_store(req, group_config, 28, key)
    [event] = tracker.take_events([_stored_event([key])])

    assert isinstance(event, BlockStored)
    assert event.block_hashes == [_wire_hash(_hash(i)) for i in range(4, 7)]
    assert event.parent_block_hash == _wire_hash(_hash(3))
    assert event.token_ids == list(range(17, 29))
    assert event.block_size == 4


def test_partial_tail_lookup_does_not_overwrite_store_metadata():
    tracker = _tracker()
    group_config = _group_config()
    stored_req = _request(block_hashes=[_hash(0)], token_count=4)
    lookup_req = _request(block_hashes=[_hash(0)], token_count=4)
    lookup_req.all_token_ids = [9, 9, 9, 9]
    key = make_offload_key(stored_req.block_hashes[0], group_config.group_idx)

    tracker.record_partial_store(stored_req, group_config, 4, key)
    tracker.record_partial_lookup(lookup_req, group_config, 4, key)
    [event] = tracker.take_events([_stored_event([key])])

    assert isinstance(event, BlockStored)
    assert event.token_ids == [1, 2, 3, 4]


@pytest.mark.parametrize(
    "record_method", ["record_partial_store", "record_partial_lookup"]
)
def test_partial_tail_sliding_window_event_uses_placeholder(record_method):
    tracker = _tracker()
    group_config = _group_config(sliding_window_size_in_chunks=1)
    req = _request(block_hashes=[_hash(0)], token_count=4)
    key = make_offload_key(req.block_hashes[0], group_config.group_idx)

    getattr(tracker, record_method)(req, group_config, 4, key)
    [event] = tracker.take_events([_stored_event([key])])

    assert isinstance(event, BlockStored)
    assert event.block_hashes == [_wire_hash(_hash(0))]
    assert event.token_ids == []
    assert event.block_size == 0


def test_take_events_forwards_locality_to_remove():
    tracker = _tracker()
    req = _request(block_hashes=[_hash(0)], token_count=4)
    key = _record_chunks(tracker, req, _group_config(), num_chunks=1)[0]

    events = list(
        tracker.take_events(
            [_removed_event([key], locality=Locality.LOCAL, medium=Medium.STORAGE)]
        )
    )

    assert len(events) == 1
    assert isinstance(events[0], BlockRemoved)
    assert events[0].locality == "LOCAL"


@pytest.mark.parametrize("record_snapshot", [False, True])
def test_store_uses_snapshot_or_request_context_for_removal(record_snapshot):
    block_hashes = [_hash(i) for i in range(4)]
    request = Request(
        request_id="request",
        prompt_token_ids=list(range(1, 17)),
        sampling_params=SamplingParams(max_tokens=1),
        pooling_params=None,
        block_hashes=block_hashes,
    )
    group_config = _group_config(block_size=4, blocks_per_chunk=2)
    key = make_offload_key(block_hashes[1], group_config.group_idx)
    tracker = _tracker()
    tracker.num_hash_lookahead_tokens = 5
    tracker.on_new_request(request, (group_config,))
    if record_snapshot:
        tracker.record_store(request, group_config, 0, key)
        # Reuse the existing snapshot instead of rebuilding from the request.
        tracker._pending_event_metadata[key].token_ids = ()
    request_ref = weakref.ref(request)
    del request
    gc.collect()
    assert request_ref() is None

    [stored] = tracker.take_events(
        [
            OffloadingEvent(
                keys=[key],
                medium=Medium.CPU,
                removed=False,
                removal_expected=True,
                req_id="request",
                positions=[8],
            )
        ]
    )
    assert isinstance(stored, BlockStored)
    assert stored.block_hashes == [_wire_hash(h) for h in block_hashes[:2]]
    assert stored.token_ids == ([] if record_snapshot else list(range(1, 9)))
    assert stored.block_size == 4
    assert stored.lookahead_token_ids == [
        list(range(5, 10)),
        list(range(9, 14)),
    ]
    assert key in tracker._pending_event_metadata

    [removed] = tracker.take_events(
        [OffloadingEvent(keys=[key], medium=Medium.CPU, removed=True)]
    )
    assert isinstance(removed, BlockRemoved)
    assert removed.block_hashes == [_wire_hash(h) for h in block_hashes[:2]]
    assert key not in tracker._pending_event_metadata


@pytest.mark.parametrize("record_snapshot", [False, True])
@pytest.mark.parametrize("with_lora", [False, True])
@pytest.mark.parametrize("source", ["salt", "multimodal", "embeddings"])
@pytest.mark.cpu_test
def test_store_preserves_extra_keys_after_request_freed(
    record_snapshot, with_lora, source
):
    """Async stores retain each block's namespace after Request cleanup."""
    block_hashes = [_hash(i) for i in range(4)]
    embeddings = torch.arange(32, dtype=torch.float32).reshape(16, 2)
    adapter = ("adapter",) if with_lora else ()
    extras: list[tuple[object, ...]]
    if source == "salt":
        extras = [("salt",), (), (), ()]
    elif source == "multimodal":
        extras = [(("img0", 1),), (("img1", 2),), (("img1", -2),), (("img1", -6),)]
    else:
        extras = [
            (hashlib.sha256(embeddings[i : i + 4].numpy().tobytes()).digest(),)
            for i in range(0, 16, 4)
        ]
    expected = [adapter + extra or None for extra in extras]

    request = Request(
        request_id="extra-keys",
        prompt_token_ids=list(range(16)),
        sampling_params=SamplingParams(max_tokens=1),
        pooling_params=None,
        block_hashes=block_hashes,
        cache_salt="salt" if source == "salt" else None,
        lora_request=LoRARequest("adapter", 7, "/adapter") if with_lora else None,
        mm_features=[
            MultiModalFeatureSpec(
                None,
                "image",
                identifier,
                PlaceholderRange(
                    offset, length, is_embed=torch.ones(length, dtype=torch.bool)
                ),
            )
            for identifier, offset, length in [("img0", 1, 2), ("img1", 6, 8)]
        ]
        if source == "multimodal"
        else None,
        prompt_embeds=embeddings if source == "embeddings" else None,
    )
    mask_refs = [
        weakref.ref(feature.mm_position.is_embed)
        for feature in request.mm_features
        if feature.mm_position.is_embed is not None
    ]
    group = _group_config(block_size=4, blocks_per_chunk=2)
    tracker = _tracker()
    tracker.on_new_request(request, (group,))
    assert all(ref() is not None for ref in mask_refs)
    keys = [make_offload_key(block_hashes[i], 0) for i in (1, 3)]
    positions = [(chunk_idx + 1) * 8 for chunk_idx in range(len(keys))]
    for chunk_idx, key in enumerate(keys):
        if record_snapshot:
            tracker.record_store(request, group, chunk_idx, key)
    tracker.on_request_removed(request.request_id)
    request_ref = weakref.ref(request)
    embeddings_ref = weakref.ref(embeddings)
    del request, embeddings
    gc.collect()
    assert request_ref() is None
    assert embeddings_ref() is None
    assert all(ref() is None for ref in mask_refs)

    [stored] = tracker.take_events(
        [
            OffloadingEvent(
                keys=keys,
                medium=Medium.CPU,
                removed=False,
                req_id="extra-keys",
                positions=positions,
                removal_expected=True,
            )
        ]
    )
    assert stored.extra_keys == expected
    assert stored.lora_id == (7 if with_lora else None)
    [removed] = tracker.take_events([_removed_event(keys)])
    assert removed.block_hashes == [_wire_hash(h) for h in block_hashes]


@pytest.mark.parametrize("resumable", [True, False], ids=["resumable", "truncated"])
@pytest.mark.cpu_test
def test_placeholder_store_omits_prompt_embedding_keys(resumable):
    request = Request(
        "placeholder",
        None,
        SamplingParams(max_tokens=1),
        None,
        prompt_embeds=torch.zeros(4, 2),
        block_hashes=[_hash(0)],
        resumable=resumable,
    )
    if not resumable:
        request.kv_transfer_params = {"_p_side_truncated": True}
    tracker = _tracker()
    tracker.on_new_request(request, (_group_config(),))
    key = make_offload_key(request.block_hashes[0], 0)
    [stored] = tracker.take_events(
        [_stored_event([key], req_id=request.request_id, positions=[4])]
    )
    assert stored.block_size == 0
    assert stored.extra_keys is None


@pytest.mark.cpu_test
def test_short_meta_prompt_skips_event_snapshot():
    # The request hasher has no full block to read. Registration must not
    # try to hash the partial block ahead of decode.
    request = Request(
        "short-meta",
        None,
        SamplingParams(max_tokens=1),
        None,
        prompt_embeds=torch.empty(3, 2, device="meta"),
        block_hasher=get_request_block_hasher(4, sha256),
    )
    tracker = _tracker()
    tracker.on_new_request(request, (_group_config(block_size=4),))
    assert not request.block_hashes


@pytest.mark.parametrize(
    "record_method",
    ["record_store", "record_lookup", "record_partial_store", "record_partial_lookup"],
)
@pytest.mark.cpu_test
def test_meta_prompt_with_precomputed_hash_uses_placeholder(record_method):
    request = Request(
        "meta",
        None,
        SamplingParams(max_tokens=1),
        None,
        prompt_embeds=torch.empty(4, 2, device="meta"),
        block_hashes=[_hash(0)],
    )
    partial = "partial" in record_method
    group = _group_config(block_size=8 if partial else 4, tokens_per_hash=4)
    tracker = _tracker()
    tracker.on_new_request(request, (group,))
    key = make_offload_key(request.block_hashes[0], 0)
    getattr(tracker, record_method)(request, group, 4 if partial else 0, key)
    [stored] = tracker.take_events(
        [_stored_event([key], req_id=request.request_id, positions=[4])]
    )
    assert stored.block_size == 0
    assert stored.extra_keys is None


@pytest.mark.cpu_test
def test_store_after_decode_hashes_partial_and_empty_embedding_slices():
    init_none_hash(sha256)
    embeddings = torch.arange(6, dtype=torch.float32).reshape(3, 2)
    request = Request(
        "decode",
        None,
        SamplingParams(max_tokens=13),
        None,
        prompt_embeds=embeddings,
        cache_salt="salt",
        lora_request=LoRARequest("adapter", 7, "/adapter"),
        block_hasher=get_request_block_hasher(4, sha256),
    )
    tracker = _tracker()
    tracker.on_new_request(request, (_group_config(blocks_per_chunk=2),))
    request.append_output_token_ids(list(range(4, 17)))
    keys = [make_offload_key(h, 0) for h in request.block_hashes[1::2]]
    tracker.on_request_removed(request.request_id)
    del request

    [stored] = tracker.take_events(
        [_stored_event(keys, req_id="decode", positions=[8, 16])]
    )
    tail = ("adapter", hashlib.sha256(b"").digest())
    assert stored.extra_keys == [
        ("adapter", "salt", hashlib.sha256(embeddings.numpy().tobytes()).digest()),
        tail,
        tail,
        tail,
    ]


@pytest.mark.cpu_test
def test_store_uses_registered_extra_keys_for_each_block_size():
    request = Request(
        "hybrid",
        list(range(16)),
        SamplingParams(max_tokens=1),
        None,
        block_hashes=[_hash(i) for i in range(4)],
        mm_features=[
            MultiModalFeatureSpec(None, "image", "img", PlaceholderRange(6, 4))
        ],
    )
    small = _group_config(block_size=4, blocks_per_chunk=4)
    large = _group_config(
        group_idx=1, block_size=8, blocks_per_chunk=2, tokens_per_hash=4
    )
    tracker = _tracker()
    tracker.on_new_request(request, (small, large))
    # Captured stores and delayed events should not need the inputs again.
    request.mm_features.clear()
    keys = [make_offload_key(request.block_hashes[-1], i) for i in (0, 1)]
    tracker.record_store(request, small, 0, keys[0])
    # A partial tail of the large group uses the small group's hash granularity.
    tail_key = make_offload_key(request.block_hashes[2], 1)
    tracker.record_partial_store(request, large, 12, tail_key)
    small_event, large_event, tail = tracker.take_events(
        [
            _stored_event(
                [*keys, tail_key], req_id=request.request_id, positions=[16, 16, 12]
            )
        ]
    )
    assert small_event.extra_keys == [None, (("img", 2),), (("img", -2),), None]
    assert large_event.extra_keys == [(("img", 6),), (("img", -2),)]
    assert tail.extra_keys == [None, (("img", 2),), (("img", -2),)]


@pytest.mark.parametrize("partial", [False, True])
@pytest.mark.parametrize("mamba", [False, True])
@pytest.mark.cpu_test
def test_extra_keys_align_with_complete_and_partial_checkpoint_hashes(partial, mamba):
    tracker = _tracker()
    request = Request(
        request_id="checkpoint-extra-keys",
        prompt_token_ids=list(range(16)),
        sampling_params=SamplingParams(max_tokens=1),
        pooling_params=None,
        block_hashes=[_hash(i) for i in range(4)],
        cache_salt="salt",
        lora_request=LoRARequest("adapter", 7, "/adapter"),
        mm_features=[
            MultiModalFeatureSpec(
                None, "image", "image", PlaceholderRange(offset=6, length=8)
            )
        ],
    )
    group = _group_config(
        block_size=8, blocks_per_chunk=2, tokens_per_hash=4, mamba=mamba
    )
    boundary = 12 if partial else 16
    key = make_offload_key(request.block_hashes[boundary // 4 - 1], 0)
    expected: list[tuple[object, ...]]
    if partial:
        tracker.record_partial_store(request, group, boundary, key)
        expected = [
            ("adapter", "salt"),
            ("adapter", ("image", 2)),
            ("adapter", ("image", -2)),
        ]
    else:
        tracker.record_store(request, group, 0, key)
        expected = [("adapter", ("image", 6), "salt"), ("adapter", ("image", -2))]
    [stored] = tracker.take_events([_stored_event([key])])
    assert stored.extra_keys == (expected[-1:] if mamba else expected)
    assert len(stored.extra_keys) == len(stored.block_hashes)


def test_mamba_store_uses_request_context():
    block_hashes = [_hash(i) for i in range(4)]
    request = Request(
        request_id="request",
        prompt_token_ids=list(range(1, 17)),
        sampling_params=SamplingParams(max_tokens=1),
        pooling_params=None,
        block_hashes=block_hashes,
    )
    group_config = _group_config(
        group_idx=1, block_size=8, tokens_per_hash=4, mamba=True
    )
    key = make_offload_key(block_hashes[3], group_config.group_idx)
    tracker = _tracker()
    tracker.on_new_request(request, (group_config,))

    [stored] = tracker.take_events(
        [
            OffloadingEvent(
                keys=[key],
                medium=Medium.CPU,
                removed=False,
                req_id="request",
                positions=[16],
            )
        ]
    )
    assert isinstance(stored, BlockStored)
    assert stored.block_hashes == [_wire_hash(block_hashes[3])]
    assert stored.parent_block_hash == _wire_hash(block_hashes[1])
    assert stored.token_ids == []
    assert stored.kv_cache_spec_kind == KVCacheSpecKind.MAMBA.value


def _real_request(
    req_id: str,
    token_ids: list[int],
    block_hashes: list[BlockHash],
    *,
    cache_salt: str | None = None,
) -> Request:
    return Request(
        request_id=req_id,
        prompt_token_ids=token_ids,
        sampling_params=SamplingParams(max_tokens=1),
        pooling_params=None,
        block_hashes=block_hashes,
        cache_salt=cache_salt,
    )


def test_direct_fs_releases_event_metadata(tmp_path):
    spec = FSOffloadingSpec(
        replace(
            make_offloading_config(
                spec_name="FSOffloadingSpec",
                cpu_bytes_to_use=None,
                extra_config={
                    "root_dir": str(tmp_path),
                    "self_describing_kv_events": True,
                },
            ),
            enable_kv_cache_events=True,
        )
    )
    tracker = OffloadingEventsTracker(spec.kv_events_config)
    group = _group_config()
    req = _real_request("req", list(range(12)), [_hash(i) for i in range(3)])
    tracker.on_new_request(req, (group,))
    keys = _record_chunks(tracker, req, group, 2)
    tracker.record_lookup(req, group, 2, make_offload_key(req.block_hashes[2], 0))
    tracker.on_request_removed(req.request_id)
    [stored] = tracker.take_events(
        [_stored_event(keys[:1], Medium.STORAGE, req_id=req.request_id, positions=[4])]
    )
    assert stored.token_ids == list(range(4))
    tracker.prune_retired_requests()
    assert not tracker._pending_event_metadata
    [placeholder] = tracker.take_events(
        [_stored_event(keys[1:], Medium.STORAGE, req_id=req.request_id, positions=[8])]
    )
    assert not placeholder.token_ids


def test_retired_request_context_survives_until_pruned():
    block_hashes = [_hash(i) for i in range(4)]
    request = _real_request("req", list(range(1, 17)), block_hashes)
    group_config = _group_config(block_size=4, blocks_per_chunk=2)
    key0 = make_offload_key(block_hashes[1], group_config.group_idx)
    key1 = make_offload_key(block_hashes[3], group_config.group_idx)
    tracker = _tracker()
    tracker.on_new_request(request, (group_config,))
    tracker.on_request_removed("req")

    [stored] = tracker.take_events(
        [_stored_event([key0], Medium.STORAGE, req_id="req", positions=[8])]
    )
    assert isinstance(stored, BlockStored)
    assert stored.token_ids == list(range(1, 9))

    tracker.prune_retired_requests()
    [placeholder] = tracker.take_events(
        [_stored_event([key1], Medium.STORAGE, req_id="req", positions=[16])]
    )
    assert isinstance(placeholder, BlockStored)
    assert placeholder.block_size == 0
    assert placeholder.token_ids == []


def test_reused_req_id_clears_prior_retirement():
    group_config = _group_config(block_size=4, blocks_per_chunk=1)
    tracker = _tracker()
    tracker.on_new_request(
        _real_request("req", [1, 2, 3, 4], [_hash(0)]), (group_config,)
    )
    tracker.on_request_removed("req")
    tracker.on_new_request(
        _real_request("req", [11, 12, 13, 14], [_hash(1)]), (group_config,)
    )
    tracker.prune_retired_requests()

    key = make_offload_key(_hash(1), group_config.group_idx)
    [stored] = tracker.take_events([_stored_event([key], req_id="req", positions=[4])])
    assert isinstance(stored, BlockStored)
    assert stored.token_ids == [11, 12, 13, 14]


def test_stale_event_after_reused_req_id_falls_back_to_placeholder():
    group_config = _group_config(block_size=4, blocks_per_chunk=1)
    old_key = make_offload_key(_hash(1), group_config.group_idx)
    tracker = _tracker()
    tracker.on_new_request(
        _real_request("req", list(range(1, 9)), [_hash(0), _hash(1)]),
        (group_config,),
    )
    tracker.on_request_removed("req")

    # Reuse req_id with a shorter prompt: stale event at pos 8 must not crash.
    tracker.on_new_request(
        _real_request("req", [11, 12, 13, 14], [_hash(10)]),
        (group_config,),
    )
    [shorter] = tracker.take_events(
        [_stored_event([old_key], Medium.STORAGE, req_id="req", positions=[8])]
    )
    assert isinstance(shorter, BlockStored)
    assert shorter.block_size == 0
    assert shorter.token_ids == []

    # Reuse req_id with a different prompt of equal length: hash mismatch must
    # not publish the new request's tokens under the old key.
    tracker.on_new_request(
        _real_request("req", list(range(21, 29)), [_hash(20), _hash(21)]),
        (group_config,),
    )
    [mismatched] = tracker.take_events(
        [_stored_event([old_key], Medium.STORAGE, req_id="req", positions=[8])]
    )
    assert isinstance(mismatched, BlockStored)
    assert mismatched.block_size == 0
    assert mismatched.token_ids == []

    # Non-positive position falls back to placeholder instead of asserting,
    # even when the last block hash matches block_hashes[-1].
    tail_key = make_offload_key(_hash(21), group_config.group_idx)
    [zero_pos] = tracker.take_events(
        [_stored_event([tail_key], Medium.STORAGE, req_id="req", positions=[0])]
    )
    assert isinstance(zero_pos, BlockStored)
    assert zero_pos.block_size == 0
    assert zero_pos.token_ids == []


def test_key_without_position_falls_back_alone():
    group_config = _group_config(block_size=4, blocks_per_chunk=1)
    keys = [make_offload_key(_hash(i), group_config.group_idx) for i in range(2)]
    tracker = _tracker()
    tracker.on_new_request(
        _real_request("req", list(range(1, 9)), [_hash(0), _hash(1)]),
        (group_config,),
    )

    unpositioned, positioned = tracker.take_events(
        [_stored_event(keys, Medium.STORAGE, req_id="req", positions=[None, 8])]
    )
    assert isinstance(unpositioned, BlockStored)
    assert unpositioned.block_size == 0
    assert isinstance(positioned, BlockStored)
    assert positioned.token_ids == [5, 6, 7, 8]


def test_retired_request_cap_applies_after_the_drain():
    group_config = _group_config(block_size=4, blocks_per_chunk=1)
    tracker = OffloadingEventsTracker(
        OffloadingKVEventsConfig(
            enable_kv_cache_events=True, self_describing_kv_events=True
        ),
        max_retired_request_contexts=1,
    )
    names = ("active", "old", "new")
    for i, name in enumerate(names):
        req = _real_request(name, [i * 10 + j for j in range(4)], [_hash(i)])
        tracker.on_new_request(req, (group_config,))
    tracker.on_request_removed("old")
    tracker.on_request_removed("new")

    def drain() -> list[BlockStored]:
        events = tracker.take_events(
            [
                _stored_event(
                    [make_offload_key(_hash(i), group_config.group_idx)],
                    Medium.STORAGE,
                    req_id=name,
                    positions=[4],
                )
                for i, name in enumerate(names)
            ]
        )
        return [event for event in events if isinstance(event, BlockStored)]

    # Both removed contexts exceed the cap but still describe this drain.
    active_ev, old_ev, new_ev = drain()
    assert active_ev.token_ids == [0, 1, 2, 3]
    assert old_ev.token_ids == [10, 11, 12, 13]
    assert new_ev.token_ids == [20, 21, 22, 23]

    active_ev, old_ev, new_ev = drain()
    assert active_ev.token_ids == [0, 1, 2, 3]
    assert old_ev.block_size == 0
    assert new_ev.token_ids == [20, 21, 22, 23]


def test_reset_keeps_request_contexts_for_post_reset_drain():
    group_config = _group_config(block_size=4, blocks_per_chunk=1)
    tracker = _tracker()
    tracker.on_new_request(
        _real_request("active", [1, 2, 3, 4], [_hash(0)]), (group_config,)
    )
    tracker.on_new_request(
        _real_request("done", [5, 6, 7, 8], [_hash(1)]), (group_config,)
    )
    tracker.on_request_removed("done")
    tracker.reset()

    active_ev, done_ev = list(
        tracker.take_events(
            [
                _stored_event(
                    [make_offload_key(_hash(0), group_config.group_idx)],
                    req_id="active",
                    positions=[4],
                ),
                _stored_event(
                    [make_offload_key(_hash(1), group_config.group_idx)],
                    Medium.STORAGE,
                    req_id="done",
                    positions=[4],
                ),
            ]
        )
    )
    assert isinstance(active_ev, BlockStored)
    assert isinstance(done_ev, BlockStored)
    assert active_ev.token_ids == [1, 2, 3, 4]
    assert done_ev.token_ids == [5, 6, 7, 8]

    tracker.prune_retired_requests()
    [after_prune] = list(
        tracker.take_events(
            [
                _stored_event(
                    [make_offload_key(_hash(1), group_config.group_idx)],
                    Medium.STORAGE,
                    req_id="done",
                    positions=[4],
                )
            ]
        )
    )
    assert isinstance(after_prune, BlockStored)
    assert after_prune.block_size == 0


def test_offloading_event_serializes_with_msgpack():
    event = OffloadingEvent(
        keys=[make_offload_key(_hash(0), 0), make_offload_key(_hash(1), 0)],
        medium=Medium.STORAGE,
        removed=False,
        locality=Locality.REMOTE,
        ownership="fs",
        removal_expected=True,
        req_id="req-1",
        positions=[16, 32],
    )
    encoded = msgspec.msgpack.encode(event)
    assert msgspec.msgpack.decode(encoded, type=OffloadingEvent) == event


def test_offloading_event_positions_mismatch_rejected():
    tracker = _tracker()
    event = _stored_event(
        [make_offload_key(_hash(0), 0), make_offload_key(_hash(1), 0)],
        req_id="req",
        positions=[4],
    )
    with pytest.raises(AssertionError, match="positions"):
        list(tracker.take_events([event]))


def test_take_events_publishes_routable_block_stored():
    block_size = 4
    tracker = _tracker()
    group_config = _group_config(block_size=block_size)
    req = _request(
        block_hashes=[_hash(i) for i in range(6)],
        token_count=block_size * 6,
    )
    keys = _record_chunks(tracker, req, group_config, num_chunks=6)

    for start in (0, 3):
        end = start + 3
        [event] = tracker.take_events([_stored_event(keys[start:end])])
        assert isinstance(event, BlockStored)
        assert event.medium == _CPU_MEDIUM.value
        assert event.block_hashes == [_wire_hash(_hash(i)) for i in range(start, end)]
        assert event.parent_block_hash == (
            _wire_hash(_hash(start - 1)) if start else None
        )
        assert event.block_size == block_size
        assert event.token_ids == list(
            range(start * block_size + 1, end * block_size + 1)
        )
        assert event.lora_id is None
        assert event.lora_name is None
        assert event.extra_keys == [None] * 3
        assert event.group_idx == 0
        assert event.kv_cache_spec_kind == KVCacheSpecKind.FULL_ATTENTION.value
        assert event.kv_cache_spec_sliding_window is None

    assert len(tracker._pending_event_metadata) == 6


@pytest.mark.parametrize(
    ("blocks_per_chunk", "stored_chunks", "expected_blocks"),
    [
        pytest.param(1, [0, 1, 3, 4], [[0, 1], [3, 4]], id="gap"),
        pytest.param(1, [2, 0, 1], [[2], [0, 1]], id="out_of_order"),
        pytest.param(2, [0, 1, 3], [[0, 1, 2, 3], [6, 7]], id="two_blocks_per_chunk"),
    ],
)
def test_stored_event_covers_chunks_that_follow_each_other(
    blocks_per_chunk, stored_chunks, expected_blocks
):
    tracker = _tracker()
    group_config = _group_config(block_size=4, blocks_per_chunk=blocks_per_chunk)
    num_chunks = max(stored_chunks) + 1
    num_blocks = num_chunks * blocks_per_chunk
    req = _request(
        block_hashes=[_hash(i) for i in range(num_blocks)], token_count=num_blocks * 4
    )
    keys = _record_chunks(tracker, req, group_config, num_chunks=num_chunks)

    events = tracker.take_events([_stored_event([keys[i] for i in stored_chunks])])

    assert [(event.block_hashes, event.token_ids) for event in events] == [
        (
            [_wire_hash(_hash(i)) for i in blocks],
            list(range(blocks[0] * 4 + 1, blocks[-1] * 4 + 5)),
        )
        for blocks in expected_blocks
    ]


def test_stored_event_ends_where_the_adapter_id_changes():
    """An adapter that is loaded again gets a new id, but keeps its block hashes."""
    tracker = _tracker()
    group_config = _group_config()
    hashes = [_hash(i) for i in range(4)]
    keys = [make_offload_key(block_hash, 0) for block_hash in hashes]
    for adapter_id, chunks in ((7, (0, 1)), (8, (2, 3))):
        req = _request(block_hashes=hashes, token_count=16, req_id=str(adapter_id))
        req.lora_request = LoRARequest("adapter", adapter_id, "/adapter")
        for chunk_idx in chunks:
            tracker.record_store(req, group_config, chunk_idx, keys[chunk_idx])

    events = tracker.take_events([_stored_event(keys)])

    assert [(event.lora_id, event.block_hashes) for event in events] == [
        (7, [_wire_hash(_hash(0)), _wire_hash(_hash(1))]),
        (8, [_wire_hash(_hash(2)), _wire_hash(_hash(3))]),
    ]


@pytest.mark.parametrize("blocks_per_chunk", [1, 2])
def test_stored_event_covers_windowed_chunks_that_follow_each_other(blocks_per_chunk):
    """Windowed chunks carry no tokens, so only their hashes show the order."""
    tracker = _tracker()
    group_config = _group_config(
        blocks_per_chunk=blocks_per_chunk, sliding_window_size_in_chunks=2
    )
    hashes = [_hash(i) for i in range(4 * blocks_per_chunk)]
    req = _request(block_hashes=hashes, token_count=4 * len(hashes))
    tracker.on_new_request(req, (group_config,))
    keys = _record_chunks(tracker, req, group_config, num_chunks=4)

    stored = _stored_event([keys[i] for i in (0, 1, 3)], req_id="req")
    events = tracker.take_events([stored])

    wire_hashes = [_wire_hash(block_hash) for block_hash in hashes]
    assert [(event.block_hashes, event.token_ids) for event in events] == [
        (wire_hashes[: 2 * blocks_per_chunk], []),
        (wire_hashes[3 * blocks_per_chunk :], []),
    ]


def test_state_checkpoints_keep_an_event_each():
    tracker = _tracker()
    req = _request(block_hashes=[_hash(i) for i in range(3)], token_count=12)
    keys = _record_chunks(tracker, req, _group_config(mamba=True), num_chunks=3)

    events = tracker.take_events([_stored_event(keys)])

    assert [event.block_hashes for event in events] == [
        [_wire_hash(_hash(i))] for i in range(3)
    ]


def test_stored_event_has_the_extra_keys_of_each_block():
    tracker = _tracker()
    req = _request(block_hashes=[_hash(i) for i in range(3)], token_count=12)
    req.cache_salt = "salt"
    keys = _record_chunks(tracker, req, _group_config(), num_chunks=3)

    [event] = tracker.take_events([_stored_event(keys)])

    assert event.extra_keys == [("salt",), None, None]


def test_promotion_emits_full_cpu_stored_event():
    tracker, _, _, key = _lookup_chunk()

    [event] = tracker.take_events([_stored_event([key])])

    assert isinstance(event, BlockStored)
    assert event.medium == MEDIUM_CPU
    assert event.block_hashes == [_wire_hash(_hash(0))]
    assert event.parent_block_hash is None
    assert event.token_ids == [1, 2, 3, 4]
    assert event.block_size == 4
    assert event.lora_id is None
    assert event.lora_name is None
    assert event.extra_keys == [None]
    assert event.group_idx == 0
    assert event.kv_cache_spec_kind == KVCacheSpecKind.FULL_ATTENTION.value
    assert event.kv_cache_spec_sliding_window is None


@pytest.mark.parametrize(
    ("blocks_per_chunk", "expected_hash_indices"),
    [(1, [63]), (2, [63, 127])],
)
def test_event_hashes_use_group_block_size(
    blocks_per_chunk: int, expected_hash_indices: list[int]
):
    tokens_per_hash = 4
    block_size = 256
    hashes_per_block = block_size // tokens_per_hash
    tracker = _tracker()
    group_config = _group_config(
        block_size=block_size,
        blocks_per_chunk=blocks_per_chunk,
        tokens_per_hash=tokens_per_hash,
    )
    req = _request(
        block_hashes=[_hash(i) for i in range(hashes_per_block * blocks_per_chunk)],
        token_count=block_size * blocks_per_chunk,
    )
    [key] = _record_chunks(tracker, req, group_config, num_chunks=1)

    [event] = tracker.take_events([_stored_event([key])])

    assert isinstance(event, BlockStored)
    assert event.block_hashes == [_wire_hash(_hash(i)) for i in expected_hash_indices]
    assert event.block_size == block_size
    assert len(event.token_ids) == block_size * blocks_per_chunk


def test_lookup_promotion_factor_gt_1_store_and_remove():
    block_size = 4
    blocks_per_chunk = 2
    tracker = _tracker()
    group_config = _group_config(
        block_size=block_size, blocks_per_chunk=blocks_per_chunk
    )
    req = _request(
        block_hashes=[_hash(i) for i in range(4)],
        token_count=block_size * blocks_per_chunk * 2,
    )
    keys = _record_lookup_chunks(tracker, req, group_config, num_chunks=2)

    [stored] = tracker.take_events([_stored_event(keys)])

    expected_hashes = [_wire_hash(_hash(i)) for i in range(4)]
    assert isinstance(stored, BlockStored)
    assert stored.block_hashes == expected_hashes
    assert stored.parent_block_hash is None
    assert stored.block_size == block_size
    assert len(stored.token_ids) == 4 * block_size

    assert len(tracker._pending_event_metadata) == 2

    removed = list(tracker.take_events([_removed_event(keys)]))
    assert len(removed) == 1
    assert isinstance(removed[0], BlockRemoved)
    assert removed[0].block_hashes == expected_hashes
    assert removed[0].medium == _CPU_MEDIUM.value
    assert removed[0].group_idx == 0
    assert not tracker._pending_event_metadata


def test_take_events_factor_gt_1_store_is_order_independent():
    blocks_per_chunk = 3
    tracker = _tracker()
    group_config = _group_config(blocks_per_chunk=blocks_per_chunk)
    req = _request(
        block_hashes=[_hash(i) for i in range(6)],
        token_count=4 * blocks_per_chunk * 2,
    )
    keys = _record_chunks(tracker, req, group_config, num_chunks=2)
    unknown_key = make_offload_key(_hash(12345), 0)

    events = list(tracker.take_events([_stored_event([keys[1], unknown_key, keys[0]])]))

    assert len(events) == 3
    chunk1, placeholder, chunk0 = events
    assert [len(event.block_hashes) for event in events] == [3, 1, 3]
    assert placeholder.block_size == 0
    assert placeholder.token_ids == []
    assert chunk0.parent_block_hash is None
    assert chunk1.parent_block_hash == chunk0.block_hashes[-1]


def test_take_events_opt_out_keeps_placeholders():
    tracker = _tracker(self_describing_kv_events=False)
    group_config = _group_config()
    req = _request(block_hashes=[_hash(i) for i in range(3)], token_count=12)
    keys = _record_chunks(tracker, req, group_config, num_chunks=3)
    _record_lookup_chunks(tracker, req, group_config, num_chunks=3)

    assert not tracker.self_describing_enabled
    assert not tracker._pending_event_metadata

    events = list(
        tracker.take_events(
            [
                _stored_event(keys),
                _removed_event(keys),
            ]
        )
    )
    assert len(events) == 4
    for event in events[:3]:
        assert isinstance(event, BlockStored)
        assert event.block_size == 0
        assert event.token_ids == []
        assert event.parent_block_hash is None
    assert isinstance(events[3], BlockRemoved)
    assert len(events[3].block_hashes) == 3


def test_mamba_chunk_store_emits_state_checkpoint_event():
    """A recurrent group's chunk is announced as one state checkpoint: the
    chunk's last hash, chained to its predecessor, with no tokens and
    kv_cache_spec_kind "mamba", so a consumer aligns it by hash."""
    tracker = _tracker()
    group_config = _group_config(
        group_idx=1, block_size=8, tokens_per_hash=4, mamba=True
    )
    req = _request(block_hashes=[_hash(i) for i in range(4)], token_count=16)
    keys = _record_chunks(tracker, req, group_config, num_chunks=2)

    events = list(tracker.take_events([_stored_event(keys[1:])]))

    assert len(events) == 1
    event = events[0]
    assert isinstance(event, BlockStored)
    assert event.block_hashes == [_wire_hash(_hash(3))]
    assert event.parent_block_hash == _wire_hash(_hash(1))
    assert event.token_ids == []
    assert event.block_size == 8
    assert event.group_idx == 1
    assert event.kv_cache_spec_kind == KVCacheSpecKind.MAMBA.value
    assert event.kv_cache_spec_sliding_window is None

    [removed] = tracker.take_events([_removed_event(keys[1:])])
    assert isinstance(removed, BlockRemoved)
    assert removed.block_hashes == [_wire_hash(_hash(3))]
    assert removed.group_idx == 1


def test_mamba_multi_hash_chunk_announces_only_last_hash():
    """In chunk mode a recurrent chunk spans several hashes, but only the
    last one is a resumable checkpoint; the others are not announced."""
    tracker = _tracker()
    group_config = _group_config(block_size=4, blocks_per_chunk=4, mamba=True)
    req = _request(block_hashes=[_hash(i) for i in range(8)], token_count=32)
    keys = _record_chunks(tracker, req, group_config, num_chunks=2)

    [event] = tracker.take_events([_stored_event(keys[1:])])
    assert isinstance(event, BlockStored)
    assert event.block_hashes == [_wire_hash(_hash(7))]
    assert event.parent_block_hash == _wire_hash(_hash(6))
    assert event.token_ids == []
    assert event.block_size == 4

    [removed] = tracker.take_events([_removed_event(keys[1:])])
    assert isinstance(removed, BlockRemoved)
    assert removed.block_hashes == [_wire_hash(_hash(7))]


@pytest.mark.parametrize(
    "record_method", ["record_partial_store", "record_partial_lookup"]
)
def test_mamba_partial_tail_event_is_state_checkpoint(record_method):
    tracker = _tracker()
    group_config = _group_config(
        block_size=16, blocks_per_chunk=1, mamba=True
    )._replace(hashes_per_chunk=4)
    req = _request(block_hashes=[_hash(i) for i in range(8)], token_count=32)
    key = make_offload_key(req.block_hashes[6], group_config.group_idx)

    getattr(tracker, record_method)(req, group_config, 28, key)
    [event] = tracker.take_events([_stored_event([key])])

    assert isinstance(event, BlockStored)
    assert event.block_hashes == [_wire_hash(_hash(6))]
    assert event.parent_block_hash == _wire_hash(_hash(5))
    assert event.token_ids == []
    assert event.block_size == 4
    assert event.kv_cache_spec_kind == KVCacheSpecKind.MAMBA.value


@pytest.mark.parametrize(
    "sliding_window_size_in_chunks",
    [1, 2],
    ids=["one-chunk-window", "sliding-window"],
)
def test_windowed_chunk_without_captured_store_keeps_placeholder(
    sliding_window_size_in_chunks: int,
):
    """A lookup does not know which pages of a windowed chunk are null."""
    tracker = _tracker()
    group_config = _group_config(
        sliding_window_size_in_chunks=sliding_window_size_in_chunks
    )
    req = _request(block_hashes=[_hash(i) for i in range(3)], token_count=12)
    keys = _record_lookup_chunks(tracker, req, group_config, num_chunks=3)

    assert not tracker._pending_event_metadata

    events = list(tracker.take_events([_stored_event(keys[:1])]))
    assert len(events) == 1
    assert isinstance(events[0], BlockStored)
    assert events[0].block_size == 0


@pytest.mark.parametrize("secondary_removal_in_same_batch", [False, True])
def test_primary_removal_preserves_metadata_for_same_batch_kvcr_store(
    secondary_removal_in_same_batch,
):
    """A removal must not drop the payload a later store in the same batch
    still needs, and must still drop it once no residency is left."""
    tracker = _tracker()
    group_config = _group_config(block_size=64, blocks_per_chunk=2)
    req = _request(block_hashes=[_hash(i) for i in range(4)], token_count=256)
    key = _record_chunks(tracker, req, group_config, num_chunks=2)[1]
    secondary_removal = _removed_event([key], ownership="kvcr")

    batch = [
        _removed_event([key]),
        _stored_event([key], ownership="kvcr", removal_expected=True),
    ]
    if secondary_removal_in_same_batch:
        batch.append(secondary_removal)
    events = list(tracker.take_events(batch))
    if not secondary_removal_in_same_batch:
        events += tracker.take_events([secondary_removal])
    removed, stored, final_removal = events

    hashes = [_wire_hash(_hash(2)), _wire_hash(_hash(3))]
    assert isinstance(removed, BlockRemoved)
    assert removed.block_hashes == hashes
    assert stored.block_size == 64
    assert stored.token_ids == list(range(129, 257))
    assert stored.parent_block_hash == _wire_hash(_hash(1))
    assert stored.block_hashes == hashes
    assert stored.ownership == "kvcr"
    assert final_removal.block_hashes == hashes

    # Nothing holds a residency now, so the payload is gone.
    [after_eviction] = tracker.take_events([_stored_event([key], ownership="kvcr")])
    assert after_eviction.block_size == 0


@pytest.mark.parametrize(
    "history", ["never_seen", "evicted", "retained", "secondary_only"]
)
@pytest.mark.parametrize("success", [False, True])
def test_pending_promotion_captures_payload_before_inventory(history, success):
    tracker = _tracker()
    req = _request(block_hashes=[_hash(0)], token_count=1600)
    group = _group_config(block_size=1600)
    key = make_offload_key(_hash(0), 0)
    if history != "never_seen":
        tracker.record_store(req, group, 0, key)
        if history == "evicted":
            list(tracker.take_events([_removed_event([key])]))
        elif history == "secondary_only":
            list(
                tracker.take_events(
                    [
                        _stored_event([key], ownership="kvcr", removal_expected=True),
                        _removed_event([key]),
                    ]
                )
            )

    primary = CPUOffloadingManager(num_chunks=1, enable_events=True)
    ctx = ReqContext(req_id="promotion")
    primary.prepare_store([key], [1600], ctx, trigger=StoreTrigger.ON_COMPUTE)

    scheduler = SimpleNamespace(manager=primary, _events_tracker=tracker)
    # A present-but-unreadable chunk now counts as a hit; the commit/readiness
    # layer is what defers the request.
    assert (
        OffloadingConnectorScheduler._maximal_prefix_lookup(
            scheduler,
            [key],
            ctx,
            req,
            group,
            0,
            probe=_LookupProbe(),
            results={},
        )
        == 1
    )
    assert primary.lookup([key], ctx)[0] is LookupResult.HIT_PENDING
    assert list(tracker.take_events(primary.take_events())) == []

    if history == "secondary_only":
        list(tracker.take_events([_removed_event([key], ownership="kvcr")]))

    if success:
        [event] = tracker.take_events(
            [_stored_event([key], ownership="kvcr", removal_expected=True)]
        )
        assert event.ownership == "kvcr"
        assert event.block_size == 1600
        assert event.token_ids == list(req.all_token_ids)
        assert event.block_hashes == [_wire_hash(_hash(0))]

    primary.complete_store(
        [key], [1600], ctx, trigger=StoreTrigger.ON_COMPUTE, success=success
    )
    raw_events = list(primary.take_events())
    if success:
        assert raw_events[0].removal_expected
    events = list(tracker.take_events(raw_events))
    if success:
        assert primary.lookup([key], ctx)[0] is LookupResult.HIT
        assert len(events) == 1 and isinstance(events[0], BlockStored)
        assert events[0].block_size == 1600
        list(
            tracker.take_events(
                [_removed_event([key]), _removed_event([key], ownership="kvcr")]
            )
        )
    else:
        assert primary.lookup([key], ctx)[0] is LookupResult.MISS
        assert events == []
    assert key not in tracker._pending_event_metadata


@pytest.mark.parametrize(
    "history", ["never_seen", "evicted", "retained", "secondary_only"]
)
@pytest.mark.parametrize("success", [False, True])
@pytest.mark.parametrize("recurrent", [False, True])
def test_partial_tail_pending_promotion_captures_payload_before_inventory(
    history, success, recurrent
):
    tracker = _tracker()
    group = _group_config(block_size=16, blocks_per_chunk=1, mamba=recurrent)._replace(
        hashes_per_chunk=4
    )
    req = _request(block_hashes=[_hash(i) for i in range(8)], token_count=32)
    boundary = 28
    key = make_offload_key(req.block_hashes[6], group.group_idx)
    if history != "never_seen":
        tracker.record_partial_store(req, group, boundary, key)
        if history == "evicted":
            list(tracker.take_events([_removed_event([key])]))
        elif history == "secondary_only":
            list(
                tracker.take_events(
                    [
                        _stored_event([key], ownership="kvcr", removal_expected=True),
                        _removed_event([key]),
                    ]
                )
            )

    primary = CPUOffloadingManager(num_chunks=1, enable_events=True)
    ctx = ReqContext(req_id="partial-tail-promotion")
    primary.prepare_store([key], [boundary], ctx, trigger=StoreTrigger.ON_COMPUTE)

    req_status = SimpleNamespace(
        req=req,
        make_req_context=lambda *_: ctx,
        boundary_key=lambda group_idx, b: key,
    )
    scheduler = SimpleNamespace(
        config=SimpleNamespace(kv_group_configs=[group]),
        manager=primary,
        _chunks_being_loaded=None,
        _events_tracker=tracker,
    )
    # A present chunk counts as a hit even before it is readable.
    keys_for_boundary = [(group, key)]
    assert OffloadingConnectorScheduler._apply_partial_tail_candidate(
        scheduler,
        req_status,
        boundary,
        keys_for_boundary,
        primary.lookup([key], ctx),
        bridge_pending=False,
        probe=_LookupProbe(),
    ) == _TailCandidate(hit=True, pending=False)
    assert primary.lookup([key], ctx)[0] is LookupResult.HIT_PENDING
    assert list(tracker.take_events(primary.take_events())) == []

    if history == "secondary_only":
        list(tracker.take_events([_removed_event([key], ownership="kvcr")]))

    expected_hashes = (
        [_wire_hash(_hash(6))]
        if recurrent
        else [_wire_hash(_hash(i)) for i in range(4, 7)]
    )
    expected_parent = _wire_hash(_hash(5 if recurrent else 3))
    expected_tokens = [] if recurrent else list(range(17, 29))

    if success:
        [event] = tracker.take_events(
            [_stored_event([key], ownership="kvcr", removal_expected=True)]
        )
        assert event.ownership == "kvcr"
        assert event.block_size == 4
        assert event.block_hashes == expected_hashes
        assert event.parent_block_hash == expected_parent
        assert event.token_ids == expected_tokens
        if recurrent:
            assert event.kv_cache_spec_kind == KVCacheSpecKind.MAMBA.value

    primary.complete_store(
        [key], [boundary], ctx, trigger=StoreTrigger.ON_COMPUTE, success=success
    )
    raw_events = list(primary.take_events())
    if success:
        assert raw_events[0].removal_expected
    events = list(tracker.take_events(raw_events))
    if success:
        assert primary.lookup([key], ctx)[0] is LookupResult.HIT
        assert len(events) == 1 and isinstance(events[0], BlockStored)
        assert events[0].block_size == 4
        assert events[0].block_hashes == expected_hashes
        assert events[0].parent_block_hash == expected_parent
        assert events[0].token_ids == expected_tokens
        list(
            tracker.take_events(
                [_removed_event([key]), _removed_event([key], ownership="kvcr")]
            )
        )
    else:
        assert primary.lookup([key], ctx)[0] is LookupResult.MISS
        assert events == []
    assert key not in tracker._pending_event_metadata


def test_partial_tail_lookup_retry_does_not_record_metadata():
    tracker = _tracker()
    group = _group_config(block_size=16, blocks_per_chunk=1)._replace(
        hashes_per_chunk=4
    )
    req = _request(block_hashes=[_hash(i) for i in range(8)], token_count=32)
    key = make_offload_key(req.block_hashes[6], group.group_idx)
    ctx = ReqContext(req_id="partial-tail-retry")

    req_status = SimpleNamespace(
        req=req,
        make_req_context=lambda *_: ctx,
        boundary_key=lambda group_idx, b: key,
    )
    scheduler = SimpleNamespace(
        config=SimpleNamespace(kv_group_configs=[group]),
        manager=SimpleNamespace(
            lookup=lambda keys, ctx: [LookupResult.RETRY] * len(keys)
        ),
        _chunks_being_loaded=None,
        _events_tracker=tracker,
    )
    assert OffloadingConnectorScheduler._apply_partial_tail_candidate(
        scheduler,
        req_status,
        boundary=28,
        keys_for_boundary=[(group, key)],
        results=[LookupResult.RETRY],
        bridge_pending=False,
        probe=_LookupProbe(),
    ) == _TailCandidate(hit=False, pending=True)
    assert key not in tracker._pending_event_metadata


def test_unconfirmed_bridge_chunk_pending_promotion_captures_payload():
    tracker = _tracker()
    group = _group_config(block_size=16, blocks_per_chunk=1)._replace(
        hashes_per_chunk=4
    )
    req = _request(block_hashes=[_hash(i) for i in range(6)], token_count=24)
    req.num_prompt_tokens = 24
    bridge_key = make_offload_key(req.block_hashes[3], group.group_idx)
    tail_key = make_offload_key(req.block_hashes[4], group.group_idx)

    primary = CPUOffloadingManager(num_chunks=2, enable_events=True)
    ctx = ReqContext(req_id="bridge-promotion")
    primary.prepare_store([bridge_key], [16], ctx, trigger=StoreTrigger.ON_COMPUTE)

    group_state = SimpleNamespace(
        offload_keys=[bridge_key],
        lookup_hit_end_chunk_idx=0,
    )
    req_status = SimpleNamespace(
        req=req,
        make_req_context=lambda *_: ctx,
        num_locally_computed_tokens=0,
        max_load_tokens=None,
        partial_tail_boundary=None,
        group_states=[group_state],
        boundary_key=lambda group_idx, b: tail_key,
        register_boundary_key=lambda group, b: tail_key,
    )
    scheduler = SimpleNamespace(
        config=SimpleNamespace(
            supports_partial_tail=True,
            tokens_per_hash=4,
            partial_tail_block_size=16,
            kv_group_configs=[group],
        ),
        num_hash_lookahead_tokens=4,
        manager=primary,
        _chunks_being_loaded=None,
        _events_tracker=tracker,
    )
    scheduler._apply_partial_tail_candidate = MethodType(
        OffloadingConnectorScheduler._apply_partial_tail_candidate, scheduler
    )

    # A pending bridge chunk counts as present, so the search does not wait;
    # the stubbed tail search finds no tail.
    assert (
        OffloadingConnectorScheduler._lookup_partial_tail_hit(
            scheduler,
            req_status,
            complete_hit=0,
            full_attention_hit_boundary=8,
            max_num_new_tokens=None,
            probe=_LookupProbe(),
            results={},
            req_context=ctx,
        )
        == 0
    )
    primary.complete_store(
        [bridge_key], [16], ctx, trigger=StoreTrigger.ON_COMPUTE, success=True
    )
    [stored] = tracker.take_events(primary.take_events())
    assert isinstance(stored, BlockStored)
    assert stored.block_size == 16
    assert stored.block_hashes == [_wire_hash(_hash(3))]
    assert stored.token_ids == list(range(1, 17))
    list(tracker.take_events([_removed_event([bridge_key])]))
    assert bridge_key not in tracker._pending_event_metadata

    fail_tracker = _tracker()
    fail_primary = CPUOffloadingManager(num_chunks=2, enable_events=True)
    fail_ctx = ReqContext(req_id="bridge-promotion-fail")
    fail_primary.prepare_store(
        [bridge_key], [16], fail_ctx, trigger=StoreTrigger.ON_COMPUTE
    )
    fail_scheduler = SimpleNamespace(
        config=scheduler.config,
        num_hash_lookahead_tokens=4,
        manager=fail_primary,
        _chunks_being_loaded=None,
        _events_tracker=fail_tracker,
    )
    fail_scheduler._apply_partial_tail_candidate = MethodType(
        OffloadingConnectorScheduler._apply_partial_tail_candidate, fail_scheduler
    )
    assert (
        OffloadingConnectorScheduler._lookup_partial_tail_hit(
            fail_scheduler,
            SimpleNamespace(
                req=req,
                make_req_context=lambda *_: fail_ctx,
                num_locally_computed_tokens=0,
                max_load_tokens=None,
                partial_tail_boundary=None,
                group_states=[group_state],
                boundary_key=lambda group_idx, b: tail_key,
                register_boundary_key=lambda group, b: tail_key,
            ),
            complete_hit=0,
            full_attention_hit_boundary=8,
            max_num_new_tokens=None,
            probe=_LookupProbe(),
            results={},
            req_context=fail_ctx,
        )
        == 0
    )
    fail_primary.complete_store(
        [bridge_key], [16], fail_ctx, trigger=StoreTrigger.ON_COMPUTE, success=False
    )
    assert list(fail_tracker.take_events(fail_primary.take_events())) == []
    assert bridge_key not in fail_tracker._pending_event_metadata

    retry_tracker = _tracker()
    retry_scheduler = SimpleNamespace(
        config=scheduler.config,
        num_hash_lookahead_tokens=4,
        manager=SimpleNamespace(
            lookup=lambda keys, ctx: [LookupResult.RETRY] * len(keys)
        ),
        _chunks_being_loaded=None,
        _events_tracker=retry_tracker,
    )
    retry_scheduler._apply_partial_tail_candidate = MethodType(
        OffloadingConnectorScheduler._apply_partial_tail_candidate, retry_scheduler
    )
    assert (
        OffloadingConnectorScheduler._lookup_partial_tail_hit(
            retry_scheduler,
            req_status,
            complete_hit=0,
            full_attention_hit_boundary=8,
            max_num_new_tokens=None,
            probe=_LookupProbe(),
            results={},
            req_context=ctx,
        )
        is None
    )
    assert bridge_key not in retry_tracker._pending_event_metadata


def test_partial_tail_multigroup_hit_pending_before_miss_captures_payload():
    tracker = _tracker()
    group0 = _group_config(group_idx=0, block_size=16, blocks_per_chunk=1)._replace(
        hashes_per_chunk=4
    )
    group1 = _group_config(
        group_idx=1, block_size=16, blocks_per_chunk=1, mamba=True
    )._replace(hashes_per_chunk=4)
    req = _request(block_hashes=[_hash(i) for i in range(8)], token_count=32)
    boundary = 28
    key0 = make_offload_key(req.block_hashes[6], group0.group_idx)
    key1 = make_offload_key(req.block_hashes[6], group1.group_idx)

    primary = CPUOffloadingManager(num_chunks=2, enable_events=True)
    ctx = ReqContext(req_id="multigroup-partial")
    primary.prepare_store([key0], [boundary], ctx, trigger=StoreTrigger.ON_COMPUTE)

    req_status = SimpleNamespace(
        req=req,
        make_req_context=lambda *_: ctx,
        boundary_key=lambda group_idx, b: key0 if group_idx == 0 else key1,
    )
    scheduler = SimpleNamespace(
        config=SimpleNamespace(kv_group_configs=[group0, group1]),
        manager=primary,
        _chunks_being_loaded=None,
        _events_tracker=tracker,
    )
    assert OffloadingConnectorScheduler._apply_partial_tail_candidate(
        scheduler,
        req_status,
        boundary=boundary,
        keys_for_boundary=[(group0, key0), (group1, key1)],
        results=primary.lookup([key0, key1], ctx),
        bridge_pending=False,
        probe=_LookupProbe(),
    ) == _TailCandidate(hit=False, pending=False)

    primary.complete_store(
        [key0], [boundary], ctx, trigger=StoreTrigger.ON_COMPUTE, success=True
    )
    [stored] = tracker.take_events(primary.take_events())
    assert isinstance(stored, BlockStored)
    assert stored.block_size == 4
    assert stored.block_hashes == [_wire_hash(_hash(i)) for i in range(4, 7)]
    assert stored.token_ids == list(range(17, 29))

    list(tracker.take_events([_removed_event([key0])]))
    assert tracker._pending_event_metadata == {}


def test_failed_pending_chunk_does_not_remove_shared_ready_prefix():
    tracker = _tracker()
    group = _group_config(block_size=1600, blocks_per_chunk=2)
    ready_req = _request(block_hashes=[_hash(0), _hash(1)], token_count=3200)
    failed_req = _request(block_hashes=[_hash(0), _hash(2)], token_count=3200)
    ready_key, failed_key = [make_offload_key(_hash(i), 0) for i in (1, 2)]
    primary = CPUOffloadingManager(num_chunks=2, enable_events=True)
    ctx = ReqContext(req_id="shared-prefix")
    primary.prepare_store([ready_key], [3200], ctx, trigger=StoreTrigger.ON_COMPUTE)
    tracker.record_store(ready_req, group, 0, ready_key)
    primary.complete_store([ready_key], [3200], ctx, trigger=StoreTrigger.ON_COMPUTE)
    [stored] = tracker.take_events(primary.take_events())
    assert stored.block_hashes == [_wire_hash(_hash(0)), _wire_hash(_hash(1))]

    primary.prepare_store([failed_key], [3200], ctx, trigger=StoreTrigger.ON_COMPUTE)
    scheduler = SimpleNamespace(manager=primary, _events_tracker=tracker)
    assert (
        OffloadingConnectorScheduler._maximal_prefix_lookup(
            scheduler,
            [failed_key],
            ctx,
            failed_req,
            group,
            0,
            probe=_LookupProbe(),
            results={},
        )
        == 1
    )
    primary.complete_store(
        [failed_key], [3200], ctx, trigger=StoreTrigger.ON_COMPUTE, success=False
    )
    assert list(tracker.take_events(primary.take_events())) == []
    assert primary.lookup([ready_key], ctx)[0] is LookupResult.HIT
    assert ready_key in tracker._pending_event_metadata
    assert failed_key not in tracker._pending_event_metadata


@pytest.mark.parametrize("success", [False, True])
def test_failed_pending_retry_preserves_replacement_metadata(success):
    tracker = _tracker()
    req = _request(block_hashes=[_hash(0)], token_count=1600)
    group = _group_config(block_size=1600)
    key = make_offload_key(_hash(0), 0)
    primary = CPUOffloadingManager(num_chunks=1, enable_events=True)
    ctx = ReqContext(req_id="retry")
    scheduler = SimpleNamespace(manager=primary, _events_tracker=tracker)
    for attempt in range(2):
        primary.prepare_store([key], [1600], ctx, trigger=StoreTrigger.ON_COMPUTE)

        assert (
            OffloadingConnectorScheduler._maximal_prefix_lookup(
                scheduler,
                [key],
                ctx,
                req,
                group,
                0,
                probe=_LookupProbe(),
                results={},
            )
            == 1
        )
        if attempt == 0:
            primary.complete_store(
                [key], [1600], ctx, trigger=StoreTrigger.ON_COMPUTE, success=False
            )
    # Drain the old failure only after the retry captured its metadata.
    old_cleanup = list(tracker.take_events(primary.take_events()))
    [inventory] = tracker.take_events(
        [_stored_event([key], ownership="kvcr", removal_expected=True)]
    )
    assert inventory.block_size == 1600
    assert inventory.token_ids == list(req.all_token_ids)
    assert old_cleanup == []
    assert primary.lookup([key], ctx)[0] is LookupResult.HIT_PENDING
    primary.complete_store(
        [key], [1600], ctx, trigger=StoreTrigger.ON_COMPUTE, success=success
    )
    events = list(tracker.take_events(primary.take_events()))
    assert len(events) == int(success)
    assert key in tracker._pending_event_metadata
    removals = [_removed_event([key], ownership="kvcr")]
    if success:
        removals.append(_removed_event([key]))
    list(tracker.take_events(removals))
    assert key not in tracker._pending_event_metadata


def test_pending_cpu_removal_consumes_hit_backfill_until_next_hit():
    tracker = _tracker()
    block_hashes = [_hash(0), _hash(1)]
    req = _request(block_hashes=block_hashes, token_count=8)
    group_config = _group_config(blocks_per_chunk=2)
    key = _record_chunks(tracker, req, group_config, num_chunks=1)[0]
    confirmed_meta = tracker._pending_event_metadata[key]
    lookup_req = _request(
        block_hashes=block_hashes,
        token_count=8,
        req_id="new-request",
    )

    tracker.record_lookup(
        lookup_req,
        group_config,
        0,
        key,
    )
    assert tracker._pending_event_metadata[key] is confirmed_meta

    list(
        tracker.take_events([_stored_event([key], Medium.STORAGE, ownership="custom")])
    )
    removed = list(tracker.take_events([_removed_event([key])]))
    assert len(removed) == 1
    assert removed[0].block_hashes == [
        _wire_hash(_hash(0)),
        _wire_hash(_hash(1)),
    ]

    stored = list(tracker.take_events([_stored_event([key])]))
    assert len(stored) == 1
    assert stored[0].block_size == 0
    assert stored[0].token_ids == []

    tracker.record_lookup(lookup_req, group_config, 0, key)
    removed = list(tracker.take_events([_removed_event([key])]))
    assert removed[0].block_hashes == [
        _wire_hash(_hash(0)),
        _wire_hash(_hash(1)),
    ]


@pytest.mark.parametrize(
    ("record_method", "position"),
    [("record_store", 0), ("record_partial_store", 4)],
)
def test_reoffload_preserves_secondary_residency(record_method, position):
    tracker, req, group_config, key = _lookup_chunk()
    [stored] = tracker.take_events(
        [
            _stored_event(
                [key],
                Medium.STORAGE,
                ownership="custom",
                removal_expected=True,
            )
        ]
    )

    getattr(tracker, record_method)(req, group_config, position, key)

    assert not gc.is_tracked(tracker._pending_event_metadata[key])
    list(tracker.take_events([_removed_event([key])]))
    assert key in tracker._pending_event_metadata
    [removed] = tracker.take_events(
        [_removed_event([key], Medium.STORAGE, ownership="custom")]
    )

    assert stored.token_ids == [1, 2, 3, 4]
    assert stored.ownership == removed.ownership == "custom"
    assert key not in tracker._pending_event_metadata


def _windowed_chunk(*, cache_salt: str | None = None):
    """A windowed chunk of four blocks: its tracker, a function that captures
    a store of it, the raw event of a CPU store, its key and its hashes."""
    block_hashes = [_hash(i) for i in range(4)]
    req = _real_request("req", list(range(16)), block_hashes, cache_salt=cache_salt)
    group_config = _group_config(blocks_per_chunk=4, sliding_window_size_in_chunks=1)
    key = make_offload_key(block_hashes[3], group_config.group_idx)
    tracker = _tracker()
    tracker.on_new_request(req, (group_config,))
    record_store = partial(tracker.record_store, req, group_config, 0, key)
    stored = _stored_event([key], removal_expected=True, req_id="req", positions=[16])
    return tracker, record_store, stored, key, [_wire_hash(h) for h in block_hashes]


@pytest.mark.cpu_test
@pytest.mark.parametrize("live_suffix_start", [0, 2])
def test_windowed_store_keeps_salt_only_on_the_first_block(live_suffix_start):
    tracker, record_store, stored, _, hashes = _windowed_chunk(cache_salt="salt")
    record_store(live_suffix_start)
    [event] = tracker.take_events([stored])

    assert isinstance(event, BlockStored)
    assert event.block_hashes == hashes[live_suffix_start:]
    assert event.extra_keys == [("salt",), None, None, None][live_suffix_start:]


def test_windowed_restore_keeps_hashes_another_tier_announces():
    """A key has one payload. While a secondary tier still announces the first
    store, a second CPU store that holds fewer blocks announces the same hashes,
    so the removals of both tiers match."""
    tracker, record_store, stored, key, hashes = _windowed_chunk()

    record_store()
    tier_stored = _stored_event([key], ownership="kvcr", removal_expected=True)
    events = list(tracker.take_events([stored, tier_stored, _removed_event([key])]))
    record_store(2)
    removals = [_removed_event([key], ownership="kvcr"), _removed_event([key])]
    events += tracker.take_events([stored, *removals])

    assert [event.block_hashes for event in events] == [hashes] * 6
    assert not tracker._pending_event_metadata


def test_windowed_restore_keeps_placeholder_removal_of_promoted_copy():
    """A promoted copy is announced as a placeholder. Storing the chunk again
    before the copy's removal is drained does not change what that removal
    names."""
    tracker, record_store, stored, key, hashes = _windowed_chunk()

    events = list(tracker.take_events([stored]))
    record_store(2)
    events += tracker.take_events([_removed_event([key])])
    events += tracker.take_events([stored, _removed_event([key])])

    assert [event.block_hashes for event in events] == [
        hashes[3:],
        hashes[3:],
        hashes[2:],
        hashes[2:],
    ]


def test_take_events_groups_removed_hashes_by_kv_group():
    tracker = _tracker()
    group0_config = _group_config(group_idx=0, blocks_per_chunk=2)
    group1_config = _group_config(group_idx=1, blocks_per_chunk=2)
    req0 = _request(block_hashes=[_hash(0), _hash(1)], token_count=8)
    req1 = _request(block_hashes=[_hash(10), _hash(11)], token_count=8)
    key0 = _record_chunks(tracker, req0, group0_config, num_chunks=1)[0]
    key1 = _record_chunks(tracker, req1, group1_config, num_chunks=1)[0]

    removed = list(tracker.take_events([_removed_event([key0, key1])]))

    assert len(removed) == 2
    by_group = {event.group_idx: event.block_hashes for event in removed}
    assert by_group == {
        0: [_wire_hash(_hash(0)), _wire_hash(_hash(1))],
        1: [_wire_hash(_hash(10)), _wire_hash(_hash(11))],
    }


def test_take_events_supports_restore_after_eviction():
    block_size = 4
    tracker = _tracker()
    group_config = _group_config(block_size=block_size)
    req = _request(block_hashes=[_hash(0)], token_count=block_size)
    key = _record_chunks(tracker, req, group_config, num_chunks=1)[0]

    first_store = list(tracker.take_events([_stored_event([key])]))
    assert len(first_store) == 1
    assert isinstance(first_store[0], BlockStored)
    assert first_store[0].token_ids == [1, 2, 3, 4]

    removed = list(tracker.take_events([_removed_event([key])]))
    assert len(removed) == 1
    assert isinstance(removed[0], BlockRemoved)
    assert not tracker._pending_event_metadata

    req.all_token_ids = [5, 6, 7, 8]
    tracker.record_store(req, group_config, chunk_idx=0, offload_key=key)

    second_store = list(tracker.take_events([_stored_event([key])]))
    assert len(second_store) == 1
    assert isinstance(second_store[0], BlockStored)
    assert second_store[0].token_ids == [5, 6, 7, 8]


def test_reset_cache_clears_side_table():
    tracker = _tracker()
    group_config = _group_config()
    req = _request(block_hashes=[_hash(i) for i in range(3)], token_count=12)
    _record_lookup_chunks(tracker, req, group_config, num_chunks=3)

    assert tracker._pending_event_metadata

    tracker.reset()

    assert not tracker._pending_event_metadata


def test_tiering_accepts_self_describing_kv_events():
    vllm_config = create_vllm_config(
        block_size=4,
        max_num_batched_tokens=16,
        disable_hybrid_kv_cache_manager=False,
    )
    vllm_config.kv_transfer_config = KVTransferConfig(
        kv_connector="OffloadingConnector",
        kv_role="kv_both",
        kv_connector_extra_config={
            "spec_name": "TieringOffloadingSpec",
            "cpu_bytes_to_use": 1 << 20,
            "self_describing_kv_events": True,
            "secondary_tiers": [{"type": "example"}],
        },
    )
    vllm_config.kv_events_config = KVEventsConfig(
        enable_kv_cache_events=True,
        publisher="null",
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=0,
        kv_cache_tensors=[],
        kv_cache_groups=[
            make_kv_cache_group(
                ["layer"],
                AttentionSpec(
                    block_size=4,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
            )
        ],
    )

    spec = TieringOffloadingSpec(
        build_offloading_config(vllm_config, as_single_stage(kv_cache_config))
    )
    tracker = OffloadingEventsTracker(spec.kv_events_config)

    assert spec.kv_events_config.enable_kv_cache_events
    assert spec.kv_events_config.self_describing_kv_events
    assert tracker.self_describing_enabled


def _build_tiering_spec(secondary_tiers, *, top_level_backpressure=None):
    vllm_config = create_vllm_config(
        block_size=4,
        max_num_batched_tokens=16,
        disable_hybrid_kv_cache_manager=False,
    )
    extra_config = {
        "spec_name": "TieringOffloadingSpec",
        "cpu_bytes_to_use": 1 << 20,
        "secondary_tiers": secondary_tiers,
    }
    if top_level_backpressure is not None:
        extra_config["backpressure"] = top_level_backpressure
    vllm_config.kv_transfer_config = KVTransferConfig(
        kv_connector="OffloadingConnector",
        kv_role="kv_both",
        kv_connector_extra_config=extra_config,
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=0,
        kv_cache_tensors=[],
        kv_cache_groups=[
            make_kv_cache_group(
                ["layer"],
                AttentionSpec(
                    block_size=4,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
            )
        ],
    )
    return TieringOffloadingSpec(
        build_offloading_config(vllm_config, as_single_stage(kv_cache_config))
    )


def test_partial_tier_backpressure_inherits_top_level_defaults():
    """A partial tier override still inherits missing fields.

    Field-by-field merge means an override that sets only `high_water_s`
    keeps `backpressure_cls` (and any other field) from the top-level
    default, so the resolved dict reaching the factory is complete.
    """
    spec = _build_tiering_spec(
        [{"type": "example", "backpressure": {"high_water_s": 0.1}}],
        top_level_backpressure={
            "backpressure_cls": "EMABackpressureDetector",
            "high_water_s": 0.5,
            "low_water_s": 0.05,
        },
    )

    resolved = spec.secondary_tier_configs[0]["backpressure"]
    # Tier override wins for the field it sets.
    assert resolved["high_water_s"] == 0.1
    # Missing fields fall back to the top-level default.
    assert resolved["backpressure_cls"] == "EMABackpressureDetector"
    assert resolved["low_water_s"] == 0.05


def test_tier_override_wins_over_top_level():
    """Precedence is tier override > top-level default, field-by-field."""
    spec = _build_tiering_spec(
        [
            {
                "type": "example",
                "backpressure": {"high_water_s": 0.1, "low_water_s": 0.02},
            }
        ],
        top_level_backpressure={
            "backpressure_cls": "EMABackpressureDetector",
            "high_water_s": 0.5,
            "low_water_s": 0.05,
        },
    )

    resolved = spec.secondary_tier_configs[0]["backpressure"]
    # Tier override wins for the fields it sets.
    assert resolved["high_water_s"] == 0.1
    assert resolved["low_water_s"] == 0.02
    # Fields only in top-level still fill in.
    assert resolved["backpressure_cls"] == "EMABackpressureDetector"


def test_tier_without_backpressure_stays_unconfigured():
    spec = _build_tiering_spec([{"type": "example"}])
    assert "backpressure" not in spec.secondary_tier_configs[0]


@pytest.mark.parametrize("partial", [False, True])
@pytest.mark.parametrize("mamba", [False, True])
@pytest.mark.parametrize("source", ["multimodal", "embeddings"])
@pytest.mark.cpu_test
def test_lookahead_events_match_gpu(partial, mamba, source):
    """Each announced hash carries the GPU event's lookahead and extra keys."""
    init_none_hash(sha256)
    lookahead = 5
    tracker = _tracker()
    tracker.num_hash_lookahead_tokens = lookahead
    block_size, hash_size = 8, 4
    group = _group_config(
        block_size=block_size,
        blocks_per_chunk=2,
        tokens_per_hash=hash_size,
        mamba=mamba,
    )
    end = 12 if partial else 16
    step = hash_size if partial else block_size
    token_ids = list(range(21))
    req = Request(
        "lookahead",
        token_ids,
        SamplingParams(max_tokens=1),
        None,
        # Starts in the first block's lookahead and belongs to the next block too.
        mm_features=[
            MultiModalFeatureSpec(
                None,
                "image",
                f"image-{offset}",
                PlaceholderRange(offset=offset, length=1),
            )
            for offset in (step, end)
        ]
        if source == "multimodal"
        else None,
        prompt_embeds=torch.arange(42, dtype=torch.float32).reshape(21, 2)
        if source == "embeddings"
        else None,
        block_hasher=get_request_block_hasher(hash_size, sha256, lookahead),
    )
    pool = BlockPool(
        num_gpu_blocks=8,
        enable_caching=True,
        hash_block_size=hash_size,
        enable_kv_cache_events=True,
        num_hash_lookahead_tokens=lookahead,
    )
    blocks = pool.get_new_blocks(end // step)
    checkpoint_hash = req.block_hashes[end // hash_size - 1]
    key = make_offload_key(checkpoint_hash, 0)
    if partial:
        for boundary, block in zip(range(step, end + 1, step), blocks):
            pool.cache_partial_block(req, block, boundary, 0, block_size)
        tracker.record_partial_store(req, group, end, key)
        raw_event = _stored_event([key])
    else:
        pool.cache_full_blocks(req, blocks, 0, len(blocks), block_size, 0)
        tracker.on_new_request(req, (group,))
        raw_event = OffloadingEvent(
            keys=[key],
            medium=Medium.CPU,
            removed=False,
            req_id=req.request_id,
            positions=[end],
        )
    del req
    [cpu_event] = tracker.take_events([raw_event])
    expected: dict[bytes | int, tuple[tuple[object, ...] | None, list[int]]] = {}
    for event in pool.take_events():
        assert isinstance(event, BlockStored)
        assert event.extra_keys is not None and event.lookahead_token_ids is not None
        expected.update(
            zip(
                event.block_hashes,
                zip(event.extra_keys, event.lookahead_token_ids, strict=True),
                strict=True,
            )
        )
    assert isinstance(cpu_event, BlockStored)
    assert cpu_event.block_hashes == (
        [_wire_hash(checkpoint_hash)] if mamba else list(expected)
    )
    assert cpu_event.token_ids == ([] if mamba else token_ids[:end])
    assert cpu_event.extra_keys == [
        expected[block_hash][0] for block_hash in cpu_event.block_hashes
    ]
    assert cpu_event.lookahead_token_ids == [
        expected[block_hash][1] for block_hash in cpu_event.block_hashes
    ]


def test_primary_reset_preserves_kvcr_cpu_removal_hashes():
    tracker = _tracker()
    group = _group_config(block_size=4, blocks_per_chunk=2)
    req = _request(block_hashes=[_hash(0), _hash(1)], token_count=8)
    [key] = _record_chunks(tracker, req, group, num_chunks=1)
    [stored] = tracker.take_events(
        [_stored_event([key], ownership="kvcr", removal_expected=True)]
    )
    tracker.reset()
    cleared, removed = tracker.take_events(
        [
            OffloadingEvent(keys=[], medium=Medium.CPU, removed=True, cleared=True),
            _removed_event([key], ownership="kvcr"),
        ]
    )
    assert cleared == AllBlocksCleared(medium=MEDIUM_CPU)
    assert removed.ownership == "kvcr"
    assert (
        removed.block_hashes
        == stored.block_hashes
        == [_wire_hash(_hash(0)), _wire_hash(_hash(1))]
    )


def test_tracker_cleared_event_drops_only_matching_residency():
    tracker = _tracker()
    group = _group_config()
    req = _request(block_hashes=[_hash(0)], token_count=4)
    key = _record_chunks(tracker, req, group, num_chunks=1)[0]
    secondary_store = _stored_event(
        [key],
        medium=Medium.STORAGE,
        locality=Locality.REMOTE,
        ownership="fs",
        removal_expected=True,
    )
    list(
        tracker.take_events([_stored_event([key], medium=Medium.CPU), secondary_store])
    )
    assert key in tracker._pending_event_metadata

    cleared_cpu = OffloadingEvent(
        keys=[], medium=Medium.CPU, removed=True, cleared=True
    )
    assert list(tracker.take_events([cleared_cpu])) == [
        AllBlocksCleared(medium=MEDIUM_CPU)
    ]
    # A different location with the same medium and owner must survive.
    cleared_local = OffloadingEvent(
        keys=[],
        medium=Medium.STORAGE,
        removed=True,
        cleared=True,
        locality=Locality.LOCAL,
        ownership="fs",
    )
    assert list(tracker.take_events([cleared_local])) == [
        AllBlocksCleared(medium=MEDIUM_STORAGE, locality="LOCAL", ownership="fs")
    ]
    assert key in tracker._pending_event_metadata

    cleared_storage = OffloadingEvent(
        keys=[],
        medium=Medium.STORAGE,
        removed=True,
        cleared=True,
        locality=Locality.REMOTE,
        ownership="fs",
    )
    assert list(tracker.take_events([cleared_storage])) == [
        AllBlocksCleared(medium=MEDIUM_STORAGE, locality="REMOTE", ownership="fs")
    ]
    assert not tracker._pending_event_metadata

    # A secondary store after a primary clear in the same batch retains metadata.
    tracker.record_store(req, group, chunk_idx=0, offload_key=key)
    events = list(tracker.take_events([cleared_cpu, secondary_store]))
    assert events[0] == AllBlocksCleared(medium=MEDIUM_CPU)
    assert isinstance(events[1], BlockStored)
    assert events[1].medium == MEDIUM_STORAGE
    assert key in tracker._pending_event_metadata


@pytest.mark.parametrize("tiered", [False, True])
def test_offloading_scheduler_reset_cache_emits_cpu_clear(
    tiered: bool, monkeypatch: pytest.MonkeyPatch, tmp_path
):
    monkeypatch.setattr(
        "vllm.v1.kv_offload.cpu.shared_offload_region.SHM_PATH", str(tmp_path)
    )
    vllm_config = create_vllm_config(
        block_size=4,
        max_num_batched_tokens=16,
        disable_hybrid_kv_cache_manager=False,
    )
    extra_config = {
        "cpu_bytes_to_use": 1 << 20,
    }
    if tiered:
        extra_config["spec_name"] = "TieringOffloadingSpec"
        extra_config["secondary_tiers"] = [{"type": "example"}]
    vllm_config.kv_transfer_config = KVTransferConfig(
        kv_connector="OffloadingConnector",
        kv_role="kv_both",
        kv_connector_extra_config=extra_config,
    )
    vllm_config.kv_events_config = KVEventsConfig(
        enable_kv_cache_events=True,
        publisher="null",
    )
    raw_kv_cache_config = KVCacheConfig(
        num_blocks=16,
        kv_cache_tensors=[],
        kv_cache_groups=[
            make_kv_cache_group(
                ["layer"],
                AttentionSpec(
                    block_size=4,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
            )
        ],
    )
    worker_region = (
        create_worker_offload_region(vllm_config, raw_kv_cache_config)
        if tiered
        else None
    )
    kv_cache_config = as_single_stage(raw_kv_cache_config)
    offload_config = build_offloading_config(vllm_config, kv_cache_config)
    spec = (
        TieringOffloadingSpec(offload_config)
        if tiered
        else CPUOffloadingSpec(offload_config)
    )
    try:
        scheduler = OffloadingConnectorScheduler(spec, vllm_config, kv_cache_config)
    except Exception:
        if worker_region is not None:
            worker_region.cleanup()
        raise
    if worker_region is not None:
        release_worker_region_on_shutdown(scheduler, worker_region)
    try:
        scheduler.reset_cache()
        assert list(scheduler.take_events()) == [AllBlocksCleared(medium=MEDIUM_CPU)]
    finally:
        scheduler.shutdown()


def test_offloading_scheduler_reset_cache_preserves_drained_kvcr_store_and_removal(
    monkeypatch: pytest.MonkeyPatch,
):
    """Secondary stores drained during reset_cache() keep chunk metadata."""
    vllm_config = create_vllm_config(
        block_size=4,
        max_num_batched_tokens=16,
        disable_hybrid_kv_cache_manager=False,
    )
    vllm_config.kv_transfer_config = KVTransferConfig(
        kv_connector="OffloadingConnector",
        kv_role="kv_both",
        kv_connector_extra_config={
            "cpu_bytes_to_use": 1 << 20,
            "block_size": 8,
            "self_describing_kv_events": True,
        },
    )
    vllm_config.kv_events_config = KVEventsConfig(
        enable_kv_cache_events=True,
        publisher="null",
    )
    raw_kv_cache_config = KVCacheConfig(
        num_blocks=16,
        kv_cache_tensors=[],
        kv_cache_groups=[
            make_kv_cache_group(
                ["layer"],
                AttentionSpec(
                    block_size=4,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
            )
        ],
    )
    kv_cache_config = as_single_stage(raw_kv_cache_config)
    offload_config = build_offloading_config(vllm_config, kv_cache_config)
    spec = CPUOffloadingSpec(offload_config)
    scheduler = OffloadingConnectorScheduler(spec, vllm_config, kv_cache_config)
    try:
        group = scheduler.config.kv_group_configs[0]
        req = _request(block_hashes=[_hash(0), _hash(1)], token_count=8)
        [key] = _record_chunks(scheduler._events_tracker, req, group, num_chunks=1)

        # Simulate TieringOffloadingManager.reset_cache() draining an in-flight
        # KVCR inventory event (no req_id/positions) alongside the primary clear.
        kvcr_events = [
            _stored_event([key], ownership="kvcr", removal_expected=True),
        ]
        orig_on_step_end = scheduler.manager.on_step_end

        def on_step_end(context):
            result = orig_on_step_end(context)
            if kvcr_events:
                result.events.extend(kvcr_events)
                kvcr_events.clear()
            return result

        monkeypatch.setattr(scheduler.manager, "on_step_end", on_step_end)

        scheduler.reset_cache()
        # A post-reset primary store recorded before take_events() must survive.
        req2 = _request(block_hashes=[_hash(2), _hash(3)], token_count=8, req_id="r2")
        [post_key] = _record_chunks(
            scheduler._events_tracker, req2, group, num_chunks=1
        )

        cleared, stored = list(scheduler.take_events())
        assert cleared == AllBlocksCleared(medium=MEDIUM_CPU)
        assert isinstance(stored, BlockStored)
        assert stored.ownership == "kvcr"
        assert stored.block_hashes == [_wire_hash(_hash(0)), _wire_hash(_hash(1))]
        assert stored.token_ids == list(req.all_token_ids)
        assert post_key in scheduler._events_tracker._pending_event_metadata

        kvcr_events.append(_removed_event([key], ownership="kvcr"))
        [removed] = list(scheduler.take_events())
        assert isinstance(removed, BlockRemoved)
        assert removed.ownership == "kvcr"
        assert removed.block_hashes == [_wire_hash(_hash(0)), _wire_hash(_hash(1))]
    finally:
        scheduler.shutdown()
