# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for EncoderRunner.gather_mm_embeddings (model runner V2).

Covers the speculative-drafter encoder-cache handling: the drafter reads one
position ahead of the target model (`draft_lookahead`). The +1 look-ahead
feature past the processed boundary is used when its encoder output is present
and tolerated (token-embedding fallback) when it is not, while a miss within
the processed range still fails loudly.
"""

import weakref
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from vllm.config.compilation import CUDAGraphMode
from vllm.model_executor.models.interfaces import SupportsEncoderCudaGraph
from vllm.multimodal.inputs import (
    MultiModalBatchedField,
    MultiModalFeatureSpec,
    MultiModalFieldElem,
    MultiModalKwargsItem,
    MultiModalSharedField,
    PlaceholderRange,
)
from vllm.multimodal.utils import get_mm_embedding_modality_masks
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache
from vllm.v1.worker.gpu.mm.encoder_runner import EncoderRunner
from vllm.v1.worker.gpu.model_states.interface import ModelState
from vllm.v1.worker.utils import reserve_encoder_cache_residency

pytestmark = pytest.mark.cpu_test

HIDDEN = 4


@pytest.mark.parametrize(
    "enabled,enforce_eager,supported,expected",
    [
        (True, False, True, True),
        (False, False, True, False),
        (True, True, True, False),
        (True, False, False, False),
    ],
)
def test_encoder_graph_configuration(enabled, enforce_eager, supported, expected):
    """Encoder graph eligibility is independent of decoder graph mode."""
    config = MagicMock()
    config.model_config.enforce_eager = enforce_eager
    config.model_config.dtype = torch.float32
    config.model_config.get_inputs_embeds_size.return_value = HIDDEN
    config.scheduler_config.max_num_batched_tokens = 8
    config.compilation_config.cudagraph_mode = CUDAGraphMode.NONE
    config.compilation_config.cudagraph_mm_encoder = enabled
    model = MagicMock(spec=SupportsEncoderCudaGraph) if supported else torch.nn.Module()
    state = _model_state(EncoderCache())
    with patch("vllm.v1.worker.gpu.model_states.interface.EncoderCudaGraphManager"):
        ModelState.__init__(state, config, model, state.encoder_cache, state.device)
    assert state.encoder_runner.has_cudagraph() is expected


def test_encoder_graph_unsupported_modality_uses_eager_output():
    """An image graph must not intercept another modality's encoder output."""
    from vllm.v1.worker.encoder_cudagraph import EncoderCudaGraphManager

    runner = _make_runner([], [])
    output = torch.ones(2, HIDDEN)
    runner.model = MagicMock()
    runner.model.embed_multimodal.return_value = [output]
    manager = MagicMock(spec=EncoderCudaGraphManager)
    manager.config = SimpleNamespace(modalities=["image"])
    manager.is_captured.return_value = True
    manager.supports_modality.side_effect = lambda modality: (
        EncoderCudaGraphManager.supports_modality(manager, modality)
    )
    manager.supports_batch.side_effect = lambda modality, mm_kwargs: (
        EncoderCudaGraphManager.supports_batch(manager, modality, mm_kwargs)
    )
    runner.cudagraph_manager = manager
    with patch(
        "vllm.v1.worker.gpu.mm.encoder_runner.group_and_batch_mm_kwargs",
        return_value=[("audio", 1, {"audio_values": torch.zeros(2)})],
    ):
        result = runner.execute_mm_encoder([("audio", MagicMock())])
    assert len(result) == 1
    assert result[0] is output
    manager.execute.assert_not_called()


def test_encoder_outputs_do_not_share_batch_storage():
    """Per-item slices of a batch output must not pin the whole batch in cache."""
    tokens_per_item = 3
    slices: list[torch.Tensor] = []

    def embed_multimodal(**kwargs):
        n = kwargs["pixel_values"].shape[0]
        flat = torch.randn(n * tokens_per_item, HIDDEN)
        slices.extend(
            flat[i * tokens_per_item : (i + 1) * tokens_per_item] for i in range(n)
        )
        return slices[-n:]

    def item() -> MultiModalKwargsItem:
        return MultiModalKwargsItem(
            {
                "pixel_values": MultiModalFieldElem(
                    data=torch.zeros(1), field=MultiModalBatchedField()
                )
            }
        )

    runner = _make_runner([], [])
    runner.model = MagicMock()
    runner.model.embed_multimodal.side_effect = embed_multimodal
    result = runner.execute_mm_encoder([("image", item()) for _ in range(4)])

    assert len(result) == 4
    for output, expected in zip(result, slices):
        assert output.untyped_storage().nbytes() == output.nbytes
        assert torch.equal(output, expected)


def _model_state(cache: EncoderCache) -> MagicMock:
    """A mock ModelState backed by a real EncoderCache."""
    state = MagicMock()
    state.encoder_cache = cache
    state.device = torch.device("cpu")
    return state


def _embeds_item(embeds: torch.Tensor) -> MultiModalKwargsItem:
    """A `prompt_embeds` kwargs item, as the HF renderer builds it."""
    return MultiModalKwargsItem(
        {
            "embedding": MultiModalFieldElem(
                data=embeds, field=MultiModalSharedField(batch_size=1)
            )
        }
    )


def _feature(identifier: str, offset: int, length: int) -> MultiModalFeatureSpec:
    return MultiModalFeatureSpec(
        data=None,
        modality="image",
        identifier=identifier,
        mm_position=PlaceholderRange(offset=offset, length=length),
    )


def _make_runner(
    features: list[MultiModalFeatureSpec],
    cached: list[MultiModalFeatureSpec],
) -> EncoderRunner:
    cache = EncoderCache()
    cache.mm_features["req0"] = features
    for f in cached:
        length = f.mm_position.get_num_embeds()
        cache.encoder_outputs[f.identifier] = torch.arange(
            length * HIDDEN, dtype=torch.float32
        ).reshape(length, HIDDEN)
    return EncoderRunner(
        model=None,  # unused by gather_mm_embeddings
        max_num_tokens=64,
        hidden_size=HIDDEN,
        encoder_cache=cache,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )


def _gather(
    runner: EncoderRunner,
    *,
    num_scheduled: int,
    draft_lookahead: int,
    num_computed: int = 0,
):
    # Single prefilling request, prefill_len large.
    return runner.gather_mm_embeddings(
        req_ids=["req0"],
        total_num_scheduled_tokens=num_scheduled,
        num_scheduled_tokens=np.array([num_scheduled]),
        query_start_loc=np.array([0]),
        prefill_lens=np.array([1000]),
        num_computed_tokens=np.array([num_computed]),
        draft_lookahead=draft_lookahead,
    )


def test_empty_pcp_segment_inside_image_span():
    """An idle PCP rank must not gather a zero-width slice of an image."""
    feature = _feature("image", offset=8, length=10)
    runner = _make_runner([feature], cached=[feature])

    mm_embeds, is_mm_embed = _gather(
        runner, num_scheduled=0, num_computed=10, draft_lookahead=0
    )

    assert mm_embeds == []
    assert is_mm_embed.numel() == 0


@pytest.mark.parametrize("with_embed_mask", [False, True])
def test_pcp_segments_gather_image_embeddings_in_local_order(with_embed_mask):
    """Repeated request IDs use each segment's absolute image offset."""
    feature = _feature("image", offset=8, length=10)
    if with_embed_mask:
        feature = replace(
            feature,
            mm_position=PlaceholderRange(
                offset=8,
                length=10,
                is_embed=torch.tensor(
                    [True, False, True, True, False, True, True, False, True, True]
                ),
            ),
        )
    runner = _make_runner([feature], cached=[feature])
    image = runner.encoder_cache.encoder_outputs[feature.identifier]
    # A leading text row, two noncontiguous parts of the same image, and an
    # empty PCP segment whose cursor is inside the image.
    starts = np.array([6, 14, 10])
    lengths = np.array([5, 5, 0])
    mm_embeds, is_mm_embed = runner.gather_mm_embeddings(
        req_ids=["req0"] * 3,
        total_num_scheduled_tokens=10,
        num_scheduled_tokens=lengths,
        query_start_loc=np.array([0, 5, 10, 10]),
        prefill_lens=np.full(3, 1000),
        num_computed_tokens=starts,
    )

    assert len(mm_embeds) == 2
    if with_embed_mask:
        expected = [image[:2], image[4:7]]
        expected_mask = [
            False,
            False,
            True,
            False,
            True,
            True,
            False,
            True,
            True,
            False,
        ]
    else:
        expected = [image[:3], image[6:10]]
        expected_mask = [False, False, True, True, True, True, True, True, True, False]
    for actual, reference in zip(mm_embeds, expected, strict=True):
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    assert is_mm_embed.tolist() == expected_mask


def test_draft_lookahead_uses_boundary_feature_when_cached():
    """The drafter's +1 look-ahead can reach the feature at offset ==
    processed_end (the next chunk). When its encoder output is already cached
    (the scheduler encoded it ahead), it is used for the look-ahead position
    rather than ignored."""
    f0 = _feature("h0", offset=0, length=8)
    f1 = _feature("h1", offset=8, length=8)  # starts exactly at processed_end
    runner = _make_runner([f0, f1], cached=[f0, f1])

    mm_embeds, is_mm_embed = _gather(runner, num_scheduled=8, draft_lookahead=1)

    # f0 covers positions 0..6 (+1 skew); f1's first embed covers position 7.
    assert len(mm_embeds) == 2
    assert [e.modality for e in mm_embeds] == ["image", "image"]
    assert bool(is_mm_embed[7])
    assert int(is_mm_embed.sum()) == 8


def test_draft_lookahead_tolerates_missing_boundary_feature():
    """When the +1 look-ahead feature past the processed boundary is not yet
    encoded, fall back to the token embedding (the draft token is verified by
    the target) instead of raising."""
    f0 = _feature("h0", offset=0, length=8)
    f1 = _feature("h1", offset=8, length=8)  # boundary feature, not cached
    runner = _make_runner([f0, f1], cached=[f0])

    mm_embeds, is_mm_embed = _gather(runner, num_scheduled=8, draft_lookahead=1)

    # Only f0 is gathered; f1's boundary position falls back silently.
    assert len(mm_embeds) == 1
    assert [e.modality for e in mm_embeds] == ["image"]
    assert not bool(is_mm_embed[7])
    assert int(is_mm_embed.sum()) == 7


@pytest.mark.parametrize("draft_lookahead", [1, 3])
@pytest.mark.parametrize("num_computed", [8, 9])
def test_draft_lookahead_ignores_freed_feature(draft_lookahead, num_computed):
    """A consumed feature may be freed without removing its request metadata."""
    freed = _feature("freed", offset=0, length=8)
    current = _feature("current", offset=8, length=8)
    runner = _make_runner([freed, current], cached=[freed, current])
    runner.encoder_cache.free_encoder_cache(freed.identifier)

    mm_embeds, is_mm_embed = _gather(
        runner,
        num_scheduled=4,
        draft_lookahead=draft_lookahead,
        num_computed=num_computed,
    )

    start = num_computed + draft_lookahead - current.mm_position.offset
    expected = runner.encoder_cache.encoder_outputs[current.identifier][
        start : start + 4
    ]
    assert len(mm_embeds) == 1
    torch.testing.assert_close(mm_embeds[0], expected)
    assert is_mm_embed.tolist() == [True] * 4


def test_draft_lookahead_raises_on_interior_miss():
    """A miss for a feature within the processed range (not the look-ahead
    boundary) is a real invariant violation and must fail loudly, even on the
    drafter path."""
    f0 = _feature("h0", offset=0, length=8)  # interior, within processed range
    runner = _make_runner([f0], cached=[])

    with pytest.raises(RuntimeError, match="Encoder cache miss"):
        _gather(runner, num_scheduled=8, draft_lookahead=1)


def test_target_path_raises_on_encoder_cache_miss():
    """On the target path (no look-ahead) a miss is a real invariant
    violation and must fail loudly."""
    f0 = _feature("h0", offset=0, length=8)
    runner = _make_runner([f0], cached=[])

    with pytest.raises(RuntimeError, match="Encoder cache miss"):
        _gather(runner, num_scheduled=8, draft_lookahead=0)


@pytest.mark.parametrize("draft_lookahead", [0, 1])
def test_multi_request_batch_gathers_per_request(draft_lookahead):
    """Two prefilling requests in one batch: per-request query bounds must be
    indexed by request, not applied as whole arrays."""
    a0 = _feature("a0", offset=0, length=8)
    b0 = _feature("b0", offset=0, length=8)
    cache = EncoderCache()
    cache.mm_features["req0"] = [a0]
    cache.mm_features["req1"] = [b0]
    for f in (a0, b0):
        cache.encoder_outputs[f.identifier] = torch.arange(
            f.mm_position.length * HIDDEN, dtype=torch.float32
        ).reshape(f.mm_position.length, HIDDEN)
    runner = EncoderRunner(
        model=None,
        max_num_tokens=64,
        hidden_size=HIDDEN,
        encoder_cache=cache,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )

    mm_embeds, is_mm_embed = runner.gather_mm_embeddings(
        req_ids=["req0", "req1"],
        total_num_scheduled_tokens=16,
        num_scheduled_tokens=np.array([8, 8]),
        query_start_loc=np.array([0, 8]),
        prefill_lens=np.array([1000, 1000]),
        num_computed_tokens=np.array([0, 0]),
        draft_lookahead=draft_lookahead,
    )

    # Both requests contribute a feature; with the +1 skew each marks 7 of its
    # 8 positions (the skew drops one), otherwise all 8.
    assert len(mm_embeds) == 2
    assert [e.modality for e in mm_embeds] == ["image", "image"]
    assert int(is_mm_embed.sum()) == (14 if draft_lookahead else 16)


def test_gather_preserves_mixed_modalities():
    """Modalities must be attached on tensors in gather order."""
    video = MultiModalFeatureSpec(
        data=None,
        modality="video",
        identifier="v0",
        mm_position=PlaceholderRange(offset=0, length=4),
    )
    audio = MultiModalFeatureSpec(
        data=None,
        modality="audio",
        identifier="a0",
        mm_position=PlaceholderRange(offset=4, length=4),
    )
    runner = _make_runner([video, audio], cached=[video, audio])

    mm_embeds, is_mm_embed = _gather(runner, num_scheduled=8, draft_lookahead=0)

    assert len(mm_embeds) == 2
    assert [e.modality for e in mm_embeds] == ["video", "audio"]
    assert int(is_mm_embed.sum()) == 8


def test_execute_mm_encoder_caches_outputs_without_gathering():
    """An encoder instance encodes and publishes, and must stop there.

    `ModelState.execute_mm_encoder` is the half of `get_mm_embeddings` that an
    EPD encoder instance needs: it runs no language model, so gathering would
    build an `inputs_embeds` nobody reads -- and the gather raises
    `Encoder cache miss` for any scheduled item absent from the local cache,
    which on a producer takes the whole engine down (the scheduler hands it
    items the connector already holds, and a producer has no load path).
    """
    cache = EncoderCache()
    state = _model_state(cache)
    embedding = torch.ones(2, HIDDEN)
    # (mm_hashes, [(modality, kwargs item), ...]), as prepare_mm_inputs returns.
    state.encoder_runner.prepare_mm_inputs.return_value = (
        ["hash0"],
        [("image", MagicMock())],
    )
    state.encoder_runner.execute_mm_encoder.return_value = [embedding]

    ModelState.execute_mm_encoder(state, {"req0": [0]})

    assert cache.encoder_outputs == {"hash0": embedding}
    state.encoder_runner.gather_mm_embeddings.assert_not_called()


def test_execute_mm_encoder_sorts_by_modality():
    """Items are encoded sorted by modality; outputs keep the input order."""
    mm_kwargs = [("video", 0), ("image", 1), ("video", 2), ("image", 3)]
    runner = _make_runner([], [])
    runner.model = MagicMock()
    runner.model.embed_multimodal.side_effect = lambda x: [torch.full((1, 1), x)]
    with patch(
        "vllm.v1.worker.gpu.mm.encoder_runner.group_and_batch_mm_kwargs",
        side_effect=lambda items, **_: [(m, 1, {"x": x}) for m, x in items],
    ) as group:
        outputs = runner.execute_mm_encoder(mm_kwargs)
    assert group.call_args.args[0] == [mm_kwargs[i] for i in (1, 3, 0, 2)]
    assert [int(o) for o in outputs] == [0, 1, 2, 3]


def test_execute_mm_encoder_is_a_noop_without_scheduled_items():
    """A step that schedules no encoder input must not touch the encoder."""
    cache = EncoderCache()
    state = _model_state(cache)
    state.encoder_runner.prepare_mm_inputs.return_value = ([], [])

    ModelState.execute_mm_encoder(state, {})

    assert not cache.encoder_outputs
    state.encoder_runner.execute_mm_encoder.assert_not_called()


def _pe_feature(identifier: str, embeds: torch.Tensor, offset: int = 0):
    return MultiModalFeatureSpec(
        data=_embeds_item(embeds),
        modality="prompt_embeds",
        identifier=identifier,
        mm_position=PlaceholderRange(offset=offset, length=embeds.shape[0]),
    )


def test_prepare_mm_inputs_passes_prompt_embeds_through():
    """`prompt_embeds` is already in embedding space, so no encoder may run.

    The renderer delivers prompt_embeds mixed with real media as an ordinary MM
    modality. prepare_mm_inputs must cache the tensor directly and keep it out
    of the encoder batch -- the vision encoder cannot consume it, and a missing
    cache entry makes the subsequent gather raise "Encoder cache miss".
    """
    prompt_embeds = torch.arange(2 * HIDDEN, dtype=torch.float32).view(2, HIDDEN)
    image_feature = MultiModalFeatureSpec(
        data=MagicMock(),
        modality="image",
        identifier="hash_img",
        mm_position=PlaceholderRange(offset=2, length=2),
    )
    runner = _make_runner(
        [_pe_feature("hash_pe", prompt_embeds), image_feature], cached=[]
    )

    mm_hashes, mm_kwargs = runner.prepare_mm_inputs({"req0": [0, 1]})

    # Only the image remains for the encoder; the embeds are already cached.
    assert mm_hashes == ["hash_img"]
    assert [modality for modality, _ in mm_kwargs] == ["image"]
    assert torch.equal(runner.encoder_cache.encoder_outputs["hash_pe"], prompt_embeds)


def test_prepare_mm_inputs_skips_cached_prompt_embeds():
    """A prompt_embeds item already in the cache must not be re-uploaded."""
    prompt_embeds = torch.ones(3, HIDDEN)
    feature = _pe_feature("hash_pe", prompt_embeds)
    runner = _make_runner([feature], cached=[feature])
    sentinel = runner.encoder_cache.encoder_outputs["hash_pe"]

    mm_hashes, mm_kwargs = runner.prepare_mm_inputs({"req0": [0]})

    assert mm_hashes == [] and mm_kwargs == []
    assert runner.encoder_cache.encoder_outputs["hash_pe"] is sentinel


def test_execute_mm_encoder_skips_encoder_for_prompt_embeds_only():
    """A batch of nothing but prompt_embeds must not invoke the encoder."""
    prompt_embeds = torch.ones(3, HIDDEN)
    runner = _make_runner([_pe_feature("hash_pe", prompt_embeds)], cached=[])
    state = _model_state(runner.encoder_cache)
    state.encoder_runner.prepare_mm_inputs.side_effect = runner.prepare_mm_inputs

    ModelState.execute_mm_encoder(state, {"req0": [0]})

    state.encoder_runner.execute_mm_encoder.assert_not_called()
    assert torch.equal(runner.encoder_cache.encoder_outputs["hash_pe"], prompt_embeds)


def test_encoder_timing_stats_registry():
    runner = _make_runner([], [])
    runner.enable_timing = True

    with runner.timed_encoder_operation({"r1"}):
        pass
    with runner.timed_encoder_operation({"r1"}):
        pass

    stats = runner.get_encoder_timing_stats()
    assert set(stats) == {"r1"}
    assert stats["r1"]["num_encoder_calls"] == 2
    assert stats["r1"]["encoder_forward_secs"] >= 0
    assert runner.get_encoder_timing_stats() == {}


class _LimitedCloneAllocator(TorchDispatchMode):
    def __init__(self, successful_copies):
        super().__init__()
        self.successful_copies = successful_copies
        self.attempts = 0
        self.copy_refs = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func is torch.ops.aten._foreach_clone.default:
            tensors = args[0]
            results = []
            for t in tensors:
                self.attempts += 1
                if self.attempts > self.successful_copies:
                    raise torch.OutOfMemoryError("Compaction allocation exhausted")
                c = func([t])[0]
                self.copy_refs.append(weakref.ref(c))
                results.append(c)
            return results
        return func(*args, **(kwargs or {}))


def test_encoder_connector_avoids_full_batch_copies_and_never_relocates():
    """With EC connector active, full batches stay zero-copy and registered
    entries (both local and externally inserted pool views) never move."""
    cache = EncoderCache()
    cache.allow_storage_relocation = False
    outputs = list(torch.arange(16).reshape(2, 8).unbind(0))
    with _LimitedCloneAllocator(0) as allocator:
        cache.add_encoder_outputs(["local_a", "local_b"], outputs)
    assert allocator.attempts == 0
    assert cache.encoder_outputs["local_a"] is outputs[0]
    assert cache.encoder_outputs["local_b"] is outputs[1]
    # Cropped insertion still compacts before any connector registers it.
    cropped = list(torch.arange(16).reshape(2, 8).unbind(0))[:1]
    cache.add_encoder_outputs(["cropped"], cropped)
    assert (
        cache.encoder_outputs["cropped"].untyped_storage().nbytes()
        == cache.encoder_outputs["cropped"].nbytes
    )
    # External connector pool views are never tracked or relocated on eviction.
    pool_views = list(torch.arange(32).reshape(4, 8).unbind(0))
    cache.encoder_outputs.update(zip(("remote_a", "remote_b"), pool_views[:2]))
    # Overwriting a hash must not relocate surviving siblings from an earlier batch.
    replacement = torch.ones(8)
    with _LimitedCloneAllocator(0) as allocator:
        cache.add_encoder_outputs(["local_a"], [replacement])
        cache.free_encoder_caches(["local_a", "remote_a"])
    assert allocator.attempts == 0
    assert cache.encoder_outputs["local_b"] is outputs[1]
    assert cache.encoder_outputs["remote_b"] is pool_views[1]
    assert not cache._storage_groups
    assert not cache._hash_to_storage


@pytest.mark.parametrize("duplicate_hash", [False, True])
def test_encoder_insertion_does_not_retain_unowned_storage(duplicate_hash):
    cache = EncoderCache()
    outputs = list(torch.arange(16).reshape(2, 8).unbind(0))
    hashes = ["same", "same"] if duplicate_hash else ["cropped"]
    cache.add_encoder_outputs(hashes, outputs if duplicate_hash else outputs[:1])
    assert len(cache.encoder_outputs) == 1
    output = next(iter(cache.encoder_outputs.values()))
    torch.testing.assert_close(output, outputs[1 if duplicate_hash else 0])
    assert output.untyped_storage().nbytes() == output.nbytes


@pytest.mark.parametrize(
    ("operation", "successful_copies"),
    [("evict", 0), ("evict", 1), ("insert", 1)],
)
def test_encoder_compaction_oom_preserves_entries_and_releases_partial_copies(
    operation, successful_copies
):
    """Compaction must fail atomically at both insertion and eviction."""
    cache = EncoderCache()
    independent = torch.ones(8)
    cache.add_encoder_outputs(["other"], [independent])
    outputs = list(torch.arange(48).reshape(6, 8).unbind(0))
    hashes = ["a", "b", "c", "d", "e", "f"]
    if operation == "evict":
        cache.add_encoder_outputs(hashes, outputs)
        hashes, outputs = hashes[3:], outputs[3:]
    else:
        hashes, outputs = hashes[:3], outputs[:3]
    expected = dict(zip(hashes, outputs))
    with _LimitedCloneAllocator(successful_copies) as allocator:
        if operation == "evict":
            cache.free_encoder_caches(["a", "b", "c"])
        else:
            cache.add_encoder_outputs(hashes, outputs)
    assert allocator.attempts == successful_copies + 1
    assert all(ref() is None for ref in allocator.copy_refs)
    assert set(cache.encoder_outputs) == set(expected) | {"other"}
    assert cache.encoder_outputs["other"] is independent
    for key, original in expected.items():
        assert cache.encoder_outputs[key] is original


@pytest.mark.parametrize("partial_insertion", [False, True])
def test_encoder_compaction_does_not_copy_more_than_it_reclaims(partial_insertion):
    """Small evictions retain views until enough backing storage is unused."""
    cache = EncoderCache()
    independent = torch.ones(8)
    cache.add_encoder_outputs(["other"], [independent])
    outputs = list(torch.arange(32).reshape(4, 8).unbind(0))
    keys = ["a", "b", "c", "d"]
    with _LimitedCloneAllocator(0) as allocator:
        cache.add_encoder_outputs(
            keys[1:] if partial_insertion else keys,
            outputs[1:] if partial_insertion else outputs,
        )
        cache.free_encoder_cache("a")
    assert allocator.attempts == 0
    assert all(cache.encoder_outputs[keys[i]] is outputs[i] for i in range(1, 4))

    cache.free_encoder_cache("b")
    for i in range(2, 4):
        current = cache.encoder_outputs[keys[i]]
        torch.testing.assert_close(current, outputs[i])
        assert current.untyped_storage().nbytes() == current.nbytes
    assert cache.encoder_outputs["other"] is independent

    # Evicting an entire shared allocation together needs no copy.
    full_batch = list(torch.arange(32).reshape(4, 8).unbind(0))
    full_keys = ["w", "x", "y", "z"]
    with _LimitedCloneAllocator(0) as allocator:
        cache.add_encoder_outputs(full_keys, full_batch)
        cache.free_encoder_caches(full_keys)
    assert allocator.attempts == 0
    assert not cache._storage_groups
    assert not cache._hash_to_storage


def test_consumed_cpu_input_updates_are_request_local_and_replayable():
    """Release one occurrence, keep layout/embeddings, then restore encode input."""
    pixels = torch.ones(8, HIDDEN)
    feature = replace(_feature("same", 0, 8), data=_embeds_item(pixels))
    later = replace(feature, mm_position=PlaceholderRange(offset=16, length=8))
    source = [feature, later]
    cache = EncoderCache()
    cache.add_request("a", source)
    cache.add_request("b", source)
    cache.encoder_outputs["same"] = torch.ones(8, HIDDEN)
    cache.update_encoder_inputs("a", {0: None})
    assert cache.mm_features["a"][0].data is None
    assert cache.mm_features["a"][0].mm_position is feature.mm_position
    assert cache.mm_features["a"][1].data is feature.data
    assert cache.mm_features["b"][0].data is feature.data
    assert source[0].data is not None
    assert "same" in cache.encoder_outputs
    cache.free_encoder_cache("same")
    cache.update_encoder_inputs("a", {0: source[0].data})
    runner = EncoderRunner(
        model=torch.nn.Module(),
        max_num_tokens=32,
        hidden_size=HIDDEN,
        encoder_cache=cache,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )
    hashes, inputs = runner.prepare_mm_inputs({"a": [0]})
    assert hashes == ["same"]
    assert inputs == [(feature.modality, feature.data)]


def test_consumed_cpu_input_releases_storage_before_request_finishes():
    """The request may stay alive after its worker-owned storage is freed."""
    cache = EncoderCache()
    pixels = torch.ones(8, HIDDEN)
    ref = weakref.ref(pixels)
    cache.add_request("a", [replace(_feature("h", 0, 8), data=_embeds_item(pixels))])
    del pixels
    assert ref() is not None
    cache.update_encoder_inputs("a", {0: None})
    assert ref() is None
    assert "a" in cache.mm_features


# ------------------ encoder cache residency profiling ------------------ #
def _dummy_outputs(num_items: int, tokens: int, hidden: int = 16):
    return [torch.zeros(tokens, hidden, dtype=torch.bfloat16) for _ in range(num_items)]


def test_residency_reservation_covers_the_cache_shortfall():
    """The dummy batch only covers the compute budget; the cache may hold more."""
    cache: dict[str, torch.Tensor] = {}
    outputs = _dummy_outputs(num_items=2, tokens=100)

    cache_bytes = reserve_encoder_cache_residency(cache, outputs, 1000)

    # 1000 tokens of capacity, 200 already resident in the dummy outputs.
    assert cache["tmp_residency"].shape == (800, 16)
    assert cache["tmp_residency"].dtype == torch.bfloat16
    assert cache_bytes == 1000 * 16 * 2


def test_residency_reservation_is_a_noop_when_the_batch_already_fills_the_cache():
    cache: dict[str, torch.Tensor] = {}
    outputs = _dummy_outputs(num_items=2, tokens=100)

    cache_bytes = reserve_encoder_cache_residency(cache, outputs, 200)

    assert cache == {}
    assert cache_bytes == 200 * 16 * 2


def test_residency_reservation_tolerates_no_dummy_outputs():
    cache: dict[str, torch.Tensor] = {}
    assert reserve_encoder_cache_residency(cache, [], 1000) == 0
    assert cache == {}


def test_gather_attaches_batch_placement():
    """Each gathered embedding carries the batch positions it fills, so Omni
    models can rebuild per-modality masks without reading input_ids. Covers an
    audio-in-video span (shared by both items, split by is_embed) of a second,
    chunked request."""
    pattern = ["v", "v", "a", "v", "a", "a", "v", "a"]
    span_features = [
        MultiModalFeatureSpec(
            data=None,
            modality=modality,
            identifier=modality,
            mm_position=PlaceholderRange(
                offset=2,
                length=len(pattern),
                is_embed=torch.tensor([m == modality[0] for m in pattern]),
            ),
        )
        for modality in ("video", "audio")
    ]
    image = _feature("image", offset=0, length=4)
    cache = EncoderCache()
    cache.mm_features["req0"] = [image]
    cache.mm_features["req1"] = span_features
    cache.encoder_outputs["image"] = torch.zeros(4, HIDDEN)
    for f in span_features:
        cache.encoder_outputs[f.identifier] = torch.zeros(4, HIDDEN)
    runner = EncoderRunner(
        model=None,
        max_num_tokens=64,
        hidden_size=HIDDEN,
        encoder_cache=cache,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )

    # req0 schedules 3 image tokens; req1 resumes at token 5 (span index 3).
    mm_embeds, is_mm_embed = runner.gather_mm_embeddings(
        req_ids=["req0", "req1"],
        total_num_scheduled_tokens=8,
        num_scheduled_tokens=np.array([3, 5]),
        query_start_loc=np.array([0, 3]),
        prefill_lens=np.array([1000, 1000]),
        num_computed_tokens=np.array([0, 5]),
    )

    masks = get_mm_embedding_modality_masks(mm_embeds, is_mm_embed)
    assert masks is not None
    batch = ["i"] * 3 + pattern[3:]
    for modality, mask in masks.items():
        assert mask.tolist() == [m == modality[0] for m in batch], modality
    assert sum(int(m.sum()) for m in masks.values()) == int(is_mm_embed.sum())
    for embeds, mask in zip(
        mm_embeds, (masks["image"], masks["video"], masks["audio"])
    ):
        assert embeds.shape[0] == int(mask.sum())
