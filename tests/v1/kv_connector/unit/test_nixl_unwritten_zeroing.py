# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Zeroing of the local attention pages a NIXL pull leaves unwritten.

The scheduler skips alloc-time zeroing for blocks an async load fills, so every
page the pull does not write must be zeroed by the connector, and on a failed
pull every page. No GPU or NIXL required.
"""

from types import SimpleNamespace

import pytest
import torch

from vllm.distributed.kv_transfer.kv_connector.v1.nixl import page_zeroer
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import ReqMeta
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.page_zeroer import (
    PageZeroer,
    page_segments,
    unwritten_blocks,
)

POISON = 0xFF


def test_unwritten_blocks_whole_blocks():
    assert unwritten_blocks([4, 5, 6, 7], {5, 7}) == [4, 6]
    assert unwritten_blocks([4, 5], {4, 5}) == []
    assert unwritten_blocks([4, 5], set()) == [4, 5]
    # Duplicates in the request's list are zeroed once.
    assert unwritten_blocks([4, 4, 5], set()) == [4, 5]


def test_unwritten_blocks_sub_block_units():
    # ratio 4: block 2 owns units 8..11. A partly written block counts as
    # touched; the receive post-process zeroes its token tail.
    assert unwritten_blocks([2, 3, 9], {8, 9, 12}, ratio=4) == [9]
    assert unwritten_blocks([2, 3], {11}, ratio=4) == [3]


def test_page_segments_block_major():
    cache = torch.zeros(6, 4, 8, dtype=torch.bfloat16)
    ((addr, stride, page, n),) = page_segments(cache, None)
    assert (addr, stride, page, n) == (cache.data_ptr(), 64, 64, 6)


def test_page_segments_padded_page():
    # A layer view narrower than the shared block stride (hybrid page padding).
    backing = torch.zeros(6, 96, dtype=torch.uint8)
    view = backing[:, :40].view(6, 5, 8)
    ((addr, stride, page, n),) = page_segments(view, None)
    assert (addr, stride, page, n) == (backing.data_ptr(), 96, 40, 6)


def test_page_segments_outer_head_dim():
    # Heads laid out outside the block stride (LHBNC-like): one segment each.
    backing = torch.zeros(3, 6, 4, 8, dtype=torch.uint8)  # [H, B, N, C]
    view = backing.permute(1, 0, 2, 3)  # [B, H, N, C]
    segs = page_segments(view, None)
    assert [s[0] - backing.data_ptr() for s in segs] == [0, 192, 384]
    assert {(s[1], s[2], s[3]) for s in segs} == {(32, 32, 6)}


def test_page_segments_flat_view():
    flat = torch.zeros(6 * 48, dtype=torch.uint8)
    assert page_segments(flat, 48) == [(flat.data_ptr(), 48, 48, 6)]


def _poisoned(*shape):
    return torch.full(shape, POISON, dtype=torch.uint8)


def test_page_zeroer_zeroes_only_given_pages():
    a, b = _poisoned(6, 4, 8), _poisoned(6, 4, 8)
    other = _poisoned(6, 4, 8)
    zeroer = PageZeroer({0: [a, b], 2: [other]}, {0: None, 2: None})
    assert zeroer.groups == (0, 2)
    zeroer.zero({0: [1, 4], 1: [0], 2: []})
    for cache in (a, b):
        assert not cache[[1, 4]].any()
        assert (cache[[0, 2, 3, 5]] == POISON).all()
    assert (other == POISON).all()


def test_page_zeroer_keeps_padding_and_widest_overlay():
    backing = _poisoned(6, 96)
    narrow = backing[:, :16].view(6, 2, 8)
    wide = backing[:, :40].view(6, 5, 8)
    zeroer = PageZeroer({0: [narrow, wide]}, {0: None})
    zeroer.zero({0: [3]})
    assert not backing[3, :40].any()
    # Bytes past the attention page belong to no attention layer here.
    assert (backing[3, 40:] == POISON).all()
    assert (backing[[0, 1, 2, 4, 5]] == POISON).all()


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="needs a CUDA device"
            ),
        ),
    ],
)
def test_page_zeroer_zeroes_packed_slots(device, monkeypatch):
    """A group packed as slots of the block-outermost rows (the release DSpark
    draft on Kimi K3.1): its block IDs are slot IDs, and a slot holds its
    layers' pages side by side, slots a row's bytes / slots apart. Zeroing
    slots clears exactly their pages, not the rest of their rows nor the
    slots' padding; on CUDA through the zeroing kernel."""
    if device == "cpu":
        # Block ids are staged in pinned memory, which CPU-only hosts lack.
        monkeypatch.setattr(
            page_zeroer,
            "async_tensor_h2d",
            lambda data, device, dtype: torch.tensor(data, dtype=dtype, device=device),
        )
    rows, slots, layers, heads, tokens, width = 3, 4, 5, 2, 16, 32
    page = heads * tokens * width
    stride = layers * page + 256
    backing = torch.full(
        (rows * slots * stride,), POISON, dtype=torch.uint8, device=device
    )
    views = [
        backing.as_strided(
            (rows * slots, heads, tokens, width),
            (stride, tokens * width, width, 1),
            layer * page,
        )
        for layer in range(layers)
    ]
    zeroer = PageZeroer({3: views}, {3: None})
    zeroer.zero({3: [1, 6, 11]})
    expected = torch.full_like(backing, POISON)
    for slot in (1, 6, 11):
        expected[slot * stride : slot * stride + layers * page] = 0
    assert torch.equal(backing, expected)


def test_page_zeroer_flat_views_page_per_layer():
    """Flat 1-D views of one group may page differently: each is cut by its
    own layer's page size, never the group's summed page."""
    a, b = _poisoned(6 * 48), _poisoned(6 * 16)
    zeroer = PageZeroer({0: [a, b]}, {0: [48, 16]})
    zeroer.zero({0: [2]})
    assert not a[96:144].any() and not b[32:48].any()
    assert (a[:96] == POISON).all() and (a[144:] == POISON).all()
    assert (b[:32] == POISON).all() and (b[48:] == POISON).all()


def test_page_zeroer_async_on_cpu_is_inline():
    cache = _poisoned(4, 2, 8)
    zeroer = PageZeroer({0: [cache]}, {0: None})
    zeroer.zero_async({0: [2]})
    zeroer.step_fence(include_fresh=True)
    assert not cache[2].any() and (cache[[0, 1, 3]] == POISON).all()



@pytest.fixture
def cpu_h2d(monkeypatch):
    # Block ids are staged in pinned memory, which CPU-only hosts lack.
    monkeypatch.setattr(
        page_zeroer,
        "async_tensor_h2d",
        lambda data, device, dtype: torch.tensor(data, dtype=dtype, device=device),
    )


def _zeroing_worker(cache: torch.Tensor, use_host_buffer: bool = False):
    """Pull worker with one MLA attention transfer group backed by `cache`
    (group 0) and one state group (group 1), as register_kv_caches leaves it
    for the zeroing bookkeeping."""
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.worker import (
        NixlConnectorWorker,
    )

    w = object.__new__(NixlConnectorWorker)
    w.use_host_buffer = use_host_buffer
    w._physical_blocks_per_logical_kv_block = 1
    w.device_kv_caches = {"mla": cache}
    w._layer_specs = {"mla": SimpleNamespace(page_size_bytes=cache[0].nbytes)}
    w.kv_cache_config = SimpleNamespace(
        transfer_groups=(SimpleNamespace(layer_names=["mla"], host_resident=False),)
    )
    w._page_zero_groups = (0,)
    w._unwritten_batch = {}
    w._fresh_zeroed_reqs = set()
    return w


def _meta(local_blocks: list[int]) -> ReqMeta:
    return ReqMeta(
        local_block_ids=[local_blocks, [3]],
        local_physical_block_ids=[local_blocks, [3]],
        tp_size=1,
    )


def test_fully_written_pull_builds_and_launches_nothing():
    """A pull whose reads write every block it was given (any symmetric pull)
    queues nothing: no zeroer is built and no kernel is launched."""
    cache = _poisoned(8, 4, 8)
    w = _zeroing_worker(cache)
    w._queue_unwritten_zeroing("r", _meta([5, 6]), [{5, 6}, {3}], 1)
    w._flush_unwritten_zeroing()
    assert w._page_zeroer is None
    assert w._unwritten_batch == {} and w._fresh_zeroed_reqs == set()
    assert (cache == POISON).all()


def test_partly_written_pull_zeroes_only_the_unwritten_blocks(cpu_h2d):
    """Blocks no read writes (e.g. a DCP slice past the prefill's last chunk)
    are zeroed once the step's reads have all been posted; written blocks and
    state groups are never touched."""
    cache = _poisoned(8, 4, 8)
    w = _zeroing_worker(cache)
    # The lazy builder keeps device views only; build it over the CPU cache.
    w._page_zeroer = PageZeroer({0: [cache]}, {0: None})
    w._queue_unwritten_zeroing("r", _meta([5, 6, 7]), [{5}, set()], 1)
    # Nothing is zeroed until the step's reads have all been posted.
    assert (cache == POISON).all()
    assert w._fresh_zeroed_reqs == {"r"}
    w._flush_unwritten_zeroing()
    assert w._page_zeroer is not None and w._page_zeroer.groups == (0,)
    assert not cache[[6, 7]].any()
    assert (cache[[0, 1, 2, 3, 4, 5]] == POISON).all()
    # Sub-block units: block 5 owns units 10, 11 at ratio 2.
    cache.fill_(POISON)
    w._queue_unwritten_zeroing("q", _meta([5, 6]), [{11}, set()], 2)
    w._flush_unwritten_zeroing()
    assert not cache[6].any() and (cache[[0, 1, 2, 3, 4, 5, 7]] == POISON).all()


def test_host_buffer_defers_zeroing_past_the_sync():
    """With a host buffer the h2d sync at completion rewrites every page, so the
    unwritten blocks are recorded on the request instead of zeroed now."""
    cache = _poisoned(8, 4, 8)
    w = _zeroing_worker(cache, use_host_buffer=True)
    meta = _meta([5, 6])
    w._queue_unwritten_zeroing("r", meta, [{5}, set()], 1)
    w._flush_unwritten_zeroing()
    assert meta.unwritten_blocks == {0: [6]}
    assert w._page_zeroer is None and (cache == POISON).all()


def test_push_or_unregistered_worker_is_inert():
    """Workers without zeroable groups (push mode, or built without
    register_kv_caches) keep the stock path."""
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.worker import (
        NixlConnectorWorker,
    )

    w = object.__new__(NixlConnectorWorker)
    w._queue_unwritten_zeroing("r", _meta([5]), [set(), set()], 1)
    w._flush_unwritten_zeroing()
    assert w._get_page_zeroer() is None
