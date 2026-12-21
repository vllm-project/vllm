# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.distributed.kv_transfer.kv_connector.v1.hisparse.connector import (
    HiSparseConnectorMetadata,
)
from vllm.platforms import current_platform
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.hisparse.block_pool import SharedEventQueueBlockPool
from vllm.v1.hisparse.whole_layer import (
    GROUPS_PER_BANK,
    HOT_BUFFER_SIZE,
    PACKED_TOPK,
    PAGE_SIZE,
    QSA_BLOCK_TOPK,
    QSA_COMPRESS_RATIO,
    TOPK,
    LayerHotCache,
    LayerLruWorkspace,
)

pytestmark = pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA only")


class LayerLruTestCache:
    def __init__(self, host, num_requests, batch_capacity=64):
        device = torch.device("cuda")
        self.host = host.pin_memory()
        self.hot = torch.zeros(
            (1 + 2 * num_requests, PAGE_SIZE, host.shape[1]),
            dtype=host.dtype,
            device=device,
        )
        self.cache_ops = torch.ops._C_cache_ops
        self.topk = torch.full(
            (num_requests, TOPK), -1, dtype=torch.int32, device=device
        )
        self.raw = torch.empty_like(self.topk)
        self.indices = torch.empty_like(self.topk)
        self.counts = torch.empty(num_requests, dtype=torch.int32, device=device)
        self.swap_src = torch.full(
            (num_requests, PACKED_TOPK), -1, dtype=torch.int32, device=device
        )
        self.swap_dst = torch.full_like(self.swap_src, -1)
        self.swap_counts = torch.empty(num_requests, dtype=torch.int32, device=device)
        self.step_error = torch.empty(1, dtype=torch.int32, device=device)
        self.workspace = LayerLruWorkspace(self.topk, batch_capacity)
        self.owners = torch.zeros((batch_capacity, 3), dtype=torch.int32, device=device)
        self.requests = torch.arange(num_requests, dtype=torch.int32, device=device)
        self.request_states = self.requests
        shape = (num_requests, 1)
        self.source = torch.ones(shape, dtype=torch.int32, device=device)
        self.resident = torch.zeros_like(self.source)
        self.hot_blocks = torch.arange(
            1, self.hot.shape[0], dtype=torch.int32, device=device
        ).reshape(num_requests, 2)
        self.valid_queries = torch.tensor(
            [num_requests], dtype=torch.int32, device=device
        )
        self.host_epochs = torch.zeros(2, dtype=torch.int32, device=device)
        self.leases = torch.ones_like(self.requests)

    def resolve_and_gather(self, frame, slots_per_bank, *, swap_stats=None):
        self.step_error.zero_()
        w = self.workspace
        self.cache_ops.hisparse_layer_lru(
            self.topk,
            self.requests,
            self.request_states,
            self.source,
            self.resident,
            self.hot_blocks,
            self.valid_queries,
            self.host_epochs,
            self.leases,
            [w.slot_hosts, w.slot_age, w.lru_queue, w.next_lru_queue, self.owners],
            [
                self.raw,
                self.indices,
                self.counts,
                self.swap_src,
                self.swap_dst,
                self.swap_counts,
            ],
            w.scratch,
            w.sort_temp,
            frame,
            PAGE_SIZE,
            len(self.host),
            slots_per_bank,
            self.step_error,
            swap_stats,
        )
        w.lru_queue, w.next_lru_queue = w.next_lru_queue, w.lru_queue
        self.cache_ops.hisparse_gather_compact(
            self.host, self.hot, self.swap_src, self.swap_dst, self.swap_counts
        )


def test_hisparse_full_pool_preserves_cache():
    """A miss with every slot needed by this step must leave the hot pool intact."""
    device = torch.device("cuda")
    slots_per_bank = 16
    group_rows = 4
    num_hot_rows = slots_per_bank * group_rows
    host = torch.arange(2 * PAGE_SIZE, dtype=torch.int32)[:, None].repeat(1, 4)
    cache = LayerLruTestCache(host, num_requests=1)

    def resolve_and_gather(frame, first_row, num_rows):
        cache.topk.fill_(-1)
        cache.topk[0, :num_rows] = torch.arange(
            first_row, first_row + num_rows, dtype=torch.int32, device=device
        )
        cache.resolve_and_gather(frame, slots_per_bank)

    def assert_kv(first_row):
        assert cache.step_error.item() == 0
        assert cache.counts.item() == num_hot_rows
        rows = cache.indices[0, :num_hot_rows].long()
        assert (rows >= 0).all()
        expected = host[PAGE_SIZE + first_row : PAGE_SIZE + first_row + num_hot_rows]
        assert torch.equal(cache.hot.flatten(0, 1)[rows].cpu(), expected)

    resolve_and_gather(frame=1, first_row=0, num_rows=num_hot_rows)
    assert cache.swap_counts.sum().item() == num_hot_rows
    assert_kv(first_row=0)

    # A stale count would make gather overwrite valid KV with unrelated host bytes.
    cache.swap_counts[0] = group_rows
    cache.swap_src[0, :group_rows] = torch.arange(group_rows, device=device)
    w = cache.workspace
    committed = (
        w.slot_hosts,
        w.slot_age,
        cache.owners,
        cache.swap_src,
        cache.swap_dst,
        cache.hot,
    )
    before = [tensor.clone() for tensor in committed]
    queue_before = w.lru_queue.clone()

    resolve_and_gather(frame=2, first_row=0, num_rows=num_hot_rows + group_rows)
    assert cache.step_error.item() == 1
    assert not cache.swap_counts.any()
    assert cache.counts.item() == 0
    assert (cache.raw == -1).all()
    assert (cache.indices == -1).all()
    assert torch.equal(w.lru_queue, queue_before)
    for actual, expected in zip(committed, before, strict=True):
        assert torch.equal(actual, expected)

    resolve_and_gather(frame=3, first_row=group_rows, num_rows=num_hot_rows)
    assert_kv(first_row=group_rows)


def test_hisparse_late_prefix_hit_preserves_hot_rows():
    """A late prefix hit must reuse the existing GPU copy."""
    device = torch.device("cuda")
    host = torch.arange(2 * PAGE_SIZE, dtype=torch.int32)[:, None].repeat(1, 4)
    cache = LayerLruTestCache(host, num_requests=2, batch_capacity=2)
    state = LayerHotCache(num_host_blocks=2, max_num_seqs=2, device=device)

    owner = BlockPool(
        num_gpu_blocks=2,
        enable_caching=True,
        hash_block_size=PAGE_SIZE,
    )
    pool = SharedEventQueueBlockPool(
        num_gpu_blocks=2,
        enable_caching=True,
        hash_block_size=PAGE_SIZE,
        event_owner=owner,
    )
    pool.track_allocations = True

    cache.host_epochs = state.host_epoch
    cache.leases = state.leases
    cache.topk[:, :4] = torch.arange(4, dtype=torch.int32, device=device)

    def run_step(request_ids, host_block_ids, expected_copies):
        metadata = HiSparseConnectorMetadata(
            command=None,
            host_cow_copies=(),
            host_block_ids=host_block_ids,
            row_mirrors={},
            all_context_pages_on_device=False,
            residency_updates={},
            layer_hot_leases=tuple(request_ids),
            allocated_host_block_ids=pool.take_allocated_block_ids(),
        )
        state.start_step(metadata, request_ids)
        cache.valid_queries.fill_(len(request_ids))
        cache.resolve_and_gather(state.frame, GROUPS_PER_BANK)

        assert cache.step_error.item() == 0
        assert cache.swap_counts.sum().item() == expected_copies
        assert cache.host_epochs[1].item() == 1

        rows = cache.indices[: len(request_ids), :4].long()
        assert (rows >= 0).all()
        assert torch.equal(rows, rows[0].expand_as(rows))

        expected = host[PAGE_SIZE : PAGE_SIZE + 4].expand(len(request_ids), -1, -1)
        assert torch.equal(cache.hot.flatten(0, 1)[rows].cpu(), expected)

    # A allocates a host page and loads four KV rows.
    block = pool.get_new_blocks(1)[0]
    assert block.block_id == 1
    run_step(["A"], (block.block_id,), expected_copies=4)

    # B joins one step later and references A's existing prefix.
    pool.touch([block])
    run_step(["A", "B"], (block.block_id,), expected_copies=0)

    # Both requests continue using the cached rows.
    run_step(["A", "B"], (), expected_copies=0)


@pytest.mark.parametrize("num_requests", [1, 256])
def test_hisparse_batch_capacity_256(num_requests):
    """Request state 255 can share slots and reuse cached rows on the next step."""
    device = torch.device("cuda")
    host = torch.arange(2 * PAGE_SIZE, dtype=torch.int32)[:, None].repeat(1, 4)
    cache = LayerLruTestCache(host, num_requests, batch_capacity=256)
    cache.request_states = cache.requests + (256 - num_requests)
    cache.topk[:, :4] = torch.arange(4, dtype=torch.int32, device=device)
    swap_stats = torch.zeros(2, dtype=torch.uint64, device=device)

    for frame, expected_copies in [(1, 4), (2, 0)]:
        cache.resolve_and_gather(frame, GROUPS_PER_BANK, swap_stats=swap_stats)
        assert cache.step_error.item() == 0
        assert cache.swap_counts.sum().item() == expected_copies
        assert (cache.counts == 4).all()

        expected_hits = frame * num_requests * 4 - 4
        assert swap_stats.tolist() == [expected_hits, 4]


def test_hisparse_fixed_input_attention_matches_native():
    """Two requests share one host page while keeping their QSA outputs."""
    from vllm.models.qwen4_exp.nvidia.ops.qsa import qsa_sparse_paged_attention

    device = torch.device("cuda")
    dtype = torch.float8_e4m3fn
    head_size = 256
    rng = torch.Generator().manual_seed(11)
    host = (
        torch.randn(2 * PAGE_SIZE, 2 * head_size, generator=rng)
        .to(dtype)
        .view(torch.uint8)
    )
    cache = LayerLruTestCache(host, num_requests=2)
    blocks = torch.randperm(QSA_BLOCK_TOPK, generator=rng)[:, None]
    logical = (QSA_COMPRESS_RATIO * blocks + torch.arange(QSA_COMPRESS_RATIO)).flatten()
    cache.topk[:, :PACKED_TOPK] = logical.to(device)

    native_hot = torch.zeros_like(cache.hot)
    native_raw = torch.empty_like(cache.topk)
    native_indices = torch.empty_like(native_raw)
    native_counts = torch.empty_like(cache.counts)
    native_src = torch.empty_like(native_raw)
    native_dst = torch.empty_like(native_raw)
    native_copies = torch.empty_like(native_counts)
    cache.cache_ops.hisparse_resolve_residency(
        cache.host,
        native_hot,
        cache.hot_blocks,
        cache.topk,
        native_raw,
        torch.full((2, HOT_BUFFER_SIZE), -1, dtype=torch.int32, device=device),
        torch.arange(HOT_BUFFER_SIZE, dtype=torch.int16, device=device).repeat(2, 1),
        cache.requests,
        HOT_BUFFER_SIZE,
        TOPK,
        None,
        native_indices,
        PAGE_SIZE,
        cache.requests,
        cache.source,
        PAGE_SIZE,
        native_counts,
        native_src,
        native_dst,
        native_copies,
        cache.resident,
        PAGE_SIZE,
        cache.valid_queries,
    )
    cache.cache_ops.hisparse_gather_compact(
        cache.host, native_hot, native_src, native_dst, native_copies
    )
    cache.resolve_and_gather(frame=1, slots_per_bank=GROUPS_PER_BANK)

    assert cache.step_error.item() == 0
    assert native_counts.tolist() == cache.counts.tolist() == [PACKED_TOPK, PACKED_TOPK]
    assert native_copies.sum().item() == 2 * PACKED_TOPK
    assert cache.swap_counts.sum().item() == PACKED_TOPK
    assert torch.equal(cache.indices[0], cache.indices[1])
    assert (cache.indices[:, :PACKED_TOPK] >= 0).all()
    assert (native_indices[:, :PACKED_TOPK] >= 0).all()

    expected = host[PAGE_SIZE + logical].expand(2, -1, -1)
    for hot, indices in ((native_hot, native_indices), (cache.hot, cache.indices)):
        rows = indices[:, :PACKED_TOPK].long()
        assert torch.equal(hot.flatten(0, 1)[rows].cpu(), expected)

    shape = (2, 8, head_size)
    query = torch.randn(*shape, generator=rng).to(device=device, dtype=dtype)
    gate = torch.ones(shape, dtype=torch.bfloat16, device=device)

    def attend(hot, indices, counts):
        kv = hot.unsqueeze(2)
        if current_platform.has_device_capability(89):
            kv = kv.view(dtype)
        key, value = kv.split(head_size, dim=-1)
        return qsa_sparse_paged_attention(
            query,
            key,
            value,
            indices,
            cache.hot_blocks,
            cache.requests,
            False,
            k_scale=1.0,
            v_scale=1.0,
            output_gate=gate,
            valid_counts=counts,
        )

    torch.testing.assert_close(
        attend(cache.hot, cache.indices, cache.counts),
        attend(native_hot, native_indices, native_counts),
        atol=1e-3,
        rtol=1e-3,
    )
