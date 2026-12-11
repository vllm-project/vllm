# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.platforms import current_platform
from vllm.v1.hisparse.whole_layer import (
    PACKED,
    PAGE,
    SLOTS,
    TOPK,
    LayerLruWorkspace,
)

pytestmark = pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA only")


class LayerLruTestCache:
    def __init__(self, host, num_requests, batch_capacity=64):
        device = torch.device("cuda")
        self.host = host.pin_memory()
        self.hot = torch.zeros(
            (1 + 2 * num_requests, PAGE, host.shape[1]), dtype=host.dtype, device=device
        )
        self.cache_ops = torch.ops._C_cache_ops
        self.topk = torch.full(
            (num_requests, TOPK), -1, dtype=torch.int32, device=device
        )
        self.raw = torch.empty_like(self.topk)
        self.indices = torch.empty_like(self.topk)
        self.counts = torch.empty(num_requests, dtype=torch.int32, device=device)
        self.swap_src = torch.full(
            (num_requests, PACKED), -1, dtype=torch.int32, device=device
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

    def resolve_and_gather(self, frame, slots_per_bank):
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
            PAGE,
            len(self.host),
            slots_per_bank,
            self.step_error,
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
    host = torch.arange(2 * PAGE, dtype=torch.int32)[:, None].repeat(1, 4)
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
        expected = host[PAGE + first_row : PAGE + first_row + num_hot_rows]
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


@pytest.mark.parametrize("num_requests", [1, 256])
def test_hisparse_batch_capacity_256(num_requests):
    """Request state 255 can share slots and reuse cached rows on the next step."""
    device = torch.device("cuda")
    host = torch.arange(2 * PAGE, dtype=torch.int32)[:, None].repeat(1, 4)
    cache = LayerLruTestCache(host, num_requests, batch_capacity=256)
    cache.request_states = cache.requests + (256 - num_requests)
    cache.topk[:, :4] = torch.arange(4, dtype=torch.int32, device=device)

    for frame, expected_copies in [(1, 4), (2, 0)]:
        cache.resolve_and_gather(frame, SLOTS // 4)
        assert cache.step_error.item() == 0
        assert cache.swap_counts.sum().item() == expected_copies
        assert (cache.counts == 4).all()
        rows = cache.indices[:, :4].long()
        assert (rows >= 0).all()
        assert torch.equal(rows, rows[0].expand_as(rows))
        expected = host[PAGE : PAGE + 4].expand(num_requests, -1, -1)
        assert torch.equal(cache.hot.flatten(0, 1)[rows].cpu(), expected)


def test_hisparse_fixed_input_attention_matches_native():
    """Two requests share one host page while keeping their QSA outputs."""
    from vllm.models.qwen4_exp.nvidia.ops.qsa import qsa_sparse_paged_attention

    device = torch.device("cuda")
    dtype = torch.float8_e4m3fn
    head_size = 256
    groups = PACKED // 4
    rng = torch.Generator().manual_seed(11)
    host = (
        torch.randn(2 * PAGE, 2 * head_size, generator=rng).to(dtype).view(torch.uint8)
    )
    cache = LayerLruTestCache(host, num_requests=2)
    blocks = torch.randperm(groups, generator=rng)[:, None]
    logical = (4 * blocks + torch.arange(4)).flatten()
    cache.topk[:, :PACKED] = logical.to(device)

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
        torch.full((2, SLOTS), -1, dtype=torch.int32, device=device),
        torch.arange(SLOTS, dtype=torch.int16, device=device).repeat(2, 1),
        cache.requests,
        SLOTS,
        TOPK,
        None,
        native_indices,
        PAGE,
        cache.requests,
        cache.source,
        PAGE,
        native_counts,
        native_src,
        native_dst,
        native_copies,
        cache.resident,
        PAGE,
        cache.valid_queries,
    )
    cache.cache_ops.hisparse_gather_compact(
        cache.host, native_hot, native_src, native_dst, native_copies
    )
    cache.resolve_and_gather(frame=1, slots_per_bank=SLOTS // 4)

    assert cache.step_error.item() == 0
    assert native_counts.tolist() == cache.counts.tolist() == [PACKED, PACKED]
    assert native_copies.sum().item() == 2 * PACKED
    assert cache.swap_counts.sum().item() == PACKED
    assert torch.equal(cache.indices[0], cache.indices[1])
    assert (cache.indices[:, :PACKED] >= 0).all()
    assert (native_indices[:, :PACKED] >= 0).all()

    expected = host[PAGE + logical].expand(2, -1, -1)
    for hot, indices in ((native_hot, native_indices), (cache.hot, cache.indices)):
        rows = indices[:, :PACKED].long()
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
