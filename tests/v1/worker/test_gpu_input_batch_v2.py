# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the V2 model runner's InputBatch (vllm.v1.worker.gpu.input_batch)."""

import numpy as np
import pytest
import torch

from tests.v1.core.utils import new_kv_cache_group
from vllm.config import VllmConfig
from vllm.forward_context import set_forward_context
from vllm.model_executor.layers.fused_moe.router.fused_topk_router import fused_topk
from vllm.platforms import current_platform
from vllm.v1.attention.backends.utils import get_dcp_local_seq_lens
from vllm.v1.core.single_type_kv_cache_manager import CircularBufferManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig
from vllm.v1.worker.gpu import cp_utils
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.dp_utils import DPSyncState, dispatch_cg_and_sync_dp
from vllm.v1.worker.gpu.input_batch import (
    InputBatch,
    InputBuffers,
    get_num_sampled_and_rejected,
    set_dummy_context,
)
from vllm.v1.worker.utils import get_uniform_decode_token_count

DEVICE = current_platform.device_type


def test_dummy_profile_context_preserves_padded_rows():
    """Profiling context belongs only to real dummy rows, never graph padding."""
    device = torch.device(DEVICE)
    buffers = InputBuffers(8, 8, device)
    batch = InputBatch.make_dummy(8, 8, buffers, uniform_token_count=3)
    blocks = BlockTables([16], 8, 8, [4], device)
    tables = blocks.get_dummy_block_tables(batch.num_reqs_after_padding)
    set_dummy_context(
        batch,
        blocks,
        context_len=16,
        num_kv_blocks_per_group=[64],
        max_model_len=64,
        input_block_tables=tables,
    )
    assert batch.seq_lens.tolist() == [19, 19, 0, 0, 0, 0, 0, 0]
    assert batch.seq_lens_cpu_upper_bound.tolist() == [19, 19, 0, 0, 0, 0, 0, 0]
    assert batch.positions.tolist() == [16, 17, 18, 16, 17, 18, 0, 0]
    assert tables[0][batch.num_reqs :].eq(0).all()


@pytest.mark.parametrize("num_reqs,num_blocks", [(1, 5), (2, 7), (2, 2)])
def test_dummy_profile_isolates_ring_blocks(num_reqs, num_blocks):
    """Each writable ring needs its own non-null block, even when KV reads wrap."""
    device = torch.device(DEVICE)
    spec = AttentionSpec(
        block_size=8, num_kv_heads=1, head_size=64, dtype=torch.float32
    )
    ring = CircularBufferManager.layer_config(spec)
    config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(["kv"], spec),
            new_kv_cache_group(["state"], ring),
            new_kv_cache_group(["host"], spec, host_resident=True),
            new_kv_cache_group(["other_state"], ring),
        ],
        hisparse_host_num_blocks=4,
    )
    buffers = InputBuffers(4, 4, device)
    batch = InputBatch.make_dummy(4, 4, buffers, uniform_token_count=4 // num_reqs)
    blocks = BlockTables([8] * 4, 4, 4, [4, 1, 4, 1], device)
    tables = blocks.get_dummy_block_tables(4)
    set_dummy_context(
        batch,
        blocks,
        context_len=24,
        num_kv_blocks_per_group=config.num_blocks_per_group(num_blocks),
        max_model_len=32,
        input_block_tables=tables,
        kv_cache_config=config,
    )
    kv, state, host, other_state = tables
    assert host[0].tolist() == [0, 1, 2, 3]
    states = torch.cat((state, other_state), dim=1)
    assert states[num_reqs:].eq(0).all()
    if num_blocks <= num_reqs:
        assert states.eq(0).all()
        assert kv[0].tolist() == [0, 1, 0, 1]
    else:
        state_ids = set(states[:num_reqs].flatten().tolist())
        assert len(state_ids) == 2 * num_reqs
        assert all(0 < block < num_blocks for block in state_ids)
        assert state_ids.isdisjoint(kv.flatten().tolist())
        assert kv[0].tolist() == [0, 1, 2, 0]


@pytest.mark.parametrize("physical_tokens,query_len", [(4, 4), (8, 3)])
def test_dummy_batch_preserves_dp_agreement(physical_tokens, query_len):
    """Varlen graph capacity must not repartition the target's uniform batch."""
    buffers = InputBuffers(8, 8, torch.device("cpu"))
    batch = InputBatch.make_dummy(
        physical_tokens,
        physical_tokens,
        buffers,
        max_query_len=4,
        uniform_token_count=query_len,
    )
    uniform = get_uniform_decode_token_count(
        batch.num_reqs,
        batch.num_tokens,
        int(batch.num_scheduled_tokens.max()),
        batch.decode_graph_eligible,
    )
    assert uniform == query_len
    assert batch.num_tokens == (physical_tokens // query_len) * query_len
    assert batch.num_tokens_after_padding == physical_tokens
    assert batch.num_reqs_after_padding == physical_tokens
    assert batch.input_ids.numel() == physical_tokens
    assert batch.seq_lens.numel() == batch.num_reqs_after_padding
    assert batch.query_start_loc.numel() == batch.num_reqs_after_padding + 1
    assert batch.query_start_loc_np.size == batch.num_reqs_after_padding + 1
    assert batch.seq_lens_cpu_upper_bound.numel() == batch.num_reqs_after_padding
    assert batch.logits_indices.numel() == batch.num_reqs
    assert batch.query_start_loc[batch.num_reqs :].eq(batch.num_tokens).all()
    assert buffers.seq_lens[batch.num_reqs :].eq(0).all()
    sync = DPSyncState(
        num_tokens_across_dp=torch.full((2,), physical_tokens),
        uniform_token_count=query_len,
        max_query_len=4,
        eager=True,
        num_reqs=1,
    )
    desc, reused = dispatch_cg_and_sync_dp(
        None,
        batch.num_reqs,
        batch.num_tokens_after_padding,
        uniform,
        dp_size=2,
        dp_rank=1,
        dp_sync_state=sync,
    )
    assert desc.num_tokens == physical_tokens
    assert reused is sync


@pytest.mark.parametrize(
    "graph_rows,expected_lens",
    [
        (7, [3, 4, 0, 0, 0, 0, 0]),
        (1, [3, 4]),
        (None, [3, 4]),
    ],
)
def test_make_dummy_pads_to_graph_rows(graph_rows, expected_lens):
    """A FULL graph reads all its rows, so those past the dummy requests must be
    in the batch with zero length."""
    buffers = InputBuffers(8, 8, torch.device("cpu"))
    batch = InputBatch.make_dummy(2, 7, buffers, num_reqs_after_padding=graph_rows)
    assert batch.num_reqs == 2
    assert batch.num_reqs_after_padding == len(expected_lens)
    assert batch.seq_lens.tolist() == expected_lens
    assert batch.query_start_loc.diff().tolist() == expected_lens


@pytest.mark.parametrize(
    "num_reqs,num_tokens",
    [
        (256, 496),  # remainder 240: previously gave the last request 241 tokens
        (128, 512),  # no remainder
        (3, 8),
        (1, 7),
    ],
)
def test_make_dummy_distributes_remainder(num_reqs: int, num_tokens: int):
    """No dummy request may exceed ceil(num_tokens / num_reqs) tokens.

    Dumping the remainder on a single request can produce a dummy request with
    seq_len > max_model_len, which the block tables cannot back; attention
    kernels running on the dummy batch during cudagraph capture then read
    block-table entries out of bounds (https://github.com/vllm-project/vllm/pull/49364
    CI failure).
    """
    buffers = InputBuffers(
        max_num_reqs=num_reqs, max_num_tokens=num_tokens, device=torch.device(DEVICE)
    )
    batch = InputBatch.make_dummy(num_reqs, num_tokens, buffers)

    max_per_req = -(-num_tokens // num_reqs)
    assert batch.num_scheduled_tokens.sum() == num_tokens
    assert batch.num_scheduled_tokens.max() == max_per_req
    assert batch.num_scheduled_tokens.min() >= num_tokens // num_reqs
    # Requests with an extra token are placed at the end of the batch.
    assert (batch.num_scheduled_tokens[:-1] <= batch.num_scheduled_tokens[1:]).all()

    # seq_len == query_len for the dummy prefill-shaped batch, on GPU and CPU.
    query_lens = batch.query_start_loc_np[1:] - batch.query_start_loc_np[:-1]
    assert (query_lens == batch.num_scheduled_tokens).all()
    assert torch.equal(
        batch.seq_lens, torch.from_numpy(batch.num_scheduled_tokens).to(DEVICE)
    )
    assert batch.query_start_loc_np[-1] == num_tokens
    assert torch.equal(
        batch.query_start_loc.cpu(), torch.from_numpy(batch.query_start_loc_np)
    )


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="Requires CUDA/ROCm top-k."
)
@pytest.mark.parametrize("is_padding", [True, False])
def test_make_dummy_padding_controls_moe_routing(monkeypatch, is_padding: bool):
    """Dummy tokens marked as padding are dropped by the MoE router (top-k id
    -1), which is wanted for idle DP ranks. Profile runs must not mark them, or
    no token reaches the experts and MoE memory is never profiled."""
    monkeypatch.setenv("VLLM_MOE_SKIP_PADDING", "1")
    num_tokens = 16
    buffers = InputBuffers(
        max_num_reqs=4, max_num_tokens=num_tokens, device=torch.device(DEVICE)
    )
    batch = InputBatch.make_dummy(4, num_tokens, buffers, is_padding=is_padding)
    hidden_states = torch.randn(num_tokens, 4, device=DEVICE)
    router_logits = torch.randn(num_tokens, 8, device=DEVICE)

    with set_forward_context(None, VllmConfig(), is_padding=batch.is_padding):
        _, topk_ids, _ = fused_topk(hidden_states, router_logits, 2, False)

    assert bool((topk_ids == -1).all()) is is_padding
    assert bool((topk_ids >= 0).all()) is not is_padding


def test_prepare_dcp_local_seq_lens_uses_shared_buffer(monkeypatch):
    """The batch must view the caller-owned buffer, sliced to padded length.

    Runtime (and capture) paths all funnel through this helper; attention
    metadata indexes padded rows, so the view must reach
    num_reqs_after_padding, and it must alias the persistent buffer so CUDA
    graph replay sees the recomputed values.
    """
    buffers = InputBuffers(max_num_reqs=4, max_num_tokens=4, device=torch.device("cpu"))
    batch = InputBatch.make_dummy(2, 4, buffers)
    batch.num_reqs_after_padding = 4

    def fake_kernel(
        output,
        seq_lens,
        dcp_size,
        dcp_rank,
        cp_interleave,
        num_reqs,
        max_num_reqs,
        block_size,
    ):
        assert output is buffers.dcp_local_seq_lens
        assert seq_lens is batch.seq_lens
        assert (num_reqs, dcp_size, dcp_rank, cp_interleave) == (2, 4, 1, 16)
        assert (max_num_reqs, block_size) == (4, 128)
        output[:] = torch.tensor([1, 2, 0, 0], dtype=output.dtype)

    class FakeKernel:
        def __getitem__(self, grid):
            assert grid == (1,)
            return fake_kernel

    monkeypatch.setattr(cp_utils, "_dcp_local_seq_lens_kernel", FakeKernel())
    batch.dcp_local_seq_lens = cp_utils.prepare_dcp_local_seq_lens(
        buffers.dcp_local_seq_lens,
        batch.seq_lens,
        batch.num_reqs,
        4,
        1,
        16,
        num_reqs_padded=batch.num_reqs_after_padding,
    )

    assert batch.dcp_local_seq_lens is not None
    assert batch.dcp_local_seq_lens.data_ptr() == buffers.dcp_local_seq_lens.data_ptr()
    assert batch.dcp_local_seq_lens.tolist() == [1, 2, 0, 0]


@pytest.mark.skipif(
    not (current_platform.is_cuda_alike() or current_platform.is_xpu()),
    reason="triton kernel needs CUDA or XPU",
)
@pytest.mark.parametrize("dcp_size", [2, 4])
@pytest.mark.parametrize("cp_interleave", [1, 16])
def test_prepare_dcp_local_seq_lens_matches_reference(
    dcp_size: int, cp_interleave: int
):
    """Every rank's local lengths must equal the reference torch formula."""
    device = torch.device(DEVICE)
    seq_lens_np = np.array([7, 16, 33, 64, 512, 1023], dtype=np.int32)
    buffers = InputBuffers(max_num_reqs=8, max_num_tokens=32, device=device)
    batch = InputBatch.make_dummy(6, 12, buffers)
    buffers.seq_lens[: len(seq_lens_np)] = torch.from_numpy(seq_lens_np).to(device)

    for dcp_rank in range(dcp_size):
        buffers.dcp_local_seq_lens.fill_(-1)
        batch.dcp_local_seq_lens = cp_utils.prepare_dcp_local_seq_lens(
            buffers.dcp_local_seq_lens,
            batch.seq_lens,
            batch.num_reqs,
            dcp_size,
            dcp_rank,
            cp_interleave,
            num_reqs_padded=batch.num_reqs_after_padding,
        )
        expected = get_dcp_local_seq_lens(
            torch.from_numpy(seq_lens_np), dcp_size, dcp_rank, cp_interleave
        )
        assert batch.dcp_local_seq_lens is not None
        assert torch.equal(batch.dcp_local_seq_lens.cpu(), expected.to(torch.int32))


@pytest.mark.skipif(
    not (current_platform.is_cuda_alike() or current_platform.is_xpu()),
    reason="triton kernel needs CUDA or XPU",
)
def test_single_token_sampled_counts_ignore_stale_buffer():
    """single_token=True writes 1 (0 mid-prefill) per row without reading the
    buffer, so uninitialized (`new_empty`) memory is safe."""
    kw = dict(dtype=torch.int32, device=DEVICE)
    seq_lens = torch.tensor([5, 2, 7, 4], **kw)
    idx_mapping = torch.arange(3, -1, -1, **kw)  # Reversed to test indirection.
    prefill_len = torch.tensor([9, 4, 5, 5], **kw)
    args = (seq_lens, torch.arange(5, **kw), idx_mapping, prefill_len, True)
    buf = torch.full((6,), 7, **kw)

    sampled, rejected = get_num_sampled_and_rejected(buf[:4], *args)
    assert sampled.tolist() == [1, 0, 1, 0]
    assert rejected.tolist() == [0, 0, 0, 0]
    assert buf[4:].tolist() == [7, 7]

    # Chunked-prefill rows reach their final chunk: stale 0s must flip to 1.
    seq_lens.copy_(torch.tensor([6, 5, 8, 9]))
    sampled, _ = get_num_sampled_and_rejected(buf[:4], *args)
    assert sampled.tolist() == [1, 1, 1, 1]
