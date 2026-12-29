# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the V2 model runner's InputBatch (vllm.v1.worker.gpu.input_batch)."""

import numpy as np
import pytest
import torch

from vllm.config import VllmConfig
from vllm.forward_context import set_forward_context
from vllm.model_executor.layers.fused_moe.router.fused_topk_router import fused_topk
from vllm.platforms import current_platform
from vllm.v1.attention.backends.utils import get_dcp_local_seq_lens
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


def test_dummy_mamba_slot_plan_overlaid_groups_zero_ctx_and_disjoint():
    """Static DummyMambaSlotPlan assigns strictly disjoint pool-0 slots across
    overlaid Mamba groups and Attention, aligns prefix-caching & speculative
    columns for both L>0 and L=0 (including over-width eager tails), and matches
    get_dummy_pool0_capacities sizing."""
    from types import SimpleNamespace

    from vllm.v1.kv_cache_interface import AttentionSpec, MambaSpec
    from vllm.v1.worker.gpu.spec_decode.probe_kv_utils import (
        build_dummy_mamba_slot_plan,
        get_dummy_pool0_capacities,
        populate_dummy_mamba_state_slots,
        set_dummy_probe_context,
    )

    device = torch.device("cpu")
    attn_spec = AttentionSpec(
        block_size=16, num_kv_heads=2, head_size=64, dtype=torch.bfloat16
    )
    mamba_spec = MambaSpec(
        shapes=((4, 8), (2, 8, 8)),
        dtypes=(torch.bfloat16, torch.float32),
        block_size=512,
    )

    def _make_mamba_group(layer_name: str, *, prefix_caching: bool, num_spec: int):
        return SimpleNamespace(
            uses_slot_mapping=False,
            host_resident=False,
            kv_cache_specs={layer_name: mamba_spec},
            block_size=512,
            manager_config=SimpleNamespace(
                params=SimpleNamespace(
                    enable_prefix_caching=prefix_caching,
                    num_speculative_blocks=num_spec,
                )
            ),
        )

    g_attn = SimpleNamespace(
        uses_slot_mapping=True,
        host_resident=False,
        kv_cache_specs={"attn.0": attn_spec},
        block_size=16,
        sliding_window_reach=0,
        manager_config=None,
    )

    # Case 1: TWO overlaid Mamba groups + 1 Full group, B_max=2, K=3, 64 blocks.
    # Group 1 gets [1..8], Group 2 gets [9..16], Attention starts at 17!
    groups_2m = [
        g_attn,
        _make_mamba_group("gdn.0", prefix_caching=True, num_spec=3),
        _make_mamba_group("gdn.1", prefix_caching=True, num_spec=3),
    ]
    plan = build_dummy_mamba_slot_plan(groups_2m, committed_blocks=64, max_num_reqs=2)
    assert plan is not None
    assert plan.max_num_reqs == 2
    assert plan.reserved_pool0_blocks == 17
    caps = get_dummy_pool0_capacities(
        groups_2m, 64, reserved_blocks=plan.reserved_pool0_blocks
    )
    assert caps == [(47, 16, 0)]  # exact remaining span: 64 - 17 = 47

    buffers = InputBuffers(4, 16, device)
    batch = InputBatch.make_dummy(2, 8, buffers, uniform_token_count=4)
    blocks = BlockTables(
        [16, 512, 512],
        4,
        16,
        [1040, 40, 40],
        device,
        slot_mapping_enabled=[True, False, False],
    )
    tables = blocks.get_dummy_block_tables(batch.num_reqs_after_padding)
    touched: dict[int, int] = {}
    set_dummy_probe_context(
        batch,
        blocks,
        context_len=16384,
        num_kv_blocks_per_group=[64, 64, 64],
        max_model_len=16896,
        input_block_tables=tables,
        kv_cache_groups=groups_2m,
        reserved_pool0_blocks=plan.reserved_pool0_blocks,
        touched_pool0_ranges=touched,
    )
    populate_dummy_mamba_state_slots(batch, tables, plan)
    # seq_len = 16388 -> first_col = 32; zero overlap between gdn.0, gdn.1, attn.0!
    assert tables[1][0, 32:36].tolist() == [1, 2, 3, 4]
    assert tables[1][1, 32:36].tolist() == [5, 6, 7, 8]
    assert tables[2][0, 32:36].tolist() == [9, 10, 11, 12]
    assert tables[2][1, 32:36].tolist() == [13, 14, 15, 16]
    assert int(tables[0][:2, :10].min().item()) >= 17
    assert min(touched) >= 17

    # Case 2: Zero-context (L=0) over-width eager tail (q=1024, block_size=512).
    # seq_len = 1024 -> first_col = (1024 - 1) // 512 = 1 -> populates cols 1..4!
    buffers_l0 = InputBuffers(2, 1024, device)
    batch_l0 = InputBatch.make_dummy(1, 1024, buffers_l0)
    blocks_l0 = BlockTables(
        [16, 512, 512],
        2,
        1024,
        [64, 8, 8],
        device,
        slot_mapping_enabled=[True, False, False],
    )
    tables_l0 = blocks_l0.get_dummy_block_tables(batch_l0.num_reqs_after_padding)
    populate_dummy_mamba_state_slots(batch_l0, tables_l0, plan)
    assert tables_l0[1][0, 1:5].tolist() == [1, 2, 3, 4]
    assert tables_l0[2][0, 1:5].tolist() == [9, 10, 11, 12]
    assert tables_l0[0].eq(0).all()  # No blanket col-0 write into Attention!

    # Case 3: Constrained pool (192 blocks, 1 Mamba K=3 + 1 Attn, Bmax=32):
    # - With 512-tok Attention pages at L0=64, q=4 (1 Attn block/req):
    #   fits full B=32 (1 + 32*4 = 129, leaving 63 >= 32 Attn blocks).
    # - With 16-tok Attention pages at L0=64, q=4 (5 Attn blocks/req):
    #   reserves 5 Attn blocks/req -> B=21 (1 + 21*4 = 85, leaving 107 >= 105).
    g_attn_512 = SimpleNamespace(
        uses_slot_mapping=True,
        host_resident=False,
        kv_cache_specs={"attn.0": attn_spec},
        block_size=512,
        sliding_window_reach=0,
        manager_config=None,
    )
    groups_1m_512 = [
        g_attn_512,
        _make_mamba_group("gdn.0", prefix_caching=True, num_spec=3),
    ]
    groups_1m = [
        g_attn,
        _make_mamba_group("gdn.0", prefix_caching=True, num_spec=3),
    ]
    plan_192 = build_dummy_mamba_slot_plan(
        groups_1m_512,
        committed_blocks=192,
        max_num_reqs=32,
        ref_context_len=64,
        decode_width=4,
    )
    assert plan_192 is not None
    assert plan_192.max_num_reqs == 32
    assert plan_192.reserved_pool0_blocks == 129

    # Case 4: Small pool (64 blocks, 1 Mamba K=3 + 1 Attn, Bmax=64):
    # - 512-tok Attn pages -> 63 // (4 + 1) = 12 reqs, Attn gets 15 >= 12 pages.
    # - 16-tok Attn pages at L0=64, q=4 -> 63 // (4 + 5) = 7 reqs, Attn gets
    #   35 >= 7*5 pages (zero Attention page wrap at L0!).
    plan_64_512 = build_dummy_mamba_slot_plan(
        groups_1m_512,
        committed_blocks=64,
        max_num_reqs=64,
        ref_context_len=64,
        decode_width=4,
    )
    assert plan_64_512 is not None
    assert plan_64_512.max_num_reqs == 12
    assert plan_64_512.reserved_pool0_blocks == 49

    plan_64_16 = build_dummy_mamba_slot_plan(
        groups_1m,
        committed_blocks=64,
        max_num_reqs=64,
        ref_context_len=64,
        decode_width=4,
    )
    assert plan_64_16 is not None
    assert plan_64_16.max_num_reqs == 7
    assert plan_64_16.reserved_pool0_blocks == 29
    assert get_dummy_pool0_capacities(
        groups_1m, 64, reserved_blocks=plan_64_16.reserved_pool0_blocks
    ) == [(35, 16, 0)]

    # Case 5: Heterogeneous Attention groups (16-tok + 128-tok + 1 Mamba K=3)
    # share per-group L0 weights (5 and 1) across sizing and set_dummy_context:
    # - 13-block pool fits B=1 with Attn spans (6, 2) >= (5, 1);
    # - 64-block pool fits B=6 with Attn spans (32, 7) >= (30, 6).
    g_attn_128 = SimpleNamespace(
        uses_slot_mapping=True,
        host_resident=False,
        kv_cache_specs={"attn.1": attn_spec},
        block_size=128,
        sliding_window_reach=0,
        manager_config=None,
    )
    groups_het = [
        g_attn,
        g_attn_128,
        _make_mamba_group("gdn.0", prefix_caching=True, num_spec=3),
    ]
    plan_het_13 = build_dummy_mamba_slot_plan(
        groups_het,
        committed_blocks=13,
        max_num_reqs=8,
        ref_context_len=64,
        decode_width=4,
    )
    assert plan_het_13 is not None and plan_het_13.max_num_reqs == 1
    assert get_dummy_pool0_capacities(
        groups_het,
        13,
        reserved_blocks=plan_het_13.reserved_pool0_blocks,
        ref_context_len=64,
        decode_width=4,
    ) == [(6, 16, 0), (2, 128, 0)]
    plan_het_64 = build_dummy_mamba_slot_plan(
        groups_het,
        committed_blocks=64,
        max_num_reqs=32,
        ref_context_len=64,
        decode_width=4,
    )
    assert plan_het_64 is not None and plan_het_64.max_num_reqs == 6
    assert get_dummy_pool0_capacities(
        groups_het,
        64,
        reserved_blocks=plan_het_64.reserved_pool0_blocks,
        ref_context_len=64,
        decode_width=4,
    ) == [(32, 16, 0), (7, 128, 0)]

    # Case 6: Tiny pool (committed=4 or 2 < 1 + 4 + 1) cannot fit even one
    # request's distinct checkpoint columns plus one Attention block -> None.
    assert (
        build_dummy_mamba_slot_plan(groups_1m, committed_blocks=4, max_num_reqs=8)
        is None
    )
    assert (
        build_dummy_mamba_slot_plan(groups_1m, committed_blocks=2, max_num_reqs=8)
        is None
    )
