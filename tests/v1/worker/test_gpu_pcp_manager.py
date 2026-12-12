# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tests.v1.spec_decode.utils import fake_speculative_config
from vllm.config import CUDAGraphMode, ParallelConfig, VllmConfig
from vllm.forward_context import set_forward_context
from vllm.model_executor.layers.fused_moe.router.fused_topk_router import fused_topk
from vllm.v1.attention.backends.utils import PAD_SLOT_ID, get_dcp_local_seq_lens
from vllm.v1.attention.ops import pcp as attention_pcp
from vllm.v1.worker.gpu import cp_utils as gpu_cp_utils
from vllm.v1.worker.gpu import pcp_manager as pcp_manager_module
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.dp_utils import DPSyncState, dispatch_cg_and_sync_dp
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers, set_dummy_context
from vllm.v1.worker.gpu.pcp_manager import PCPManager
from vllm.v1.worker.gpu.spec_decode.draft_logits import DraftLogitsCache
from vllm.v1.worker.gpu.spec_decode.dspark.config import DSparkSpeculatorConfig


def _make_config(cudagraph_mode: CUDAGraphMode):
    return SimpleNamespace(
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=2,
            decode_context_parallel_size=1,
            pipeline_parallel_size=1,
            dcp_comm_backend="ag_rs",
        ),
        model_config=SimpleNamespace(
            use_mla=True,
            is_encoder_decoder=False,
            hf_text_config=SimpleNamespace(),
        ),
        lora_config=None,
        speculative_config=None,
        compilation_config=SimpleNamespace(cudagraph_mode=cudagraph_mode),
    )


def _make_capture_manager(block_table: torch.Tensor):
    block_tables = SimpleNamespace(
        input_block_tables=(block_table,),
        num_kv_cache_groups=1,
        block_sizes=(2,),
        cp_interleave=1,
    )
    manager = PCPManager(
        pcp_world_size=2,
        pcp_rank=0,
        device=torch.device("cpu"),
        shard_decode_requests=False,
        max_num_reqs=4,
        max_num_tokens=8,
        block_tables=block_tables,
    )
    return manager, block_tables


@pytest.mark.parametrize(
    "cudagraph_mode",
    [CUDAGraphMode.FULL_DECODE_ONLY, CUDAGraphMode.FULL_AND_PIECEWISE],
)
def test_validate_config_accepts_decode_only_full_graphs(cudagraph_mode):
    PCPManager.validate_config(_make_config(cudagraph_mode), supports_mm_inputs=False)


def test_validate_config_rejects_full_graph_for_prefills():
    with pytest.raises(NotImplementedError, match="decode-only routines"):
        PCPManager.validate_config(
            _make_config(CUDAGraphMode.FULL), supports_mm_inputs=False
        )


def test_validate_config_defers_sparse_mla_cudagraph_check_to_layers():
    config = _make_config(CUDAGraphMode.FULL_DECODE_ONLY)
    config.model_config.hf_text_config.index_topk = 2048
    config.model_config.hf_text_config.model_type = "custom_sparse_mla"
    PCPManager.validate_config(config, supports_mm_inputs=False)


@pytest.mark.parametrize("draft_uses_mla", [False, True])
@pytest.mark.parametrize("dcp_size", [1, 2, 4])
def test_validate_config_dcp_for_dspark(draft_uses_mla, dcp_size):
    config = _make_config(CUDAGraphMode.NONE)
    config.parallel_config.prefill_context_parallel_size = 4
    config.parallel_config.decode_context_parallel_size = dcp_size
    config.model_config.hf_text_config.index_topk = 1
    config.speculative_config = fake_speculative_config(
        DSparkSpeculatorConfig,
        draft_decode_context_parallel_size=dcp_size if draft_uses_mla else 1,
    )
    if draft_uses_mla and dcp_size == 2:
        with pytest.raises(NotImplementedError, match="requires DCP=1 or DCP=PCP"):
            PCPManager.validate_config(config, supports_mm_inputs=False)
        return
    PCPManager.validate_config(config, supports_mm_inputs=False)


def test_sharded_decode_piecewise_graph_padding():
    manager = PCPManager(
        pcp_world_size=2,
        pcp_rank=0,
        device=torch.device("cpu"),
        shard_decode_requests=True,
        dcp_world_size=1,
    )

    layout = manager._build_batch_layout(
        num_scheduled_tokens=np.ones(3, dtype=np.int32),
        is_prefilling=np.zeros(3, dtype=np.bool_),
        query_start_loc_np=np.arange(4, dtype=np.int32),
        padded_num_tokens=4,
    )

    assert layout.token_counts.tolist() == [2, 1]
    assert layout.rows(0)[0].tolist() == [0, 2]
    assert layout.rows(1)[0].tolist() == [1]
    assert torch.equal(manager._hidden_restore_idx, torch.tensor([0, 4, 1]))
    assert torch.equal(
        manager._padded_gather_idx,
        torch.tensor([0, 2, 0, 0, 1, 0, 0, 0]),
    )
    assert torch.equal(
        manager._gathered_kv_write_mask,
        torch.tensor([True, True, False, False, True, False, False, False]),
    )


def test_sync_drafts_writes_logits_to_request_slots(monkeypatch):
    """Rank 0's draft logits land in each batch request's persistent slot."""
    manager = PCPManager(
        pcp_world_size=2,
        pcp_rank=1,
        device=torch.device("cpu"),
        shard_decode_requests=False,
        max_num_reqs=4,
        max_num_tokens=8,
    )
    root_tokens = torch.tensor([[11, 12, 13]])
    root_logits = torch.arange(24, dtype=torch.float32).view(1, 3, 8)
    broadcasts = iter([root_tokens, root_logits])
    group = SimpleNamespace(
        broadcast=lambda tensor, src: tensor.copy_(next(broadcasts))
    )
    monkeypatch.setattr(pcp_manager_module, "get_pcp_group", lambda: group)
    draft_tokens = torch.full((1, 3), -1)
    draft_logits = DraftLogitsCache(
        4, 3, 8, dtype=torch.float32, fill=-1.0, device="cpu"
    )

    manager.sync_drafts(draft_tokens, torch.tensor([2]), draft_logits)

    torch.testing.assert_close(draft_tokens, root_tokens)
    torch.testing.assert_close(draft_logits.values[2], root_logits[0])
    assert (draft_logits.values[[0, 1, 3]] == -1).all()


@pytest.mark.parametrize(
    ("pcp_world_size", "num_scheduled_tokens", "is_prefilling", "expected"),
    [
        (2, [8], [True], 4),
        (2, [7], [True], 4),
        (2, [3], [False], 3),
        (2, [3, 8], [False, True], 7),
        (4, [2, 9], [False, True], 4),
    ],
)
def test_num_tokens_for_dispatch_uses_largest_pcp_rank(
    pcp_world_size, num_scheduled_tokens, is_prefilling, expected
):
    manager = PCPManager(
        pcp_world_size=pcp_world_size,
        pcp_rank=0,
        device=torch.device("cpu"),
        shard_decode_requests=True,
    )

    actual = manager.get_num_tokens_for_dispatch(
        np.asarray(num_scheduled_tokens, dtype=np.int32),
        np.asarray(is_prefilling, dtype=np.bool_),
    )

    assert actual == expected


def test_graph_padding_cannot_be_smaller_than_largest_pcp_rank():
    manager = PCPManager(
        pcp_world_size=2,
        pcp_rank=0,
        device=torch.device("cpu"),
        shard_decode_requests=True,
        dcp_world_size=1,
    )

    with pytest.raises(ValueError, match="smaller than the largest rank-local batch"):
        manager._build_batch_layout(
            num_scheduled_tokens=np.ones(3, dtype=np.int32),
            is_prefilling=np.zeros(3, dtype=np.bool_),
            query_start_loc_np=np.arange(4, dtype=np.int32),
            padded_num_tokens=1,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs GPU kernels")
@pytest.mark.parametrize(
    ("cg_mode", "num_reqs", "expected_tokens", "expected_reqs"),
    [
        (CUDAGraphMode.NONE, 4, 2, 2),
        (CUDAGraphMode.PIECEWISE, None, 8, 2),
        (CUDAGraphMode.FULL, 4, 8, 4),
    ],
)
def test_partition_padding_is_derived_from_batch_descriptor(
    cg_mode, num_reqs, expected_tokens, expected_reqs
):
    """partition_batch derives graph padding from the batch descriptor: no
    padding without graphs, token padding only for PIECEWISE, and request
    padding on top for FULL."""
    device = torch.device("cuda:0")
    manager = PCPManager(
        pcp_world_size=2,
        pcp_rank=0,
        device=device,
        shard_decode_requests=False,
        max_num_reqs=4,
        max_num_tokens=8,
    )
    global_batch = _make_global_batch(InputBuffers(4, 8, device), [16, 24])

    local_batch = manager.partition_batch(
        global_batch,
        BatchExecutionDescriptor(
            cg_mode=cg_mode,
            num_tokens=8,
            num_reqs=num_reqs,
        ),
    )

    assert local_batch.num_tokens_after_padding == expected_tokens
    assert local_batch.num_reqs_after_padding == expected_reqs


def test_dummy_draft_does_not_reuse_previous_graph_batch():
    manager, _ = _make_capture_manager(torch.ones((4, 2), dtype=torch.int32))
    dummy_batch = InputBatch.make_dummy(1, 4, manager.input_buffers)
    manager.draft_prefill_batch = replace(dummy_batch)

    manager.prepare_draft_prefill(dummy_batch, dummy_batch.input_ids)

    draft_inputs, _ = manager.get_draft_input_buffers(
        manager.input_buffers, dummy_batch.num_tokens_after_padding
    )
    assert draft_inputs is manager.input_buffers


def test_capture_uses_pcp_persistent_inputs():
    manager, _ = _make_capture_manager(torch.ones((4, 2), dtype=torch.int32))

    dummy_batch = InputBatch.make_dummy(
        num_reqs=4,
        num_tokens=4,
        input_buffers=InputBuffers(4, 8, torch.device("cpu")),
        max_query_len=1,
    )
    for name in ("input_ids", "positions", "is_padding"):
        assert getattr(manager.input_buffers, name).shape == (8,)
    dummy_batch.input_ids.copy_(torch.arange(4))
    dummy_batch.positions.fill_(7)
    input_batch, _ = manager.prepare_inputs_for_capture_or_profile(dummy_batch)

    assert input_batch is not dummy_batch
    # Capture slot mappings cover every PCP rank, so the layout is partitioned;
    # the caller's batch (e.g. reused by a replicated draft) stays rank-local.
    assert input_batch.pcp is not None
    assert input_batch.pcp.global_query_lens_np is None
    assert dummy_batch.pcp is None
    assert input_batch.req_ids == dummy_batch.req_ids
    for name in ("input_ids", "positions", "is_padding", "query_start_loc", "seq_lens"):
        actual = getattr(input_batch, name)
        torch.testing.assert_close(actual, getattr(dummy_batch, name))
        assert actual.data_ptr() == getattr(manager.input_buffers, name).data_ptr()


def _profile_desc(batch: InputBatch) -> BatchExecutionDescriptor:
    desc, _ = dispatch_cg_and_sync_dp(
        None,
        batch.num_reqs,
        batch.num_tokens,
        uniform_token_count=None,
        dp_size=1,
        dp_rank=0,
        need_eager=True,
    )
    return desc


@pytest.mark.parametrize("moe_gathers_tokens", [False, True])
@pytest.mark.parametrize("is_profile", [False, True])
def test_prepare_inputs_for_capture_or_profile_partition_gate(
    monkeypatch, is_profile, moe_gathers_tokens
):
    """Only a memory profile whose MoE keeps tokens rank-local is sharded.
    Capture and MoE-gathering profiles keep the full dummy extent."""
    monkeypatch.setattr(pcp_manager_module, "async_tensor_h2d", _copy_to_cpu)
    manager = PCPManager(
        pcp_world_size=2,
        pcp_rank=0,
        device=torch.device("cpu"),
        shard_decode_requests=False,
        max_num_reqs=4,
        max_num_tokens=8,
        moe_gathers_tokens=moe_gathers_tokens,
    )
    partitioned = manager.should_partition_profile(is_profile)
    assert partitioned is (is_profile and not moe_gathers_tokens)
    dummy = InputBatch.make_dummy(
        num_reqs=3,
        num_tokens=8,
        input_buffers=InputBuffers(4, 8, torch.device("cpu")),
        is_padding=not is_profile,
        is_prefill=partitioned,
    )
    assert dummy.positions.tolist() == (
        [0, 1, 0, 1, 2, 0, 1, 2] if partitioned else [0] * 8
    )
    assert dummy.prefill_len_np.tolist() == ([2, 3, 3] if partitioned else [0, 0, 0])
    assert not dummy.num_computed_prefill_tokens_np.any()
    assert dummy.is_prefilling_np.tolist() == [partitioned] * 3
    assert dummy.has_prefill is partitioned
    assert dummy.decode_graph_eligible is not partitioned
    dp_state = DPSyncState(
        num_tokens_across_dp=torch.tensor([8, 8], dtype=torch.int32),
        uniform_token_count=1,
        max_query_len=3,
        eager=True,
        num_reqs=dummy.num_reqs,
    )
    batch, state = manager.prepare_inputs_for_capture_or_profile(
        dummy, _profile_desc(dummy), dp_state
    )
    # Unsharded dummy/capture batches still use PCP-gathered dummy slot
    # mappings (`pcp is not None`), while only sharded profiles carry a global
    # batch to restore after the forward.
    assert batch.pcp is not None
    assert (batch.pcp.global_num_tokens is not None) is partitioned
    for name in ("input_ids", "positions", "query_start_loc", "seq_lens"):
        assert (
            getattr(batch, name).data_ptr()
            == getattr(manager.input_buffers, name).data_ptr()
        )
    if partitioned:
        expected = manager.get_num_tokens_for_dispatch(
            dummy.num_scheduled_tokens, np.ones(dummy.num_reqs, dtype=np.bool_)
        )
        assert batch.num_tokens_after_padding == expected
        assert batch.is_padding.shape[0] == expected
        # The global extent is kept for the post-forward restore.
        assert manager.global_batch is dummy
        assert state is not None
        assert state.num_tokens_across_dp.tolist() == [expected, expected]
        assert state.uniform_token_count is None
        assert state.max_query_len is None
    else:
        assert state is dp_state
        assert batch.num_tokens_after_padding == dummy.num_tokens_after_padding
        expected_is_padding = (
            2 * dummy.num_tokens if moe_gathers_tokens else dummy.num_tokens
        )
        assert batch.is_padding.shape[0] == expected_is_padding


@pytest.mark.parametrize("is_prefill", [False, True])
def test_make_dummy_is_prefill_contract(is_prefill: bool):
    """Dummy prefill/decode batches set consistent state and zero padded tails."""
    buffers = InputBuffers(8, 8, torch.device("cpu"))
    buffers.positions.fill_(99)
    batch = InputBatch.make_dummy(
        num_reqs=8,
        num_tokens=8,
        input_buffers=buffers,
        uniform_token_count=3,
        is_prefill=is_prefill,
    )
    assert (batch.num_reqs, batch.num_reqs_after_padding) == (2, 8)
    assert (batch.num_tokens, batch.num_tokens_after_padding) == (6, 8)
    assert batch.positions.tolist() == (
        [0, 1, 2, 0, 1, 2, 0, 0] if is_prefill else [0] * 8
    )
    assert batch.prefill_len_np.tolist() == ([3, 3] if is_prefill else [0, 0])
    assert not np.shares_memory(batch.prefill_len_np, batch.num_scheduled_tokens)
    assert batch.is_prefilling_np.tolist() == [is_prefill, is_prefill]
    assert batch.has_prefill is is_prefill
    assert batch.decode_graph_eligible is not is_prefill


@pytest.mark.parametrize("pcp_rank", [0, 1])
def test_profile_partition_shards_prefill_chunks_per_rank(monkeypatch, pcp_rank):
    """Each rank profiles the same DualChunkSwap chunks a real prefill runs."""
    monkeypatch.setattr(pcp_manager_module, "async_tensor_h2d", _copy_to_cpu)
    manager = PCPManager(
        pcp_world_size=2,
        pcp_rank=pcp_rank,
        device=torch.device("cpu"),
        shard_decode_requests=False,
        max_num_reqs=4,
        max_num_tokens=8,
    )
    dummy = InputBatch.make_dummy(
        num_reqs=2,
        num_tokens=8,
        input_buffers=InputBuffers(4, 8, torch.device("cpu")),
        max_query_len=4,
        is_padding=False,
        is_prefill=True,
    )
    dummy.input_ids.copy_(torch.arange(dummy.num_tokens))

    batch, state = manager.prepare_inputs_for_capture_or_profile(
        dummy, _profile_desc(dummy)
    )
    assert state is None

    # PCP=2 gives each 4-token request two 1-token chunks per rank: rank 0
    # owns chunks 0 and 3, rank 1 owns chunks 1 and 2.
    expected = ([0, 3, 4, 7], [1, 2, 5, 6])[pcp_rank]
    assert batch.num_tokens == 4
    assert batch.input_ids.tolist() == expected
    expected_pos = ([0, 3, 0, 3], [1, 2, 1, 2])[pcp_rank]
    assert batch.positions.tolist() == expected_pos
    assert (
        batch.seq_lens[: batch.num_reqs].tolist()
        == ([1, 4, 1, 4], [2, 3, 2, 3])[pcp_rank]
    )


@pytest.mark.parametrize("pcp_rank", [0, 1])
def test_dummy_prefill_positions_preserve_seq_lens(monkeypatch, pcp_rank):
    """Sharded dummy prefills set positions so PCP seq_lens >= query_lens."""
    monkeypatch.setattr(pcp_manager_module, "async_tensor_h2d", _copy_to_cpu)
    manager = PCPManager(
        pcp_world_size=2,
        pcp_rank=pcp_rank,
        device=torch.device("cpu"),
        shard_decode_requests=False,
        max_num_reqs=4,
        max_num_tokens=32,
    )
    dummy = InputBatch.make_dummy(
        num_reqs=3,
        num_tokens=20,
        input_buffers=InputBuffers(4, 32, torch.device("cpu")),
        max_query_len=8,
        is_padding=False,
        is_prefill=True,
    )
    assert dummy.positions.tolist() == [*range(6), *range(7), *range(7)]

    batch, _ = manager.prepare_inputs_for_capture_or_profile(
        dummy, _profile_desc(dummy)
    )
    local_query_lens = (
        batch.query_start_loc[1 : batch.num_reqs + 1]
        - batch.query_start_loc[: batch.num_reqs]
    )
    assert (local_query_lens > 1).any()
    assert (batch.seq_lens[: batch.num_reqs] >= local_query_lens).all()


def test_profile_partition_keeps_global_extent_for_sampling(monkeypatch):
    """Sampling restores the global extent, while the drafter runs on the
    rank-local batch."""
    monkeypatch.setattr(pcp_manager_module, "async_tensor_h2d", _copy_to_cpu)
    manager = PCPManager(
        pcp_world_size=2,
        pcp_rank=0,
        device=torch.device("cpu"),
        shard_decode_requests=False,
        max_num_reqs=4,
        max_num_tokens=8,
    )
    dummy = InputBatch.make_dummy(
        num_reqs=2,
        num_tokens=8,
        input_buffers=InputBuffers(4, 8, torch.device("cpu")),
        max_query_len=4,
        is_padding=False,
        is_prefill=True,
    )
    local_batch, state = manager.prepare_inputs_for_capture_or_profile(
        dummy, _profile_desc(dummy)
    )
    assert state is None
    assert local_batch.pcp is not None

    manager.prepare_draft_prefill(manager.global_batch, manager.global_batch.input_ids)
    assert manager.draft_prefill_batch is local_batch

    gathered = torch.arange(dummy.num_tokens * 4, dtype=torch.float32).view(
        dummy.num_tokens, 4
    )
    group = SimpleNamespace(all_gather=lambda tensor, dim: gathered)
    monkeypatch.setattr(pcp_manager_module, "get_pcp_group", lambda: group)
    restored, aux_hidden_states, batch = manager.restore_for_sampling(
        torch.zeros(local_batch.num_tokens_after_padding, 4), None
    )
    assert aux_hidden_states is None
    assert batch is manager.global_batch
    assert restored.shape[0] == dummy.num_tokens


def test_block_table_rebind_updates_interleave():
    manager, block_tables = _make_capture_manager(torch.ones((4, 2), dtype=torch.int32))
    final_block_tables = SimpleNamespace(**vars(block_tables))
    final_block_tables.cp_interleave = 64

    manager.set_block_tables(final_block_tables)

    assert manager._block_tables is final_block_tables
    assert manager.cp_interleave == 64


def test_dummy_context_updates_pcp_local_block_tables():
    global_block_table = torch.full((4, 4), -1, dtype=torch.int32)
    manager, block_tables = _make_capture_manager(global_block_table)
    input_batch = InputBatch.make_dummy(
        num_reqs=2,
        num_tokens=2,
        input_buffers=manager.input_buffers,
        max_query_len=1,
    )
    input_batch, _ = manager.prepare_inputs_for_capture_or_profile(input_batch)
    local_block_tables = manager.get_dummy_block_tables(input_batch.num_reqs)

    set_dummy_context(
        input_batch,
        block_tables,
        context_len=3,
        num_kv_blocks_per_group=[16] * len(local_block_tables),
        max_model_len=16,
        input_block_tables=local_block_tables,
    )

    torch.testing.assert_close(
        local_block_tables[0][:2, :2],
        torch.tensor([[0, 1], [2, 3]], dtype=torch.int32),
    )
    assert torch.all(global_block_table == -1)


def _make_global_batch(
    buffers: InputBuffers, computed: list[int], query_lens: list[int] | None = None
) -> InputBatch:
    """One-token decodes and longer prefills with the given cached context."""
    lens = np.array(
        query_lens if query_lens is not None else [1] * len(computed), dtype=np.int32
    )
    batch = InputBatch.make_dummy(len(lens), int(lens.sum()), buffers, is_padding=False)
    batch.num_scheduled_tokens = lens
    batch.num_computed_tokens_np[:] = computed
    np.cumsum(lens, out=batch.query_start_loc_np[1:])
    batch.query_start_loc.copy_(torch.from_numpy(batch.query_start_loc_np))
    batch.seq_lens_cpu_upper_bound = torch.from_numpy(
        batch.num_computed_tokens_np + lens
    )
    batch.seq_lens.copy_(batch.seq_lens_cpu_upper_bound)
    batch.positions.copy_(
        torch.cat([torch.arange(c, c + n) for c, n in zip(computed, lens)])
    )
    batch.is_prefilling_np = lens > 1
    batch.has_prefill = bool(batch.is_prefilling_np.any())
    batch.decode_graph_eligible = not batch.has_prefill
    batch.prefill_len_np = batch.num_computed_tokens_np + np.where(
        batch.is_prefilling_np, lens, 0
    )
    batch.num_computed_prefill_tokens_np[:] = computed
    return batch


def _partition(batch: InputBatch, world: int, dcp: int):
    for rank in range(world):
        manager = PCPManager(
            pcp_world_size=world,
            pcp_rank=rank,
            device=torch.device("cpu"),
            shard_decode_requests=dcp == 1,
            dcp_world_size=dcp,
            max_num_reqs=batch.num_reqs,
            max_num_tokens=batch.num_tokens,
        )
        yield manager.partition_batch(
            batch, BatchExecutionDescriptor(CUDAGraphMode.NONE, batch.num_tokens, None)
        )


@pytest.mark.parametrize("world,dcp,num_reqs", [(4, 1, 18), (4, 1, 1), (2, 2, 3)])
def test_decode_ownership_follows_batch_order(world, dcp, num_reqs):
    batch = _make_global_batch(
        InputBuffers(num_reqs, num_reqs, torch.device("cpu")), [16] * num_reqs
    )
    for ids in (batch.req_ids, batch.req_ids[::2] + batch.req_ids[1::2]):
        batch.req_ids = ids
        for rank, local in enumerate(_partition(batch, world, dcp)):
            expected = ids[rank::world] if dcp == 1 else ids
            # An idle rank has a dummy row with no tokens.
            assert local.num_tokens == len(expected)
            assert local.req_ids[: local.num_tokens] == expected


def test_prefill_partitioning_is_preserved_with_sharded_decode():
    manager = PCPManager(2, 0, torch.device("cpu"), shard_decode_requests=True)
    layout = manager._layout(
        np.array([8, 1, 0, 1], dtype=np.int32),
        np.array([True, False, False, False]),
    )
    # The empty request consumes no decode turn. Each rank gets its decode
    # first, followed by the two zigzag chunks of request zero.
    assert layout.rows(0)[0].tolist() == [1, 0, 0]
    assert layout.rows(1)[0].tolist() == [3, 0, 0]
    tokens = layout.token_ids(np.array([0, 8, 9, 9, 10], dtype=np.int32))
    assert tokens.tolist() == [8, 0, 1, 6, 7, 9, 2, 3, 4, 5]


def test_sharded_decode_layout_selects_owner_kv_for_replication(monkeypatch):
    manager = PCPManager(
        pcp_world_size=2,
        pcp_rank=0,
        device=torch.device("cpu"),
        shard_decode_requests=True,
        dcp_world_size=1,
    )
    manager._build_batch_layout(
        num_scheduled_tokens=np.array([1, 1, 1], dtype=np.int32),
        is_prefilling=np.array([False, False, False]),
        query_start_loc_np=np.array([0, 1, 2, 3], dtype=np.int32),
    )

    gathered_slot_mapping = manager._convert_to_gathered_slot_mappings(
        torch.tensor([[123, 456, 789]], dtype=torch.int64)
    )
    assert torch.equal(
        gathered_slot_mapping,
        torch.tensor([[123, 789, 456, PAD_SLOT_ID]], dtype=torch.int64),
    )
    assert torch.equal(manager._hidden_restore_idx, torch.tensor([0, 2, 1]))

    class FakePCPGroup:
        world_size = 2

        def all_gather(self, tensor: torch.Tensor, dim: int = 0) -> torch.Tensor:
            assert dim == 0
            assert tensor.shape == (2, 1)
            return torch.tensor([[11.0], [33.0], [22.0], [0.0]])

    monkeypatch.setattr(attention_pcp, "get_pcp_group", FakePCPGroup)
    (gathered_kv,), cache_slot_mapping = attention_pcp._gather_prefill_cache_inputs(
        (torch.tensor([[11.0], [33.0]]),),
        gathered_slot_mapping[0],
        num_decode_tokens=0,
        shard_decode_requests=True,
    )

    assert torch.equal(gathered_kv, torch.tensor([[11.0], [33.0], [22.0], [0.0]]))
    assert torch.equal(cache_slot_mapping, torch.tensor([123, 789, 456, PAD_SLOT_ID]))


def test_replicated_draft_cache_inputs_keep_unexpanded_slot_mapping(monkeypatch):
    def unexpected_gather():
        pytest.fail("replicated draft decode must not gather PCP cache inputs")

    monkeypatch.setattr(attention_pcp, "get_pcp_group", unexpected_gather)
    kv = torch.tensor([[11.0], [22.0], [0.0]])
    slot_mapping = torch.tensor([123, 456])

    cache_kv, cache_slot_mapping = attention_pcp.maybe_gather_indexer_k(
        kv,
        slot_mapping,
        num_decode_tokens=2,
        pcp_partitioned=False,
        pcp_shard_decode_requests=True,
    )

    assert torch.equal(cache_kv, kv[:2])
    assert torch.equal(cache_slot_mapping, slot_mapping)


@pytest.mark.parametrize(
    "lens,computed,rows",
    [
        ([32, 32], [0, 0], [0, 0, 1, 1]),
        ([32] * 4, [0] * 4, [0, 0, 1, 1, 2, 2, 3, 3]),
        ([32, 32], [100, 0], [0, 0, 1, 1]),
        ([64, 32, 48], [0, 512, 0], [0, 0, 1, 1, 2, 2]),
        # A short replicated prefill stays in request order, a decode comes first.
        ([64, 3], [100, 0], [0, 0, 1]),
        ([64, 3, 64], [0, 0, 0], [0, 0, 1, 2, 2]),
        ([32, 1], [100, 20], [1, 0, 0]),
    ],
)
@pytest.mark.parametrize("world", [2, 4])
def test_dcp_ranks_publish_same_requests_and_full_extents(lens, computed, rows, world):
    batch = _make_global_batch(
        InputBuffers(len(lens), sum(lens), torch.device("cpu")), computed, lens
    )
    for local in _partition(batch, world, dcp=2):
        assert local.idx_mapping_np.tolist() == rows
        assert local.pcp is not None
        np.testing.assert_array_equal(
            local.pcp.global_query_lens_np, np.array(lens)[rows]
        )
        np.testing.assert_array_equal(
            local.pcp.global_seq_lens_cpu_upper_bound_np, np.add(lens, computed)[rows]
        )


@pytest.mark.parametrize("query_len", [1, 2, 3, 5, 6, 9])
def test_dcp_replicates_prefills_too_short_to_split(query_len):
    """A prefill that cannot fill 2*pcp chunks is replicated, not split."""
    manager = PCPManager(
        2, 0, torch.device("cpu"), shard_decode_requests=False, dcp_world_size=2
    )
    layout = manager._layout(np.array([query_len]), np.array([True]))
    for rank in range(2):
        assert list(zip(*layout.rows(rank))) == [(0, 0, query_len)]


@pytest.mark.parametrize("pcp_world_size", [2, 4, 8])
@pytest.mark.parametrize(
    "query_len", [16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 1000, 4097]
)
def test_pcp_first_chunk_row_is_never_short(pcp_world_size, query_len):
    manager = PCPManager(
        pcp_world_size,
        0,
        torch.device("cpu"),
        shard_decode_requests=False,
        dcp_world_size=pcp_world_size,
    )
    layout = manager._layout(np.array([query_len]), np.array([True]))
    charged_per_rank = []
    for rank in range(pcp_world_size):
        chunk_lens = layout.rows(rank)[2].tolist()
        assert chunk_lens, f"rank {rank} got no rows for {query_len=}"
        assert chunk_lens[0] == max(chunk_lens), (
            f"rank {rank} emitted a short first chunk for {query_len=}: {chunk_lens}"
        )
        charged_per_rank.append(len(chunk_lens) * chunk_lens[0])

    assert len(set(charged_per_rank)) == 1, (
        f"ranks would chunk differently for {query_len=}: {charged_per_rank}"
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs GPU kernels")
def test_partition_defers_dcp_metadata_to_post_partition_batch():
    """DCP-local lengths must derive from the partitioned batch, not the
    global one: the partition replaces seq_lens, so a pre-partition value is
    stale. partition_batch therefore returns None, and the runtime populates
    the field afterwards from the PCP-owned buffers.
    """
    device = torch.device("cuda:0")
    manager = PCPManager(
        pcp_world_size=2,
        pcp_rank=0,
        device=device,
        shard_decode_requests=False,
        max_num_reqs=4,
        max_num_tokens=8,
        dcp_world_size=2,
        dcp_rank=0,
    )

    global_buffers = InputBuffers(4, 8, device)
    global_batch = _make_global_batch(global_buffers, [16, 24])
    # A leftover from an earlier DCP batch must not survive the partition.
    global_batch.dcp_local_seq_lens = global_buffers.dcp_local_seq_lens[:2]
    global_batch.dcp_local_seq_lens.fill_(-1)

    local_batch = manager.partition_batch(
        global_batch,
        BatchExecutionDescriptor(
            cg_mode=CUDAGraphMode.FULL,
            num_tokens=4,
            num_reqs=4,
        ),
    )

    assert local_batch.dcp_local_seq_lens is None
    assert local_batch.seq_lens.tolist() == [17, 25, 0, 0]
    assert local_batch.pcp is not None
    assert global_batch.pcp is None

    # What execute_model does next: derive DCP metadata from the final batch
    # on the PCP-owned buffers.
    local_batch.dcp_local_seq_lens = gpu_cp_utils.prepare_dcp_local_seq_lens(
        manager.input_buffers.dcp_local_seq_lens,
        local_batch.seq_lens,
        local_batch.num_reqs,
        dcp_size=2,
        dcp_rank=0,
        cp_interleave=1,
        num_reqs_padded=local_batch.num_reqs_after_padding,
    )
    expected = get_dcp_local_seq_lens(
        torch.tensor([17, 25, 0, 0], dtype=torch.int32), 2, 0, 1
    )
    assert local_batch.dcp_local_seq_lens is not None
    assert torch.equal(local_batch.dcp_local_seq_lens.cpu(), expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs GPU kernels")
def test_moe_padding_matches_pcp_all_gather(monkeypatch):
    """The PCP batch carries the all-gather of every rank's local padding mask,
    the rows the MoE routes, even when ranks own different numbers of tokens."""
    monkeypatch.setenv("VLLM_MOE_SKIP_PADDING", "1")
    device = torch.device("cuda:0")
    local_masks, batch_masks = [], []
    for pcp_rank in range(2):
        manager = PCPManager(
            pcp_world_size=2,
            pcp_rank=pcp_rank,
            device=device,
            shard_decode_requests=True,
            max_num_reqs=4,
            max_num_tokens=8,
            moe_gathers_tokens=True,
        )
        global_batch = _make_global_batch(InputBuffers(4, 8, device), [16, 24, 32])
        local_batch = manager.partition_batch(
            global_batch,
            BatchExecutionDescriptor(
                cg_mode=CUDAGraphMode.PIECEWISE, num_tokens=4, num_reqs=None
            ),
        )
        num_tokens = local_batch.num_tokens_after_padding
        local_masks.append(manager.input_buffers.is_padding[:num_tokens].cpu())
        batch_masks.append(local_batch.is_padding.clone())

    # Sharded decode puts two requests on rank 0 and one on rank 1.
    assert [mask.logical_not().sum().item() for mask in local_masks] == [2, 1]
    for batch_mask in batch_masks:
        assert torch.equal(batch_mask.cpu(), torch.cat(local_masks))
        num_tokens = batch_mask.numel()
        hidden_states = torch.randn(num_tokens, 4, device=device)
        router_logits = torch.randn(num_tokens, 8, device=device)
        with set_forward_context(None, VllmConfig(), is_padding=batch_mask):
            _, topk_ids, _ = fused_topk(hidden_states, router_logits, 2, False)
        assert (topk_ids[~batch_mask] >= 0).all()
        assert (topk_ids[batch_mask] == -1).all()


@pytest.mark.parametrize(
    ("pcp_world_size", "dcp_world_size", "expected"),
    [(1, 1, False), (2, 1, True), (2, 2, False)],
)
def test_parallel_config_manages_decode_sharding(
    pcp_world_size: int, dcp_world_size: int, expected: bool
):
    parallel_config = ParallelConfig(
        prefill_context_parallel_size=pcp_world_size,
        decode_context_parallel_size=dcp_world_size,
        distributed_executor_backend="ray",
    )

    assert parallel_config.pcp_shard_decode_requests is expected


def test_dspark_speculator_preserves_physical_pcp_topology(tmp_path, monkeypatch):
    """DFlash/DSpark must not rewrite prefill_context_parallel_size to 1:
    TP1/PCP4/DCP4 stays valid without creating an invalid TP1/PCP1/DCP4 config."""
    from transformers import DeepseekV3Config

    from vllm.config import ModelConfig, SchedulerConfig, SpeculativeConfig
    from vllm.platforms.cpu import CpuPlatform
    from vllm.transformers_utils.configs.k3_dspark import K3DSparkConfig
    from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

    dims = dict(
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=8,
        num_key_value_heads=8,
        vocab_size=128,
        q_lora_rank=64,
        kv_lora_rank=512,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        v_head_dim=128,
        max_position_embeddings=128,
        n_routed_experts=0,
        n_shared_experts=0,
        num_experts_per_tok=0,
    )
    target_path, draft_path = tmp_path / "target", tmp_path / "draft"
    DeepseekV3Config(architectures=["DeepseekV3ForCausalLM"], **dims).save_pretrained(
        target_path
    )
    K3DSparkConfig(
        architectures=["K3DSparkModel"],
        target_layer_ids=[0],
        num_target_layers=1,
        block_size=2,
        mask_token_id=127,
        **dims,
    ).save_pretrained(draft_path)
    if not torch.cuda.is_available():
        monkeypatch.setattr("vllm.platforms.current_platform", CpuPlatform())
        monkeypatch.setattr(
            CpuPlatform,
            "uses_standalone_cpu_model_runner",
            classmethod(lambda cls: False),
        )
    model = ModelConfig(
        model=str(target_path),
        skip_tokenizer_init=True,
        dtype="bfloat16",
        max_model_len=128,
        enforce_eager=True,
    )
    parallel = ParallelConfig(
        prefill_context_parallel_size=4,
        decode_context_parallel_size=4,
        distributed_executor_backend="mp",
    )
    spec = SpeculativeConfig(
        model=str(draft_path),
        method="dspark",
        num_speculative_tokens=2,
        target_model_config=model,
        target_parallel_config=parallel,
    )
    config = VllmConfig(
        model_config=model,
        parallel_config=parallel,
        speculative_config=spec,
        scheduler_config=SchedulerConfig(
            is_encoder_decoder=False,
            max_model_len=128,
            max_num_batched_tokens=128,
            max_num_seqs=2,
        ),
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    drafter = DSparkSpeculator(config, device)
    draft_parallel = drafter.vllm_config.parallel_config
    assert draft_parallel.world_size == parallel.world_size == 4
    assert draft_parallel.prefill_context_parallel_size == 4
    assert draft_parallel.decode_context_parallel_size == 4
    assert draft_parallel == parallel
