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
from vllm.v1.worker.gpu.spec_decode.multi_module_mtp import (
    speculator as multi_module_mtp_module,
)
from vllm.v1.worker.gpu.spec_decode.multi_module_mtp.config import (
    MultiModuleMTPSpeculatorConfig,
)
from vllm.v1.worker.gpu.spec_decode.multi_module_mtp.speculator import (
    MultiModuleMTPSpeculator,
)


def _copy_to_cpu(value, device=None, dtype=None, out=None):
    tensor = torch.from_numpy(value) if isinstance(value, np.ndarray) else value
    if out is not None:
        return out.copy_(tensor)
    return tensor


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


def test_sharded_decode_piecewise_graph_padding(monkeypatch):
    manager = PCPManager(
        pcp_world_size=2,
        pcp_rank=0,
        device=torch.device("cpu"),
        shard_decode_requests=True,
        dcp_world_size=1,
    )
    monkeypatch.setattr(pcp_manager_module, "async_tensor_h2d", _copy_to_cpu)

    segments_by_rank, per_rank_num_tokens = manager._build_batch_layout(
        num_scheduled_tokens=np.ones(3, dtype=np.int32),
        num_computed_tokens=np.full(3, 16, dtype=np.int32),
        is_prefilling=np.zeros(3, dtype=np.bool_),
        query_start_loc_np=np.arange(4, dtype=np.int32),
        padded_num_tokens=4,
    )

    assert per_rank_num_tokens == [2, 1]
    request_indices = [
        [segment.global_batch_req_idx for segment in rank] for rank in segments_by_rank
    ]
    assert request_indices == [[0, 2], [1]]
    assert torch.equal(manager._hidden_restore_idx, torch.tensor([0, 4, 1]))
    assert torch.equal(
        manager._padded_gather_idx,
        torch.tensor([0, 2, 0, 0, 1, 0, 0, 0]),
    )
    assert torch.equal(
        manager._gathered_kv_write_mask,
        torch.tensor([True, True, False, False, True, False, False, False]),
    )


def test_input_buffers_are_exposed_for_cudagraph_capture():
    manager = PCPManager(
        pcp_world_size=2,
        pcp_rank=0,
        device=torch.device("cpu"),
        shard_decode_requests=False,
        max_num_reqs=4,
        max_num_tokens=8,
    )

    assert manager.input_buffers is manager._input_buffers
    assert manager.input_buffers.input_ids.shape == (8,)
    assert manager.input_buffers.positions.shape == (8,)
    assert manager.input_buffers.is_padding.shape == (8,)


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


def test_graph_padding_cannot_be_smaller_than_largest_pcp_rank(monkeypatch):
    manager = PCPManager(
        pcp_world_size=2,
        pcp_rank=0,
        device=torch.device("cpu"),
        shard_decode_requests=True,
        dcp_world_size=1,
    )
    monkeypatch.setattr(pcp_manager_module, "async_tensor_h2d", _copy_to_cpu)

    with pytest.raises(ValueError, match="smaller than the largest rank-local batch"):
        manager._build_batch_layout(
            num_scheduled_tokens=np.ones(3, dtype=np.int32),
            num_computed_tokens=np.full(3, 16, dtype=np.int32),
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
    global_batch = _make_global_decode_batch(
        [16, 24], InputBuffers(4, 8, device), device
    )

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
    dummy_batch.input_ids.copy_(torch.arange(4))
    dummy_batch.positions.fill_(7)
    input_batch, _ = manager.prepare_inputs_for_capture_or_profile(dummy_batch)

    assert input_batch is not dummy_batch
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
    assert (batch.pcp is not None) is partitioned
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


def _rank_request_ids(
    manager: PCPManager,
    rank: int,
    req_ids: list[str],
    *,
    is_prefilling: np.ndarray | None = None,
) -> list[str]:
    num_reqs = len(req_ids)
    if is_prefilling is None:
        is_prefilling = np.zeros(num_reqs, dtype=np.bool_)
    segments = manager._get_rank_segments(
        rank=rank,
        num_scheduled_tokens=np.ones(num_reqs, dtype=np.int32),
        is_prefilling=is_prefilling,
        query_start_loc_np=np.arange(num_reqs + 1, dtype=np.int32),
    )
    return [req_ids[segment.global_batch_req_idx] for segment in segments]


def test_pcp_only_decode_requests_are_round_robin_balanced_each_step():
    manager = PCPManager(
        pcp_world_size=4,
        pcp_rank=0,
        device=torch.device("cpu"),
        shard_decode_requests=True,
        dcp_world_size=1,
    )
    req_ids = [f"request-{idx}" for idx in range(18)]

    owners: dict[str, int] = {}
    for rank in range(manager.pcp_world_size):
        for req_id in _rank_request_ids(manager, rank, req_ids):
            assert req_id not in owners
            owners[req_id] = rank

    assert owners == {
        req_id: index % manager.pcp_world_size for index, req_id in enumerate(req_ids)
    }
    counts = [list(owners.values()).count(rank) for rank in range(4)]
    assert max(counts) - min(counts) == 1

    reordered_req_ids = req_ids[::2] + req_ids[1::2]
    reordered_owners = {
        req_id: rank
        for rank in range(manager.pcp_world_size)
        for req_id in _rank_request_ids(manager, rank, reordered_req_ids)
    }
    assert reordered_owners == {
        req_id: index % manager.pcp_world_size
        for index, req_id in enumerate(reordered_req_ids)
    }
    assert reordered_owners != owners


def test_decode_requests_remain_replicated_when_dcp_is_enabled():
    manager = PCPManager(
        pcp_world_size=2,
        pcp_rank=0,
        device=torch.device("cpu"),
        shard_decode_requests=False,
        dcp_world_size=2,
    )
    req_ids = ["request-a", "request-b", "request-c"]

    assert _rank_request_ids(manager, 0, req_ids) == req_ids
    assert _rank_request_ids(manager, 1, req_ids) == req_ids


def test_decode_sharding_allows_ranks_with_no_owned_request():
    manager = PCPManager(
        pcp_world_size=4,
        pcp_rank=0,
        device=torch.device("cpu"),
        shard_decode_requests=True,
        dcp_world_size=1,
    )
    req_ids = ["request-a"]

    assert _rank_request_ids(manager, 0, req_ids) == req_ids
    assert _rank_request_ids(manager, 1, req_ids) == []
    assert _rank_request_ids(manager, 2, req_ids) == []
    assert _rank_request_ids(manager, 3, req_ids) == []


def test_prefill_partitioning_is_preserved_with_sharded_decode():
    manager = PCPManager(
        pcp_world_size=2,
        pcp_rank=0,
        device=torch.device("cpu"),
        shard_decode_requests=True,
        dcp_world_size=1,
    )
    segments_by_rank = [
        manager._get_rank_segments(
            rank=rank,
            num_scheduled_tokens=np.array([8, 1, 0, 1], dtype=np.int32),
            is_prefilling=np.array([True, False, False, False]),
            query_start_loc_np=np.array([0, 8, 9, 9, 10], dtype=np.int32),
        )
        for rank in range(manager.pcp_world_size)
    ]

    prefill_tokens = sorted(
        token_idx
        for segments in segments_by_rank
        for segment in segments
        if segment.global_batch_req_idx == 0
        for token_idx in range(
            segment.global_batch_slice.start, segment.global_batch_slice.stop
        )
    )
    decode_owners = {
        segment.global_batch_req_idx: rank
        for rank, segments in enumerate(segments_by_rank)
        for segment in segments
        if segment.global_batch_req_idx in (1, 3)
    }

    assert prefill_tokens == list(range(8))
    assert decode_owners == {1: 0, 3: 1}


def test_sharded_decode_layout_selects_owner_kv_for_replication(monkeypatch):
    manager = PCPManager(
        pcp_world_size=2,
        pcp_rank=0,
        device=torch.device("cpu"),
        shard_decode_requests=True,
        dcp_world_size=1,
    )
    monkeypatch.setattr(pcp_manager_module, "async_tensor_h2d", _copy_to_cpu)
    manager._build_batch_layout(
        num_scheduled_tokens=np.array([1, 1, 1], dtype=np.int32),
        num_computed_tokens=np.array([16, 16, 16], dtype=np.int32),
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

    (cache_kv,), cache_slot_mapping = attention_pcp._gather_prefill_cache_inputs(
        (kv,), slot_mapping, num_decode_tokens=2, shard_decode_requests=True
    )

    assert torch.equal(cache_kv, kv[:2])
    assert torch.equal(cache_slot_mapping, slot_mapping)


def _rank_rows(
    pcp_rank: int,
    pcp_world_size: int,
    num_scheduled_tokens: np.ndarray,
    num_computed_tokens: np.ndarray,
    is_prefilling: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """One PCP+DCP rank's rows as (global request, extent)."""
    manager = PCPManager(
        pcp_world_size=pcp_world_size,
        pcp_rank=pcp_rank,
        device=torch.device("cpu"),
        shard_decode_requests=False,
        dcp_world_size=2,
    )
    query_start_loc_np = np.concatenate([[0], np.cumsum(num_scheduled_tokens)]).astype(
        np.int32
    )
    segments = manager._get_rank_segments(
        pcp_rank, num_scheduled_tokens, is_prefilling, query_start_loc_np
    )
    rows = np.array([segment.global_batch_req_idx for segment in segments])
    extents = (num_computed_tokens + num_scheduled_tokens)[rows]
    return rows, extents


@pytest.mark.parametrize(
    ("num_scheduled_tokens", "num_computed_tokens"),
    [
        ([32, 32], [0, 0]),
        ([32, 32, 32, 32], [0, 0, 0, 0]),
        ([32, 32], [100, 0]),  # one continued, one fresh
        ([64, 32, 48], [0, 512, 0]),  # ragged lengths and mixed contexts
        # A replicated prefill BEHIND a split one. Sorting replicated rows first
        # put request 1 ahead of request 0.
        ([64, 3], [0, 0]),
        ([64, 3, 64], [0, 0, 0]),
    ],
)
@pytest.mark.parametrize("pcp_world_size", [2, 4])
def test_published_row_order_is_identical_on_every_pcp_rank(
    num_scheduled_tokens, num_computed_tokens, pcp_world_size
):
    """Every rank must map its rows to the same global requests, in the same order."""
    num_scheduled_tokens = np.array(num_scheduled_tokens, dtype=np.int32)
    num_computed_tokens = np.array(num_computed_tokens, dtype=np.int32)
    is_prefilling = np.ones(len(num_scheduled_tokens), dtype=np.bool_)

    orders = [
        _rank_rows(
            rank,
            pcp_world_size,
            num_scheduled_tokens,
            num_computed_tokens,
            is_prefilling,
        )[0]
        for rank in range(pcp_world_size)
    ]
    for rank, order in enumerate(orders[1:], start=1):
        assert np.array_equal(orders[0], order), (
            f"rank {rank} rows map to {order.tolist()}, rank 0 to {orders[0].tolist()}"
        )
    # Grouped by request and ascending: what the indexer plan indexes by.
    assert np.all(np.diff(orders[0]) >= 0)


def test_published_row_order_puts_every_decode_before_every_prefill():
    """split_decodes_and_prefills takes the FIRST prefilling row as the boundary."""
    # req 0 is a continued prefill, req 1 is a decode.
    req_idx, _ = _rank_rows(
        pcp_rank=0,
        pcp_world_size=2,
        num_scheduled_tokens=np.array([32, 1], dtype=np.int32),
        num_computed_tokens=np.array([100, 20], dtype=np.int32),
        is_prefilling=np.array([True, False], dtype=np.bool_),
    )
    # The decode (request 1) must be row 0.
    assert req_idx[0] == 1


def test_split_prefill_rows_repeat_the_request_and_its_full_extent():
    """Equal adjacent request indices are what let a backend share a KV region."""
    req_idx, extents = _rank_rows(
        pcp_rank=1,
        pcp_world_size=2,
        num_scheduled_tokens=np.array([64, 3], dtype=np.int32),
        num_computed_tokens=np.array([100, 0], dtype=np.int32),
        is_prefilling=np.ones(2, dtype=np.bool_),
    )
    assert req_idx.tolist() == [0, 0, 1]
    assert extents.tolist() == [164, 164, 3]


@pytest.mark.parametrize("query_len", [1, 2, 3, 5, 6, 9])
def test_dcp_replicates_prefills_too_short_to_split(query_len):
    """A prefill that cannot fill 2*pcp chunks is replicated, not split."""
    pcp_world_size = 2
    num_scheduled_tokens = np.array([query_len], dtype=np.int32)
    is_prefilling = np.ones(1, dtype=np.bool_)

    rows_per_rank = []
    for rank in range(pcp_world_size):
        manager = PCPManager(
            pcp_world_size=pcp_world_size,
            pcp_rank=rank,
            device=torch.device("cpu"),
            shard_decode_requests=False,
            dcp_world_size=2,
        )
        assert manager.replicated_requests(num_scheduled_tokens, is_prefilling)[0]
        rows = list(
            manager._iter_rank_chunks(rank, num_scheduled_tokens, is_prefilling)
        )
        assert rows == [(0, 0, query_len)]
        rows_per_rank.append(rows)
    assert rows_per_rank[0] == rows_per_rank[1]


@pytest.mark.parametrize("pcp_world_size", [2, 4, 8])
@pytest.mark.parametrize(
    "query_len", [16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 1000, 4097]
)
def test_pcp_first_chunk_row_is_never_short(pcp_world_size, query_len):
    num_scheduled_tokens = np.array([query_len], dtype=np.int32)
    is_prefilling = np.ones(1, dtype=np.bool_)

    charged_per_rank = []
    for rank in range(pcp_world_size):
        manager = PCPManager(
            pcp_world_size=pcp_world_size,
            pcp_rank=rank,
            device=torch.device("cpu"),
            shard_decode_requests=False,
            dcp_world_size=pcp_world_size,
        )
        chunk_lens = [
            chunk_len
            for _, _, chunk_len in manager._iter_rank_chunks(
                rank, num_scheduled_tokens, is_prefilling
            )
        ]
        assert chunk_lens, f"rank {rank} got no rows for {query_len=}"
        assert chunk_lens[0] == max(chunk_lens), (
            f"rank {rank} emitted a short first chunk for {query_len=}: {chunk_lens}"
        )
        charged_per_rank.append(len(chunk_lens) * chunk_lens[0])

    assert len(set(charged_per_rank)) == 1, (
        f"ranks would chunk differently for {query_len=}: {charged_per_rank}"
    )


def _make_global_decode_batch(
    num_computed_tokens: list[int], buffers: InputBuffers, device: torch.device
) -> InputBatch:
    """A replicate-decode global batch as `prepare_inputs` would build it."""
    num_reqs = len(num_computed_tokens)
    num_tokens = num_reqs
    seq_lens_np = np.asarray(num_computed_tokens, dtype=np.int32) + 1

    base = InputBatch.make_dummy(num_reqs, num_tokens, buffers)
    buffers.seq_lens[:num_reqs] = torch.from_numpy(seq_lens_np).to(device)
    buffers.positions[:num_reqs] = torch.tensor(num_computed_tokens, device=device)
    query_start_loc_np = np.arange(num_reqs + 1, dtype=np.int32)
    buffers.query_start_loc[: num_reqs + 1] = torch.from_numpy(query_start_loc_np).to(
        device
    )

    return replace(
        base,
        req_ids=[f"req_{i}" for i in range(num_reqs)],
        num_reqs=num_reqs,
        num_reqs_after_padding=num_reqs,
        idx_mapping=torch.arange(num_reqs, dtype=torch.int32, device=device),
        idx_mapping_np=np.arange(num_reqs, dtype=np.int32),
        num_scheduled_tokens=np.ones(num_reqs, dtype=np.int32),
        num_tokens=num_tokens,
        num_tokens_after_padding=num_tokens,
        num_draft_tokens=0,
        num_draft_tokens_per_req=np.zeros(num_reqs, dtype=np.int32),
        query_start_loc=buffers.query_start_loc[: num_reqs + 1],
        query_start_loc_np=query_start_loc_np,
        seq_lens=buffers.seq_lens[:num_reqs],
        seq_lens_cpu_upper_bound=torch.from_numpy(seq_lens_np),
        dcp_local_seq_lens=None,
        num_computed_tokens_np=np.asarray(num_computed_tokens, dtype=np.int32),
        prefill_len_np=np.zeros(num_reqs, dtype=np.int32),
        num_computed_prefill_tokens_np=np.zeros(num_reqs, dtype=np.int32),
        is_prefilling_np=np.zeros(num_reqs, dtype=np.bool_),
        input_ids=buffers.input_ids[:num_tokens],
        positions=buffers.positions[:num_tokens],
        is_padding=buffers.is_padding[:num_tokens],
        prompt_lens=None,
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
    global_batch = _make_global_decode_batch([16, 24], global_buffers, device)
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
    assert local_batch.pcp.dcp_local_seq_lens_cpu_upper_bound is not None
    expected_dcp_upper_bound = get_dcp_local_seq_lens(
        torch.tensor([17, 25], dtype=torch.int32), 2, 0, 1
    )
    assert torch.equal(
        local_batch.pcp.dcp_local_seq_lens_cpu_upper_bound,
        torch.cat([expected_dcp_upper_bound, torch.zeros(2, dtype=torch.int32)]),
    )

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
        global_batch = _make_global_decode_batch(
            [16, 24, 32], InputBuffers(4, 8, device), device
        )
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


@pytest.mark.parametrize("dcp_size", [1, 2])
def test_validate_config_accepts_multi_module_mtp(dcp_size: int):
    config = _make_config(CUDAGraphMode.NONE)
    config.parallel_config.prefill_context_parallel_size = 2
    config.parallel_config.decode_context_parallel_size = dcp_size
    if dcp_size > 1:
        config.model_config.hf_text_config.index_topk = 1
    config.speculative_config = fake_speculative_config(
        MultiModuleMTPSpeculatorConfig,
        num_speculative_tokens=3,
    )
    PCPManager.validate_config(config, supports_mm_inputs=False)


def test_prepare_multi_module_draft_partitions_mixed_batch_and_pads_slots(monkeypatch):
    """Multi-module draft partitioning updates decode seq_lens/positions after
    rejection re-prefill, preserves prefill chunk seq_lens, and keeps
    trailing PAD_SLOT_ID entries intact."""
    monkeypatch.setattr(pcp_manager_module, "async_tensor_h2d", _copy_to_cpu)
    device = torch.device("cpu")

    # Global batch: req 0 = decode (4 tokens, pos 10..13, seq_len=14),
    # req 1 = prefill (8 tokens, pos 0..7, seq_len=8).
    # Under PCP=2, DCP=1 (shard_decode_requests=True):
    #   rank 0 owns decode req 0 [0:4] + prefill chunks [4:6] & [10:12] -> 8 toks
    #   rank 1 owns prefill chunks [6:10] -> 4 toks (padded to 8)
    buffers = InputBuffers(4, 16, device)
    base = InputBatch.make_dummy(2, 12, buffers)
    query_start_loc_np = np.array([0, 4, 12], dtype=np.int32)
    buffers.query_start_loc[:3] = torch.from_numpy(query_start_loc_np)
    buffers.positions[:12] = torch.tensor(
        [10, 11, 12, 13, 0, 1, 2, 3, 4, 5, 6, 7], dtype=torch.int32
    )
    buffers.seq_lens[:2] = torch.tensor([14, 8], dtype=torch.int32)
    global_batch = replace(
        base,
        req_ids=["dec_0", "pre_1"],
        num_reqs=2,
        num_reqs_after_padding=2,
        idx_mapping=torch.tensor([0, 1], dtype=torch.int32),
        idx_mapping_np=np.array([0, 1], dtype=np.int32),
        num_scheduled_tokens=np.array([4, 8], dtype=np.int32),
        num_tokens=12,
        num_tokens_after_padding=12,
        query_start_loc=buffers.query_start_loc[:3],
        query_start_loc_np=query_start_loc_np,
        seq_lens=buffers.seq_lens[:2],
        seq_lens_cpu_upper_bound=torch.tensor([14, 8], dtype=torch.int32),
        num_computed_tokens_np=np.array([10, 0], dtype=np.int32),
        prefill_len_np=np.array([10, 8], dtype=np.int32),
        num_computed_prefill_tokens_np=np.array([10, 0], dtype=np.int32),
        is_prefilling_np=np.array([False, True], dtype=np.bool_),
        has_prefill=True,
        decode_graph_eligible=False,
        input_ids=torch.arange(100, 112, dtype=torch.int32),
        positions=buffers.positions[:12],
    )

    # Draft inputs after rejection re-prefill on req 0 (2 cached tokens + 1
    # target token + 1 trailing padded slot):
    #   req 0 draft_positions=[8, 9, 10, 99], draft_seq_len=12, last slot PAD.
    draft_input_ids = torch.arange(200, 212, dtype=torch.int32)
    draft_positions = torch.tensor(
        [8, 9, 10, 99, 0, 1, 2, 3, 4, 5, 6, 7], dtype=torch.int64
    )
    draft_seq_lens = torch.tensor([12, 8], dtype=torch.int32)
    global_slot_mappings = torch.tensor(
        [[10, 11, 12, PAD_SLOT_ID, 20, 21, 22, 23, 24, 25, 26, 27]],
        dtype=torch.int64,
    )

    def _make_bt():
        table = torch.zeros((4, 4), dtype=torch.int32)

        def gather_block_tables(idx_mapping, num_reqs_padded, out=None, out_ptrs=None):
            assert out is not None
            return tuple(t[:num_reqs_padded] for t in out)

        return SimpleNamespace(
            input_block_tables=(table,),
            num_kv_cache_groups=1,
            block_sizes=(2,),
            cp_interleave=1,
            gather_block_tables=gather_block_tables,
        )

    for rank in (0, 1):
        bt = _make_bt()
        manager = PCPManager(
            pcp_world_size=2,
            pcp_rank=rank,
            device=device,
            shard_decode_requests=True,
            max_num_reqs=4,
            max_num_tokens=16,
            block_tables=bt,
        )
        manager.partition_batch(
            global_batch,
            BatchExecutionDescriptor(
                cg_mode=CUDAGraphMode.NONE, num_tokens=8, num_reqs=None
            ),
        )
        local_batch, local_bt, gathered_slots = manager.prepare_multi_module_draft(
            global_batch,
            draft_input_ids,
            draft_positions,
            draft_seq_lens,
            global_slot_mappings=global_slot_mappings,
        )
        assert local_batch is not None
        assert local_bt is not None
        assert gathered_slots is not None
        if rank == 0:
            # Local segments: decode [0:4], prefill chunk 0 [4:6], chunk 3 [10:12]
            assert local_batch.input_ids[:8].tolist() == [
                200,
                201,
                202,
                203,
                204,
                205,
                210,
                211,
            ]
            assert local_batch.positions[:8].tolist() == [8, 9, 10, 99, 0, 1, 6, 7]
            # Decode seq_len shrunk to 12; prefill chunk seq_lens stay 2 and 8.
            assert local_batch.seq_lens[:3].tolist() == [12, 2, 8]
        else:
            # Local segments: prefill chunk 1 [6:8], chunk 2 [8:10], padded to 8
            assert local_batch.input_ids[:8].tolist() == [
                206,
                207,
                208,
                209,
                0,
                0,
                0,
                0,
            ]
            assert local_batch.positions[:8].tolist() == [2, 3, 4, 5, 0, 0, 0, 0]
            assert local_batch.seq_lens[:2].tolist() == [4, 6]

        # Gathered slot mappings must keep PAD_SLOT_ID on req 0's trailing slot
        # (index 3) and on rank 1's padded rows (indices 12..15).
        assert gathered_slots.shape == (1, 16)
        assert gathered_slots[0].tolist() == [
            10,
            11,
            12,
            PAD_SLOT_ID,
            20,
            21,
            26,
            27,
            22,
            23,
            24,
            25,
            PAD_SLOT_ID,
            PAD_SLOT_ID,
            PAD_SLOT_ID,
            PAD_SLOT_ID,
        ]

        # Step-to-step input_id refresh updates local input_ids and keeps pad zero.
        shifted_ids = draft_input_ids + 1000
        manager.refresh_draft_input_ids(shifted_ids)
        if rank == 0:
            assert local_batch.input_ids[:8].tolist() == [
                1200,
                1201,
                1202,
                1203,
                1204,
                1205,
                1210,
                1211,
            ]
        else:
            assert local_batch.input_ids[:8].tolist() == [
                1206,
                1207,
                1208,
                1209,
                0,
                0,
                0,
                0,
            ]

        manager.clear_draft_prefill()
        assert manager.draft_prefill_batch is None
        assert not manager.is_active_global_batch(replace(global_batch))


def test_prepare_multi_module_draft_empty_rank_zeroes_padding(monkeypatch):
    """Under sharded decode with fewer requests than PCP ranks, idle ranks
    must zero-fill padded draft input_ids, positions, and hidden states."""
    monkeypatch.setattr(pcp_manager_module, "async_tensor_h2d", _copy_to_cpu)
    device = torch.device("cpu")
    global_batch = _make_global_decode_batch([16], InputBuffers(4, 8, device), device)

    bt = SimpleNamespace(
        input_block_tables=(torch.zeros((4, 2), dtype=torch.int32),),
        num_kv_cache_groups=1,
        block_sizes=(2,),
        cp_interleave=1,
        gather_block_tables=lambda idx, n, out=None, out_ptrs=None: tuple(
            t[:n] for t in out
        ),
    )
    manager = PCPManager(
        pcp_world_size=2,
        pcp_rank=1,
        device=device,
        shard_decode_requests=True,
        max_num_reqs=4,
        max_num_tokens=8,
        block_tables=bt,
    )
    manager.partition_batch(
        global_batch,
        BatchExecutionDescriptor(
            cg_mode=CUDAGraphMode.NONE, num_tokens=1, num_reqs=None
        ),
    )
    local_batch, _, gathered_slots = manager.prepare_multi_module_draft(
        global_batch,
        torch.tensor([42], dtype=torch.int32),
        torch.tensor([16], dtype=torch.int64),
        torch.tensor([17], dtype=torch.int32),
        global_slot_mappings=torch.tensor([[77]], dtype=torch.int64),
    )
    assert local_batch.num_tokens == 0
    assert local_batch.input_ids[:1].tolist() == [0]
    assert local_batch.positions[:1].tolist() == [0]
    assert local_batch.seq_lens[:1].tolist() == [0]
    # Rank 0 writes slot 77; idle rank 1 slot is masked to PAD_SLOT_ID.
    assert gathered_slots.tolist() == [[77, PAD_SLOT_ID]]
    local_hidden = manager.gather_draft_tensor(torch.full((1, 4), 7.0))
    assert torch.equal(local_hidden, torch.zeros((1, 4)))


def test_multi_module_mtp_init_cudagraph_manager_uses_eager_under_pcp(monkeypatch):
    recorded_modes: list[CUDAGraphMode] = []

    class _DummyCGManager:
        def __init__(self, vllm_config, device, cudagraph_mode, decode_query_lens):
            recorded_modes.append(cudagraph_mode)

    monkeypatch.setattr(
        multi_module_mtp_module, "SpeculatorCudaGraphManager", _DummyCGManager
    )
    speculator = object.__new__(MultiModuleMTPSpeculator)
    speculator.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(prefill_context_parallel_size=2),
        compilation_config=SimpleNamespace(),
        uniform_decode_query_len=4,
        get_decode_cudagraph_query_lens=lambda n: [n],
    )
    speculator.device = torch.device("cpu")
    speculator.num_speculative_steps = 3

    speculator.init_cudagraph_manager(CUDAGraphMode.FULL_DECODE_ONLY)
    assert recorded_modes == [CUDAGraphMode.NONE]


def test_multi_module_mtp_pcp_propose_keeps_hidden_states_local_across_steps(
    monkeypatch,
):
    """MultiModuleMTPSpeculator.propose under PCP restores target hidden states
    once, caches global inputs before partitioning, keeps feedback hidden states
    PCP-local across steps, and refreshes local input_ids after shifting."""
    monkeypatch.setattr(pcp_manager_module, "async_tensor_h2d", _copy_to_cpu)
    device = torch.device("cpu")
    hidden_size, num_steps = 4, 2

    buffers = InputBuffers(2, 8, device)
    qsl_np = np.array([0, 4], dtype=np.int32)
    buffers.query_start_loc[:2] = torch.from_numpy(qsl_np)
    buffers.positions[:4] = torch.arange(4, dtype=torch.int32)
    buffers.seq_lens[:1] = torch.tensor([4], dtype=torch.int32)
    global_batch = replace(
        InputBatch.make_dummy(1, 4, buffers),
        req_ids=["req_0"],
        idx_mapping=torch.tensor([0], dtype=torch.int32),
        idx_mapping_np=np.array([0], dtype=np.int32),
        num_scheduled_tokens=np.array([4], dtype=np.int32),
        query_start_loc=buffers.query_start_loc[:2],
        query_start_loc_np=qsl_np,
        seq_lens=buffers.seq_lens[:1],
        seq_lens_cpu_upper_bound=torch.tensor([4], dtype=torch.int32),
        num_computed_tokens_np=np.array([0], dtype=np.int32),
        prefill_len_np=np.array([4], dtype=np.int32),
        num_computed_prefill_tokens_np=np.array([0], dtype=np.int32),
        is_prefilling_np=np.array([True], dtype=np.bool_),
        has_prefill=True,
        decode_graph_eligible=False,
        input_ids=torch.tensor([10, 11, 12, 13], dtype=torch.int32),
        positions=buffers.positions[:4],
    )

    bt = SimpleNamespace(
        input_block_tables=(torch.zeros((2, 4), dtype=torch.int32),),
        num_kv_cache_groups=1,
        block_sizes=(2,),
        cp_interleave=1,
        gather_block_tables=lambda idx, n, out=None, out_ptrs=None: tuple(
            t[:n] for t in out
        ),
        compute_slot_mappings=lambda idx, qsl, pos, n: torch.tensor(
            [[100, 101, 102, 103]], dtype=torch.int64
        ),
    )
    manager = PCPManager(
        pcp_world_size=2,
        pcp_rank=0,
        device=device,
        shard_decode_requests=True,
        max_num_reqs=2,
        max_num_tokens=8,
        block_tables=bt,
    )
    manager.partition_batch(
        global_batch,
        BatchExecutionDescriptor(
            cg_mode=CUDAGraphMode.NONE, num_tokens=2, num_reqs=None
        ),
    )

    restore_calls = 0

    def fake_restore(local_h: torch.Tensor) -> torch.Tensor:
        nonlocal restore_calls
        restore_calls += 1
        gathered = torch.cat([local_h, local_h + 100.0], dim=0)
        return gathered[manager._hidden_restore_idx]

    monkeypatch.setattr(manager, "restore_hidden_states", fake_restore)

    speculator = object.__new__(MultiModuleMTPSpeculator)
    speculator.__dict__.update(
        vllm_config=SimpleNamespace(
            parallel_config=SimpleNamespace(prefill_context_parallel_size=2),
            model_config=SimpleNamespace(max_model_len=32),
        ),
        device=device,
        max_num_reqs=2,
        max_num_tokens=8,
        hidden_size=hidden_size,
        num_speculative_steps=num_steps,
        dp_size=1,
        dp_rank=0,
        pcp_manager=manager,
        cudagraph_manager=None,
        block_tables=bt,
        attn_groups=[],
        kv_cache_config=SimpleNamespace(),
        input_buffers=InputBuffers(2, 8, device),
        idx_mapping=torch.zeros(2, dtype=torch.int64),
        temperature=torch.zeros(2),
        seeds=torch.zeros(2, dtype=torch.int64),
        draft_tokens=torch.zeros((2, num_steps), dtype=torch.int64),
        draft_logits=None,
        hidden_states=torch.zeros((8, hidden_size)),
        inputs_embeds=None,
        current_draft_step=torch.tensor(0, dtype=torch.int64),
        last_token_indices=torch.zeros(2, dtype=torch.int64),
        draft_input_id_overrides=torch.full((2, num_steps - 1), -1, dtype=torch.int64),
        num_cached_tokens=torch.zeros(2, dtype=torch.int32),
        cached_draft_input_ids=torch.zeros((2, num_steps - 1), dtype=torch.int64),
        cached_draft_input_embeds=None,
        cached_target_hidden_states=torch.zeros((2, num_steps - 1, hidden_size)),
        _copy_request_inputs=lambda *a, **kw: None,
        _prepare_eplb_forward=lambda n: None,
        model_state=SimpleNamespace(prepare_attn=lambda *a, **kw: {"mock": True}),
    )

    def fake_prepare_inputs(target_h, *args):
        assert target_h.shape == (4, hidden_size)
        speculator.input_buffers.input_ids[:4] = torch.tensor([11, 12, 13, 99])
        speculator.input_buffers.positions[:4] = torch.arange(4, dtype=torch.int32)
        speculator.input_buffers.seq_lens[:1] = torch.tensor([4], dtype=torch.int32)
        speculator.last_token_indices[0] = 3
        speculator.hidden_states[:4] = target_h

    speculator._prepare_inputs = fake_prepare_inputs

    cache_calls = 0

    def fake_cache_inputs(*args, **kwargs):
        nonlocal cache_calls
        cache_calls += 1
        assert speculator.hidden_states[:4].shape == (4, hidden_size)

    monkeypatch.setattr(multi_module_mtp_module, "cache_inputs", fake_cache_inputs)
    monkeypatch.setattr(
        multi_module_mtp_module, "pad_trailing_draft_slots", lambda *a, **kw: None
    )
    monkeypatch.setattr(
        multi_module_mtp_module,
        "build_slot_mappings_by_layer",
        lambda slots, cfg: {"layer0": slots},
    )
    monkeypatch.setattr(
        multi_module_mtp_module,
        "dispatch_cg_and_sync_dp",
        lambda cg, nr, nt, *a, **kw: (
            BatchExecutionDescriptor(
                cg_mode=CUDAGraphMode.NONE, num_tokens=nt, num_reqs=nr
            ),
            None,
        ),
    )

    def fake_update_draft_inputs(draft_tokens, _emb, bufs, *_rest):
        bufs.input_ids[:3] = bufs.input_ids[1:4].clone()
        bufs.input_ids[3] = draft_tokens[0]

    monkeypatch.setattr(
        multi_module_mtp_module, "update_draft_inputs", fake_update_draft_inputs
    )

    seen_steps: list[tuple[int, list[int], torch.Tensor]] = []

    def fake_run_model(num_tokens, *args, spec_module_idx=0, **kwargs):
        assert num_tokens == 2 and manager.draft_prefill_batch is not None
        seen_steps.append(
            (
                spec_module_idx,
                manager.draft_prefill_batch.input_ids[:num_tokens].tolist(),
                speculator.hidden_states[:num_tokens].clone(),
            )
        )
        return (
            torch.full((num_tokens, hidden_size), float(spec_module_idx + 1)),
            torch.full((num_tokens, hidden_size), float(spec_module_idx + 50)),
        )

    speculator._run_model = fake_run_model
    speculator.sample_draft = lambda h, *a, spec_step_idx=0, **kw: torch.tensor(
        [500 + spec_step_idx], dtype=torch.int64
    )

    drafts = speculator.propose(
        global_batch,
        attn_metadata={},
        slot_mappings={},
        last_hidden_states=torch.tensor([[1.0] * 4, [2.0] * 4]),
        aux_hidden_states=None,
        num_sampled=torch.tensor([1], dtype=torch.int32),
        num_rejected=torch.tensor([0], dtype=torch.int32),
        last_sampled=torch.tensor([99, 0], dtype=torch.int64),
        next_prefill_tokens=torch.zeros((num_steps, 2), dtype=torch.int32),
        temperature=torch.zeros(2),
        seeds=torch.zeros(2, dtype=torch.int64),
    )

    assert drafts.tolist() == [[500, 501]]
    assert restore_calls == 1 + num_steps
    assert cache_calls == 1
    assert manager.draft_prefill_batch is None
    assert seen_steps[0][:2] == (0, [11, 99])
    assert seen_steps[1][:2] == (1, [12, 500])
    assert torch.equal(seen_steps[1][2], torch.full((2, hidden_size), 50.0))


def test_default_model_state_prepare_attn_slices_padded_is_prefilling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Eager draft prepare_attn on a FULL-graph-padded PCP local batch must
    slice is_prefilling_np to unpadded num_reqs."""
    from vllm.v1.worker.gpu.model_states import default as default_state_mod

    monkeypatch.setattr(pcp_manager_module, "async_tensor_h2d", _copy_to_cpu)
    device = torch.device("cpu")
    global_batch = _make_global_decode_batch([16], InputBuffers(4, 8, device), device)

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
    # Target ran FULL cudagraph padded from 1 local req to 2 reqs.
    local_batch = manager.partition_batch(
        global_batch,
        BatchExecutionDescriptor(cg_mode=CUDAGraphMode.FULL, num_tokens=2, num_reqs=2),
    )
    assert local_batch.num_reqs == 1
    assert local_batch.num_reqs_after_padding == 2
    assert local_batch.is_prefilling_np.shape == (2,)

    captured: dict[str, object] = {}

    def fake_build_attn_metadata(**kwargs):
        captured.update(kwargs)
        return {}

    monkeypatch.setattr(
        default_state_mod, "build_attn_metadata", fake_build_attn_metadata
    )

    state = object.__new__(default_state_mod.DefaultModelState)
    state.mm_prefix_ranges = None

    # Draft runs eagerly (CUDAGraphMode.NONE) on the FULL-padded local_batch.
    state.prepare_attn(
        local_batch,
        CUDAGraphMode.NONE,
        block_tables=(),
        slot_mappings=torch.zeros((1, 4), dtype=torch.int64),
        attn_groups=[],
        kv_cache_config=SimpleNamespace(kv_cache_groups=[]),
    )

    assert captured["num_reqs"] == 1
    assert captured["is_prefilling"].shape == (1,)
    assert captured["is_prefilling"].tolist() == [False]
