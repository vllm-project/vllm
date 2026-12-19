# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GPU regression test for the kpool tail group's slot mapping.

The kpool tail cache holds one circular block per request, so its block table
row is orders of magnitude shorter than the sequence it serves.
`_compute_slot_mappings_kernel` indexes block tables by
`position // block_size` with an effectively unmasked load, so
this leads to a read of neighboring requests' rows (and for the later requests, outside
the buffer entirely).
"""

from types import SimpleNamespace

import pytest
import torch

from tests.v1.core.utils import new_kv_cache_group
from vllm.platforms import current_platform
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.attention.backends.mla.indexer import KpoolTailMetadataBuilder
from vllm.v1.attention.backends.utils import PAD_SLOT_ID
from vllm.v1.core.single_type_kv_cache_manager import CircularBufferManager
from vllm.v1.kv_cache_interface import AttentionSpec, get_block_table_width
from vllm.v1.worker.gpu.block_table import BlockTables

pytestmark = pytest.mark.skipif(
    not (current_platform.is_cuda_alike() or current_platform.is_xpu()),
    reason="requires CUDA, ROCm or XPU",
)

KPOOL = 4
MAX_MODEL_LEN = 1 << 20
MLA_BLOCK_SIZE = 640
MAX_NUM_REQS = 4
POISON_BLOCK_ID = 1 << 20


def make_tail_spec():
    return CircularBufferManager.layer_config(
        AttentionSpec(
            block_size=KPOOL,
            num_kv_heads=2,
            head_size=128,
            head_size_v=0,
            dtype=torch.bfloat16,
        )
    )


def test_kpool_tail_group_never_position_indexes_its_block_table():
    device = torch.device(current_platform.device_type)
    group = new_kv_cache_group(["tail"], make_tail_spec())
    tail_width = group.block_table_width(None, MAX_MODEL_LEN)
    mla_width = get_block_table_width(MAX_MODEL_LEN // MLA_BLOCK_SIZE, MLA_BLOCK_SIZE)

    # Positions chosen against the tail row: `in_row` still lands inside
    # request 0's own row, `next_row` lands on request 1's poisoned row, and
    # `past_table` is past the whole [MAX_NUM_REQS, tail_width] allocation.
    in_row = KPOOL - 1
    next_row = tail_width * KPOOL
    past_table = MAX_NUM_REQS * tail_width * KPOOL + KPOOL
    assert past_table < MAX_MODEL_LEN
    positions = [0, in_row, next_row, past_table]

    block_tables = BlockTables(
        block_sizes=[MLA_BLOCK_SIZE, group.block_size],
        max_num_reqs=MAX_NUM_REQS,
        max_num_batched_tokens=len(positions),
        max_num_blocks_per_group=[mla_width, tail_width],
        device=device,
        slot_mapping_enabled=[True, group.uses_slot_mapping],
    )
    mla_blocks = list(range(1, mla_width + 1))
    block_tables.append_block_ids(0, (mla_blocks, [7]), overwrite=True)
    block_tables.append_block_ids(1, ([2], [POISON_BLOCK_ID]), overwrite=True)
    block_tables.apply_staged_writes()

    idx_mapping = torch.zeros(1, dtype=torch.int32, device=device)
    query_start_loc = torch.tensor(
        [0, len(positions)], dtype=torch.int32, device=device
    )
    slot_mappings = block_tables.compute_slot_mappings(
        idx_mapping,
        query_start_loc,
        torch.tensor(positions, dtype=torch.int64, device=device),
        num_tokens_padded=len(positions),
    )
    torch.accelerator.synchronize()

    tail_slots = slot_mappings[1].tolist()
    assert tail_slots == [PAD_SLOT_ID] * len(positions)
    assert POISON_BLOCK_ID * KPOOL not in tail_slots

    mla_slots = slot_mappings[0].tolist()
    assert mla_slots == [
        mla_blocks[p // MLA_BLOCK_SIZE] * MLA_BLOCK_SIZE + p % MLA_BLOCK_SIZE
        for p in positions
    ]


def test_kpool_tail_draft_decode_cudagraph_replay_refreshes_metadata():
    """CUDA-graph replay of update_draft_decode_metadata refreshes from live buffers."""
    device = torch.device(current_platform.device_type)
    ring_size = 8
    num_reqs = 4

    def _make_builder() -> KpoolTailMetadataBuilder:
        b = object.__new__(KpoolTailMetadataBuilder)
        b.kv_cache_spec = SimpleNamespace(block_size=ring_size)
        b.slot_mapping_buffer = torch.empty(64, dtype=torch.int64, device=device)
        return b

    def _make_cam(
        qsl: torch.Tensor, bt: torch.Tensor, pos: torch.Tensor
    ) -> CommonAttentionMetadata:
        n = bt.shape[0]
        seq_len = int(pos.numel() // n)
        return CommonAttentionMetadata(
            query_start_loc=qsl,
            query_start_loc_cpu=qsl.cpu(),
            seq_lens=torch.full((n,), seq_len, dtype=torch.int64, device=device),
            num_reqs=n,
            num_actual_tokens=int(pos.numel()),
            max_query_len=seq_len,
            max_seq_len=seq_len,
            block_table_tensor=bt,
            slot_mapping=torch.full(
                (pos.numel(),), PAD_SLOT_ID, dtype=torch.int64, device=device
            ),
            positions=pos,
        )

    builder = _make_builder()
    block_table = torch.zeros((num_reqs, 4), dtype=torch.int32, device=device)
    query_start_loc = torch.tensor([0, 1, 2, 3, 4], dtype=torch.int32, device=device)
    positions = torch.zeros(num_reqs, dtype=torch.int64, device=device)
    decode_cam = _make_cam(query_start_loc, block_table, positions)
    captured_meta = builder.build(0, decode_cam)
    orig_ptr = captured_meta.slot_mapping.data_ptr()
    assert captured_meta.slot_mapping.tolist() == [PAD_SLOT_ID] * num_reqs

    def _run_update() -> None:
        builder.update_draft_decode_metadata(captured_meta)

    if current_platform.is_cuda():
        _run_update()
        torch.accelerator.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            _run_update()
        replay = graph.replay
    else:
        replay = _run_update

    # (a) Live replay with own_blocks=[5, 9, 0, 0] and padded slots.
    block_table[:, 0].copy_(
        torch.tensor([5, 9, 0, 0], dtype=torch.int32, device=device)
    )
    query_start_loc.copy_(
        torch.tensor([0, 1, 2, 2, 2], dtype=torch.int32, device=device)
    )
    positions.copy_(torch.tensor([14, 15, 99, 100], dtype=torch.int64, device=device))
    replay()
    torch.accelerator.synchronize()
    assert captured_meta.slot_mapping.data_ptr() == orig_ptr
    assert captured_meta.slot_mapping.tolist() == [46, 79, PAD_SLOT_ID, PAD_SLOT_ID]
    fresh_meta = _make_builder().build(0, decode_cam)
    torch.accelerator.synchronize()
    assert torch.equal(captured_meta.slot_mapping, fresh_meta.slot_mapping)

    # (b) Interleaved eager prefill build() for Request C (own_block=11) must not bleed.
    prefill_cam = _make_cam(
        torch.tensor([0, 4], dtype=torch.int32, device=device),
        torch.tensor([[11, 0, 0, 0]], dtype=torch.int32, device=device),
        torch.tensor([0, 1, 2, 3], dtype=torch.int64, device=device),
    )
    assert builder.build(0, prefill_cam).slot_mapping.tolist() == [88, 89, 90, 91]
    torch.accelerator.synchronize()
    replay()
    torch.accelerator.synchronize()
    assert captured_meta.slot_mapping.tolist() == [46, 79, PAD_SLOT_ID, PAD_SLOT_ID]

    # (c) DP-dummy replay (all null blocks) keeps PAD_SLOT_ID = -1.
    block_table[:, 0].zero_()
    query_start_loc.copy_(
        torch.tensor([0, 1, 2, 3, 4], dtype=torch.int32, device=device)
    )
    positions.copy_(torch.tensor([14, 15, 16, 17], dtype=torch.int64, device=device))
    replay()
    torch.accelerator.synchronize()
    assert captured_meta.slot_mapping.tolist() == [PAD_SLOT_ID] * num_reqs
