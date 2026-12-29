# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-5.3-Flash recurrent state and Kpool cache under PCP."""

from dataclasses import replace

import pytest
import torch
from transformers import Glm5NextConfig, Glm5NextTextConfig

from tests.config_utils import create_test_vllm_config
from tests.v1.core.utils import new_kv_cache_group
from tests.v1.worker.test_gpu_batch_ordering import _make_runner
from vllm.config import (
    CacheConfig,
    CompilationConfig,
    CUDAGraphMode,
    ParallelConfig,
    ParallelGroup,
    SpeculativeConfig,
    set_current_vllm_config,
)
from vllm.config.parallel import GroupParallelConfig
from vllm.forward_context import set_forward_context
from vllm.model_executor.models.config import (
    Glm5NextModelConfig,
    HybridAttentionMambaModelConfig,
)
from vllm.models.glm5next.common.kda import Glm5NextLinearAttentionBackend
from vllm.models.glm5next.common.model import Glm5NextForCausalLM
from vllm.models.glm5next.nvidia import sparse_indexer
from vllm.v1.attention.backend import AttentionCGSupport
from vllm.v1.attention.backends.mla import compressor_utils
from vllm.v1.attention.backends.mla import indexer as mla_indexer
from vllm.v1.attention.backends.mla.indexer import (
    Glm5NextIndexerBackend,
    KpoolTailBackend,
)
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    MambaSpec,
    MLAAttentionSpec,
)
from vllm.v1.worker.gpu import buffer_utils
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState
from vllm.v1.worker.gpu.pcp_manager import PCPManager
from vllm.v1.worker.utils import AttentionGroup


@pytest.fixture
def hybrid_config(request):
    text = Glm5NextTextConfig(
        num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"],
        mlp_layer_types=["dense", "dense"],
        linear_num_heads=8,
        linear_head_dim=16,
        index_kpool=4,
    )
    config = create_test_vllm_config(
        Glm5NextConfig(
            text_config=text, architectures=["Glm5NextForConditionalGeneration"]
        ),
        cache_config=CacheConfig(enable_prefix_caching=False),
        model_config_kwargs={"max_model_len": 128, "dtype": "bfloat16"},
    )
    # Exercise the model hook independently of CPU runner platform restrictions.
    config.parallel_config = ParallelConfig(
        tensor_parallel_size=2,
        prefill_context_parallel_size=getattr(request, "param", 2),
        pipeline_parallel_size=2,
        enable_expert_parallel=True,
        distributed_executor_backend="mp",
    )
    HybridAttentionMambaModelConfig.verify_and_update_config(config)
    return config


def test_hybrid_pcp_shards_state_within_each_stage(hybrid_config):
    pc = hybrid_config.parallel_config
    assert pc.for_group(ParallelGroup.MAMBA) == GroupParallelConfig(4, 1, 1)
    assert pc.for_group(None) == GroupParallelConfig(2, 2, 1)
    assert pc.world_size == 8
    _, state = Glm5NextForCausalLM.get_mamba_state_shape_from_config(hybrid_config)
    assert state == (2, 16, 16)


@pytest.mark.parametrize("mode", [None, *CUDAGraphMode])
def test_glm5next_pcp_graph_modes(hybrid_config, mode):
    hybrid_config.compilation_config = CompilationConfig(cudagraph_mode=mode)
    Glm5NextModelConfig.verify_and_update_config(hybrid_config)
    expected = (
        CUDAGraphMode.NONE if mode == CUDAGraphMode.NONE else CUDAGraphMode.PIECEWISE
    )
    assert hybrid_config.compilation_config.cudagraph_mode == expected


@pytest.fixture
def kda_state(hybrid_config, dist_init, monkeypatch, request):
    if getattr(request, "param", None):
        hybrid_config.speculative_config = SpeculativeConfig(
            method="ngram", num_speculative_tokens=request.param
        )
    monkeypatch.setattr(buffer_utils, "is_uva_available", lambda: False)
    device = torch.device("cpu")
    state = MambaHybridModelState(hybrid_config, torch.nn.Identity(), None, device)
    spec = MambaSpec(
        block_size=128,
        shapes=((3, 96), (2, 16, 16)),
        dtypes=(torch.float32, torch.float32),
    )
    group = AttentionGroup(Glm5NextLinearAttentionBackend, ["kda"], spec, 0)
    kv = KVCacheConfig(12, [], [new_kv_cache_group(["kda"], spec)])
    with set_current_vllm_config(hybrid_config):
        group.create_metadata_builders(hybrid_config, device)
        yield state, group, kv


def _partition(state, batch, desc, block_sizes, rank=0, world=2):
    device = torch.device("cpu")
    columns = [state.num_speculative_tokens + 1] * len(block_sizes)
    capacity = max(8, batch.num_tokens)
    tables = BlockTables(block_sizes, 4, capacity, columns, device)
    state.pcp_manager = PCPManager(
        world,
        rank,
        device,
        shard_decode_requests=True,
        max_num_reqs=4,
        max_num_tokens=capacity,
        block_tables=tables,
        needs_global_context=True,
    )
    local = state.pcp_manager.partition_batch(batch, desc)
    return local, state.pcp_manager.global_context


def test_kda_idle_rank_updates_global_state(hybrid_config, kda_state):
    state, group, kv = kda_state
    device = torch.device("cpu")
    batch = InputBatch.make_dummy(
        1, 1, InputBuffers(2, 2, device), max_query_len=1, is_padding=False
    )
    desc = BatchExecutionDescriptor(CUDAGraphMode.NONE, 1, None)
    local, ctx = _partition(state, batch, desc, [128], rank=1)
    ctx.block_tables[0].fill_(8)
    ctx.slot_mappings.fill_(-1)
    metadata = state.prepare_attn(
        local,
        CUDAGraphMode.NONE,
        (torch.tensor([[0]]),),
        torch.tensor([[-1, -1]]),
        [[group]],
        kv,
    )
    assert metadata["kda"].non_spec_state_indices_tensor.tolist() == [8]
    assert metadata["kda"].non_spec_query_start_loc.tolist() == [0, 1]

    with set_forward_context(metadata, hybrid_config):
        rows = torch.ops.vllm.pcp_causal_gather(torch.full((1, 2), 7.0), 2, "kda")
        assert rows[0].tolist() == [7, 7]
        assert torch.ops.vllm.pcp_causal_scatter(rows, 2, "kda").tolist() == [[0, 0]]


def _hybrid_batch(requests, drafts=None, decode_query_len=4):
    # Request values are (computed prompt tokens, prompt length, scheduled).
    runner = _make_runner({r: v[:2] for r, v in requests.items()}, decode_query_len)
    device = torch.device("cpu")
    runner.pcp_manager = PCPManager(
        2, 0, device, True, 4, 16, needs_global_context=True
    )
    output = SchedulerOutput.make_empty()
    output.num_scheduled_tokens = {r: v[2] for r, v in requests.items()}
    output.total_num_scheduled_tokens = sum(output.num_scheduled_tokens.values())
    output.scheduled_spec_decode_tokens = drafts or {}
    rows, width = runner.gather_batch_req_state(output, False)
    assert width is None and not rows.decode_graph_eligible
    assert rows.idx_mapping_np.tolist() == [
        list(requests).index(r) for r in rows.req_ids
    ]

    batch = InputBatch.make_dummy(
        len(requests), rows.num_tokens, InputBuffers(4, 16, device)
    )
    batch.req_ids = rows.req_ids
    batch.idx_mapping_np = rows.idx_mapping_np
    batch.idx_mapping.copy_(torch.from_numpy(rows.idx_mapping_np))
    batch.num_scheduled_tokens = rows.num_scheduled_tokens
    batch.num_draft_tokens_per_req = rows.num_draft_tokens_np
    batch.prefill_len_np = rows.prefill_len_np
    batch.num_computed_prefill_tokens_np = rows.num_computed_prefill_tokens_np
    batch.has_prefill = rows.has_prefill
    batch.decode_graph_eligible = rows.decode_graph_eligible
    batch.is_prefilling_np = rows.is_prefilling_np
    batch.prefill_runs_as_decode_np = rows.prefill_runs_as_decode_np
    batch.query_start_loc_np[1:] = rows.num_scheduled_tokens.cumsum()
    batch.query_start_loc.copy_(torch.from_numpy(batch.query_start_loc_np))
    batch.num_computed_tokens_np = rows.num_computed_prefill_tokens_np
    batch.seq_lens.copy_(
        torch.from_numpy(rows.num_scheduled_tokens + batch.num_computed_tokens_np)
    )
    batch.seq_lens_cpu_upper_bound.copy_(batch.seq_lens)
    offsets = (
        torch.from_numpy(batch.num_computed_tokens_np) - batch.query_start_loc[:-1]
    )
    batch.positions.copy_(
        torch.arange(rows.num_tokens)
        + offsets.repeat_interleave(batch.query_start_loc.diff())
    )
    return batch


@pytest.mark.parametrize("kda_state", [3], indirect=True)
@pytest.mark.parametrize("prefix_hit", [False, True])
def test_pcp_prompt_tail_uses_rollback_states(kda_state, prefix_hit):
    state, group, kv = kda_state
    drafts = {"D": [1, 2, 3]}
    if prefix_hit:
        drafts["T"] = [-1] * 3
    batch = _hybrid_batch(
        {"D": (16, 16, 4), "T": (32, 33, 4) if prefix_hit else (0, 1, 1)}, drafts
    )
    desc = BatchExecutionDescriptor(CUDAGraphMode.NONE, 8, None)
    local, ctx = _partition(state, batch, desc, [128])
    ctx.block_tables[0].copy_(torch.arange(4, 12).view(2, 4))
    state.num_accepted_tokens_gpu[:2] = torch.tensor([4, 1])
    kda = state.prepare_attn(local, desc.cg_mode, (), torch.empty(0), [[group]], kv)[
        "kda"
    ]
    if prefix_hit:
        assert kda.spec_query_start_loc.tolist() == [0, 4, 8]
        assert kda.spec_state_indices_tensor[1].tolist() == [8, 9, 10, 11]
        assert kda.num_accepted_tokens.tolist() == [4, 1]
        assert ctx.num_decode_tokens == 8
    else:
        assert kda.spec_query_start_loc.tolist() == [0, 4]
        assert kda.non_spec_query_start_loc.tolist() == [0, 1]
        assert kda.non_spec_state_indices_tensor.tolist() == [8]
        assert kda.prefill_has_initial_state.tolist() == [False]
        assert ctx.num_decode_tokens == 4


def _slot_gather(monkeypatch, rank, slots):
    # Model the remote ranks' compressed slots on the singleton CPU group.
    class SlotGroup:
        rank_in_group = rank

        @staticmethod
        def all_gather(local, dim):
            rows = torch.tensor(slots)
            torch.testing.assert_close(local, rows[rank])
            return rows.flatten()

    monkeypatch.setattr(mla_indexer, "get_pcp_group", lambda: SlotGroup)


def test_piecewise_pcp_updates_only_live_global_rows(
    hybrid_config, kda_state, monkeypatch
):
    state, group, kv = kda_state
    device = torch.device("cpu")
    monkeypatch.setattr(mla_indexer, "has_deep_gemm", lambda: False)
    spec = MLAAttentionSpec(
        block_size=256,
        num_kv_heads=1,
        head_size=1,
        dtype=torch.uint8,
        tokens_per_state=2,
    )
    assert (
        Glm5NextIndexerBackend.get_builder_cls().get_cudagraph_support(
            hybrid_config, spec
        )
        == AttentionCGSupport.NEVER
    )
    _slot_gather(monkeypatch, 0, [[4, 6, -1, -1], [5, -1, -1, -1]])
    index = AttentionGroup(Glm5NextIndexerBackend, ["index"], spec, 1)
    kv.kv_cache_groups.append(new_kv_cache_group(["index"], spec))
    index.create_metadata_builders(
        hybrid_config,
        device,
        kernel_block_size=128,
        kv_cache_group=kv.kv_cache_groups[1],
    )
    buffers = InputBuffers(4, 8, device)
    # Three requests share a four-token PIECEWISE graph on each rank.
    desc = BatchExecutionDescriptor(CUDAGraphMode.PIECEWISE, 4, None)
    batch = InputBatch.make_dummy(3, 4, buffers, uniform_token_count=1)
    local, ctx = _partition(state, batch, desc, [128, 256])
    manager = state.pcp_manager
    local_tables = manager.get_dummy_block_tables(2)
    local_slots = manager.get_dummy_slot_mappings(4)
    ctx.block_tables[0][:, 0] = torch.tensor([4, 5, 6])
    local_slots[1, :2] = torch.tensor([8, 12])
    local_tables[1][:, 0] = torch.tensor([4, 6])

    def compress(out, slots, starts, seq_lens, blocks, *args):
        assert blocks[:, 0].tolist() == [8, 12]
        out.copy_(slots[: len(out)] // 2)

    monkeypatch.setattr(compressor_utils, "_COMPRESSED_SLOT_MAPPING_KERNEL", compress)
    metadata = state.prepare_attn(
        local,
        desc.cg_mode,
        local_tables,
        local_slots,
        [[group], [index]],
        kv,
    )
    kda, indexer = metadata["kda"], metadata["index"]
    assert kda.pcp is indexer.pcp is ctx
    assert indexer.num_decode_tokens == 2
    assert indexer.block_table[:, 0].tolist() == [8, 12]
    assert kda.num_actual_tokens == ctx.num_decode_tokens == 3
    assert kda.non_spec_query_start_loc.tolist() == [0, 1, 2, 3]
    assert kda.non_spec_state_indices_tensor.tolist() == [4, 5, 6]
    assert indexer.slot_mapping.tolist() == [4, 5, 6]


@pytest.mark.parametrize("hybrid_config", [4], indirect=True)
def test_kpool_writes_causal_rows_on_idle_rank(hybrid_config, kda_state, monkeypatch):
    spec = MLAAttentionSpec(
        block_size=8, num_kv_heads=1, head_size=1, dtype=torch.uint8, tokens_per_state=2
    )
    state, _, _ = kda_state
    device = torch.device("cpu")
    ring = AttentionSpec(
        block_size=2, num_kv_heads=2, head_size=1, dtype=torch.bfloat16
    )
    kv = KVCacheConfig(
        12,
        [],
        [new_kv_cache_group(["index"], spec), new_kv_cache_group(["tail"], ring)],
    )
    tail = AttentionGroup(KpoolTailBackend, ["tail"], ring, 1)
    tail.create_metadata_builders(hybrid_config, device)
    _slot_gather(monkeypatch, 2, [[5, -1, -1], [7, 9, -1], [-1] * 3, [-1] * 3])
    index = AttentionGroup(Glm5NextIndexerBackend, ["index"], spec, 0)
    index.create_metadata_builders(
        hybrid_config, device, kv_cache_group=kv.kv_cache_groups[0]
    )

    def compress_slots(out, slots, starts, seq_lens, blocks, block_size, ratio, *args):
        assert starts.tolist() == [0, 0]
        assert (block_size, ratio) == (4, 2)
        assert out.numel() == 0

    monkeypatch.setattr(
        compressor_utils, "_COMPRESSED_SLOT_MAPPING_KERNEL", compress_slots
    )
    batch = InputBatch.make_dummy(3, 5, InputBuffers(3, 5, device))
    batch.seq_lens[:] = torch.tensor([4, 6, 2])
    batch.positions[:] = torch.tensor([3, 4, 5, 0, 1])
    batch.seq_lens_cpu_upper_bound.copy_(batch.seq_lens)
    batch.is_prefilling_np[:] = [False, True, True]
    # The second request verifies a padded prompt tail as a decode.
    batch.prefill_runs_as_decode_np = batch.idx_mapping_np == 1
    desc = BatchExecutionDescriptor(CUDAGraphMode.NONE, 5, None)
    local, ctx = _partition(state, batch, desc, [8, 2], rank=2, world=4)
    ctx.block_tables[0].fill_(1)
    ctx.block_tables[1][:, 0] = torch.tensor([5, 6, 7])
    ctx.slot_mappings.copy_(torch.arange(5))
    # Simulate the rank-major all-gather on a singleton process group.
    packet = torch.tensor(
        [[0, 10], [1, 11], [3, 13], [2, 12], [4, 14], [0, 0]] + [[0, 0]] * 6
    )
    metadata = state.prepare_attn(
        local,
        CUDAGraphMode.NONE,
        (torch.zeros(1, 1, dtype=torch.int32),) * 2,
        torch.full((2, len(packet)), -1),
        [[index], [tail]],
        kv,
    )
    assert metadata["index"].num_decode_tokens == 0
    tail_metadata = metadata["tail"]
    assert tail_metadata.num_decode_tokens == 3
    assert tail_metadata.num_prefill_tokens == 2
    assert tail_metadata.seq_lens.tolist() == [4, 6, 2]
    assert tail_metadata.max_seq_len == 6
    assert not tail_metadata.pcp_partitioned
    calls = {}

    def compress(cache, keys, gates, ape, slots, **kwargs):
        calls["pool"] = (keys.tolist(), slots.tolist())

    def seed(cache, keys, gates, slots, *args):
        assert keys.is_contiguous() and gates.is_contiguous()
        calls["tail"] = (gates.tolist(), slots.tolist())

    def update(cache, tail, tail_slots, keys, gates, ape, slots, pos, *args, **kwargs):
        calls["decode"] = (
            keys.squeeze(-1).tolist(),
            tail_slots.tolist(),
            slots.tolist(),
            pos.tolist(),
        )

    monkeypatch.setattr(
        sparse_indexer.kpool_ops, "kpool_compress_and_write_cache", compress
    )
    monkeypatch.setattr(sparse_indexer.kpool_ops, "kpool_seed_tail_cache", seed)
    monkeypatch.setattr(
        sparse_indexer.kpool_ops,
        "kpool_decode_update_and_maybe_write_cache_batched",
        update,
    )
    empty = torch.empty(0)
    topk = torch.zeros(len(packet), 4, dtype=torch.int32)
    with set_forward_context(metadata, hybrid_config):
        sparse_indexer.sparse_attn_indexer_kpool(
            hidden_states=packet,
            k_cache_prefix="index",
            kv_cache=empty,
            q_quant=packet[:, None, :1],
            q_scale=None,
            k=packet[:, :1],
            weights=empty,
            quant_block_size=1,
            scale_fmt=None,
            topk_tokens=4,
            head_dim=1,
            max_pool_len=4,
            total_seq_lens=6,
            topk_indices_buffer=topk,
            skip_k_cache_insert=False,
            gate_score=packet[:, 1:],
            compress_ape=empty,
            index_kpool=2,
            tail_kv_cache=empty,
            tail_prefix="tail",
        )
    assert (topk == -1).all()
    assert calls["pool"] == ([[[3], [4]]], [9])
    assert calls["tail"] == ([[13], [14]], [14, 15])
    assert calls["decode"] == (
        [[0, 0], [1, 2]],
        [[11, -1], [12, 13]],
        [[5, -1], [-1, 7]],
        [[3, -1], [4, 5]],
    )


@pytest.mark.parametrize(
    "order,start,chunks",
    [
        ("PD", 0, [0]),
        ("PSD", 0, [0]),
        ("DP", 0, [0]),
        ("DC", 255, [5]),
        ("DC", 256, [4]),
        ("PC", 255, [5]),
        ("PC", 253, [7]),
        ("PC", 249, [3]),
        ("C", 249, [2, 2]),
    ],
)
def test_kpool_mixed_chunk_writes(
    hybrid_config, kda_state, monkeypatch, order, start, chunks
):
    state, _, _ = kda_state
    requests = {"D": (15, 15, 1), "P": (0, 4, 4), "S": (0, 1, 1), "C": (start, 260, 0)}
    ring = AttentionSpec(
        block_size=8, num_kv_heads=2, head_size=1, dtype=torch.bfloat16
    )
    group = AttentionGroup(KpoolTailBackend, ["tail"], ring, 0)
    group.create_metadata_builders(hybrid_config, torch.device("cpu"))
    kv = KVCacheConfig(12, [], [new_kv_cache_group(["tail"], ring)])
    cache = torch.full((len(order) + 1, 2, 8, 1), -1)
    for i, r in enumerate(order):
        pos = requests[r][0]
        for t in range(max(0, pos - 4), pos):
            cache[i + 1, 0, t % 8, 0] = i * 1000 + t
    for count in chunks:
        requests["C"] = (start, 260, count)
        batch = _hybrid_batch(
            {r: requests[r] for r in order},
            decode_query_len=1 if order.startswith("D") else 4,
        )
        if "D" in order:
            # Async scheduling has yet to account for three rejected drafts.
            batch.seq_lens_cpu_upper_bound[order.index("D")] += 3
        start += count
        desc = BatchExecutionDescriptor(CUDAGraphMode.NONE, batch.num_tokens, None)
        local, ctx = _partition(state, batch, desc, [8])
        ctx.block_tables[0][:, 0] = batch.idx_mapping + 1
        tail = state.prepare_attn(
            local, desc.cg_mode, (), torch.empty(0), [[group]], kv
        )["tail"]
        assert batch.req_ids == list(order)
        assert ctx.num_decode_tokens == int(order.startswith("D"))
        # Keys encode request identity and absolute position. Stage a rank-major
        # packet for the singleton CPU group.
        keys = batch.positions + 1000 * batch.idx_mapping.repeat_interleave(
            batch.query_start_loc.diff()
        )
        packet = torch.zeros_like(ctx.restore_indices)
        packet[ctx.restore_indices[: batch.num_tokens]] = keys
        slots = torch.where(keys % 4 == 3, keys // 4, -1)
        metadata = replace(tail, slot_mapping=slots, pcp=ctx)
        writes = _run_kpool(monkeypatch, metadata, tail, packet, cache)
        assert writes == {
            slot: list(range(4 * slot, 4 * slot + 4))
            for slot in slots.tolist()
            if slot >= 0
        }


def _run_kpool(monkeypatch, metadata, tail, packet, cache):
    writes = {}

    def compress(_, windows, gates, ape, loc, **kwargs):
        for slot, window in zip(loc.tolist(), windows.squeeze(-1).tolist()):
            if slot >= 0:
                assert slot not in writes
                writes[slot] = window

    def update(_, history, tail_slots, k, gate, ape, loc, positions, *args, **kwargs):
        for slot, key, dest in zip(tail_slots[0], k[0], loc[0]):
            block, offset = divmod(int(slot), 8)
            history[block, 0, offset] = key
            if dest >= 0:
                assert int(dest) not in writes
                writes[int(dest)] = history[
                    block, 0, offset - 3 : offset + 1, 0
                ].tolist()

    def seed(history, k, gate, tail_slots, *args):
        for slot, key in zip(tail_slots, k):
            block, offset = divmod(int(slot), 8)
            history[block, 0, offset] = key

    monkeypatch.setattr(
        sparse_indexer.kpool_ops, "kpool_compress_and_write_cache", compress
    )
    monkeypatch.setattr(
        sparse_indexer.kpool_ops,
        "kpool_decode_update_and_maybe_write_cache_batched",
        update,
    )

    monkeypatch.setattr(sparse_indexer.kpool_ops, "kpool_seed_tail_cache", seed)
    empty = torch.empty(0)
    sparse_indexer._write_kpool_cache(
        metadata,
        packet[:, None],
        packet[:, None],
        tail.positions,
        empty,
        empty,
        cache,
        tail,
        4,
        1,
        False,
        None,
    )
    return writes
