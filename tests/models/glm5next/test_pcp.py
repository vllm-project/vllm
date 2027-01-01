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
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.models.config import (
    Glm5NextModelConfig,
    HybridAttentionMambaModelConfig,
)
from vllm.models.glm5next.common.attention import Glm5NextTailCache
from vllm.models.glm5next.common.kda import (
    Glm5NextLinearAttention,
    Glm5NextLinearAttentionBackend,
)
from vllm.models.glm5next.common.model import Glm5NextForCausalLM
from vllm.models.glm5next.nvidia import sparse_indexer
from vllm.v1.attention.backends.gdn_attn import GDNAttentionBackend
from vllm.v1.attention.backends.mla import compressor_utils
from vllm.v1.attention.backends.mla import indexer as mla_indexer
from vllm.v1.attention.backends.mla.indexer import (
    Glm5NextIndexerBackend,
    KpoolTailBackend,
)
from vllm.v1.attention.ops.pcp import pcp_causal_gather, pcp_causal_scatter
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
from vllm.v1.worker.gpu.model_runner import GPUModelRunner
from vllm.v1.worker.gpu.model_states.default import DefaultModelState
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
        num_nextn_predict_layers=1,
    )
    config = create_test_vllm_config(
        Glm5NextConfig(
            text_config=text, architectures=["Glm5NextForConditionalGeneration"]
        ),
        cache_config=CacheConfig(enable_prefix_caching=False),
        model_config_kwargs={"max_model_len": 128, "dtype": "bfloat16"},
    )
    # Exercise the model hook independently of CPU runner platform restrictions.
    tp, pcp, pp = getattr(request, "param", (2, 2, 2))
    config.parallel_config = ParallelConfig(
        tensor_parallel_size=tp,
        prefill_context_parallel_size=pcp,
        pipeline_parallel_size=pp,
        enable_expert_parallel=True,
        distributed_executor_backend="mp",
    )
    Glm5NextModelConfig.verify_and_update_config(config)
    HybridAttentionMambaModelConfig.verify_and_update_config(config)
    return config


def test_projection_collectives_use_the_sharding_group(dist_init):
    # The default TP group has only one rank. Both projections must use
    # the two-rank stage group for their output collectives.
    class StageGroup:
        rank_in_group = 1
        world_size = 2

        @staticmethod
        def all_gather(x, dim):
            return torch.cat([torch.zeros_like(x), x], dim=dim)

        @staticmethod
        def all_reduce(x):
            return x * 2

    tp = StageGroup()
    column = MergedColumnParallelLinear(
        2, [4], bias=False, gather_output=True, tp_group=tp
    )
    row = RowParallelLinear(4, 2, bias=False, tp_group=tp)
    for layer in (column, row):
        layer.weight.data.fill_(1)
        layer.quant_method.process_weights_after_loading(layer)
    inputs = torch.ones(1, 2)
    torch.testing.assert_close(column(inputs)[0], torch.tensor([[0.0, 0.0, 2.0, 2.0]]))
    torch.testing.assert_close(row(inputs)[0], torch.tensor([[4.0, 4.0]]))


def test_glm5next_pcp_rejects_adaptive_verification(hybrid_config):
    hybrid_config.speculative_config = SpeculativeConfig(
        method="ngram", num_speculative_tokens=3
    )
    hybrid_config.speculative_config.enable_adaptive_verification = True
    with pytest.raises(NotImplementedError, match="adaptive verification"):
        Glm5NextModelConfig.verify_and_update_config(hybrid_config)


@pytest.mark.parametrize("hybrid_config", [(1, 2, 1)], indirect=True)
def test_glm5next_pcp_disables_only_draft_graphs(hybrid_config, default_state):
    hybrid_config.model_config.multimodal_config.language_model_only = True
    hybrid_config.cache_config.kv_cache_layout = "BLHNC"
    spec = SpeculativeConfig(
        method="mtp",
        num_speculative_tokens=3,
        target_model_config=hybrid_config.model_config,
        target_parallel_config=hybrid_config.parallel_config,
    )
    hybrid_config.speculative_config = spec
    hybrid_config.compilation_config = CompilationConfig(
        cudagraph_mode=CUDAGraphMode.PIECEWISE,
        use_breakable_cudagraph=True,
        prefill_cudagraph_capture_token_sizes=[4],
    )
    Glm5NextModelConfig.verify_and_update_config(hybrid_config)
    runner = GPUModelRunner(hybrid_config, torch.device("cpu"))
    runner.model = torch.nn.Identity()
    runner.model_state = default_state
    runner.decode_query_len = hybrid_config.uniform_decode_query_len
    draft = runner.speculator
    draft.draft_attn_layer_names = set()
    runner.initialize_kv_cache(KVCacheConfig(1, [], []))
    assert runner.cudagraph_manager.cudagraph_mode == CUDAGraphMode.PIECEWISE
    assert draft.prefill_cudagraph_manager.cudagraph_mode == CUDAGraphMode.NONE
    assert draft.decode_cudagraph_manager.cudagraph_mode == CUDAGraphMode.NONE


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
def state(hybrid_config, dist_init, monkeypatch, request):
    if getattr(request, "param", None):
        hybrid_config.speculative_config = SpeculativeConfig(
            method="ngram", num_speculative_tokens=request.param
        )
    monkeypatch.setattr(buffer_utils, "is_uva_available", lambda: False)
    device = torch.device("cpu")
    with set_current_vllm_config(hybrid_config):
        yield MambaHybridModelState(hybrid_config, torch.nn.Identity(), None, device)


KDA = (
    "kda",
    Glm5NextLinearAttentionBackend,
    MambaSpec(
        block_size=128,
        shapes=((3, 96), (2, 16, 16)),
        dtypes=(torch.float32, torch.float32),
    ),
    Glm5NextLinearAttention.parallel_group,
)
INDEX = (
    "index",
    Glm5NextIndexerBackend,
    MLAAttentionSpec(
        block_size=256,
        num_kv_heads=1,
        head_size=1,
        dtype=torch.uint8,
        tokens_per_state=4,
    ),
    ParallelGroup.INDEXER,
)
TAIL = (
    "tail",
    KpoolTailBackend,
    AttentionSpec(block_size=8, num_kv_heads=2, head_size=1, dtype=torch.bfloat16),
    Glm5NextTailCache.parallel_group,
)


def _init_builders(state, groups):
    kv = KVCacheConfig(12, [], [])
    for backends in groups:
        names = [name for group in backends for name in group.layer_names]
        cache_group = new_kv_cache_group(names, backends[0].kv_cache_spec)
        kv.kv_cache_groups.append(cache_group)
        for group in backends:
            is_indexer = group.backend is Glm5NextIndexerBackend
            group.create_metadata_builders(
                state.vllm_config,
                torch.device("cpu"),
                kernel_block_size=128 if is_indexer else None,
                kv_cache_group=cache_group,
            )
    return kv


def _prepare(state, local, groups, tables=(), slots=None, mode=CUDAGraphMode.NONE):
    kv = _init_builders(state, groups)
    if slots is None:
        tables = tuple(
            torch.zeros((local.num_reqs, 1), dtype=torch.int32) for _ in groups
        )
        slots = torch.full((len(groups), local.num_tokens), -1)
    return state.prepare_attn(local, mode, tables, slots, groups, kv)


def _partition(state, batch, layers, rank=0, mode=CUDAGraphMode.NONE):
    specs = list(dict.fromkeys(spec for _, _, spec, _ in layers))
    block_sizes = [spec.block_size for spec in specs]
    desc = BatchExecutionDescriptor(mode, batch.num_tokens_after_padding, None)
    device = torch.device("cpu")
    config = state.vllm_config
    columns = [config.num_spec_tokens_for_verification + 1] * len(block_sizes)
    capacity = max(8, batch.num_tokens)
    tables = BlockTables(block_sizes, 4, capacity, columns, device)
    manager = PCPManager(
        config.parallel_config.prefill_context_parallel_size,
        rank,
        device,
        shard_decode_requests=True,
        max_num_reqs=4,
        max_num_tokens=capacity,
    )
    groups = [[] for _ in specs]
    for name, backend, spec, parallel_group in layers:
        i = specs.index(spec)
        sizes = config.parallel_config.for_group(parallel_group)
        groups[i].append(
            AttentionGroup(
                backend, [name], spec, i, pcp_size=sizes.prefill_context_parallel_size
            )
        )
    manager.set_block_tables(tables)
    manager.set_attn_groups(groups)
    local = manager.partition_batch(batch, desc)
    return local, local.pcp.requests, groups, manager


@pytest.fixture
def default_state(hybrid_config, dist_init, monkeypatch):
    monkeypatch.setattr(buffer_utils, "is_uva_available", lambda: False)
    device = torch.device("cpu")
    with set_current_vllm_config(hybrid_config):
        yield DefaultModelState(hybrid_config, torch.nn.Identity(), None, device)


def test_global_tail_cache_does_not_require_prompt_rollback(default_state):
    runner = _make_runner({"tail": (32, 33)}, decode_query_len=4)
    device = torch.device("cpu")
    _, _, groups, runner.pcp_manager = _partition(
        default_state, InputBatch.make_dummy(1, 1, InputBuffers(2, 2, device)), [TAIL]
    )
    kv = _init_builders(default_state, groups)
    runner.has_mamba_layers = kv.has_mamba_layers
    output = SchedulerOutput.make_empty()
    output.num_scheduled_tokens = {"tail": 4}
    output.total_num_scheduled_tokens = 4
    output.scheduled_spec_decode_tokens = {"tail": [-1] * 3}
    rows, _ = runner.gather_batch_req_state(output, False)
    assert rows.prefill_runs_as_decode_np is None
    assert not rows.decode_graph_eligible


@pytest.mark.parametrize("rank", [0, 1])
def test_tail_writes_use_global_requests_without_mamba(default_state, rank):
    device = torch.device("cpu")
    batch = InputBatch.make_dummy(1, 1, InputBuffers(2, 2, device), max_query_len=1)
    batch.positions.fill_(9)
    local, view, groups, _ = _partition(default_state, batch, [TAIL], rank=rank)
    view.block_tables[0][:, 0] = 5
    tail = _prepare(
        default_state,
        local,
        groups,
        (torch.zeros(1, 1, dtype=torch.int32),),
        torch.full((1, 2), -1),
    )["tail"]
    assert local.num_tokens == 1 - rank
    assert tail.num_decodes == 1
    assert tail.slot_mapping.tolist() == [41]


def test_pcp_routes_backends_sharing_one_cache_group(state):
    batch = InputBatch.make_dummy(
        2, 2, InputBuffers(2, 2, torch.device("cpu")), max_query_len=1
    )
    gdn = ("gdn", GDNAttentionBackend, KDA[2], None)
    local, view, groups, _ = _partition(state, batch, [KDA, gdn], rank=1)
    view.block_tables[0][:, 0] = torch.tensor([4, 5])
    metadata = _prepare(
        state,
        local,
        groups,
        (torch.tensor([[5]], dtype=torch.int32),),
        torch.full((1, 2), -1),
    )
    assert metadata["gdn"].non_spec_state_indices_tensor.tolist() == [5]
    assert metadata["kda"].non_spec_state_indices_tensor.tolist() == [4, 5]


def test_kda_idle_rank_updates_global_state(hybrid_config, state):
    device = torch.device("cpu")
    batch = InputBatch.make_dummy(
        1, 1, InputBuffers(2, 2, device), max_query_len=1, is_padding=False
    )
    local, ctx, groups, _ = _partition(state, batch, [KDA], rank=1)
    ctx.block_tables[0].fill_(8)
    ctx.slot_mappings.fill_(-1)
    metadata = _prepare(state, local, groups)
    assert metadata["kda"].non_spec_state_indices_tensor.tolist() == [8]
    assert metadata["kda"].non_spec_query_start_loc.tolist() == [0, 1]

    with set_forward_context(metadata, hybrid_config):
        rows = pcp_causal_gather(torch.full((1, 2), 7.0), 2, "kda")
        assert rows[0].tolist() == [7, 7]
        assert pcp_causal_scatter(rows, 2, "kda").tolist() == [[0, 0]]


def _hybrid_batch(requests, drafts=None, decode_query_len=4):
    # Request values are (computed prompt tokens, prompt length, scheduled).
    runner = _make_runner({r: v[:2] for r, v in requests.items()}, decode_query_len)
    device = torch.device("cpu")
    runner.has_mamba_layers = True
    runner.pcp_manager = PCPManager(2, 0, device, True, 4, 16)
    output = SchedulerOutput.make_empty()
    output.num_scheduled_tokens = {r: v[2] for r, v in requests.items()}
    output.total_num_scheduled_tokens = sum(output.num_scheduled_tokens.values())
    output.scheduled_spec_decode_tokens = drafts or {}
    rows, width = runner.gather_batch_req_state(output, False)
    assert width is None and not rows.decode_graph_eligible
    assert rows.idx_mapping_np.tolist() == [
        list(requests).index(r) for r in rows.req_ids
    ]
    fields = rows._asdict()
    fields["num_draft_tokens_per_req"] = fields.pop("num_draft_tokens_np")
    batch = replace(
        InputBatch.make_dummy(
            len(requests), rows.num_tokens, InputBuffers(4, 16, device)
        ),
        **fields,
        idx_mapping=torch.from_numpy(rows.idx_mapping_np),
        num_computed_tokens_np=rows.num_computed_prefill_tokens_np,
    )
    counts = rows.num_scheduled_tokens
    starts = batch.num_computed_tokens_np
    batch.query_start_loc_np[1:] = counts.cumsum()
    batch.query_start_loc.copy_(torch.from_numpy(batch.query_start_loc_np))
    batch.seq_lens = torch.from_numpy(starts + counts)
    batch.seq_lens_cpu_upper_bound.copy_(batch.seq_lens)
    batch.positions = torch.cat(
        [torch.arange(s, s + n) for s, n in zip(starts, counts)]
    )
    return batch


@pytest.mark.parametrize("state", [3], indirect=True)
@pytest.mark.parametrize("prefix_hit", [False, True])
def test_pcp_prompt_tail_uses_rollback_states(state, prefix_hit):
    drafts = {"D": [1, 2, 3]}
    if prefix_hit:
        drafts["T"] = [-1] * 3
    batch = _hybrid_batch(
        {"D": (16, 16, 4), "T": (32, 33, 4) if prefix_hit else (0, 1, 1)}, drafts
    )
    local, ctx, groups, _ = _partition(state, batch, [KDA])
    ctx.block_tables[0].copy_(torch.arange(4, 12).view(2, 4))
    state.num_accepted_tokens_gpu[:2] = torch.tensor([4, 1])
    kda = _prepare(state, local, groups)["kda"]
    if prefix_hit:
        assert kda.spec_query_start_loc.tolist() == [0, 4, 8]
        assert kda.spec_state_indices_tensor[1].tolist() == [8, 9, 10, 11]
        assert kda.num_accepted_tokens.tolist() == [4, 1]
    else:
        assert kda.spec_query_start_loc.tolist() == [0, 4]
        assert kda.non_spec_query_start_loc.tolist() == [0, 1]
        assert kda.non_spec_state_indices_tensor.tolist() == [8]
        assert kda.prefill_has_initial_state.tolist() == [False]


def _slot_gather(monkeypatch, rank, slots):
    # Model the remote ranks' compressed slots on the singleton CPU group.
    class SlotGroup:
        rank_in_group = rank

        @staticmethod
        def all_gather(local, dim):
            rows = torch.as_tensor(slots)
            torch.testing.assert_close(local, rows[rank])
            return rows.flatten()

    def compress(out, local, starts, seq_lens, blocks, block_size, ratio, *args):
        out.copy_(local[: len(out)] // ratio)

    monkeypatch.setattr(mla_indexer, "get_pcp_group", lambda: SlotGroup)
    monkeypatch.setattr(compressor_utils, "_COMPRESSED_SLOT_MAPPING_KERNEL", compress)


def test_piecewise_pcp_updates_only_live_global_rows(state, monkeypatch):
    monkeypatch.setattr(mla_indexer, "has_deep_gemm", lambda: False)
    _slot_gather(monkeypatch, 0, [[4, 6, -1, -1], [5, -1, -1, -1]])
    # Three requests share a four-token PIECEWISE graph on each rank.
    buffers = InputBuffers(4, 8, torch.device("cpu"))
    batch = InputBatch.make_dummy(3, 4, buffers, uniform_token_count=1)
    mode = CUDAGraphMode.PIECEWISE
    local, ctx, groups, manager = _partition(state, batch, [KDA, INDEX], mode=mode)
    local_tables = manager.get_dummy_block_tables(2)
    local_slots = manager.get_dummy_slot_mappings(4)
    ctx.block_tables[0][:, 0] = torch.tensor([4, 5, 6])
    local_slots[1, :2] = torch.tensor([16, 24])
    local_tables[1][:, 0] = torch.tensor([4, 6])

    kv = _init_builders(state, groups)
    # A profile pass skips KDA without dropping it from subsequent forwards.
    profile = state.prepare_attn(
        local, mode, local_tables, local_slots, [[], groups[1]], kv
    )
    assert set(profile) == {"index"}
    metadata = state.prepare_attn(local, mode, local_tables, local_slots, groups, kv)
    kda, indexer = metadata["kda"], metadata["index"]
    layout, write_slots = indexer.pcp_cache_write
    assert kda.pcp is layout is ctx.layout
    assert indexer.num_decode_tokens == 2
    assert indexer.block_table[:, 0].tolist() == [8, 12]
    assert kda.num_actual_tokens == 3
    assert kda.non_spec_query_start_loc.tolist() == [0, 1, 2, 3]
    assert kda.non_spec_state_indices_tensor.tolist() == [4, 5, 6]
    assert indexer.slot_mapping.shape == local_slots[1].shape
    assert write_slots.tolist() == [4, 5, 6]


@pytest.fixture
def kpool_writes(monkeypatch):
    # CPU stand-ins for the three GPU kernels. Record each completed key window
    # and retain the uncompressed keys and gates across chunk boundaries.
    writes = {}

    def write(slot, keys):
        if slot >= 0:
            assert slot not in writes
            writes[slot] = keys.tolist()

    def compress(
        _, keys, gates, ape, slots, *args, tail_kv_cache, tail_slot_mapping, **kwargs
    ):
        history = tail_kv_cache[:, 0].clone()
        for key, t, slot in zip(keys[:, 0], tail_slot_mapping.tolist(), slots.tolist()):
            history[t] = key
            write(slot, history[t - 3 : t + 1])

    def seed(history, k, gate, slots, *args):
        assert k.is_contiguous() and gate.is_contiguous()
        history[slots] = torch.cat((k, gate), dim=-1)

    def update(_, history, slots, k, gate, ape, dest, positions, pool, *args, **kwargs):
        for slot, pair, out, pos in zip(
            slots.flatten().tolist(),
            torch.cat((k, gate), -1).view(-1, 2),
            dest.flatten().tolist(),
            positions.flatten().tolist(),
        ):
            if slot < 0:
                assert pos == out == -1
                continue
            assert slot % pool == pos % pool
            history[slot] = pair
            write(out, history[slot + 1 - pool : slot + 1, 0])

    ops = sparse_indexer.kpool_ops
    monkeypatch.setattr(ops, "kpool_compress_and_write_cache", compress)
    monkeypatch.setattr(ops, "kpool_seed_tail_cache", seed)
    monkeypatch.setattr(
        ops, "kpool_decode_update_and_maybe_write_cache_batched", update
    )
    return writes


@pytest.mark.parametrize("hybrid_config", [(1, 8, 2)], indirect=True)
@pytest.mark.parametrize(
    "state,order,start,chunks,decode_tokens",
    [
        (3, "PD", 0, [0], 5),
        (3, "PSD", 0, [0], 6),
        (0, "DP", 0, [0], 1),
        (1, "TDP", 0, [0], 3),
        (0, "DC", 256, [4], 1),
        (3, "PC", 256, [7], 4),
        (0, "PC", 257, [6], 0),
        (0, "C", 255, [2], 0),
        (3, "C", 257, [6], 0),
    ],
    indirect=["state"],
)
def test_kpool_writes_on_idle_rank(
    hybrid_config, state, monkeypatch, kpool_writes, order, start, chunks, decode_tokens
):
    # D is a clipped decode, T a padded prompt tail, C a chunked continuation.
    requests = {"D": (15, 15, 1), "P": (0, 4, 4), "S": (0, 1, 1), "T": (14, 15, 2)}
    requests["C"] = (start, 263, 0)
    cache = torch.full(((len(order) + 1) * 8, 2), -1)
    for i, r in enumerate(order):
        pos = requests[r][0]
        for t in range(max(0, pos - 4), pos):
            cache[(i + 1) * 8 + t % 8, 0] = i * 1000 + t
    for count in chunks:
        requests["C"] = (start, 263, count)
        batch = _hybrid_batch(
            {r: requests[r] for r in order},
            drafts={"T": [-1]} if "T" in order else None,
            decode_query_len=state.num_speculative_tokens + 1,
        )
        if "D" in order:
            # Async scheduling has yet to account for three rejected drafts.
            batch.seq_lens_cpu_upper_bound[order.index("D")] += 3
        start += count
        local, ctx, groups, _ = _partition(state, batch, [INDEX, TAIL], rank=7)
        ctx.block_tables[1][:, 0] = batch.idx_mapping + 1
        assert batch.req_ids == list(order)
        # Encode request and position in each key. Simulate the other ranks'
        # gathered keys, gates and compressed slots on a singleton CPU group.
        req = batch.idx_mapping.repeat_interleave(batch.query_start_loc.diff())
        keys = batch.positions + 1000 * req
        packet = torch.full_like(ctx.layout.restore_indices, -1)
        packet[ctx.layout.restore_indices[: batch.num_tokens]] = keys
        slots = torch.where(packet % 4 == 3, packet // 4, -1)
        _slot_gather(monkeypatch, 7, slots.view(8, -1))
        metadata = _prepare(
            state,
            local,
            groups,
            (torch.zeros(1, 1, dtype=torch.int32),) * 2,
            torch.full((2, len(packet)), -1),
        )
        assert metadata["index"].num_decode_tokens == 0
        assert metadata["tail"].num_decode_tokens == decode_tokens
        kpool_writes.clear()
        _run_indexer(hybrid_config, metadata, packet, cache)
        assert kpool_writes == {
            k // 4: list(range(k - 3, k + 1)) for k in keys.tolist() if k % 4 == 3
        }

        tail_slots = (req + 1) * 8 + batch.positions % 8
        assert cache[tail_slots].tolist() == [[k, k + 10] for k in keys.tolist()]


def _run_indexer(hybrid_config, metadata, packet, history):
    packet = torch.stack((packet, packet + 10), dim=-1)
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
            total_seq_lens=metadata["tail"].max_seq_len,
            topk_indices_buffer=topk,
            skip_k_cache_insert=False,
            gate_score=packet[:, 1:],
            compress_ape=empty,
            index_kpool=4,
            tail_kv_cache=history,
            tail_prefix="tail",
        )
    assert (topk == -1).all()
