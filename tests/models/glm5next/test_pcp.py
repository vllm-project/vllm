# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-5.3-Flash recurrent state and Kpool cache under PCP."""

import numpy as np
import pytest
import torch
from transformers import Glm5NextConfig, Glm5NextTextConfig

from tests.config_utils import create_test_vllm_config
from tests.v1.core.utils import new_kv_cache_group
from vllm.config import (
    CacheConfig,
    CompilationConfig,
    CUDAGraphMode,
    ParallelConfig,
    ParallelGroup,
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
    DeepseekV32IndexerMetadata,
    Glm5NextIndexerBackend,
)
from vllm.v1.attention.ops import pcp
from vllm.v1.kv_cache_interface import KVCacheConfig, MambaSpec, MLAAttentionSpec
from vllm.v1.worker.gpu import buffer_utils
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState
from vllm.v1.worker.gpu.pcp_manager import (
    PCPBatchMetadata,
    PCPGlobalContext,
    PCPManager,
)
from vllm.v1.worker.utils import AttentionGroup


@pytest.fixture
def hybrid_config():
    text = Glm5NextTextConfig(
        num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"],
        mlp_layer_types=["dense", "dense"],
        linear_num_heads=8,
        linear_head_dim=16,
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
        prefill_context_parallel_size=2,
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


@pytest.mark.parametrize("mode", list(CUDAGraphMode))
def test_glm5next_pcp_graph_modes(hybrid_config, mode):
    hybrid_config.compilation_config.cudagraph_mode = mode
    if mode.has_full_cudagraphs():
        with pytest.raises(ValueError, match="GLM-5.3-Flash.*PCP.*PIECEWISE"):
            Glm5NextModelConfig.verify_and_update_config(hybrid_config)
    else:
        Glm5NextModelConfig.verify_and_update_config(hybrid_config)
        assert hybrid_config.compilation_config.cudagraph_mode == mode


def test_glm5next_pcp_defaults_to_piecewise(hybrid_config):
    hybrid_config.compilation_config = CompilationConfig()
    Glm5NextModelConfig.verify_and_update_config(hybrid_config)
    assert hybrid_config.compilation_config.cudagraph_mode == CUDAGraphMode.PIECEWISE


@pytest.fixture
def kda_state(hybrid_config, dist_init):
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


def test_kda_idle_rank_updates_global_state(hybrid_config, kda_state):
    state, group, kv = kda_state
    device = torch.device("cpu")
    batch = InputBatch.make_dummy(
        1, 1, InputBuffers(2, 2, device), max_query_len=1, is_padding=False
    )
    local = InputBatch.make_dummy(1, 1, InputBuffers(2, 2, device), max_query_len=1)
    local.num_tokens = 0
    local.query_start_loc.zero_()
    local.query_start_loc_np.fill(0)
    mapping = pcp.PCPTokenMapping(
        torch.tensor([0, 0]), torch.tensor([0]), torch.tensor([True])
    )
    local.pcp = PCPBatchMetadata(
        global_context=PCPGlobalContext(
            batch,
            mapping,
            (torch.tensor([[8]], dtype=torch.int32),),
            torch.tensor([[-1]]),
        )
    )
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


def test_piecewise_pcp_updates_only_live_global_rows(
    hybrid_config, kda_state, monkeypatch
):
    state, group, kv = kda_state
    device = torch.device("cpu")
    monkeypatch.setattr(buffer_utils, "is_uva_available", lambda: False)
    monkeypatch.setattr(mla_indexer, "has_deep_gemm", lambda: False)
    spec = MLAAttentionSpec(
        block_size=8, num_kv_heads=1, head_size=1, dtype=torch.uint8, tokens_per_state=2
    )
    assert (
        Glm5NextIndexerBackend.get_builder_cls().get_cudagraph_support(
            hybrid_config, spec
        )
        == AttentionCGSupport.NEVER
    )
    index = AttentionGroup(Glm5NextIndexerBackend, ["index"], spec, 1)
    kv.kv_cache_groups.append(new_kv_cache_group(["index"], spec))
    index.create_metadata_builders(
        hybrid_config, device, kv_cache_group=kv.kv_cache_groups[1]
    )
    tables = BlockTables([128, 8], 4, 8, [1, 1], device)
    manager = PCPManager(
        2,
        0,
        device,
        shard_decode_requests=True,
        max_num_reqs=4,
        max_num_tokens=8,
        block_tables=tables,
        needs_global_context=True,
    )
    buffers = InputBuffers(4, 8, device)
    # Three requests share a four-token PIECEWISE graph on each rank.
    desc = BatchExecutionDescriptor(CUDAGraphMode.PIECEWISE, 4, None)
    batch = InputBatch.make_dummy(3, 4, buffers, uniform_token_count=1)
    local = manager.partition_batch(batch, desc)
    local_tables = manager.get_dummy_block_tables(2)
    local_slots = manager.get_dummy_slot_mappings(4)
    local.pcp.global_context.block_tables[0][:, 0] = torch.tensor([4, 5, 6])
    local.pcp.global_context.slot_mappings[1] = torch.tensor([8, 10, 12])

    def compress(out, slots, *args):
        out[: len(slots)].copy_(slots // 2)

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
    assert indexer.num_decode_tokens == 2
    assert kda.num_actual_tokens == indexer.pcp_writes.num_decode_tokens == 3
    assert kda.non_spec_query_start_loc.tolist() == [0, 1, 2, 3]
    assert kda.non_spec_state_indices_tensor.tolist() == [4, 5, 6]
    assert indexer.pcp_writes.slot_mapping.tolist() == [4, 5, 6]


def test_kpool_writes_causal_rows_on_idle_rank(hybrid_config, dist_init, monkeypatch):
    # Simulate rank-major rows after the collective using a singleton group.
    packet = torch.tensor([[0, 10], [4, 14], [0, 0], [1, 11], [2, 12], [3, 13]])
    mapping = pcp.PCPTokenMapping(
        torch.tensor([0, 3, 4, 5, 1, 0]),
        torch.tensor([0]),
        torch.tensor([True]),
    )
    spec = MLAAttentionSpec(
        block_size=8, num_kv_heads=1, head_size=1, dtype=torch.uint8, tokens_per_state=2
    )
    builder = Glm5NextIndexerBackend.get_builder_cls()(
        spec, ["index"], hybrid_config, torch.device("cpu"), block_table_width=1
    )

    def compress_slots(out, slots, starts, seq_lens, blocks, block_size, ratio, *args):
        assert starts.tolist() == [0, 1, 3, 5]
        assert (block_size, ratio) == (4, 2)
        out[:5] = torch.tensor([5, -1, 7, -1, 9])

    monkeypatch.setattr(
        compressor_utils, "_COMPRESSED_SLOT_MAPPING_KERNEL", compress_slots
    )
    starts = torch.tensor([0, 1, 3, 5], dtype=torch.int32)
    writes = builder.build_pcp_writes(
        mapping,
        torch.arange(5),
        torch.ones(3, 1),
        starts,
        starts.numpy(),
        torch.tensor([4, 6, 2]),
        torch.tensor([3, 4, 5, 0, 1]),
        np.array([False, False, True]),
    )
    meta = DeepseekV32IndexerMetadata(
        torch.tensor([0]), 0, torch.full((6,), -1), 0, 0, 0, 0, pcp_writes=writes
    )
    tail = DeepseekV32IndexerMetadata(
        torch.tensor([4, 6, 2]), 6, torch.arange(10, 15), 2, 3, 1, 2
    )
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
    topk = torch.zeros(6, 4, dtype=torch.int32)
    with set_forward_context({"index": meta, "tail": tail}, hybrid_config):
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
    assert calls["tail"] == ([[13], [14]], [13, 14])
    assert calls["decode"] == (
        [[0, 0], [1, 2]],
        [[10, -1], [11, 12]],
        [[5, -1], [-1, 7]],
        [[3, -1], [4, 5]],
    )
