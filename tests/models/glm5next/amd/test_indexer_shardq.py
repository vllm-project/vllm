# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The ROCm kpool indexer scores a ShardQ attention layer's rows compactly."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.multiprocessing as mp

from vllm.config import (
    CacheConfig,
    ParallelConfig,
    SchedulerConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.distributed.parallel_state import (
    destroy_distributed_environment,
    destroy_model_parallel,
    ensure_model_parallel_initialized,
    init_distributed_environment,
)
from vllm.forward_context import set_forward_context
from vllm.platforms import current_platform
from vllm.utils.math_utils import cdiv
from vllm.utils.network_utils import get_open_port

KPOOL = 4


def _compact_rows_match_unsharded(rank, world, port, num_spec):
    from transformers import Glm5NextTextConfig

    from vllm.models.glm5next.amd.sparse_indexer import SparseAttnIndexerKpool
    from vllm.models.glm5next.common.attention import Glm5NextIndexerCache
    from vllm.models.glm5next.common.model import get_sparse_topk_buffer_width
    from vllm.v1.attention.backend import CommonAttentionMetadata
    from vllm.v1.attention.backends.mla.indexer import (
        DeepseekV32IndexerMetadataBuilder,
        get_max_prefill_buffer_size,
    )
    from vllm.v1.attention.ops.rocm_aiter_mla_sparse import (
        indexer_k_quant_and_cache_triton,
    )
    from vllm.v1.kv_cache_interface import get_block_table_width
    from vllm.v1.worker.workspace import init_workspace_manager

    torch.accelerator.set_device_index(rank)
    device = torch.device("cuda", rank)
    text_cfg = Glm5NextTextConfig(
        index_topk=2048, index_kpool=KPOOL, index_n_heads=32, index_head_dim=128
    )
    head_dim, block_size, max_model_len = 128, 256, 32768
    cfg = VllmConfig(
        scheduler_config=SchedulerConfig(
            max_num_seqs=4,
            max_num_batched_tokens=1024,
            max_model_len=max_model_len,
            is_encoder_decoder=False,
        ),
        cache_config=CacheConfig(block_size=block_size),
        parallel_config=ParallelConfig(tensor_parallel_size=world),
    )
    cfg.attention_config.sparse_mla_shard_q_min_tokens = 64
    cfg.attention_config.sparse_mla_prefill_workspace_factor = 5
    with set_current_vllm_config(cfg):
        init_distributed_environment(
            world_size=world,
            rank=rank,
            distributed_init_method=f"tcp://127.0.0.1:{port}",
            local_rank=rank,
        )
        ensure_model_parallel_initialized(world, 1)
        cfg.model_config = SimpleNamespace(
            hf_text_config=text_cfg, max_model_len=max_model_len
        )
        cfg.speculative_config = SimpleNamespace(
            num_speculative_tokens=num_spec, enable_adaptive_verification=False
        )
        init_workspace_manager(device)

        # A decode, then ragged prefills. With speculation, only ShardQ counts
        # the 1-token request as a decode.
        reqs = [(17000, 1), (16384, 96), (20000, 161)]
        if num_spec:
            reqs = [(18000, 2), *reqs]
        context_lens, query_lens = map(list, zip(*reqs))
        seq_lens = [c + q for c, q in zip(context_lens, query_lens)]
        num_tokens = sum(query_lens)
        width = get_sparse_topk_buffer_width(text_cfg)
        # A reference layer, and one whose attention runs ShardQ.
        prefixes = [f"model.layers.{i}.self_attn.indexer.k_cache" for i in (3, 7)]
        ops = []
        for prefix in prefixes:
            k_cache = Glm5NextIndexerCache(
                head_dim=head_dim + 4,
                dtype=torch.uint8,
                prefix=prefix,
                cache_config=cfg.cache_config,
                index_kpool=KPOOL,
            )
            ops.append(
                SparseAttnIndexerKpool(
                    k_cache,
                    head_dim,
                    "ue8m0",
                    text_cfg.index_topk,
                    head_dim,
                    max_model_len // KPOOL,
                    get_max_prefill_buffer_size(cfg) // KPOOL,
                    torch.full(
                        (num_tokens, width), -7, dtype=torch.int32, device=device
                    ),
                    skip_k_cache_insert=True,
                )
            )
        ops[1].k_cache.use_shardq = True

        # The same random keys on every rank, written per pool state.
        per_block = block_size // KPOOL
        num_blocks = [cdiv(cdiv(s, KPOOL), per_block) for s in seq_lens]
        first = np.concatenate(([0], np.cumsum(num_blocks)[:-1]))
        kv_cache = torch.zeros(
            (sum(num_blocks), per_block, head_dim + 4), dtype=torch.uint8, device=device
        )
        bt_width = get_block_table_width(max_model_len // block_size, block_size)
        block_table = torch.zeros(
            (len(reqs), bt_width), dtype=torch.int32, device=device
        )
        state_slots, token_slots = [], []
        for r, (c, s) in enumerate(zip(context_lens, seq_lens)):
            block_table[r, : num_blocks[r]] = torch.arange(
                first[r], first[r] + num_blocks[r]
            )
            states = torch.arange(cdiv(s, KPOOL))
            state_slots.append(
                (first[r] + states // per_block) * per_block + states % per_block
            )
            pos = torch.arange(c, s)
            token_slots.append(
                (first[r] + pos // block_size) * block_size + pos % block_size
            )
        torch.manual_seed(0)
        slots = torch.cat(state_slots).to(device)
        k_states = torch.randn((slots.numel(), head_dim), device=device).bfloat16()
        indexer_k_quant_and_cache_triton(k_states, kv_cache, slots, head_dim, "ue8m0")
        for op in ops:
            op.k_cache.kv_cache = kv_cache

        qsl = torch.tensor([0, *np.cumsum(query_lens)], dtype=torch.int32)
        seq = torch.tensor(seq_lens, dtype=torch.int32)
        common = CommonAttentionMetadata(
            query_start_loc=qsl.to(device),
            query_start_loc_cpu=qsl,
            seq_lens=seq.to(device),
            seq_lens_cpu_upper_bound=seq,
            num_reqs=len(reqs),
            num_actual_tokens=num_tokens,
            max_query_len=max(query_lens),
            max_seq_len=int(seq.max()),
            block_table_tensor=block_table,
            slot_mapping=torch.cat(token_slots).to(device),
            causal=True,
        )
        spec = ops[0].k_cache.get_kv_cache_config(cfg).spec
        reference, sharded = (
            DeepseekV32IndexerMetadataBuilder(
                kv_cache_spec=spec,
                layer_names=[prefix],
                vllm_config=cfg,
                device=device,
                block_table_width=bt_width,
            ).build(0, common)
            for prefix in prefixes
        )
        assert reference.prefill.shardq_split is None
        rows = sharded.prefill.shardq_gather_indices
        assert rows is not None

        q = torch.randn((num_tokens, 32, head_dim), device=device)
        q = q.to(current_platform.fp8_dtype())
        weights = torch.rand((num_tokens, 32), device=device)
        hidden = torch.zeros((num_tokens, 64), dtype=torch.bfloat16, device=device)
        k = torch.zeros((num_tokens, head_dim), dtype=torch.bfloat16, device=device)
        positions = torch.cat(
            [torch.arange(c, s) for c, s in zip(context_lens, seq_lens)]
        ).to(device)
        metadata = dict(zip(prefixes, (reference, sharded)))
        with set_forward_context(metadata, cfg):
            expected, got = (
                op(hidden, q, k, weights, index_kpool=KPOOL, positions=positions)
                .clone()
                .sort(dim=-1)
                .values
                for op in ops
            )
        assert (expected[:, -1] >= 0).all()
        assert torch.equal(got[: rows.numel()], expected[rows])
        destroy_model_parallel()
        destroy_distributed_environment()


@pytest.mark.distributed(num_gpus=2)
@pytest.mark.skipif(not current_platform.is_rocm(), reason="ROCm kpool indexer")
@pytest.mark.parametrize("num_spec", [0, 1])
def test_shardq_rows_match_unsharded(monkeypatch, num_spec):
    """Under ShardQ attention, each rank's compact top-k rows equal the rows
    an unsharded indexer selects for the same tokens."""
    world = 2
    if torch.accelerator.device_count() < world:
        pytest.skip(f"needs {world} GPUs")
    monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1")
    mp.spawn(
        _compact_rows_match_unsharded,
        args=(world, get_open_port(), num_spec),
        nprocs=world,
    )
