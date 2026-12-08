# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ShardQ pool-id all-gather restores token order across TP ranks."""

import numpy as np
import pytest
import torch
import torch.multiprocessing as mp

from vllm.config import VllmConfig, set_current_vllm_config
from vllm.distributed.parallel_state import (
    destroy_distributed_environment,
    destroy_model_parallel,
    ensure_model_parallel_initialized,
    get_tp_group,
    init_distributed_environment,
)
from vllm.forward_context import set_forward_context
from vllm.platforms import current_platform
from vllm.utils.network_utils import get_open_port
from vllm.v1.attention.backends.mla.indexer import (
    DeepseekV32IndexerPrefillMetadata,
)
from vllm.v1.attention.ops.rocm_aiter_mla_sparse import exchange_shardq_topk
from vllm.v1.attention.ops.shardq import ShardQSplit, zigzag_split

SELECT_K = 512
KPOOL = 4
PREFIX = "model.layers.3.self_attn.indexer.k_cache"


def _top_pools(scores, num_valid, num_pools):
    """The selection kernel's layout: ascending pool ids, -1 past a row's pools."""
    pools = torch.arange(num_pools, device=scores.device)
    masked = scores.masked_fill(pools[None, :] >= num_valid[:, None], -float("inf"))
    ids = masked.topk(SELECT_K, dim=-1).indices.to(torch.int32)
    kept = torch.arange(SELECT_K, device=scores.device)[None, :] < num_valid[:, None]
    ids = torch.where(kept, ids, num_pools).sort(dim=-1).values
    return torch.where(ids == num_pools, -1, ids)


def _selection_round_trip(rank, world, port, num_pools):
    from vllm.models.glm5next.common.attention import Glm5NextIndexerCache

    torch.accelerator.set_device_index(rank)
    cfg = VllmConfig()
    with set_current_vllm_config(cfg):
        k_cache = Glm5NextIndexerCache(
            head_dim=132,
            dtype=torch.uint8,
            prefix=PREFIX,
            cache_config=cfg.cache_config,
            index_kpool=KPOOL,
        )
        k_cache.gather_shardq_topk = True
        cfg.compilation_config.static_forward_context = {PREFIX: k_cache}
        init_distributed_environment(
            world_size=world,
            rank=rank,
            distributed_init_method=f"tcp://127.0.0.1:{port}",
            local_rank=rank,
        )
        ensure_model_parallel_initialized(world, 1)
        torch.manual_seed(0)
        query_lens = np.array([601, 64, 200])
        context_lens = np.array([131000, 0, 12000])
        rows = int(query_lens.sum())
        # The indexer is replicated, so every rank scores a given row identically.
        scores = torch.randn(rows, num_pools, device="cuda")
        positions = torch.cat(
            [
                torch.arange(c, c + q, device="cuda")
                for c, q in zip(context_lens, query_lens)
            ]
        )
        num_valid = (positions // KPOOL + 1).clamp(max=num_pools)
        expected = _top_pools(scores, num_valid, num_pools)

        split = ShardQSplit(0, *zigzag_split(query_lens, world))
        mine = torch.from_numpy(split.local_token_ids).cuda()
        got = torch.full_like(expected, -7)
        got[: mine.numel()] = _top_pools(scores[mine], num_valid[mine], num_pools)
        group = get_tp_group()
        sent_dtypes = []
        original = group.all_gatherv

        def record(tensor, *args, **kwargs):
            sent_dtypes.append(tensor.dtype)
            return original(tensor, *args, **kwargs)

        group.all_gatherv = record
        with set_forward_context(None, cfg):
            exchange_shardq_topk(
                PREFIX,
                DeepseekV32IndexerPrefillMetadata([], shardq_split=split),
                got,
                SELECT_K,
                num_pools,
            )
        group.all_gatherv = original
        narrow = num_pools <= torch.iinfo(torch.int16).max
        assert sent_dtypes == [torch.float16 if narrow else torch.int32]
        assert torch.equal(got, expected)
        destroy_model_parallel()
        destroy_distributed_environment()


@pytest.mark.distributed(num_gpus=2)
@pytest.mark.parametrize("num_pools", [32767, 40000, 65535, 65536])
def test_shardq_selection_matches_unsharded(num_pools):
    """Scoring only a rank's own tokens and gathering selects the same pools."""
    world = 2
    if torch.accelerator.device_count() < world:
        pytest.skip(f"needs {world} GPUs")
    mp.spawn(
        _selection_round_trip, args=(world, get_open_port(), num_pools), nprocs=world
    )


def _cdiv(a, b):
    return -(-a // b)


def _shared_split_round_trip(rank, world, port, num_spec):
    from types import SimpleNamespace

    from transformers import Glm5NextTextConfig

    from vllm.config import CacheConfig, ParallelConfig, SchedulerConfig
    from vllm.forward_context import set_forward_context
    from vllm.models.glm5next.amd.sparse_indexer import (
        _SHARDQ_MIN_SEQ_LEN,
        SparseAttnIndexerKpool,
    )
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
            num_speculative_tokens=num_spec,
            enable_adaptive_verification=False,
            max_num_new_slots_for_drafting=0,
        )
        init_workspace_manager(device)

        # A decode, then ragged prefills past the floor. With speculation, only
        # ShardQ counts the 1-token request as a decode.
        reqs = [(17000, 1), (16384, 96), (20000, 161)]
        if num_spec:
            reqs = [(18000, 2), *reqs]
        context_lens, query_lens = map(list, zip(*reqs))
        seq_lens = [c + q for c, q in zip(context_lens, query_lens)]
        num_tokens = sum(query_lens)
        width = get_sparse_topk_buffer_width(text_cfg)
        # A layer that opted in, one that did not (MTP), and a reference.
        prefixes = [f"model.layers.{i}.self_attn.indexer.k_cache" for i in (3, 45, 7)]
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
        assert ops[0].enable_shardq()
        assert ops[1].enable_shardq(scores_split=False)

        # The same random keys on every rank, written per pool state.
        per_block = block_size // KPOOL
        num_blocks = [_cdiv(_cdiv(s, KPOOL), per_block) for s in seq_lens]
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
            states = torch.arange(_cdiv(s, KPOOL))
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

        def make_common(reqs, block_table, slot_mapping):
            qsl = torch.tensor([0, *np.cumsum([q for _, q in reqs])], dtype=torch.int32)
            seq = torch.tensor([c + q for c, q in reqs], dtype=torch.int32)
            return CommonAttentionMetadata(
                query_start_loc=qsl.to(device),
                query_start_loc_cpu=qsl,
                seq_lens=seq.to(device),
                seq_lens_cpu_upper_bound=seq,
                num_reqs=len(reqs),
                num_actual_tokens=int(qsl[-1]),
                max_query_len=max(q for _, q in reqs),
                max_seq_len=int(seq.max()),
                block_table_tensor=block_table,
                slot_mapping=slot_mapping,
                causal=True,
            )

        spec = ops[0].k_cache.get_kv_cache_config(cfg).spec

        def build(layer_names, common):
            return DeepseekV32IndexerMetadataBuilder(
                kv_cache_spec=spec,
                layer_names=layer_names,
                vllm_config=cfg,
                device=device,
                block_table_width=bt_width,
            ).build(0, common)

        common = make_common(reqs, block_table, torch.cat(token_slots).to(device))
        shared, replicated = build(prefixes[:2], common), build(prefixes[2:], common)
        split = shared.prefill.shardq_split
        assert split is not None and replicated.prefill.shardq_split is None
        assert (split.num_decode_tokens > shared.num_decode_tokens) == bool(num_spec)
        # The split starts at the floor, not one token below it.
        at_floor = [
            build(
                prefixes[:1],
                make_common([(s - 96, 96)], block_table[-1:], common.slot_mapping[:96]),
            ).prefill.shardq_split
            is not None
            for s in (_SHARDQ_MIN_SEQ_LEN - 1, _SHARDQ_MIN_SEQ_LEN)
        ]
        assert at_floor == [False, True]

        q = torch.randn((num_tokens, 32, head_dim), device=device)
        q = q.to(current_platform.fp8_dtype())
        weights = torch.rand((num_tokens, 32), device=device)
        hidden = torch.zeros((num_tokens, 64), dtype=torch.bfloat16, device=device)
        k = torch.zeros((num_tokens, head_dim), dtype=torch.bfloat16, device=device)
        positions = torch.cat(
            [torch.arange(c, s) for c, s in zip(context_lens, seq_lens)]
        ).to(device)
        metadata = dict(zip(prefixes, (shared, shared, replicated)))
        rows = shared.prefill.shardq_gather_indices
        with set_forward_context(metadata, cfg):
            outs = [
                op(
                    hidden, q, k, weights, index_kpool=KPOOL, positions=positions
                ).clone()
                for op in ops
            ]
            # Both layers project only this rank's rows in a ShardQ step and
            # say so; the op scores them without slicing again.
            compacts = []
            for op in ops[:2]:
                assert op.k_cache.shardq_split_scores
                op.k_cache.shardq_q_compact = True
                compacts.append(
                    op(
                        hidden,
                        q[rows],
                        k,
                        weights[rows],
                        index_kpool=KPOOL,
                        positions=positions,
                    ).clone()
                )
                op.k_cache.shardq_q_compact = False
        expected = outs[2].sort(dim=-1).values
        assert (expected[:, -1] >= 0).all()
        differing = [
            int((out.sort(dim=-1).values != expected).any(dim=-1).sum())
            for out in (*outs[:2], *compacts)
        ]
        assert differing == [0, 0, 0, 0], (
            f"rows differing (opted in, not, both with a compact q): {differing}"
        )
        destroy_model_parallel()
        destroy_distributed_environment()


def test_layer_projects_full_q_without_the_rocm_kpool_split():
    """A layer that only set `use_shardq` keeps projecting every row."""
    from types import SimpleNamespace

    from vllm.models.glm5next.common.attention import Indexer

    k_cache = SimpleNamespace(use_shardq=True, prefix=PREFIX)
    assert Indexer._shardq_rows(SimpleNamespace(k_cache=k_cache)) is None


@pytest.mark.distributed(num_gpus=2)
@pytest.mark.skipif(not current_platform.is_rocm(), reason="ROCm kpool indexer")
@pytest.mark.parametrize("num_spec", [0, 1])
def test_layer_reading_a_shared_split_restores_token_order(monkeypatch, num_spec):
    """A layer that did not opt in, like MTP on draft prefill, still gathers."""
    world = 2
    if torch.accelerator.device_count() < world:
        pytest.skip(f"needs {world} GPUs")
    monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1")
    mp.spawn(
        _shared_split_round_trip,
        args=(world, get_open_port(), num_spec),
        nprocs=world,
    )
