# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Query-parallel indexer: the pool-id all-gather restores token order."""

import numpy as np
import pytest
import torch
import torch.multiprocessing as mp

from vllm.config import CUDAGraphMode, VllmConfig, set_current_vllm_config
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
@pytest.mark.parametrize("num_pools", [32767, 32768])
def test_query_parallel_selection_matches_unsharded(num_pools):
    """Scoring only a rank's own tokens and gathering selects the same pools."""
    world = 2
    if torch.accelerator.device_count() < world:
        pytest.skip(f"needs {world} GPUs")
    mp.spawn(
        _selection_round_trip, args=(world, get_open_port(), num_pools), nprocs=world
    )


def _decoder_layer_wiring(rank, world, port):
    from vllm.config import CacheConfig, ModelConfig, ParallelConfig
    from vllm.models.glm5next.amd.sparse_indexer import _QUERY_PARALLEL_MIN_SEQ_LEN
    from vllm.models.glm5next.common.model import (
        Glm5NextDecoderLayer,
        get_sparse_topk_buffer_width,
    )
    from vllm.utils.torch_utils import set_default_torch_dtype
    from vllm.v1.worker.workspace import init_workspace_manager

    torch.accelerator.set_device_index(rank)
    model_config = ModelConfig(
        model="zai-org/GLM-5.3-Flash",
        tokenizer_mode="glm5_next",
        trust_remote_code=True,
        dtype="bfloat16",
        max_model_len=32768,
        # Dense MLPs keep the layers small; attention is unchanged.
        hf_overrides={"text_config": {"mlp_layer_types": ["dense"]}},
    )
    text_cfg = model_config.hf_text_config
    cfg = VllmConfig(
        model_config=model_config,
        cache_config=CacheConfig(block_size=256),
        parallel_config=ParallelConfig(tensor_parallel_size=world),
    )
    with set_current_vllm_config(cfg):
        init_distributed_environment(
            world_size=world,
            rank=rank,
            distributed_init_method=f"tcp://127.0.0.1:{port}",
            local_rank=rank,
        )
        ensure_model_parallel_initialized(world, 1)
        init_workspace_manager(torch.device("cuda", rank))
        mtp_idx = text_cfg.num_hidden_layers
        with set_default_torch_dtype(torch.bfloat16), torch.device("cuda"):
            rows = cfg.scheduler_config.max_num_batched_tokens
            width = get_sparse_topk_buffer_width(text_cfg)
            topk = torch.empty((rows, width), dtype=torch.int32)
            main, mtp = (
                Glm5NextDecoderLayer(
                    cfg,
                    text_cfg,
                    layer_idx=i,
                    prefix=f"model.layers.{i}",
                    topk_indices_buffer=topk,
                    is_mtp_layer=i == mtp_idx,
                )
                for i in (3, mtp_idx)
            )
        main_cache = main.self_attn.indexer.k_cache
        mtp_cache = mtp.self_attn.indexer.k_cache
        assert getattr(main_cache, "use_shardq", False)
        assert main_cache.query_parallel_min_seq_len == _QUERY_PARALLEL_MIN_SEQ_LEN
        assert not getattr(mtp_cache, "use_shardq", False)
        for cache in (main_cache, mtp_cache):
            assert cache.gather_shardq_topk and cache.shardq_split_scores
        # Attention reads the top-k in token order: it must stay head-sharded.
        for layer in (main, mtp):
            assert not layer.self_attn.mla_attn.mla_attn.use_shardq
        destroy_model_parallel()
        destroy_distributed_environment()


@pytest.mark.distributed(num_gpus=2)
@pytest.mark.skipif(not current_platform.is_rocm(), reason="ROCm kpool indexer")
def test_decoder_layers_split_only_the_indexer(monkeypatch):
    """Main layers split the indexer, MTP only gathers, attention never splits."""
    world = 2
    if torch.accelerator.device_count() < world:
        pytest.skip(f"needs {world} GPUs")
    monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1")
    mp.spawn(_decoder_layer_wiring, args=(world, get_open_port()), nprocs=world)


def _cdiv(a, b):
    return -(-a // b)


def _shared_split_round_trip(rank, world, port, num_spec):
    from vllm.config import (
        CacheConfig,
        ModelConfig,
        ParallelConfig,
        SchedulerConfig,
        SpeculativeConfig,
    )
    from vllm.forward_context import set_forward_context
    from vllm.models.glm5next.amd.sparse_indexer import _QUERY_PARALLEL_MIN_SEQ_LEN
    from vllm.models.glm5next.common.attention import Indexer
    from vllm.models.glm5next.common.model import get_sparse_topk_buffer_width
    from vllm.utils.torch_utils import set_default_torch_dtype
    from vllm.v1.attention.backend import CommonAttentionMetadata
    from vllm.v1.attention.backends.mla.indexer import (
        DeepseekV32IndexerMetadataBuilder,
    )
    from vllm.v1.attention.ops.rocm_aiter_mla_sparse import (
        indexer_k_quant_and_cache_triton,
    )
    from vllm.v1.kv_cache_interface import get_block_table_width
    from vllm.v1.worker.workspace import init_workspace_manager

    torch.accelerator.set_device_index(rank)
    device = torch.device("cuda", rank)
    block_size, max_model_len = 256, 32768
    model_config = ModelConfig(
        model="zai-org/GLM-5.3-Flash",
        tokenizer_mode="glm5_next",
        trust_remote_code=True,
        dtype="bfloat16",
        max_model_len=max_model_len,
    )
    text_cfg = model_config.hf_text_config
    head_dim = text_cfg.index_head_dim
    assert text_cfg.index_kpool == KPOOL
    cfg = VllmConfig(
        model_config=model_config,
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
    if num_spec:
        cfg.speculative_config = SpeculativeConfig(
            method="ngram", num_speculative_tokens=num_spec
        )
    with set_current_vllm_config(cfg):
        init_distributed_environment(
            world_size=world,
            rank=rank,
            distributed_init_method=f"tcp://127.0.0.1:{port}",
            local_rank=rank,
        )
        ensure_model_parallel_initialized(world, 1)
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
        # A layer that opted in, one that only reads the split (MTP), and a
        # reference that never splits.
        layer_ids = (3, 45, 7)
        prefixes = [f"model.layers.{i}.self_attn.indexer.k_cache" for i in layer_ids]
        indexers = []
        for i in layer_ids:
            torch.manual_seed(1234)
            with set_default_torch_dtype(torch.bfloat16), torch.device(device):
                indexer = Indexer(
                    cfg,
                    text_cfg,
                    text_cfg.hidden_size,
                    text_cfg.q_lora_rank,
                    None,
                    cfg.cache_config,
                    torch.full((num_tokens, width), -7, dtype=torch.int32),
                    f"model.layers.{i}.self_attn.indexer",
                )
            # Every rank scores a row identically only if the replicated
            # weights match, so seed before each layer and fill them here.
            for _, param in sorted(indexer.named_parameters()):
                param.data.copy_(torch.randn_like(param) * param.shape[-1] ** -0.5)
            indexer.process_weights_after_loading()
            indexers.append(indexer)
        ops = [indexer.indexer_op for indexer in indexers]
        assert ops[0].enable_query_parallel()
        assert ops[1].enable_query_parallel(scores_split=False)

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
        # Each layer inserts the step's own keys, so give each its own copy of
        # the context pools. No tail metadata is built, so tail seeding is a
        # no-op here.
        for indexer in indexers:
            indexer.k_cache.bind_kv_cache(kv_cache.clone())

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
            for s in (_QUERY_PARALLEL_MIN_SEQ_LEN - 1, _QUERY_PARALLEL_MIN_SEQ_LEN)
        ]
        assert at_floor == [False, True]

        # The indexer is replicated: every rank sees the same tokens.
        torch.manual_seed(7)
        hidden = torch.randn(
            (num_tokens, text_cfg.hidden_size), dtype=torch.bfloat16, device=device
        )
        qr = torch.randn(
            (num_tokens, text_cfg.q_lora_rank), dtype=torch.bfloat16, device=device
        )
        positions = torch.cat(
            [torch.arange(c, s) for c, s in zip(context_lens, seq_lens)]
        ).to(device)
        metadata = dict(zip(prefixes, (shared, shared, replicated)))
        with set_forward_context(metadata, cfg):
            # `rotary_emb` is unused at `qk_rope_head_dim == 0`.
            outs = [
                indexer(hidden, qr, positions, None).clone() for indexer in indexers
            ]
        # Under a cudagraph the layer projects every row, so the op slices them.
        with set_forward_context(
            metadata, cfg, cudagraph_runtime_mode=CUDAGraphMode.PIECEWISE
        ):
            full_q_out = indexers[0](hidden, qr, positions, None).clone()

        def canonical(out):
            """Sorted selection, with every unfilled slot spelled the same."""
            return out.where(out >= 0, -1).sort(dim=-1).values

        # Both split layers scored the same compact q, so they agree exactly.
        selected, shared_reader, reference = map(canonical, outs)
        assert torch.equal(selected, shared_reader)
        assert (selected[:, -1] >= 0).all()
        for row, pos in enumerate(positions.tolist()):
            ids = selected[row][selected[row] >= 0]
            # Each row holds its own causal, ascending ids, so the gather put
            # every token's selection back on that token's row.
            assert (ids[1:] > ids[:-1]).all() and int(ids[-1]) <= pos

        def pools_missing(selection):
            """Per row, the share of its pools the reference did not select."""
            missing = []
            for ids, ref_ids in zip(selection, reference):
                row_pools = torch.unique(ids[ids >= 0] // KPOOL)
                ref_pools = ref_ids[ref_ids >= 0] // KPOOL
                shared = int(torch.isin(row_pools, ref_pools).sum())
                missing.append((row_pools.numel() - shared) / row_pools.numel())
            return missing

        # Each arm projects and scores a different row count, so a pool on the
        # selection cut can flip between kernel shapes; nothing else may differ.
        for selection in (selected, canonical(full_q_out)):
            missing = pools_missing(selection)
            assert max(missing) <= 0.01, (
                f"pools missing against the reference: worst {max(missing):.2%}, "
                f"{sum(m > 0 for m in missing)} of {num_tokens} rows"
            )
        destroy_model_parallel()
        destroy_distributed_environment()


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
