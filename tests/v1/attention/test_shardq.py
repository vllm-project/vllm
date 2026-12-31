# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Attention PCP batches and exchanges (vllm/v1/attention/ops/shardq.py)."""

from dataclasses import dataclass
from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import pytest
import torch
import torch.multiprocessing as mp

from tests.utils import init_test_distributed_environment
from tests.v1.attention.utils import (
    BatchSpec,
    create_common_attn_metadata,
    create_vllm_config,
)
from vllm.config import (
    CompilationConfig,
    CUDAGraphMode,
    HiSparseConfig,
    ModelConfig,
    ParallelGroup,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.distributed.parallel_state import (
    destroy_distributed_environment,
    destroy_model_parallel,
)
from vllm.platforms import current_platform
from vllm.v1.attention.ops import shardq
from vllm.v1.attention.ops.pcp import (
    segment_token_ids,
    zigzag_partition,
)
from vllm.v1.attention.ops.shardq import (
    allocate_shardq_buffers,
    build_shardq_split,
    can_use_q_proj_pcp,
    shard_q,
    unshard_out,
)


@pytest.mark.parametrize(
    "num_tokens,input_tokens,mode,prefill_limit,capture_limit,expected",
    [
        (2000, 3000, CUDAGraphMode.NONE, None, None, False),
        (3000, 3000, CUDAGraphMode.NONE, None, None, True),
        (2001, 2002, CUDAGraphMode.NONE, None, None, True),
        (2001, 2003, CUDAGraphMode.NONE, None, None, False),
        (2048, 2048, CUDAGraphMode.PIECEWISE, 2048, 1024, False),
        (2049, 2049, CUDAGraphMode.PIECEWISE, 2048, 4096, True),
        (2048, 2048, CUDAGraphMode.PIECEWISE, None, 2048, False),
        (2049, 2049, CUDAGraphMode.PIECEWISE, None, 2048, True),
        (2048, 2048, CUDAGraphMode.NONE, 2048, 2048, True),
    ],
)
def test_q_proj_pcp_requires_matching_projection_layout(
    num_tokens, input_tokens, mode, prefill_limit, capture_limit, expected
):
    """Graph capture and DP padding must preserve the local query layout."""
    metadata = _single_request(num_tokens, input_tokens, torch.device("cpu"))
    compilation = CompilationConfig(
        cudagraph_mode=mode,
        max_prefill_cudagraph_capture_tokens=prefill_limit,
        max_cudagraph_capture_size=capture_limit,
    )
    assert can_use_q_proj_pcp(True, metadata, compilation, 2) == expected
    assert not can_use_q_proj_pcp(False, metadata, compilation, 2)


def _single_request(tokens: int, input_tokens: int, device: torch.device):
    """A step of one request past the top-k, its slot mapping padded to
    `input_tokens` rows as DP padding leaves it."""
    common = create_common_attn_metadata(
        BatchSpec(seq_lens=[tokens + 128], query_lens=[tokens]),
        block_size=16,
        device=device,
    )
    common.slot_mapping = torch.nn.functional.pad(
        common.slot_mapping, (0, input_tokens - tokens), value=-1
    )
    return common


def _run_round_trip(tmp_path, worker, *args):
    from transformers import DeepseekV2Config

    if torch.accelerator.device_count() < 2:
        pytest.skip("needs 2 GPUs")
    DeepseekV2Config(
        architectures=["DeepseekV2ForCausalLM"], index_topk=128
    ).save_pretrained(tmp_path)
    mp.spawn(worker, args=(2, uuid4().hex, str(tmp_path), *args), nprocs=2)


def _round_trip_config(model_path, world):
    config = VllmConfig(model_config=ModelConfig(model=model_path))
    config.attention_config.sparse_mla_shard_q_min_tokens = 1
    config.parallel_config.prefill_context_parallel_group_sizes[
        ParallelGroup.ATTENTION
    ] = world
    return config


def _sp_projection_round_trip(rank, world, rendezvous, model_path):
    from vllm.model_executor.layers.linear import ColumnParallelLinear
    from vllm.models.common.ops.sequence_parallel import sp_all_gather, sp_shard

    torch.accelerator.set_device_index(rank)
    device = torch.device("cuda", rank)
    config = _round_trip_config(model_path, world)
    config.compilation_config.cudagraph_mode = CUDAGraphMode.NONE
    with set_current_vllm_config(config):
        init_test_distributed_environment(world, 1, rank, rendezvous, local_rank=rank)
        try:
            with torch.device("cuda"):
                full_proj = ColumnParallelLinear(
                    8, 32, bias=False, disable_tp=True, params_dtype=torch.float32
                )
                head_proj = ColumnParallelLinear(
                    8, 32, bias=False, params_dtype=torch.float32
                )
            # Dyadic inputs make the GEMM exact despite its different M and N.
            weight = torch.arange(256, device="cuda").reshape(32, 8).float() / 256
            full_proj.weight.weight_loader(full_proj.weight, weight)
            head_proj.weight.weight_loader(head_proj.weight, weight)
            for tokens in (8, 11, 1025):
                hidden = torch.arange(tokens * 8, device="cuda").reshape(tokens, 8)
                hidden = hidden.remainder(16).float() / 16
                local = sp_shard(hidden)
                torch.testing.assert_close(
                    sp_all_gather(local)[:tokens], hidden, rtol=0, atol=0
                )
                batch = build_shardq_split(
                    _single_request(tokens, tokens, device),
                    config,
                    q_proj_pcp=True,
                )
                assert batch is not None
                assert batch.q_proj_pcp
                local_q = full_proj(local)[0].view(-1, 8, 4)
                local_q = local_q[: batch.num_tokens_per_rank[rank]]
                restored = unshard_out(local_q, batch, None)
                expected = head_proj(hidden)[0].view(tokens, 8 // world, 4)
                torch.testing.assert_close(restored, expected, rtol=0, atol=0)

                # Every rank needs all packed MLA and indexer inputs in token
                # order, including the uneven last shard.
                cache_inputs = torch.arange(tokens * 704, device=device)
                cache_inputs = (
                    cache_inputs.reshape(tokens, 704).remainder(127).bfloat16()
                )
                gathered = sp_all_gather(sp_shard(cache_inputs))[:tokens]
                torch.testing.assert_close(
                    gathered, cache_inputs, rtol=0, atol=0, check_stride=True
                )

            # DP ranks with 5000/6000 tokens split into 3000-row microbatches.
            # The last microbatch has 2000/3000 real tokens, respectively.
            # Also retain SP when extra padding leaves TP boundaries unchanged.
            for tokens, padded_tokens in ((2000, 3000), (3000, 3000), (2001, 2002)):
                batch = build_shardq_split(
                    _single_request(tokens, padded_tokens, device),
                    config,
                    q_proj_pcp=True,
                )
                assert batch is not None
                # Unique, exactly representable rows expose lost or mislabeled Q.
                hidden = torch.arange(padded_tokens, device="cuda").float()
                hidden[tokens:] = -1
                hidden = hidden[:, None].expand(-1, 8).contiguous()
                local = sp_shard(hidden)
                if batch.q_proj_pcp:
                    q = full_proj(local)[0].view(-1, 8, 4)
                    q = q[: batch.num_tokens_per_rank[rank]]
                else:
                    gathered = sp_all_gather(local)[:tokens]
                    q = head_proj(gathered)[0].view(tokens, 8 // world, 4)
                _, q = shard_q(q, batch)
                restored = unshard_out(q, batch, None)
                expected = full_proj(hidden[:tokens])[0].view(tokens, 8, 4)
                torch.testing.assert_close(
                    q, expected[batch.local_token_ids], rtol=0, atol=0
                )
                torch.testing.assert_close(
                    restored,
                    head_proj(hidden[:tokens])[0].view(tokens, 8 // world, 4),
                    rtol=0,
                    atol=0,
                )
                assert batch.q_proj_pcp == (tokens != 2000)
        finally:
            destroy_model_parallel()
            destroy_distributed_environment()


def test_sp_replicated_query_projection_returns_original_head_shards(tmp_path):
    """Restore Q head shards through SP and the DP-padding fallback."""
    if not current_platform.is_cuda():
        pytest.skip("requires CUDA")
    _run_round_trip(tmp_path, _sp_projection_round_trip)


@pytest.mark.parametrize("world", [2, 4, 8])
@pytest.mark.parametrize("lens", [[4096], [65, 300, 7000], [1000, 64, 64, 129]])
def test_zigzag_partition_balances_tokens(world, lens):
    qsl = np.r_[0, np.cumsum(lens)]
    per_rank = [
        segment_token_ids(segments, qsl)
        for segments in zigzag_partition(np.array(lens), world)
    ]
    merged = np.sort(np.concatenate(per_rank))
    np.testing.assert_array_equal(merged, np.arange(qsl[-1]))
    for idx in per_rank:
        assert np.all(np.diff(idx) > 0)
    # Each rank takes one early and one late chunk of every request, so its
    # summed causal positions stay within a couple of tokens per request of
    # the mean.
    positions = [
        sum(int((idx[(idx >= a) & (idx < b)] - a).sum()) for a, b in zip(qsl, qsl[1:]))
        for idx in per_rank
    ]
    assert max(positions) - min(positions) <= sum(4 * n for n in lens)


def _pcp_config(
    monkeypatch,
    world,
    rank,
    min_tokens,
    index_topk,
    num_spec=0,
    decode_min_tokens=16,
    min_avg_context=None,
):
    monkeypatch.setattr(
        shardq,
        "get_pcp_group",
        lambda _: SimpleNamespace(world_size=world, rank_in_group=rank),
    )
    return SimpleNamespace(
        compilation_config=CompilationConfig(),
        parallel_config=SimpleNamespace(cp_kv_cache_interleave_size=1),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=8192),
        speculative_config=(
            SimpleNamespace(
                num_speculative_tokens=num_spec,
                max_num_new_slots_for_drafting=0,
            )
            if num_spec
            else None
        ),
        attention_config=SimpleNamespace(
            hisparse_config=None,
            sparse_mla_shard_q_min_tokens=min_tokens,
            sparse_mla_shard_q_min_avg_context=min_avg_context,
            sparse_mla_shard_q_decode_min_tokens=decode_min_tokens,
        ),
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(index_topk=index_topk)
        ),
    )


@dataclass
class _ShardQStepMetadata:
    """The fields `_shardq_attn_metadata` narrows, standing in for a backend's
    metadata so the test needs neither a device nor a kernel."""

    num_decodes: int = 6
    num_decode_tokens: int = 6
    topk_start: int = 0
    topk_gather: torch.Tensor | None = None
    token_gather: torch.Tensor | None = None
    req_id_per_token: torch.Tensor | None = None


def _cpu_step(query_lens, seq_lens=None):
    if seq_lens is None:
        seq_lens = [q + 300 for q in query_lens]
    return create_common_attn_metadata(
        BatchSpec(seq_lens=seq_lens, query_lens=query_lens), 16, torch.device("cpu")
    )


@pytest.mark.parametrize("num_spec", [0, 2])
def test_build_shardq_split_after_indexer_decodes(monkeypatch, num_spec):
    """MLA and the indexer must split the same rows after speculative decodes."""
    vllm_config = _pcp_config(monkeypatch, 4, 1, 9100, 5299, num_spec)
    query_lens = [1 + num_spec] * 3 + [100, 5000, 4000]
    metadata = _cpu_step(query_lens)
    batch = build_shardq_split(metadata, vllm_config)
    assert batch is not None
    assert batch.num_decode_tokens == 3 * (1 + num_spec)
    assert sum(batch.num_tokens_per_rank) == 9100
    vllm_config.model_config.hf_text_config.index_topk = 5300
    assert build_shardq_split(metadata, vllm_config) is None
    vllm_config.model_config.hf_text_config.index_topk = 5299
    vllm_config.attention_config.sparse_mla_shard_q_min_tokens = 9101
    assert build_shardq_split(metadata, vllm_config) is None
    # Five tokens split into eight chunks, three of them empty, leaving rank 2
    # without tokens.
    vllm_config.attention_config.sparse_mla_shard_q_min_tokens = 1
    short = _cpu_step([5], [5300])
    assert build_shardq_split(short, vllm_config) is None


@pytest.mark.parametrize(
    "seq_lens,query_lens,expected",
    [
        ([2304] * 4, [2304] * 4, False),
        ([4096] * 4, [4096] * 4, False),
        ([4097] * 4, [4097] * 4, True),
        ([65536, 2304], [2304, 2304], True),
        ([16384] + [2304] * 8, [16384] + [2304] * 8, True),
    ],
    ids=["short", "at-limit", "above-limit", "deep-chunk", "mixed"],
)
def test_build_shardq_split_requires_long_mean_context(
    monkeypatch, seq_lens, query_lens, expected
):
    """Count the full context of a short chunk deep into a long prompt."""
    metadata = _cpu_step(query_lens, seq_lens)
    vllm_config = _pcp_config(monkeypatch, 4, 0, 1, 2048)
    vllm_config.attention_config.sparse_mla_shard_q_min_avg_context = 4096
    assert (build_shardq_split(metadata, vllm_config) is not None) == expected


@pytest.mark.parametrize(
    "query_lens, num_decode_tokens",
    [([4, 2, 4096], None), ([4, 4, 4096], 8), ([1, 1, 4096], 2)],
)
def test_build_shardq_split_uses_hisparse_builder_boundary(
    monkeypatch, query_lens, num_decode_tokens
):
    """HiSparse requires a uniform decode prefix to share the split."""
    vllm_config = _pcp_config(monkeypatch, 4, 1, 1024, 2048, 3)
    vllm_config.attention_config.hisparse_config = object()
    metadata = _cpu_step(query_lens)
    split = build_shardq_split(metadata, vllm_config)
    if num_decode_tokens is None:
        assert split is None
    else:
        assert split is not None
        assert split.num_decode_tokens == num_decode_tokens
        assert sum(split.num_tokens_per_rank) == 4096


def test_build_shardq_split_uses_drafting_extra_slots(monkeypatch):
    """A five-token request is still a decode when drafting has one extra slot."""
    vllm_config = _pcp_config(monkeypatch, 4, 1, 1024, 2048, 3)
    vllm_config.speculative_config.max_num_new_slots_for_drafting = 1
    split = build_shardq_split(_cpu_step([5, 3, 4096]), vllm_config)
    assert split is not None
    assert split.num_decode_tokens == 8


# Two decodes, then requests of 8 tokens after 100 and 4 after 16.
_STEP = BatchSpec(seq_lens=[50, 60, 108, 20], query_lens=[1, 1, 8, 4])


@pytest.mark.parametrize(
    "rank,q_proj_pcp,tokens",
    [
        # Zigzag over 2 ranks: rank 0 owns the first and last quarter of each
        # request, counted from the first prefill token.
        (0, False, [0, 1, 6, 7, 8, 11]),
        (1, False, [2, 3, 4, 5, 9, 10]),
        # Sequence parallel: halves of the whole step, decodes included.
        (0, True, [0, 1, 2, 3, 4, 5, 6]),
        (1, True, [7, 8, 9, 10, 11, 12, 13]),
    ],
)
def test_attention_pcp_batch_token_ids(monkeypatch, rank, q_proj_pcp, tokens):
    """Each rank owns whole zigzag chunks after the head-sharded decodes, or
    its contiguous share of the step when the query projection splits it."""
    vllm_config = _pcp_config(monkeypatch, 2, rank, 1, 64)
    step = create_common_attn_metadata(_STEP, 16, torch.device("cpu"))
    batch = build_shardq_split(step, vllm_config, q_proj_pcp)
    assert batch is not None
    assert batch.q_proj_pcp == q_proj_pcp
    assert batch.num_decode_tokens == (0 if q_proj_pcp else 2)
    assert batch.num_tokens_per_rank == [len(tokens)] * 2
    assert batch.local_token_ids.tolist() == tokens
    assert batch.local_token_ids_cpu.tolist() == tokens
    assert sorted(batch.token_ids.tolist()) == list(range(2 * len(tokens)))
    assert batch.decode_prefix == 0


@pytest.mark.parametrize(
    "rank,tokens",
    [
        # Each rank takes half the decodes, then its zigzag chunks of both
        # four-token prefills, shifted past all six decodes.
        (0, [0, 1, 2, 6, 9, 10, 13]),
        (1, [3, 4, 5, 7, 8, 11, 12]),
    ],
)
def test_decode_pcp_extends_a_mixed_step(monkeypatch, rank, tokens):
    """Decode rows join this rank's shard at their batch positions."""
    vllm_config = _pcp_config(monkeypatch, 2, rank, 1, 64, decode_min_tokens=6)
    spec = BatchSpec(seq_lens=[50] * 6 + [108, 20], query_lens=[1] * 6 + [4, 4])
    step = create_common_attn_metadata(spec, 16, torch.device("cpu"))
    batch = build_shardq_split(step, vllm_config, False, True)
    assert batch is not None
    # Decodes are exchanged with the prefill tokens instead of staying
    # head-sharded, so nothing is left in front of the split.
    assert batch.num_decode_tokens == 0
    assert batch.decode_prefix == 6
    assert batch.local_token_ids_cpu.tolist() == tokens
    assert sorted(batch.token_ids.tolist()) == list(range(14))
    # Without the decode threshold the decodes keep the head-sharded layout.
    vllm_config.attention_config.sparse_mla_shard_q_decode_min_tokens = 7
    plain = build_shardq_split(step, vllm_config, False, True)
    assert plain is not None
    assert (plain.num_decode_tokens, plain.decode_prefix) == (6, 0)


@pytest.mark.parametrize("rank,tokens", [(0, [0, 1, 2]), (1, [3, 4, 5])])
def test_decode_pcp_splits_a_pure_decode_step(monkeypatch, rank, tokens):
    """A pure-decode step is dealt out contiguously from persistent buffers."""
    vllm_config = _pcp_config(monkeypatch, 2, rank, 1, 64, decode_min_tokens=6)
    step = _cpu_step([1] * 6)
    batch = build_shardq_split(step, vllm_config, False, True)
    assert batch is not None
    assert not batch.q_proj_pcp
    assert batch.num_decode_tokens == 0
    assert batch.decode_prefix == 6
    assert batch.num_tokens_per_rank == [3, 3]
    assert batch.local_token_ids_cpu.tolist() == tokens
    assert batch.local_token_ids.tolist() == tokens
    assert batch.token_ids.tolist() == list(range(6))
    # FULL CUDA graph replays read the same storage every step.
    again = build_shardq_split(step, vllm_config, False, True)
    assert again is not None
    assert again.token_ids.data_ptr() == batch.token_ids.data_ptr()
    assert again.rank_offsets.data_ptr() == batch.rank_offsets.data_ptr()


@pytest.mark.parametrize("rank", [0, 1])
def test_decode_pcp_pure_decode_covers_only_decodes(monkeypatch, rank):
    """A pure-decode split's local ids are all decodes: no prefill rows follow
    them, so attention gathers them straight from the persistent ids."""
    vllm_config = _pcp_config(monkeypatch, 2, rank, 1, 64, decode_min_tokens=6)
    step = _cpu_step([1] * 6)
    batch = build_shardq_split(step, vllm_config, False, True)
    assert batch is not None
    assert batch.decode_prefix == step.num_actual_tokens
    assert batch.num_decode_tokens == 0
    local = batch.local_token_ids_cpu
    assert np.all(local < batch.decode_prefix)
    assert local.shape[0] == batch.num_tokens_per_rank[rank]
    assert batch.local_token_ids.tolist() == local.tolist()


def test_decode_pcp_skips_small_and_unsupported_steps(monkeypatch):
    """Pure-decode steps split only above the threshold and when enabled."""
    vllm_config = _pcp_config(monkeypatch, 2, 0, 1, 64, decode_min_tokens=6)
    assert build_shardq_split(_cpu_step([1] * 6), vllm_config, False, False) is None
    assert build_shardq_split(_cpu_step([1] * 5), vllm_config, False, True) is None
    # A rank would own no tokens below one token per rank.
    vllm_config.attention_config.sparse_mla_shard_q_decode_min_tokens = 1
    assert build_shardq_split(_cpu_step([1]), vllm_config, False, True) is None


def test_decode_pcp_requires_long_mean_context(monkeypatch):
    """Short decode contexts leave nothing for the split to save: the kernel
    gathers few KV rows either way, so the exchanges would be pure cost."""
    vllm_config = _pcp_config(
        monkeypatch, 2, 0, 1, 64, decode_min_tokens=6, min_avg_context=300
    )
    short = _cpu_step([1] * 6, seq_lens=[300] * 6)
    assert build_shardq_split(short, vllm_config, False, True) is None
    long = _cpu_step([1] * 6, seq_lens=[301] * 6)
    assert build_shardq_split(long, vllm_config, False, True) is not None


@pytest.mark.parametrize("rank,start", [(0, 0), (1, 3)])
def test_decode_pcp_reads_its_rows_as_a_slice(monkeypatch, rank, start):
    """A pure-decode step's rows are contiguous, so attention slices the
    batch's buffers instead of gathering from them every layer."""
    from vllm.model_executor.layers.attention.sparse_mla_attention import (
        SparseMLACommonMetadataBuilder,
    )

    vllm_config = _pcp_config(monkeypatch, 2, rank, 1, 64, decode_min_tokens=6)
    split = build_shardq_split(_cpu_step([1] * 6), vllm_config, False, True)
    assert split is not None
    req_id_per_token = torch.arange(6, dtype=torch.int32)
    narrowed = SparseMLACommonMetadataBuilder._shardq_attn_metadata(
        split, _ShardQStepMetadata(), req_id_per_token
    )
    assert (narrowed.topk_gather, narrowed.token_gather) == (None, None)
    assert narrowed.topk_start == start
    assert narrowed.req_id_per_token.tolist() == [start, start + 1, start + 2]
    # A view of the batch's buffer, which a graph replay rereads in place.
    assert narrowed.req_id_per_token.untyped_storage().data_ptr() == (
        req_id_per_token.untyped_storage().data_ptr()
    )


def test_decode_pcp_default_threshold_leaves_small_steps_head_sharded():
    """The default keeps decode PCP off until a rank holds enough tokens.

    Below roughly 10 tokens per rank the sparse decode kernel gains nothing
    from token-sharding, so the default must not opt a small step in.
    """
    from vllm.config.attention import AttentionConfig

    default = AttentionConfig().sparse_mla_shard_q_decode_min_tokens
    assert default == 80
    for world in (2, 4, 8):
        assert default // world >= 10


@pytest.mark.parametrize(
    "query_lens, decode_min_tokens, decode_sharded, expected_tokens",
    [
        ([1] * 6, 6, True, [0, 1, 2]),
        ([1] * 6 + [4, 4], 6, True, [0, 1, 2, 6, 9, 10, 13]),
        ([1] * 6 + [4, 4], 7, False, [6, 9, 10, 13]),
    ],
    ids=["pure-decode", "mixed-decode-sharded", "mixed-head-sharded-decodes"],
)
def test_attention_reads_the_indexers_topk_rows(
    monkeypatch, query_lens, decode_min_tokens, decode_sharded, expected_tokens
):
    """Attention's top-k gather must read the rows the indexer wrote for the
    same tokens, on rank 0.

    The indexer never shards decodes: its split leaves them in place at their
    batch rows and compacts this rank's prefill rows after them. Attention
    reads the decode rows by id and the prefill rows after the decode prefix.
    """
    from vllm.v1.attention.backends.mla.indexer import upload_shardq_indices
    from vllm.v1.attention.ops.shardq import build_shardq_split

    vllm_config = _pcp_config(
        monkeypatch, 2, 0, 1, 64, decode_min_tokens=decode_min_tokens
    )
    step = _cpu_step(query_lens)
    indexer_split = build_shardq_split(step, vllm_config, False, False)
    rows = (
        upload_shardq_indices(
            indexer_split,
            step.query_start_loc_cpu[: step.num_reqs + 1],
            torch.device("cpu"),
        )[0].tolist()
        if indexer_split is not None
        else list(range(step.num_actual_tokens))
    )
    attn_split = build_shardq_split(step, vllm_config, False, True)
    assert attn_split is not None
    assert (attn_split.decode_prefix > 0) == decode_sharded
    local = attn_split.local_token_ids_cpu
    if decode_sharded:
        decode_ids = local[local < attn_split.decode_prefix]
        n_prefill = local.shape[0] - decode_ids.shape[0]
        gather = np.concatenate(
            (decode_ids, attn_split.decode_prefix + np.arange(n_prefill))
        )
        assert [rows[i] for i in gather] == expected_tokens
    else:
        # Decodes stay head-sharded ahead of the split; attention reads its
        # compact prefill rows as the contiguous range after them, holding
        # this rank's prefill tokens' batch ids.
        start = attn_split.num_decode_tokens
        assert [rows[i] for i in start + np.arange(local.shape[0])] == expected_tokens


def test_get_shardq_settings_needs_every_layer_to_shard_decodes():
    """Only layers whose backend gathers decode top-k rows enable decode PCP."""
    from vllm.v1.attention.ops.shardq import get_shardq_settings

    on = SimpleNamespace(use_shardq=True, use_q_proj_pcp=False, use_decode_pcp=True)
    off = SimpleNamespace(use_shardq=True, use_q_proj_pcp=False, use_decode_pcp=False)
    assert get_shardq_settings([on]) == (True, False, True)
    assert get_shardq_settings([on, off]) == (True, False, False)
    assert get_shardq_settings([SimpleNamespace(use_shardq=True)]) == (
        True,
        False,
        False,
    )


def _round_trip(
    rank, world, rendezvous, model_path, use_sm, q_dtype, num_decode_tokens
):
    torch.accelerator.set_device_index(rank)
    device = torch.device(current_platform.device_type, rank)
    vllm_config = _round_trip_config(model_path, world)
    with set_current_vllm_config(vllm_config):
        init_test_distributed_environment(world, 1, rank, rendezvous, local_rank=rank)
        torch.manual_seed(0)
        lens = [700, 64, 3001]
        heads, dim = 4, 576
        num_tokens = num_decode_tokens + sum(lens)
        vllm_config.scheduler_config.max_num_batched_tokens = num_tokens
        if use_sm:
            allocate_shardq_buffers(
                vllm_config, heads, dim, 512, q_dtype, torch.bfloat16
            )
        all_heads = world * heads
        full = torch.randn(num_tokens, all_heads, dim, device=device).to(q_dtype)
        # Single-token decodes, then prefills past the top-k.
        step = create_common_attn_metadata(
            BatchSpec(
                seq_lens=[10] * num_decode_tokens + [n + 200 for n in lens],
                query_lens=[1] * num_decode_tokens + lens,
            ),
            64,
            device,
        )
        batch = build_shardq_split(step, vllm_config)
        assert batch is not None
        assert batch.num_decode_tokens == num_decode_tokens
        local_heads = full[:, rank * heads : (rank + 1) * heads].contiguous()
        for _ in range(2):  # The second pass reuses the symmetric buffers.
            decode_q, sharded = shard_q(local_heads, batch)
            # Bitwise, as the exchanges only move bytes (and fp8 lacks
            # torch.equal).
            assert torch.equal(
                decode_q.view(torch.uint8),
                local_heads[:num_decode_tokens].view(torch.uint8),
            )
            expected = full[batch.local_token_ids + num_decode_tokens]
            assert torch.equal(sharded.view(torch.uint8), expected.view(torch.uint8))
            # Attention outputs are a head-padded slice; unshard reads its
            # strides.
            num_heads = sharded.shape[1]
            padded = torch.zeros(sharded.shape[0], num_heads + 8, 512, device=device)
            padded[:, :num_heads] = sharded[..., :512].float()
            out = padded.bfloat16()[:, :num_heads]
            restored = unshard_out(out, batch, decode_q[..., :512].bfloat16())
            assert torch.equal(restored, local_heads[..., :512].bfloat16())
        destroy_model_parallel()
        destroy_distributed_environment()


@pytest.mark.parametrize("q_dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize("use_sm", [False, True])
@pytest.mark.parametrize("num_decode_tokens", [0, 33])
def test_shard_q_round_trip(tmp_path, use_sm, q_dtype, num_decode_tokens):
    """The exchanges move each rank's tokens to it with all heads and back,
    through symmetric memory or NCCL, after the decode tokens."""
    _run_round_trip(tmp_path, _round_trip, use_sm, q_dtype, num_decode_tokens)


def _indexer_builder(monkeypatch, q_proj_pcp=False, rank=0, decode_pcp=False):
    from vllm.v1.attention.backends.mla.indexer import (
        DeepseekV32IndexerMetadataBuilder,
    )
    from vllm.v1.kv_cache_interface import MLAAttentionSpec

    config = create_vllm_config(max_model_len=8192)
    config.model_config.hf_text_config.index_topk = 2048
    config.attention_config.sparse_mla_shard_q_min_tokens = 1024
    config.attention_config.sparse_mla_shard_q_min_avg_context = None
    config.attention_config.sparse_mla_shard_q_decode_min_tokens = 16
    # Captured prefills keep the TP layout, up to a limit that varies by GPU.
    config.compilation_config.cudagraph_mode = CUDAGraphMode.NONE
    config.compilation_config.static_forward_context = {
        "indexer": SimpleNamespace(
            use_shardq=True,
            use_q_proj_pcp=q_proj_pcp,
            use_decode_pcp=decode_pcp,
        ),
    }
    config.parallel_config.prefill_context_parallel_group_sizes = {
        ParallelGroup.ATTENTION: 2
    }
    monkeypatch.setattr(
        shardq,
        "get_pcp_group",
        lambda _: SimpleNamespace(world_size=2, rank_in_group=rank),
    )
    return DeepseekV32IndexerMetadataBuilder(
        kv_cache_spec=MLAAttentionSpec(
            block_size=64, num_kv_heads=1, head_size=128, dtype=torch.bfloat16
        ),
        layer_names=["indexer"],
        vllm_config=config,
        device=torch.device("cuda"),
        block_table_width=128,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("q_proj_pcp", [False, True])
def test_indexer_scores_rank_tokens_over_their_contexts(monkeypatch, rank, q_proj_pcp):
    """A rank's compact rows see the same keys as their tokens do unsplit."""
    step = create_common_attn_metadata(
        BatchSpec(seq_lens=[50, 8192, 4096], query_lens=[1, 3000, 1201]),
        64,
        torch.device("cuda"),
    )
    lens = step.seq_lens.repeat_interleave(torch.tensor([1, 3000, 1201]).cuda())
    ends = step.query_start_loc[1:].repeat_interleave(
        torch.tensor([1, 3000, 1201]).cuda()
    )
    context = lens - ends + torch.arange(4202, device="cuda") + 1
    metadata = _indexer_builder(monkeypatch, q_proj_pcp, rank).build(0, step)
    assert metadata.prefill is not None
    batch = metadata.prefill.shardq_split
    assert batch is not None and batch.q_proj_pcp == q_proj_pcp
    start = batch.num_decode_tokens
    rows = torch.cat((torch.arange(start).cuda(), batch.local_token_ids + start))
    covered = metadata.num_decode_tokens
    for chunk in metadata.prefill.chunks:
        assert chunk.token_start == covered
        covered = chunk.token_end
        torch.testing.assert_close(
            chunk.cu_seqlen_ke - chunk.cu_seqlen_ks,
            context[rows[chunk.token_start : chunk.token_end]].int(),
            rtol=0,
            atol=0,
        )
    assert covered == len(rows)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("prefill_lens", [[], [3000, 1201]], ids=["pure", "mixed"])
def test_indexer_keeps_decodes_in_place(monkeypatch, rank, prefill_lens):
    """The indexer never shards decodes: they stay at their batch rows and
    only the prefill tokens are scored compactly for this rank.

    `decode_pcp=True` reaches the attention builder, never this one, so the
    split it builds must keep `decode_prefix` at 0 either way.
    """
    num_decodes = 6
    query_lens = [1] * num_decodes + prefill_lens
    seq_lens = [50] * num_decodes + [8192, 4096][: len(prefill_lens)]
    step = create_common_attn_metadata(
        BatchSpec(seq_lens=seq_lens, query_lens=query_lens),
        64,
        torch.device("cuda"),
    )
    metadata = _indexer_builder(monkeypatch, rank=rank, decode_pcp=True).build(0, step)
    assert metadata.num_decodes == num_decodes
    assert metadata.num_decode_tokens == num_decodes
    assert metadata.decode is not None
    if not prefill_lens:
        # Pure decode: no split, every decode token scores in place.
        assert metadata.prefill is None
        return
    prefill = metadata.prefill
    assert prefill is not None
    split = prefill.shardq_split
    assert split is not None
    assert split.decode_prefix == 0
    assert split.num_decode_tokens == num_decodes
    rows = prefill.shardq_gather_indices
    assert rows is not None
    expected = list(range(num_decodes)) + [
        num_decodes + int(i) for i in split.local_token_ids_cpu
    ]
    assert rows.cpu().tolist() == expected
    # Chunks cover the gathered rows after the in-place decodes.
    covered = metadata.num_decode_tokens
    for chunk in prefill.chunks:
        assert chunk.token_start == covered
        covered = chunk.token_end
    assert covered == len(expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_indexer_build_survives_next_build(monkeypatch):
    """Building the next step must not change a step's still-queued uploads."""
    device = torch.device("cuda")
    builder = _indexer_builder(monkeypatch)
    # On the device up front: a blocking copy would drain the queue below.
    steps = [
        create_common_attn_metadata(
            BatchSpec(seq_lens=[8192, 4096], query_lens=query_lens), 64, device
        )
        for query_lens in ([3000, 1200], [700, 900])
    ]

    def build_and_read(step):
        """What the step's forward reads, queued right behind its build."""
        metadata = builder.build(0, step)
        assert metadata.prefill is not None
        rows = metadata.prefill.shardq_gather_indices
        assert rows is not None
        chunk = metadata.prefill.chunks[0]
        return [t.clone() for t in (rows, chunk.cu_seqlen_ks, chunk.cu_seqlen_ke)]

    expected = [t.cpu() for t in build_and_read(steps[0])]
    torch.cuda._sleep(1 << 30)  # keep the uploads queued
    queued = build_and_read(steps[0])
    builder.build(0, steps[1])
    torch.accelerator.synchronize()
    for got, want in zip(queued, expected):
        torch.testing.assert_close(got.cpu(), want)


def _check_builder_shardq_route(rank, world, rendezvous, hisparse=False):
    from vllm.model_executor.layers.attention.mla_attention import MLAAttention
    from vllm.model_executor.layers.linear import ColumnParallelLinear
    from vllm.v1.attention.backends.mla.sparse_utils import SparseMLAPrefillRoute
    from vllm.v1.worker.workspace import init_workspace_manager, reset_workspace_manager

    rocm = current_platform.is_rocm()
    if rocm:
        from vllm.v1.attention.backends.mla.rocm_aiter_mla_sparse import (
            ROCMAiterMLASparseBackend as backend,
        )
        from vllm.v1.attention.backends.mla.rocm_aiter_mla_sparse import (
            ROCMAiterMLASparseMetadata,
        )

        # ROCm turns ShardQ off from AITER's 16-head tile up.
        num_heads = 8 * world
    else:
        from vllm.v1.attention.backends.mla.flashmla_sparse import (
            FlashMLASparseBackend as backend,
        )
        from vllm.v1.attention.backends.mla.flashmla_sparse import (
            FlashMLASparseMetadata,
        )

        num_heads = 32

    torch.accelerator.set_device_index(rank)
    device = torch.device("cuda", rank)
    config = create_vllm_config(
        model_name="deepseek-ai/DeepSeek-V3.2",
        tensor_parallel_size=world,
        max_model_len=4096,
        max_num_batched_tokens=2112,
        max_num_seqs=2,
        num_gpu_blocks=128,
        block_size=64,
        dtype="bfloat16",
    )
    # ROCm HiSparse rejects fp8_ds_mla, so its ShardQ runs AITER's Triton
    # sparse MLA on a bfloat16 cache.
    config.cache_config.cache_dtype = "auto" if rocm and hisparse else "fp8_ds_mla"
    config.parallel_config.prefill_context_parallel_group_sizes[
        ParallelGroup.ATTENTION
    ] = world
    if hisparse:
        config.attention_config.hisparse_config = HiSparseConfig(
            device_buffer_size=4096,
        )
    config.model_config = ModelConfig(
        model="deepseek-ai/DeepSeek-V3.2",
        hf_overrides={"num_attention_heads": num_heads},
        dtype="bfloat16",
        max_model_len=4096,
    )
    # ROCm's default 4096 mean-context floor declines this short batch.
    config.attention_config.sparse_mla_shard_q_min_avg_context = None
    config.compilation_config.cudagraph_mode = CUDAGraphMode.NONE
    with set_current_vllm_config(config):
        init_test_distributed_environment(world, 1, rank, rendezvous, local_rank=rank)
        init_workspace_manager(device)
        try:
            # The indexer shards the long 64-query request, while MLA classifies
            # it as decode. MLA's remaining prefill fits within the top-k.
            common = create_common_attn_metadata(
                BatchSpec(seq_lens=[4096, 2048], query_lens=[64, 2048]),
                64,
                device,
                arange_block_indices=True,
            )
            layer_names = []
            for enabled in (False, True):
                prefix = f"layer_{enabled}"
                with torch.device(device):
                    layer = MLAAttention(
                        num_heads=num_heads // world,
                        scale=192**-0.5,
                        qk_nope_head_dim=128,
                        qk_rope_head_dim=64,
                        v_head_dim=128,
                        q_lora_rank=1536,
                        kv_lora_rank=512,
                        kv_b_proj=ColumnParallelLinear(
                            512, num_heads * 256, bias=False
                        ),
                        cache_config=config.cache_config,
                        prefix=prefix,
                        attn_backend=backend,
                        use_sparse=True,
                        topk_indices_buffer=torch.empty(
                            (2112, 2048), dtype=torch.int32
                        ),
                        shardq_eligible=enabled,
                    )
                # The second layer enables ShardQ for both.
                layer_names.append(prefix)
                builder = backend.get_builder_cls()(
                    layer.get_kv_cache_config(config).spec,
                    layer_names,
                    config,
                    device,
                )
                assert layer.use_shardq == enabled
                assert getattr(layer.impl, "use_shardq", None) == enabled
                if rocm:
                    assert layer.impl.use_hisparse == hisparse
                metadata = builder.build(0, common)
                assert (metadata.shardq is not None) == enabled
                assert metadata.prefill is not None
                # ROCm decodes only single-token queries, so the 64-query
                # request stays a prefill longer than the top-k.
                expected = (
                    SparseMLAPrefillRoute.SPARSE_MQA
                    if enabled or hisparse or rocm
                    else SparseMLAPrefillRoute.DENSE_MHA
                )
                assert metadata.prefill.route is expected, metadata.prefill.route
                if rocm and enabled:
                    # The ROCm builder narrows the paged KV fields to this
                    # rank's ShardQ tokens.
                    assert isinstance(metadata, ROCMAiterMLASparseMetadata)
                    split = metadata.shardq
                    rows = split.local_token_ids + split.num_decode_tokens
                    local = split.attn_metadata
                    assert isinstance(local, ROCMAiterMLASparseMetadata)
                    assert 0 < local.num_actual_tokens == rows.numel()
                    local_indptr = local.paged_kv_indptr
                    full_indptr = metadata.paged_kv_indptr
                    assert local_indptr is not None and full_indptr is not None
                    assert int(local_indptr[0]) == 0
                    torch.testing.assert_close(
                        local_indptr.diff(), full_indptr.diff()[rows], atol=0, rtol=0
                    )

            if hisparse:
                mixed = create_common_attn_metadata(
                    BatchSpec(
                        seq_lens=[301, 364, 2347],
                        query_lens=[1, 64, 2047],
                    ),
                    64,
                    device,
                    arange_block_indices=True,
                )
                mixed_metadata = builder.build(0, mixed)
                assert mixed_metadata.num_decodes == 1
                assert mixed_metadata.num_decode_tokens == 1
                assert mixed_metadata.shardq is not None
                assert mixed_metadata.shardq.num_decode_tokens == 1
                local = mixed_metadata.shardq.attn_metadata
                assert local.num_decodes == 0
                assert local.num_decode_tokens == 0
                assert local.prefill is not None
                assert local.prefill.host_staging_plan is not None
                assert local.prefill.host_staging_plan.first_request == 1

                ids = mixed_metadata.shardq.local_token_ids
                expected_ids = mixed_metadata.req_id_per_token[
                    ids + mixed_metadata.num_decode_tokens
                ]
                torch.testing.assert_close(
                    local.req_id_per_token,
                    expected_ids,
                    atol=0,
                    rtol=0,
                )

            if hisparse and not rocm:
                assert isinstance(mixed_metadata, FlashMLASparseMetadata)
                fp8_metadata = mixed_metadata.fp8_extra_metadata
                assert isinstance(
                    fp8_metadata,
                    FlashMLASparseMetadata.FP8SeparatePrefillDecode,
                )
                assert fp8_metadata.is_shardq_local is False

                assert isinstance(local, FlashMLASparseMetadata)
                local_fp8 = local.fp8_extra_metadata
                assert isinstance(
                    local_fp8,
                    FlashMLASparseMetadata.FP8SeparatePrefillDecode,
                )
                assert local_fp8.is_shardq_local is True
                assert local_fp8.prefill is not None
                torch.testing.assert_close(
                    local_fp8.prefill.request_ids,
                    local.req_id_per_token - mixed_metadata.num_decodes,
                    atol=0,
                    rtol=0,
                )

                assert fp8_metadata.prefill is not None
                full_chunks = fp8_metadata.prefill.chunks
                full_by_start = {chunk.req_start_idx: chunk for chunk in full_chunks}
                covered = 0
                for chunk in local_fp8.prefill.chunks:
                    start, stop = chunk.tokens_slice.start, chunk.tokens_slice.stop
                    assert 0 <= start < stop <= local_fp8.num_prefill_tokens
                    covered += stop - start
                    full_chunk = full_by_start[chunk.req_start_idx]
                    torch.testing.assert_close(
                        chunk.block_table, full_chunk.block_table
                    )
                    torch.testing.assert_close(
                        chunk.workspace_starts, full_chunk.workspace_starts
                    )
                    assert chunk.chunk_tot_seqlen == full_chunk.chunk_tot_seqlen
                assert covered == local_fp8.num_prefill_tokens
        finally:
            reset_workspace_manager()
            destroy_model_parallel()
            destroy_distributed_environment()


@pytest.mark.parametrize("hisparse", [False, True])
def test_builder_selects_mqa_after_shardq_split(monkeypatch, hisparse):
    """The real builder must select the route after computing the ShardQ split,
    with and without HiSparse."""
    world = 2
    if torch.accelerator.device_count() < world:
        pytest.skip("requires two GPUs")
    if current_platform.is_rocm():
        from vllm.platforms.rocm import get_cdna_version

        if hisparse:
            if get_cdna_version() != 4:
                pytest.skip("ROCm HiSparse requires gfx950")
            monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1")
            monkeypatch.setenv("VLLM_ROCM_USE_AITER_TRITON_SPARSE_MLA", "1")
        elif get_cdna_version() not in (3, 4):
            pytest.skip("fp8_ds_mla sparse MLA requires gfx942 or gfx950")
    elif current_platform.is_cuda():
        from vllm.v1.attention.ops import flashmla

        supported, reason = flashmla.is_flashmla_sparse_supported()
        if not supported:
            pytest.skip(reason)
    else:
        pytest.skip("requires FlashMLA or ROCM_AITER_MLA_SPARSE")
    mp.spawn(
        _check_builder_shardq_route,
        args=(world, uuid4().hex, hisparse),
        nprocs=world,
    )
