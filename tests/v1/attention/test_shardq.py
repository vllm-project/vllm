# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ShardQ token split and exchanges (vllm/v1/attention/ops/shardq.py)."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.multiprocessing as mp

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
    VllmConfig,
    set_current_vllm_config,
)
from vllm.distributed.parallel_state import (
    destroy_distributed_environment,
    destroy_model_parallel,
    ensure_model_parallel_initialized,
    init_distributed_environment,
)
from vllm.platforms import current_platform
from vllm.utils.network_utils import get_open_port
from vllm.v1.attention.ops import shardq
from vllm.v1.attention.ops.shardq import (
    ShardQMetadata,
    ShardQSplit,
    allocate_shardq_buffers,
    build_combined_shardq_split,
    build_decode_shardq_split,
    build_shardq_split,
    can_use_sequence_parallel_shardq,
    decode_rank_offsets,
    decode_token_ids,
    sequence_parallel_split,
    shard_q,
    unshard_out,
    zigzag_split,
)


@pytest.mark.parametrize("num_tokens", [1, 7, 8, 9, 1025, 8192])
@pytest.mark.parametrize("world", [2, 4, 8])
def test_sp_split_matches_padded_contiguous_input(num_tokens, world):
    """No query may change owners between the SP projection and attention."""
    split = sequence_parallel_split(num_tokens, world)
    chunk = -(-num_tokens // world)
    assert split.num_decode_tokens == 0
    assert split.sequence_parallel
    shards = np.split(split.token_ids, np.cumsum(split.num_tokens_per_rank)[:-1])
    for rank, ids in enumerate(shards):
        np.testing.assert_array_equal(
            ids, np.arange(num_tokens)[rank * chunk : (rank + 1) * chunk]
        )


@pytest.mark.parametrize("sequence_parallel", [False, True])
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
def test_sp_shardq_requires_matching_projection_layout(
    sequence_parallel,
    num_tokens,
    input_tokens,
    mode,
    prefill_limit,
    capture_limit,
    expected,
):
    """Graph capture and DP padding must preserve the local query layout."""
    metadata = create_common_attn_metadata(
        BatchSpec(seq_lens=[num_tokens], query_lens=[num_tokens]),
        block_size=16,
        device=torch.device("cpu"),
    )
    metadata.slot_mapping = torch.nn.functional.pad(
        metadata.slot_mapping, (0, input_tokens - num_tokens), value=-1
    )
    compilation = CompilationConfig(
        cudagraph_mode=mode,
        max_prefill_cudagraph_capture_tokens=prefill_limit,
        max_cudagraph_capture_size=capture_limit,
    )
    assert can_use_sequence_parallel_shardq(
        sequence_parallel, metadata, compilation, 2
    ) == (sequence_parallel and expected)


def _sp_projection_round_trip(rank, world, port, model_path):
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.linear import ColumnParallelLinear
    from vllm.models.common.ops.sequence_parallel import sp_all_gather, sp_shard

    torch.accelerator.set_device_index(rank)
    config = VllmConfig(model_config=ModelConfig(model=model_path))
    config.attention_config.sparse_mla_shard_q_min_tokens = 1
    with set_current_vllm_config(config):
        init_distributed_environment(
            world_size=world,
            rank=rank,
            local_rank=rank,
            distributed_init_method=f"tcp://127.0.0.1:{port}",
        )
        ensure_model_parallel_initialized(world, 1)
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
                split = sequence_parallel_split(tokens, world)
                metadata = ShardQMetadata(
                    num_decode_tokens=0,
                    num_tokens_per_rank=split.num_tokens_per_rank.tolist(),
                    token_ids=torch.from_numpy(split.token_ids).cuda(),
                    rank_offsets=torch.from_numpy(
                        np.r_[0, np.cumsum(split.num_tokens_per_rank)]
                    ).cuda(),
                    sequence_parallel=True,
                )
                local_q = full_proj(local)[0].view(-1, 8, 4)
                local_q = local_q[: split.num_tokens_per_rank[rank]]
                restored = unshard_out(local_q, metadata, None)
                expected = head_proj(hidden)[0].view(tokens, 8 // world, 4)
                torch.testing.assert_close(restored, expected, rtol=0, atol=0)

                # Cache writes consume all rows on every rank, including the
                # uneven last shard. Keep packed slice strides and nontrivial
                # slots to catch accidental local-only writes or row swaps.
                cache_inputs = torch.arange(tokens * 704, device="cuda")
                cache_inputs = (
                    cache_inputs.reshape(tokens, 704).remainder(127).bfloat16() / 128
                )
                gathered = sp_all_gather(sp_shard(cache_inputs))[:tokens]
                slots = torch.arange(tokens, device="cuda", dtype=torch.int64).flip(0)
                blocks = -(-tokens // 64)
                scale = torch.ones(1, device="cuda", dtype=torch.float32)
                for dtype, width in (("auto", 576), ("fp8_ds_mla", 656)):
                    storage_dtype = torch.bfloat16 if dtype == "auto" else torch.uint8
                    actual_cache = torch.zeros(
                        blocks, 64, width, device="cuda", dtype=storage_dtype
                    )
                    expected_cache = torch.zeros_like(actual_cache)
                    for inputs, cache in (
                        (gathered, actual_cache),
                        (cache_inputs, expected_cache),
                    ):
                        ops.concat_and_cache_mla(
                            inputs[:, :512],
                            inputs[:, 512:576],
                            cache,
                            slots,
                            dtype,
                            scale,
                        )
                    torch.testing.assert_close(
                        actual_cache, expected_cache, rtol=0, atol=0
                    )
                actual_index_cache = torch.zeros(
                    blocks, 64, 132, device="cuda", dtype=torch.uint8
                )
                expected_index_cache = torch.zeros_like(actual_index_cache)
                for inputs, cache in (
                    (gathered, actual_index_cache),
                    (cache_inputs, expected_index_cache),
                ):
                    ops.indexer_k_quant_and_cache(
                        inputs[:, 576:].contiguous(), cache, slots, 128, "ue8m0"
                    )
                torch.testing.assert_close(
                    actual_index_cache, expected_index_cache, rtol=0, atol=0
                )

            # DP ranks with 5000/6000 tokens split into 3000-row microbatches.
            # The last microbatch has 2000/3000 real tokens, respectively.
            # Also retain SP when extra padding leaves TP boundaries unchanged.
            for tokens, padded_tokens in ((2000, 3000), (3000, 3000), (2001, 2002)):
                common = create_common_attn_metadata(
                    BatchSpec(seq_lens=[tokens + 128], query_lens=[tokens]),
                    block_size=16,
                    device=torch.device("cpu"),
                )
                common.slot_mapping = torch.nn.functional.pad(
                    common.slot_mapping, (0, padded_tokens - tokens), value=-1
                )
                split = build_shardq_split(common, config, sequence_parallel=True)
                assert split is not None
                metadata = ShardQMetadata(
                    num_decode_tokens=split.num_decode_tokens,
                    num_tokens_per_rank=split.num_tokens_per_rank.tolist(),
                    token_ids=torch.from_numpy(split.token_ids).cuda(),
                    rank_offsets=torch.from_numpy(
                        np.r_[0, np.cumsum(split.num_tokens_per_rank)]
                    ).cuda(),
                    sequence_parallel=split.sequence_parallel,
                )
                # Unique, exactly representable rows expose lost or mislabeled Q.
                hidden = torch.arange(padded_tokens, device="cuda").float()
                hidden[tokens:] = -1
                hidden = hidden[:, None].expand(-1, 8).contiguous()
                local = sp_shard(hidden)
                if split.sequence_parallel:
                    q = full_proj(local)[0].view(-1, 8, 4)
                    q = q[: split.num_tokens_per_rank[rank]]
                else:
                    gathered = sp_all_gather(local)[:tokens]
                    q = head_proj(gathered)[0].view(tokens, 8 // world, 4)
                    _, q = shard_q(q, metadata)
                restored = unshard_out(q, metadata, None)
                expected = full_proj(hidden[:tokens])[0].view(tokens, 8, 4)
                torch.testing.assert_close(
                    q, expected[metadata.local_token_ids], rtol=0, atol=0
                )
                torch.testing.assert_close(
                    restored,
                    head_proj(hidden[:tokens])[0].view(tokens, 8 // world, 4),
                    rtol=0,
                    atol=0,
                )
                assert split.sequence_parallel == (tokens != 2000)
        finally:
            destroy_model_parallel()
            destroy_distributed_environment()


def test_sp_replicated_query_projection_returns_original_head_shards(tmp_path):
    """Restore Q head shards through SP and the DP-padding fallback."""
    if not current_platform.is_cuda() or torch.accelerator.device_count() < 2:
        pytest.skip("requires two CUDA GPUs")
    from transformers import DeepseekV2Config

    DeepseekV2Config(
        architectures=["DeepseekV2ForCausalLM"], index_topk=128
    ).save_pretrained(tmp_path)
    mp.spawn(
        _sp_projection_round_trip, args=(2, get_open_port(), str(tmp_path)), nprocs=2
    )


@pytest.mark.parametrize("world", [2, 4, 8])
@pytest.mark.parametrize("lens", [[4096], [65, 300, 7000], [1000, 64, 64, 129]])
def test_zigzag_split_partitions_tokens(world, lens):
    qsl = np.r_[0, np.cumsum(lens)]
    token_ids, num_tokens_per_rank = zigzag_split(np.array(lens), world)
    per_rank = np.split(token_ids, np.cumsum(num_tokens_per_rank)[:-1])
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


@pytest.mark.parametrize("num_spec", [0, 2])
def test_build_shardq_split_after_indexer_decodes(monkeypatch, num_spec):
    """The MLA and indexer builders derive the same split from the batch:
    requests the builder classifies as decodes stay head-sharded, and the
    tokens after them are split once they reach
    sparse_mla_shard_q_min_tokens and a request is longer than the top-k."""
    monkeypatch.setattr(
        shardq, "get_tp_group", lambda: SimpleNamespace(world_size=4, rank_in_group=1)
    )
    query_lens = [1 + num_spec] * 3 + [100, 5000, 4000]
    metadata = create_common_attn_metadata(
        BatchSpec(seq_lens=[q + 300 for q in query_lens], query_lens=query_lens),
        block_size=16,
        device=torch.device("cpu"),
    )
    attention_config = SimpleNamespace(
        sparse_mla_shard_q_min_tokens=9100,
        sparse_mla_shard_q_min_avg_context=None,
        hisparse_config=None,
    )
    hf_config = SimpleNamespace(index_topk=5299)
    vllm_config = SimpleNamespace(
        compilation_config=CompilationConfig(),
        speculative_config=(
            SimpleNamespace(
                num_speculative_tokens=num_spec,
                max_num_new_slots_for_drafting=0,
            )
            if num_spec
            else None
        ),
        attention_config=attention_config,
        model_config=SimpleNamespace(hf_text_config=hf_config),
    )
    split = build_shardq_split(metadata, vllm_config)
    assert split is not None
    assert split.num_decode_tokens == 3 * (1 + num_spec)
    assert split.num_tokens_per_rank.sum() == 9100
    hf_config.index_topk = 5300
    assert build_shardq_split(metadata, vllm_config) is None
    hf_config.index_topk = 5299
    attention_config.sparse_mla_shard_q_min_tokens = 9101
    assert build_shardq_split(metadata, vllm_config) is None
    # Five tokens split into eight chunks, three of them empty, leaving rank 2
    # without tokens.
    attention_config.sparse_mla_shard_q_min_tokens = 1
    short = create_common_attn_metadata(
        BatchSpec(seq_lens=[5300], query_lens=[5]),
        block_size=16,
        device=torch.device("cpu"),
    )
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
    """Steps of short prefills skip ShardQ even above the token minimum: the
    query-weighted mean sequence length must exceed
    sparse_mla_shard_q_min_avg_context, which counts a short chunk deep into a
    long prompt by its full context."""
    monkeypatch.setattr(
        shardq, "get_tp_group", lambda: SimpleNamespace(world_size=4, rank_in_group=0)
    )
    metadata = create_common_attn_metadata(
        BatchSpec(seq_lens=seq_lens, query_lens=query_lens),
        block_size=16,
        device=torch.device("cpu"),
    )
    vllm_config = SimpleNamespace(
        compilation_config=CompilationConfig(),
        speculative_config=None,
        attention_config=SimpleNamespace(
            sparse_mla_shard_q_min_tokens=1,
            sparse_mla_shard_q_min_avg_context=4096,
            hisparse_config=None,
        ),
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(index_topk=2048)),
    )
    assert (build_shardq_split(metadata, vllm_config) is not None) == expected


@pytest.mark.parametrize(
    "query_lens, num_decode_tokens",
    [([4, 2, 4096], None), ([4, 4, 4096], 8), ([1, 1, 4096], 2)],
)
def test_build_shardq_split_uses_hisparse_builder_boundary(
    monkeypatch, query_lens, num_decode_tokens
):
    """Under HiSparse the builder classifies decodes with max_decode_query_len
    and requires uniform decode lengths. Uniform decodes share the boundary
    in both derivations; [4, 2, long] diverges and must skip ShardQ."""
    monkeypatch.setattr(
        shardq, "get_tp_group", lambda: SimpleNamespace(world_size=4, rank_in_group=1)
    )
    vllm_config = SimpleNamespace(
        compilation_config=CompilationConfig(),
        speculative_config=SimpleNamespace(
            num_speculative_tokens=3,
            max_num_new_slots_for_drafting=0,
        ),
        attention_config=SimpleNamespace(
            hisparse_config=object(),
            sparse_mla_shard_q_min_tokens=1024,
            sparse_mla_shard_q_min_avg_context=None,
        ),
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(index_topk=2048)),
    )
    metadata = create_common_attn_metadata(
        BatchSpec(seq_lens=[q + 300 for q in query_lens], query_lens=query_lens),
        block_size=16,
        device=torch.device("cpu"),
    )
    split = build_shardq_split(metadata, vllm_config)
    if num_decode_tokens is None:
        assert split is None
    else:
        assert split is not None
        assert split.num_decode_tokens == num_decode_tokens
        assert split.num_tokens_per_rank.sum() == 4096


def test_build_shardq_split_uses_drafting_extra_slots(monkeypatch):
    """max_decode_query_len includes drafter-added query slots, so a 5-token
    request is still a decode when the drafter has one extra slot."""
    monkeypatch.setattr(
        shardq, "get_tp_group", lambda: SimpleNamespace(world_size=4, rank_in_group=1)
    )
    vllm_config = SimpleNamespace(
        compilation_config=CompilationConfig(),
        speculative_config=SimpleNamespace(
            num_speculative_tokens=3,
            max_num_new_slots_for_drafting=1,
        ),
        attention_config=SimpleNamespace(
            hisparse_config=None,
            sparse_mla_shard_q_min_tokens=1024,
            sparse_mla_shard_q_min_avg_context=None,
        ),
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(index_topk=2048)),
    )
    metadata = create_common_attn_metadata(
        BatchSpec(
            seq_lens=[305, 305, 4396],
            query_lens=[5, 5, 4096],
        ),
        block_size=16,
        device=torch.device("cpu"),
    )
    split = build_shardq_split(metadata, vllm_config)
    assert split is not None
    assert split.num_decode_tokens == 10


def _decode_config(decode_min_tokens=16, min_tokens=1, index_topk=2048):
    return SimpleNamespace(
        compilation_config=CompilationConfig(),
        speculative_config=SimpleNamespace(
            num_speculative_tokens=3,
            max_num_new_slots_for_drafting=0,
        ),
        attention_config=SimpleNamespace(
            hisparse_config=None,
            sparse_mla_shard_q_min_tokens=min_tokens,
            sparse_mla_shard_q_min_avg_context=None,
            sparse_mla_shard_q_decode_min_tokens=decode_min_tokens,
        ),
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(index_topk=index_topk)
        ),
    )


@pytest.mark.parametrize("world", [2, 4, 8])
def test_build_decode_shardq_split_contiguous_chunks(monkeypatch, world):
    """Pure-decode steps shard every token contiguously across ranks."""
    monkeypatch.setattr(
        shardq,
        "get_tp_group",
        lambda: SimpleNamespace(world_size=world, rank_in_group=1),
    )
    query_lens = [4] * 11
    num_tokens = sum(query_lens)
    metadata = create_common_attn_metadata(
        BatchSpec(seq_lens=[q + 100 for q in query_lens], query_lens=query_lens),
        block_size=16,
        device=torch.device("cpu"),
    )
    split = build_decode_shardq_split(
        metadata, _decode_config(decode_min_tokens=num_tokens)
    )
    assert split is not None
    assert split.decode_only
    assert not split.sequence_parallel
    assert split.num_decode_tokens == 0
    assert split.decode_prefix == 0
    np.testing.assert_array_equal(split.token_ids, np.arange(num_tokens))
    bounds = np.arange(world + 1) * num_tokens // world
    np.testing.assert_array_equal(split.num_tokens_per_rank, np.diff(bounds))
    for rank in range(world):
        start = int(split.num_tokens_per_rank[:rank].sum())
        local = split.token_ids[start : start + split.num_tokens_per_rank[rank]]
        np.testing.assert_array_equal(
            local, np.arange(bounds[rank], bounds[rank + 1])
        )


def test_build_decode_shardq_split_rejects_ineligible_steps(monkeypatch):
    """Mixed, too-small, or too-few-token steps keep the head-sharded decode."""
    monkeypatch.setattr(
        shardq, "get_tp_group", lambda: SimpleNamespace(world_size=8, rank_in_group=0)
    )
    small = create_common_attn_metadata(
        BatchSpec(seq_lens=[104] * 4, query_lens=[4] * 4),
        block_size=16,
        device=torch.device("cpu"),
    )
    assert (
        build_decode_shardq_split(small, _decode_config(decode_min_tokens=17)) is None
    )
    few = create_common_attn_metadata(
        BatchSpec(seq_lens=[104], query_lens=[4]),
        block_size=16,
        device=torch.device("cpu"),
    )
    assert build_decode_shardq_split(few, _decode_config(decode_min_tokens=1)) is None
    mixed = create_common_attn_metadata(
        BatchSpec(seq_lens=[104, 104, 4096], query_lens=[4, 4, 3000]),
        block_size=16,
        device=torch.device("cpu"),
    )
    assert build_decode_shardq_split(mixed, _decode_config(decode_min_tokens=1)) is None


def test_build_combined_shardq_split_extends_prefill_split(monkeypatch):
    """A mixed step shards its decode prefix contiguously while prefill tokens
    keep the prefill split's zigzag ownership (shifted past the decodes)."""
    monkeypatch.setattr(
        shardq, "get_tp_group", lambda: SimpleNamespace(world_size=4, rank_in_group=0)
    )
    cat = create_common_attn_metadata(
        BatchSpec(
            seq_lens=[304, 304, 6000, 14000],
            query_lens=[4, 4, 3000, 7000],
        ),
        block_size=16,
        device=torch.device("cpu"),
    )
    config = _decode_config(decode_min_tokens=1, min_tokens=1)
    prefill_split = build_shardq_split(cat, config)
    assert prefill_split is not None
    assert prefill_split.num_decode_tokens == 8
    combined = build_combined_shardq_split(cat, config, prefill_split)
    assert combined.num_decode_tokens == 0
    assert combined.decode_prefix == 8
    assert not combined.decode_only
    assert not combined.sequence_parallel
    assert combined.num_tokens_per_rank.sum() == 10008
    bounds = np.arange(5) * 8 // 4
    off = 0
    for rank in range(4):
        n = int(prefill_split.num_tokens_per_rank[rank])
        pre = prefill_split.token_ids[off : off + n] + 8
        off += n
        dec = np.arange(bounds[rank], bounds[rank + 1])
        start = int(combined.num_tokens_per_rank[:rank].sum())
        local = combined.token_ids[
            start : start + combined.num_tokens_per_rank[rank]
        ]
        np.testing.assert_array_equal(local, np.concatenate((dec, pre)))
        assert np.all(np.diff(local) > 0)
    # A step without decode tokens keeps the prefill split as is.
    prefill_only = create_common_attn_metadata(
        BatchSpec(seq_lens=[6000, 14000], query_lens=[3000, 7000]),
        block_size=16,
        device=torch.device("cpu"),
    )
    split = build_shardq_split(prefill_only, config)
    assert split is not None
    assert build_combined_shardq_split(prefill_only, config, split) == split
    # The sequence-parallel split already covers every token.
    sp = sequence_parallel_split(100, 4)
    assert build_combined_shardq_split(prefill_only, config, sp) is sp


def test_decode_shardq_buffers_are_persistent():
    """FULL-CG replays reuse the same storage for exchange metadata."""
    device = torch.device("cpu")
    ids = decode_token_ids(10, device)
    assert torch.equal(ids, torch.arange(10))
    again = decode_token_ids(8, device)
    assert again.data_ptr() == ids.data_ptr()
    larger = decode_token_ids(2048, device)
    assert larger.numel() == 2048
    assert decode_token_ids(10, device).data_ptr() == larger.data_ptr()
    offsets = decode_rank_offsets([2, 3, 3], device)
    assert decode_rank_offsets([2, 3, 3], device) is offsets
    assert offsets.tolist() == [0, 2, 5, 8]
    assert decode_rank_offsets([4, 4], device).tolist() == [0, 4, 8]


def test_build_shardq_metadata_gathers_local_rows(monkeypatch):
    """Decode-only and mixed splits select their top-k rows and request ids
    by gather tensors instead of a contiguous slice."""
    from dataclasses import dataclass

    from vllm.model_executor.layers.attention import sparse_mla_attention

    @dataclass
    class FakeMetadata:
        num_decodes: int = 2
        num_decode_tokens: int = 8
        req_id_per_token: torch.Tensor = None
        topk_start: int = 0
        topk_gather: torch.Tensor | None = None
        token_gather: torch.Tensor | None = None

    monkeypatch.setattr(
        shardq, "get_tp_group", lambda: SimpleNamespace(world_size=4, rank_in_group=1)
    )
    device = torch.device("cpu")
    meta = FakeMetadata(
        req_id_per_token=torch.arange(16, dtype=torch.int32).repeat_interleave(4)
    )
    split = ShardQSplit(
        0,
        np.arange(16, dtype=np.int64),
        np.array([4, 4, 4, 4], dtype=np.int64),
        decode_only=True,
    )
    shardq_meta = sparse_mla_attention.build_shardq_metadata(split, meta, device)
    out = shardq_meta.attn_metadata
    assert out.num_decodes == 0 and out.num_decode_tokens == 0
    assert out.topk_start == 0
    assert out.topk_gather.tolist() == [4, 5, 6, 7]
    assert out.token_gather.tolist() == [4, 5, 6, 7]
    assert out.req_id_per_token.numel() == 64
    assert shardq_meta.token_ids.data_ptr() == decode_token_ids(16, device).data_ptr()

    monkeypatch.setattr(
        sparse_mla_attention,
        "async_tensor_h2d",
        lambda values, device=None: torch.as_tensor(values, device=device),
    )
    D = 4
    combined_ids = np.array([0, 4, 1, 5, 2, 6, 3, 7], dtype=np.int64)
    mixed = ShardQSplit(
        0,
        combined_ids,
        np.array([2, 2, 2, 2], dtype=np.int64),
        decode_prefix=D,
    )
    mixed_meta = sparse_mla_attention.build_shardq_metadata(
        mixed, meta, torch.device("cpu")
    )
    mixed_out = mixed_meta.attn_metadata
    assert mixed_out.topk_start == 0
    assert mixed_out.token_gather.tolist() == [1, 5]
    assert mixed_out.topk_gather.tolist() == [1, 4]
    assert mixed_out.req_id_per_token.numel() == 64


@pytest.mark.parametrize(
    ("num_tokens", "decode_min", "world", "expected"),
    [
        (8, 16, 8, False),
        (16, 16, 8, True),
        (16, 17, 8, False),
        (16, 16, 32, False),
        (48, 16, 8, True),
    ],
)
def test_decode_shardq_selection(monkeypatch, num_tokens, decode_min, world, expected):
    """Decode token sharding is selected only above its threshold and when
    every TP rank owns at least one token."""
    monkeypatch.setattr(
        shardq,
        "get_tp_group",
        lambda: SimpleNamespace(world_size=world, rank_in_group=0),
    )
    query_lens = [4] * (num_tokens // 4)
    metadata = create_common_attn_metadata(
        BatchSpec(seq_lens=[q + 100 for q in query_lens], query_lens=query_lens),
        block_size=16,
        device=torch.device("cpu"),
    )
    split = build_decode_shardq_split(
        metadata, _decode_config(decode_min_tokens=decode_min)
    )
    assert (split is not None) == expected
    if expected:
        assert split.decode_only
        assert split.num_tokens_per_rank.min() > 0


@pytest.mark.skipif(
    not current_platform.is_device_capability(90),
    reason="FP8 sparse decode layout test targets SM90",
)
@pytest.mark.parametrize("local_heads", [8, 16])
@pytest.mark.parametrize("tokens", [16, 48, 192])
def test_flashmla_token_sharded_decode_matches_head_padded(local_heads, tokens):
    """Token-sharded decode (all 64 heads over T/TP tokens per rank) matches
    head-sharded padded decode (64-head kernel with local heads padded) on
    the same FP8 cache and sparse indices."""
    from vllm.v1.attention.ops import flashmla as fm

    ok, reason = fm.is_flashmla_sparse_supported()
    if not ok:
        pytest.skip(reason)

    device = torch.device("cuda")
    padded_heads, topk = 64, 128
    world = padded_heads // local_heads
    n_blocks, block_size = 8, 64
    gen = torch.Generator(device=device)
    gen.manual_seed(1234)

    cache = torch.zeros(
        (n_blocks, block_size, 1, 656), dtype=torch.uint8, device=device
    )
    cache[..., :512] = torch.randint(
        0,
        120,
        (n_blocks, block_size, 1, 512),
        dtype=torch.uint8,
        device=device,
        generator=gen,
    )
    cache[..., 512:528].view(torch.float32)[...] = 0.01
    cache[..., 528:] = torch.randint(
        0,
        64,
        (n_blocks, block_size, 1, 128),
        dtype=torch.uint8,
        device=device,
        generator=gen,
    )

    q_gen = torch.Generator(device=device).manual_seed(7)
    q_full = (
        torch.randn((tokens, padded_heads, 576), device=device, generator=q_gen)
        * 0.2
    ).bfloat16()
    total = n_blocks * block_size
    indices = torch.stack(
        [
            torch.randperm(
                total,
                device=device,
                generator=torch.Generator(device=device).manual_seed(10 + i),
            )[:topk]
            for i in range(tokens)
        ]
    ).to(torch.int32).view(1, tokens, topk).contiguous()
    block_table = torch.zeros((1, 1), dtype=torch.int32, device=device)

    def run(q: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        sched = fm.get_mla_metadata()[0]
        out, _ = fm.flash_mla_with_kvcache(
            q=q.unsqueeze(0),
            k_cache=cache,
            block_table=block_table,
            cache_seqlens=None,
            head_dim_v=512,
            tile_scheduler_metadata=sched,
            softmax_scale=576**-0.5,
            is_fp8_kvcache=True,
            indices=idx,
        )
        return out

    # Head-sharded padded: each rank holds `local_heads` of the 64 heads.
    padded_outs = []
    for rank in range(world):
        q_rank = torch.zeros(
            (tokens, padded_heads, 576), dtype=torch.bfloat16, device=device
        )
        q_rank[:, :local_heads] = q_full[
            :, rank * local_heads : (rank + 1) * local_heads
        ]
        padded_outs.append(run(q_rank, indices)[:, :, :local_heads, :])
    reference = torch.cat(padded_outs, dim=2)[0]

    # Token-sharded: each rank attends its contiguous token chunk with all
    # 64 heads. This is the layout ShardQ gives decode steps.
    bounds = [rank * tokens // world for rank in range(world + 1)]
    sharded_outs = [
        run(
            q_full[bounds[rank] : bounds[rank + 1]].contiguous(),
            indices[:, bounds[rank] : bounds[rank + 1], :].contiguous(),
        )[0]
        for rank in range(world)
    ]
    got = torch.cat(sharded_outs, dim=0)
    assert got.shape == reference.shape
    error = torch.linalg.vector_norm(got.float() - reference.float())
    assert error < 1e-3 * torch.linalg.vector_norm(reference.float())


def _round_trip(rank, world, port, use_sm, q_dtype, num_decode_tokens):
    torch.accelerator.set_device_index(rank)
    device = torch.device(current_platform.device_type, rank)
    vllm_config = VllmConfig()
    with set_current_vllm_config(vllm_config):
        init_distributed_environment(
            world_size=world,
            rank=rank,
            distributed_init_method=f"tcp://127.0.0.1:{port}",
            local_rank=rank,
            backend=current_platform.dist_backend,
        )
        ensure_model_parallel_initialized(world, 1)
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
        token_ids, num_tokens_per_rank = zigzag_split(np.array(lens), world)
        shardq = ShardQMetadata(
            num_decode_tokens=num_decode_tokens,
            num_tokens_per_rank=num_tokens_per_rank.tolist(),
            token_ids=torch.from_numpy(token_ids).to(device),
            rank_offsets=torch.from_numpy(np.r_[0, np.cumsum(num_tokens_per_rank)]).to(
                device
            ),
        )
        local_heads = full[:, rank * heads : (rank + 1) * heads].contiguous()
        for _ in range(2):  # The second pass reuses the symmetric buffers.
            decode_q, sharded = shard_q(local_heads, shardq)
            # Bitwise, as the exchanges only move bytes (and fp8 lacks
            # torch.equal).
            assert torch.equal(
                decode_q.view(torch.uint8),
                local_heads[:num_decode_tokens].view(torch.uint8),
            )
            expected = full[num_decode_tokens:][shardq.local_token_ids]
            assert torch.equal(sharded.view(torch.uint8), expected.view(torch.uint8))
            # Attention outputs are a head-padded slice; unshard reads its
            # strides.
            padded = torch.zeros(sharded.shape[0], all_heads + 8, 512, device=device)
            padded[:, :all_heads] = sharded[..., :512].float()
            out = padded.bfloat16()[:, :all_heads]
            restored = unshard_out(out, shardq, decode_q[..., :512].bfloat16())
            assert torch.equal(restored, local_heads[..., :512].bfloat16())
        destroy_model_parallel()
        destroy_distributed_environment()


@pytest.mark.parametrize("q_dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize("use_sm", [False, True])
@pytest.mark.parametrize("num_decode_tokens", [0, 33])
def test_shard_q_round_trip(use_sm, q_dtype, num_decode_tokens):
    """The exchanges move each rank's tokens to it with all heads and back,
    through symmetric memory or NCCL, leaving the decode tokens head-sharded."""
    world = 2
    if torch.accelerator.device_count() < world:
        pytest.skip(f"needs {world} GPUs")
    mp.spawn(
        _round_trip,
        args=(world, get_open_port(), use_sm, q_dtype, num_decode_tokens),
        nprocs=world,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_indexer_build_survives_next_build(monkeypatch):
    """Building the next step must not change a step's still-queued uploads."""
    from vllm.v1.attention.backends.mla.indexer import (
        DeepseekV32IndexerMetadataBuilder,
    )
    from vllm.v1.kv_cache_interface import MLAAttentionSpec

    device = torch.device("cuda")
    config = create_vllm_config(max_model_len=8192)
    config.model_config.hf_text_config.index_topk = 2048
    config.attention_config.sparse_mla_shard_q_min_tokens = 1024
    config.attention_config.sparse_mla_shard_q_min_avg_context = None
    config.compilation_config.static_forward_context = {
        "indexer": SimpleNamespace(use_shardq=True)
    }
    monkeypatch.setattr(
        shardq, "get_tp_group", lambda: SimpleNamespace(world_size=2, rank_in_group=0)
    )
    builder = DeepseekV32IndexerMetadataBuilder(
        kv_cache_spec=MLAAttentionSpec(
            block_size=64, num_kv_heads=1, head_size=128, dtype=torch.bfloat16
        ),
        layer_names=["indexer"],
        vllm_config=config,
        device=device,
        block_table_width=128,
    )
    # On the device up front: a blocking copy would drain the queue below.
    steps = [
        create_common_attn_metadata(
            BatchSpec(seq_lens=[8192, 4096], query_lens=query_lens), 64, device
        )
        for query_lens in ([3000, 1200], [700, 900])
    ]

    def build_and_read(step):
        """What the step's forward reads, queued right behind its build."""
        prefill = builder.build(0, step).prefill
        assert prefill is not None
        indices = prefill.shardq_gather_indices
        assert indices is not None
        chunk = prefill.chunks[0]
        return [t.clone() for t in (indices, chunk.cu_seqlen_ks, chunk.cu_seqlen_ke)]

    expected = [t.cpu() for t in build_and_read(steps[0])]
    torch.cuda._sleep(1 << 30)  # keep the uploads queued
    queued = build_and_read(steps[0])
    builder.build(0, steps[1])
    torch.accelerator.synchronize()
    for got, want in zip(queued, expected):
        torch.testing.assert_close(got.cpu(), want)


def _check_builder_shardq_route(rank, world, port, hisparse=False):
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
        init_distributed_environment(
            world_size=world,
            rank=rank,
            distributed_init_method=f"tcp://127.0.0.1:{port}",
            local_rank=rank,
            backend=current_platform.dist_backend,
        )
        ensure_model_parallel_initialized(world, 1)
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
                builder = backend.get_builder_cls()(
                    layer.get_kv_cache_config(config).spec, [prefix], config, device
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

                expected_ids = mixed_metadata.req_id_per_token[
                    mixed_metadata.shardq.local_token_ids
                    + mixed_metadata.num_decode_tokens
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
        args=(world, get_open_port(), hisparse),
        nprocs=world,
    )
