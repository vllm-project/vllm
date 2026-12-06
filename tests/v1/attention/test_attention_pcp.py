# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Attention PCP batches and exchanges (vllm/v1/attention/ops/attention_pcp.py)."""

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
    ParallelGroup,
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
from vllm.v1.attention.ops import attention_pcp
from vllm.v1.attention.ops.attention_pcp import (
    allocate_attention_pcp_buffers,
    build_attention_pcp_batch,
    can_use_sequence_parallel,
    remap_parallelism,
    sequence_parallel_split,
    zigzag_split,
)


@pytest.mark.parametrize("num_tokens", [1, 7, 8, 9, 1025, 8192])
@pytest.mark.parametrize("world", [2, 4, 8])
def test_sp_split_matches_padded_contiguous_input(num_tokens, world):
    """No query may change owners between the SP projection and attention."""
    token_ids, num_tokens_per_rank = sequence_parallel_split(num_tokens, world)
    chunk = -(-num_tokens // world)
    shards = np.split(token_ids, np.cumsum(num_tokens_per_rank)[:-1])
    for rank, ids in enumerate(shards):
        np.testing.assert_array_equal(
            ids, np.arange(num_tokens)[rank * chunk : (rank + 1) * chunk]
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
def test_sp_requires_matching_projection_layout(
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
    assert can_use_sequence_parallel(metadata, compilation, 2) == expected


def _single_request(tokens: int, input_tokens: int):
    """A step of one request past the top-k, its slot mapping padded to
    `input_tokens` rows as DP padding leaves it."""
    common = create_common_attn_metadata(
        BatchSpec(seq_lens=[tokens + 128], query_lens=[tokens]),
        block_size=16,
        device=torch.device("cuda"),
    )
    common.slot_mapping = torch.nn.functional.pad(
        common.slot_mapping, (0, input_tokens - tokens), value=-1
    )
    return common


def _sp_projection_round_trip(rank, world, port, model_path):
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.linear import ColumnParallelLinear
    from vllm.models.common.ops.sequence_parallel import sp_all_gather, sp_shard

    torch.accelerator.set_device_index(rank)
    config = VllmConfig(model_config=ModelConfig(model=model_path))
    config.attention_config.sparse_mla_attention_pcp_min_tokens = 1
    # Captured projections keep the full-token layout.
    config.compilation_config.cudagraph_mode = CUDAGraphMode.NONE
    config.parallel_config.prefill_context_parallel_group_sizes[
        ParallelGroup.ATTENTION
    ] = world
    with set_current_vllm_config(config):
        init_distributed_environment(
            world_size=world,
            rank=rank,
            local_rank=rank,
            distributed_init_method=f"tcp://127.0.0.1:{port}",
        )
        ensure_model_parallel_initialized(world, 1)
        q_proj = config.parallel_config.for_group(ParallelGroup.Q_PROJ)
        attention = config.parallel_config.for_group(ParallelGroup.ATTENTION)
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
                batch = build_attention_pcp_batch(
                    _single_request(tokens, tokens), config, sequence_parallel=True
                )
                assert batch is not None and batch.sequence_parallel
                assert batch.query_rows is None
                local_q = full_proj(local)[0].view(-1, 8, 4)
                local_q = local_q[: batch.num_tokens_per_rank[rank]]
                restored = remap_parallelism(local_q, attention, q_proj, batch)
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
                batch = build_attention_pcp_batch(
                    _single_request(tokens, padded_tokens),
                    config,
                    sequence_parallel=True,
                )
                assert batch is not None
                # Unique, exactly representable rows expose lost or mislabeled Q.
                hidden = torch.arange(padded_tokens, device="cuda").float()
                hidden[tokens:] = -1
                hidden = hidden[:, None].expand(-1, 8).contiguous()
                local = sp_shard(hidden)
                if batch.sequence_parallel:
                    q = full_proj(local)[0].view(-1, 8, 4)
                    q = q[: batch.num_tokens_per_rank[rank]]
                else:
                    gathered = sp_all_gather(local)[:tokens]
                    q = head_proj(gathered)[0].view(tokens, 8 // world, 4)
                    q = remap_parallelism(q, q_proj, attention, batch)
                restored = remap_parallelism(q, attention, q_proj, batch)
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
                assert batch.sequence_parallel == (tokens != 2000)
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


def _pcp_config(monkeypatch, world, rank, min_tokens, index_topk, num_spec=0):
    """A config for build_attention_pcp_batch, as rank `rank` of a `world`-rank
    attention PCP group."""
    monkeypatch.setattr(
        attention_pcp,
        "get_pcp_group",
        lambda _: SimpleNamespace(world_size=world, rank_in_group=rank),
    )
    return SimpleNamespace(
        compilation_config=CompilationConfig(),
        parallel_config=SimpleNamespace(cp_kv_cache_interleave_size=1),
        speculative_config=(
            SimpleNamespace(
                num_speculative_tokens=num_spec, max_num_new_slots_for_drafting=0
            )
            if num_spec
            else None
        ),
        attention_config=SimpleNamespace(
            hisparse_config=None,
            sparse_mla_attention_pcp_min_tokens=min_tokens,
            sparse_mla_attention_pcp_min_avg_context=None,
        ),
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(index_topk=index_topk)
        ),
    )


@pytest.mark.parametrize("num_spec", [0, 2])
def test_build_attention_pcp_batch_after_indexer_decodes(monkeypatch, num_spec):
    """The MLA and indexer builders derive the same batch from the step:
    requests of at most 1 + num_spec tokens stay head-sharded, and the tokens
    after them are split once they reach sparse_mla_attention_pcp_min_tokens,
    a request is longer than the top-k and, under DCP, their requests fit the
    gathered context's pages."""
    vllm_config = _pcp_config(monkeypatch, 4, 1, 9100, 5299, num_spec)
    query_lens = [1 + num_spec] * 3 + [100, 5000, 4000]
    metadata = create_common_attn_metadata(
        BatchSpec(seq_lens=[q + 300 for q in query_lens], query_lens=query_lens),
        block_size=16,
        device=torch.device("cpu"),
    )
    batch = build_attention_pcp_batch(metadata, vllm_config)
    assert batch is not None
    assert batch.num_decodes == 3
    assert batch.num_decode_tokens == 3 * (1 + num_spec)
    assert sum(batch.num_tokens_per_rank) == 9100
    # The prefill requests take 7 + 83 + 68 64-token pages.
    for pages, fits in ((158, True), (157, False)):
        batch = build_attention_pcp_batch(
            metadata, vllm_config, max_context_pages=pages
        )
        assert (batch is not None) == fits
    vllm_config.model_config.hf_text_config.index_topk = 5300
    assert build_attention_pcp_batch(metadata, vllm_config) is None
    vllm_config.model_config.hf_text_config.index_topk = 5299
    vllm_config.attention_config.sparse_mla_attention_pcp_min_tokens = 9101
    assert build_attention_pcp_batch(metadata, vllm_config) is None
    # Five tokens split into eight chunks, three of them empty, leaving rank 2
    # without tokens.
    vllm_config.attention_config.sparse_mla_attention_pcp_min_tokens = 1
    short = create_common_attn_metadata(
        BatchSpec(seq_lens=[5300], query_lens=[5]),
        block_size=16,
        device=torch.device("cpu"),
    )
    assert build_attention_pcp_batch(short, vllm_config) is None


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
def test_build_attention_pcp_batch_requires_long_mean_context(
    monkeypatch, seq_lens, query_lens, expected
):
    """Steps of short prefills skip attention PCP even above the token minimum: the
    query-weighted mean sequence length must exceed
    sparse_mla_attention_pcp_min_avg_context, which counts a short chunk deep into a
    long prompt by its full context."""
    metadata = create_common_attn_metadata(
        BatchSpec(seq_lens=seq_lens, query_lens=query_lens),
        block_size=16,
        device=torch.device("cpu"),
    )
    vllm_config = _pcp_config(monkeypatch, 4, 0, 1, 2048)
    vllm_config.attention_config.sparse_mla_attention_pcp_min_avg_context = 4096
    assert (build_attention_pcp_batch(metadata, vllm_config) is not None) == expected


@pytest.mark.parametrize(
    "query_lens, num_decode_tokens",
    [([4, 2, 4096], None), ([4, 4, 4096], 8), ([1, 1, 4096], 2)],
)
def test_build_attention_pcp_batch_uses_hisparse_builder_boundary(
    monkeypatch, query_lens, num_decode_tokens
):
    """Under HiSparse the builder classifies decodes with max_decode_query_len
    and requires uniform decode lengths. Uniform decodes share the boundary
    in both derivations; [4, 2, long] diverges and must skip attention PCP."""
    vllm_config = _pcp_config(monkeypatch, 4, 1, 1024, 2048, 3)
    vllm_config.attention_config.hisparse_config = object()
    metadata = create_common_attn_metadata(
        BatchSpec(seq_lens=[q + 300 for q in query_lens], query_lens=query_lens),
        block_size=16,
        device=torch.device("cpu"),
    )
    split = build_attention_pcp_batch(metadata, vllm_config)
    if num_decode_tokens is None:
        assert split is None
    else:
        assert split is not None
        assert split.num_decode_tokens == num_decode_tokens
        assert sum(split.num_tokens_per_rank) == 4096


def test_build_attention_pcp_batch_uses_drafting_extra_slots(monkeypatch):
    """max_decode_query_len includes drafter-added query slots, so a 5-token
    request is still a decode when the drafter has one extra slot."""
    vllm_config = _pcp_config(monkeypatch, 4, 1, 1024, 2048, 3)
    vllm_config.speculative_config.max_num_new_slots_for_drafting = 1
    metadata = create_common_attn_metadata(
        BatchSpec(
            seq_lens=[305, 305, 4396],
            query_lens=[5, 5, 4096],
        ),
        block_size=16,
        device=torch.device("cpu"),
    )
    split = build_attention_pcp_batch(metadata, vllm_config)
    assert split is not None
    assert split.num_decode_tokens == 10


# Two decodes, then requests of 8 tokens after 100 and 4 after 16.
_STEP = BatchSpec(seq_lens=[50, 60, 108, 20], query_lens=[1, 1, 8, 4])


@pytest.mark.parametrize(
    "sequence_parallel,rows,query_start_loc,seq_lens,query_rows",
    [
        # Zigzag over 2 ranks: rank 0 owns the first and last quarter of each
        # request, a row per contiguous run.
        (
            False,
            [0, 1, 2, 2, 3, 3],
            [0, 1, 2, 4, 6, 7, 8],
            [50, 60, 102, 108, 17, 20],
            [0, 1, 2, 3, 8, 9, 10, 13],
        ),
        # Sequence parallel: rank 0 owns the step's first half, decodes
        # included, and the query arrives split.
        (True, [0, 1, 2], [0, 1, 2, 7], [50, 60, 105], None),
    ],
)
def test_attention_pcp_batch_rank_local_rows(
    monkeypatch, sequence_parallel, rows, query_start_loc, seq_lens, query_rows
):
    """The rank-local batch keeps the decode rows, then a row per run of this
    rank's tokens of a request, each attending its request's context up to its
    last token, while the KV writes keep the step's slot mapping."""
    vllm_config = _pcp_config(monkeypatch, 2, 0, 1, 64)
    step = create_common_attn_metadata(_STEP, 16, torch.device("cpu"))
    batch = build_attention_pcp_batch(step, vllm_config, sequence_parallel)
    assert batch is not None and batch.sequence_parallel == sequence_parallel
    num_decodes = 0 if sequence_parallel else 2
    assert (batch.num_decodes, batch.num_decode_tokens) == (num_decodes,) * 2
    assert batch.num_tokens_per_rank == ([7, 7] if sequence_parallel else [6, 6])
    local = batch.common_attn_metadata
    np.testing.assert_array_equal(batch.row_requests, rows)
    np.testing.assert_array_equal(local.req_idx, rows)
    assert local.num_reqs == len(rows)
    assert local.num_actual_tokens == query_start_loc[-1]
    assert local.max_query_len == max(np.diff(query_start_loc))
    for qsl in (local.query_start_loc, local.query_start_loc_cpu):
        assert qsl.tolist() == query_start_loc
    for lens in (local.seq_lens, local.seq_lens_cpu_upper_bound):
        assert lens is not None and lens.tolist() == seq_lens
    np.testing.assert_array_equal(
        local.request_seq_lens_cpu, np.array(_STEP.seq_lens)[rows]
    )
    assert torch.equal(local.block_table_tensor, step.block_table_tensor[rows])
    assert local.slot_mapping is step.slot_mapping
    if query_rows is None:
        assert batch.query_rows is None
    else:
        assert batch.query_rows is not None
        assert batch.query_rows.tolist() == query_rows
        # The decode tokens stay in place, then this rank's.
        assert (batch.local_token_ids + num_decodes).tolist() == query_rows[2:]


def _round_trip(rank, world, port, model_path, use_sm, q_dtype, num_decode_tokens):
    torch.accelerator.set_device_index(rank)
    device = torch.device(current_platform.device_type, rank)
    vllm_config = VllmConfig(model_config=ModelConfig(model=model_path))
    vllm_config.attention_config.sparse_mla_attention_pcp_min_tokens = 1
    vllm_config.parallel_config.prefill_context_parallel_group_sizes[
        ParallelGroup.ATTENTION
    ] = world
    with set_current_vllm_config(vllm_config):
        init_distributed_environment(
            world_size=world,
            rank=rank,
            distributed_init_method=f"tcp://127.0.0.1:{port}",
            local_rank=rank,
            backend=current_platform.dist_backend,
        )
        ensure_model_parallel_initialized(world, 1)
        q_proj = vllm_config.parallel_config.for_group(ParallelGroup.Q_PROJ)
        attention = vllm_config.parallel_config.for_group(ParallelGroup.ATTENTION)
        torch.manual_seed(0)
        lens = [700, 64, 3001]
        heads, dim = 4, 576
        num_tokens = num_decode_tokens + sum(lens)
        vllm_config.scheduler_config.max_num_batched_tokens = num_tokens
        if use_sm:
            allocate_attention_pcp_buffers(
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
        batch = build_attention_pcp_batch(step, vllm_config)
        assert batch is not None
        assert batch.num_decode_tokens == num_decode_tokens
        local_heads = full[:, rank * heads : (rank + 1) * heads].contiguous()
        for _ in range(2):  # The second pass reuses the symmetric buffers.
            sharded = remap_parallelism(local_heads, q_proj, attention, batch)
            # Bitwise, as the exchanges only move bytes (and fp8 lacks
            # torch.equal). The rank-local batch queries the same tokens.
            assert batch.query_rows is not None
            expected = full[batch.query_rows[num_decode_tokens:]]
            assert torch.equal(sharded.view(torch.uint8), expected.view(torch.uint8))
            # Attention outputs are a head-padded slice; unshard reads its
            # strides.
            padded = torch.zeros(sharded.shape[0], all_heads + 8, 512, device=device)
            padded[:, :all_heads] = sharded[..., :512].float()
            out = padded.bfloat16()[:, :all_heads]
            restored = remap_parallelism(out, attention, q_proj, batch)
            assert torch.equal(
                restored[num_decode_tokens:],
                local_heads[num_decode_tokens:, :, :512].bfloat16(),
            )
        destroy_model_parallel()
        destroy_distributed_environment()


@pytest.mark.parametrize("q_dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize("use_sm", [False, True])
@pytest.mark.parametrize("num_decode_tokens", [0, 33])
def test_attention_pcp_round_trip(tmp_path, use_sm, q_dtype, num_decode_tokens):
    """The remaps move each rank's tokens to it with all heads and back,
    through symmetric memory or NCCL, after the decode tokens."""
    world = 2
    if torch.accelerator.device_count() < world:
        pytest.skip(f"needs {world} GPUs")
    from transformers import DeepseekV2Config

    DeepseekV2Config(
        architectures=["DeepseekV2ForCausalLM"], index_topk=128
    ).save_pretrained(tmp_path)
    mp.spawn(
        _round_trip,
        args=(
            world,
            get_open_port(),
            str(tmp_path),
            use_sm,
            q_dtype,
            num_decode_tokens,
        ),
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
    config.attention_config.sparse_mla_attention_pcp_min_tokens = 1024
    config.attention_config.sparse_mla_attention_pcp_min_avg_context = None
    config.compilation_config.static_forward_context = {
        "indexer": SimpleNamespace(parallel_group=ParallelGroup.INDEXER),
        "attn": SimpleNamespace(parallel_group=ParallelGroup.ATTENTION),
    }
    config.parallel_config.prefill_context_parallel_group_sizes = {
        ParallelGroup.ATTENTION: 2
    }
    monkeypatch.setattr(
        attention_pcp,
        "get_pcp_group",
        lambda _: SimpleNamespace(world_size=2, rank_in_group=0),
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
        metadata = builder.build(0, step)
        assert metadata.prefill is not None
        rows = metadata.query_rows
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


def _check_builder_attention_pcp_route(rank, world, port, hisparse=False):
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
    config.cache_config.cache_dtype = "fp8_ds_mla"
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
                    )
                # A draft layer stays out of the split.
                layer.is_draft_layer = not enabled
                builder = FlashMLASparseBackend.get_builder_cls()(
                    layer.get_kv_cache_config(config).spec, [prefix], config, device
                )
                assert layer.parallel_group is ParallelGroup.ATTENTION
                metadata = builder.build(0, common)
                assert (metadata.prefill_rows is not None) == enabled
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
                assert mixed_metadata.prefill_rows is not None
                assert mixed_metadata.prefill_rows.num_decode_tokens == 1
                fp8_metadata = mixed_metadata.fp8_extra_metadata
                assert isinstance(
                    fp8_metadata,
                    FlashMLASparseMetadata.FP8SeparatePrefillDecode,
                )
                assert fp8_metadata.is_rank_local is False

                local = mixed_metadata.prefill_rows.attn_metadata
                assert isinstance(local, FlashMLASparseMetadata)
                assert local.num_decodes == 0
                assert local.num_decode_tokens == 0
                assert local.prefill is not None
                assert local.prefill.host_staging_plan is not None
                assert local.prefill.host_staging_plan.first_request == 1

                assert mixed_metadata.prefill_rows.exchange is not None
                assert mixed_metadata.prefill_rows.exchange.local_token_ids is not None
                expected_ids = mixed_metadata.req_id_per_token[
                    mixed_metadata.prefill_rows.exchange.local_token_ids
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
                assert local_fp8.is_rank_local is True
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
def test_builder_selects_mqa_for_attention_pcp_rows(hisparse):
    """The real builder must select the route after computing the attention PCP split,
    with and without HiSparse."""
    world = 2
    if not current_platform.is_cuda() or torch.accelerator.device_count() < world:
        pytest.skip("requires two CUDA GPUs for FlashMLA attention PCP")
    from vllm.v1.attention.ops import flashmla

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
        _check_builder_attention_pcp_route,
        args=(world, get_open_port(), hisparse),
        nprocs=world,
    )
