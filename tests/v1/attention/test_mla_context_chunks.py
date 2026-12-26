# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-request scheduling of MLA chunked-context prefill.

These cover the metadata contract `_compute_prefill_context` relies on: every
context row is gathered exactly once, no chunk exceeds the workspace, and a
chunk never covers a prefill without context (which is why the partial no
longer needs an empty-span masking pass).
"""

import warnings
from types import SimpleNamespace

import pytest
import torch
from torch.multiprocessing.reductions import StorageWeakRef

import vllm.utils.gpu_sync_debug as gsd
from vllm.config import (
    CacheConfig,
    DeviceConfig,
    ParallelConfig,
    SchedulerConfig,
    VllmConfig,
)
from vllm.model_executor.layers.attention import mla_attention
from vllm.model_executor.layers.attention.mla_attention import (
    MLACommonBaseImpl,
    MLACommonMetadata,
    MLACommonPrefillMetadata,
    accumulate_mla_context_chunk,
    build_mla_chunked_context_metadata,
    init_mla_context_partial,
    reorg_kvcache,
)
from vllm.model_executor.layers.attention.sparse_mla_attention import (
    SparseMLACommonMetadata,
    SparseMLACommonMetadataBuilder,
)
from vllm.model_executor.layers.linear import ColumnParallelLinear
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_random_seed
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.attention.ops.merge_attn_states import _merge_attn_states_torch
from vllm.v1.kv_cache_interface import MLAAttentionSpec

BLOCK_SIZE = 16


def build_chunked_context(
    context_lens: list[int],
    query_lens: list[int],
    workspace_size: int,
    block_size: int = BLOCK_SIZE,
    dcp_world_size: int = 1,
    dcp_local_block_size: int = 1,
):
    query_start_loc = torch.zeros(len(query_lens) + 1, dtype=torch.int32)
    query_start_loc[1:] = torch.tensor(query_lens, dtype=torch.int32).cumsum(0)
    workspace_rows = workspace_size + workspace_size // dcp_world_size
    return build_mla_chunked_context_metadata(
        context_lens_cpu=torch.tensor(context_lens, dtype=torch.int32),
        prefill_query_start_loc_cpu=query_start_loc,
        chunked_prefill_workspace=torch.empty((workspace_rows, 1)),
        chunked_prefill_workspace_size=workspace_size,
        block_size=block_size,
        align_chunk_to_block=True,
        device=torch.device("cpu"),
        dcp_world_size=dcp_world_size,
        dcp_local_block_size=dcp_local_block_size,
        dcp_virtual_block_size=dcp_local_block_size * dcp_world_size,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_sparse_context_lengths_do_not_force_gpu_sync(monkeypatch):
    """Sparse MLA must pin computed context lengths before the H2D copy."""
    builder = SimpleNamespace(
        _context_lens_cpu=torch.empty(2, dtype=torch.int32, pin_memory=True),
        _align_chunked_context_indptr=False,
        chunked_prefill_workspace=torch.empty((2048, 1)),
        chunked_prefill_workspace_size=1024,
        kv_cache_spec=SimpleNamespace(block_size=BLOCK_SIZE),
        device=torch.device("cuda"),
        dcp_world_size=1,
        dcp_local_block_size=1,
        dcp_virtual_block_size=1,
        dcp_manager=None,
    )
    common_metadata = SimpleNamespace(
        seq_lens_cpu_upper_bound=torch.tensor([17, 2052, 324], dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, 1, 5, 9], dtype=torch.int32),
    )
    monkeypatch.setattr(gsd, "_SYNC_CHECK_MODE", "error")
    monkeypatch.setattr(gsd, "_sync_check_enabled", True)
    gsd._install_copy_checkers()
    metadata = gsd.with_gpu_sync_check(
        SparseMLACommonMetadataBuilder._build_chunked_context_fields
    )(
        builder,
        common_metadata,
        num_decodes=1,
        num_prefills=2,
        prefill_query_lens_cpu=torch.tensor([4, 4], dtype=torch.int32),
    )
    assert metadata is not None
    assert metadata.context_lens.device.type == "cuda"
    assert metadata.context_lens.tolist() == [2048, 320]


@pytest.mark.parametrize("pcp_world_size", [1, 2, 4])
def test_sparse_context_lengths_pcp_preallocation(pcp_world_size: int):
    """Zigzag PCP preallocates _context_lens_cpu to 2 * max_num_seqs in __init__."""
    max_num_seqs = 4
    vllm_config = VllmConfig(
        cache_config=CacheConfig(block_size=BLOCK_SIZE),
        device_config=DeviceConfig(device="cpu"),
        parallel_config=ParallelConfig(
            prefill_context_parallel_size=pcp_world_size,
            distributed_executor_backend="mp",
        ),
        scheduler_config=SchedulerConfig(
            max_num_seqs=max_num_seqs,
            max_num_batched_tokens=256,
            max_model_len=256,
            is_encoder_decoder=False,
        ),
    )
    vllm_config.model_config = SimpleNamespace(  # type: ignore[assignment]
        dtype=torch.bfloat16,
        max_model_len=256,
        hf_text_config=SimpleNamespace(
            index_topk=128,
            kv_lora_rank=16,
            qk_nope_head_dim=16,
            qk_rope_head_dim=8,
            v_head_dim=16,
        ),
        model_arch_config=SimpleNamespace(total_num_attention_heads=4),
    )
    vllm_config.compilation_config.static_forward_context["layer"] = SimpleNamespace(  # type: ignore[assignment]
        prefill_backend=None,
        kv_cache_dtype="auto",
        impl=SimpleNamespace(masked_mha_available=False),
        get_attn_backend=lambda: SimpleNamespace(get_name=lambda: "FLASHMLA_SPARSE"),
        use_shardq=False,
    )
    kv_cache_spec = MLAAttentionSpec(
        block_size=BLOCK_SIZE,
        num_kv_heads=1,
        head_size=24,
        dtype=torch.bfloat16,
    )

    builder: SparseMLACommonMetadataBuilder[SparseMLACommonMetadata] = (
        SparseMLACommonMetadataBuilder(
            kv_cache_spec,
            ["layer"],
            vllm_config,
            torch.device("cpu"),
        )
    )

    expected_capacity = max_num_seqs if pcp_world_size == 1 else 2 * max_num_seqs
    assert builder._context_lens_cpu.shape == (expected_capacity,)

    if pcp_world_size > 1:
        num_prefills = 2 * max_num_seqs
        initial_ptr = builder._context_lens_cpu.data_ptr()
        expected_context_lens = [BLOCK_SIZE * (i + 1) for i in range(num_prefills)]
        query_len = 4
        seq_lens = torch.tensor(
            [c + query_len for c in expected_context_lens], dtype=torch.int32
        )
        query_start_loc = torch.arange(
            0, (num_prefills + 1) * query_len, query_len, dtype=torch.int32
        )
        common_metadata = CommonAttentionMetadata(
            query_start_loc=query_start_loc,
            query_start_loc_cpu=query_start_loc,
            seq_lens=seq_lens,
            seq_lens_cpu_upper_bound=seq_lens,
            num_reqs=num_prefills,
            num_actual_tokens=num_prefills * query_len,
            max_query_len=query_len,
            max_seq_len=int(seq_lens[-1].item()),
            block_table_tensor=torch.zeros((num_prefills, 1), dtype=torch.int32),
            slot_mapping=torch.arange(num_prefills * query_len, dtype=torch.int64),
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            metadata = builder._build_chunked_context_fields(
                common_metadata,
                num_decodes=0,
                num_prefills=num_prefills,
                prefill_query_lens_cpu=torch.full(
                    (num_prefills,), query_len, dtype=torch.int32
                ),
            )
        assert not [w for w in caught if "resized" in str(w.message)]
        assert builder._context_lens_cpu.data_ptr() == initial_ptr
        assert metadata is not None
        assert metadata.context_lens.tolist() == expected_context_lens


@pytest.mark.parametrize("pcp_partitioned", [False, True])
def test_sparse_mla_builder_propagates_pcp_partitioned(pcp_partitioned: bool):
    """SparseMLACommonMetadataBuilder must forward pcp_partitioned to metadata."""
    builder = object.__new__(SparseMLACommonMetadataBuilder)
    builder.metadata_cls = SparseMLACommonMetadata
    builder.reorder_batch_threshold = None
    builder.use_pcp = True
    builder.use_shardq = False
    builder.dcp_shardq = None
    builder._prefill_backend = None
    builder.vllm_config = SimpleNamespace(
        attention_config=SimpleNamespace(hisparse_config=None)
    )
    builder.kv_cache_spec = SimpleNamespace(block_size=BLOCK_SIZE)
    builder.topk_tokens = 128
    builder.cp_kv_cache_interleave_size = 1
    builder.device = torch.device("cpu")
    builder._build_req_id_per_token = lambda _: torch.zeros(4, dtype=torch.int32)
    builder._build_prefill_fields = lambda *_: (
        torch.tensor([0, 4], dtype=torch.int32),
        4,
        torch.tensor([4], dtype=torch.int32),
    )

    common_attn_metadata = SimpleNamespace(
        num_reqs=1,
        max_query_len=4,
        max_seq_len=4,
        num_actual_tokens=4,
        query_start_loc=torch.tensor([0, 4], dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, 4], dtype=torch.int32),
        slot_mapping=torch.arange(4, dtype=torch.int64),
        block_table_tensor=torch.zeros((1, 1), dtype=torch.int32),
        seq_lens=torch.tensor([4], dtype=torch.int32),
        pcp_partitioned=pcp_partitioned,
    )
    metadata = builder.build(
        common_prefix_len=0, common_attn_metadata=common_attn_metadata
    )
    assert metadata.pcp_partitioned is pcp_partitioned


@pytest.mark.parametrize(
    "context_lens,workspace_size",
    [
        # Heterogeneous batch: the long request must not shrink the chunk the
        # short ones share.
        ([960, 16, 16, 16, 16, 16, 16, 16], 1024),
        # A single request that does not fit is split on its own.
        ([2048, 320], 1024),
        # Every request needs its own chunk.
        ([1024, 1024, 1024], 1024),
        # Unaligned tails.
        ([37, 1000, 5], 1024),
        # A zero-context request between active requests must not become an
        # empty TRTLLM ragged-attention row.
        ([4, 0, 2], 1024),
        ([1], 1024),
    ],
)
def test_chunks_gather_every_context_row_exactly_once(context_lens, workspace_size):
    """Chunks tile the batch's context without gaps, overlap, or overflow.

    This is the invariant the whole schedule rests on: attention over a chunk
    only sees the rows that chunk gathered, so a row counted twice or dropped
    silently corrupts the context partial.
    """
    query_lens = [4] * len(context_lens)
    metadata = build_chunked_context(context_lens, query_lens, workspace_size)
    assert metadata is not None
    assert metadata.context_lens.tolist() == context_lens

    gathered: dict[int, list[tuple[int, int]]] = {}
    previous_request_start = -1
    for chunk in metadata.chunks:
        assert chunk.all_rows_active
        assert chunk.num_context_tokens <= workspace_size
        assert chunk.num_context_tokens == int(chunk.cu_seq_lens[-1])
        assert chunk.token_to_seq.shape[0] == chunk.num_context_tokens
        # Chunks are emitted in request order, which is what lets the partial
        # treat only a chunk's first request as a continuation.
        assert chunk.request_slice.start >= previous_request_start
        previous_request_start = chunk.request_slice.start

        starts = chunk.starts.tolist()
        seq_lens = chunk.seq_lens.tolist()
        assert len(starts) == len(seq_lens) == chunk.num_requests
        for offset, (start, length) in enumerate(zip(starts, seq_lens)):
            assert length > 0, "a chunk must not cover an empty context span"
            gathered.setdefault(chunk.request_slice.start + offset, []).append(
                (start, length)
            )

    expected = {i: length for i, length in enumerate(context_lens) if length > 0}
    assert gathered.keys() == expected.keys()
    for request, spans in gathered.items():
        cursor = 0
        for start, length in spans:
            assert start == cursor
            cursor += length
        assert cursor == expected[request]


def test_continuation_is_confined_to_a_chunks_first_request():
    """Only a chunk's first request may continue an earlier chunk.

    `accumulate_mla_context_chunk` merges the continuation token slice and
    writes the rest, so a chunk that continues a request other than its first,
    or reports the wrong boundary, folds the partial into the wrong tokens.
    """
    context_lens = [2048, 32, 32]
    query_lens = [3, 5, 7]
    metadata = build_chunked_context(context_lens, query_lens, 1024)
    assert metadata is not None
    query_start_loc = [0, 3, 8, 15]

    assert [chunk.is_continuation for chunk in metadata.chunks] == [
        False,
        True,
        False,
    ]
    for chunk in metadata.chunks:
        starts = chunk.starts.tolist()
        assert chunk.is_continuation == (starts[0] > 0)
        # Requests after the first always start at the beginning of their
        # context, so they can only ever be initialized, never merged.
        assert all(start == 0 for start in starts[1:])
        request_start = chunk.request_slice.start
        request_end = chunk.request_slice.stop
        assert chunk.continuation_token_end == query_start_loc[request_start + 1]
        assert chunk.token_slice == slice(
            query_start_loc[request_start], query_start_loc[request_end]
        )
        assert chunk.query_start_loc.tolist() == [
            offset - chunk.token_slice.start
            for offset in query_start_loc[request_start : request_end + 1]
        ]


@pytest.mark.skipif(not current_platform.is_cuda_alike(), reason="CUDA/ROCm only")
def test_continuation_merge_matches_an_out_of_place_merge():
    """A continuation chunk merges into the running partial in place.

    With V padded to the 192-wide qk head dim, 16 heads put head 5 across two
    thread blocks of the native merge kernel, so one block can read the lse
    another block already merged.
    """
    query_lens = [32, 32, 32]
    metadata = build_chunked_context([768, 512, 512], query_lens, 1024)
    assert metadata is not None
    first, second = metadata.chunks
    assert second.is_continuation
    num_tokens, num_heads, head_size = sum(query_lens), 16, 192
    device = torch.device(current_platform.device_type)

    def random_partial(chunk):
        chunk_tokens = chunk.token_slice.stop - chunk.token_slice.start
        out = torch.randn(
            chunk_tokens, num_heads, head_size, dtype=torch.bfloat16, device=device
        )
        return out, torch.randn(num_heads, chunk_tokens, device=device)

    set_random_seed(0)
    first_out, first_lse = random_partial(first)
    second_out, second_lse = random_partial(second)
    merged = slice(second.token_slice.start, second.continuation_token_end)
    num_merged = merged.stop - merged.start
    expected = torch.empty(
        num_tokens, num_heads, head_size, dtype=torch.bfloat16, device=device
    )
    expected_lse = torch.empty(num_heads, num_tokens, device=device)
    expected[first.token_slice] = first_out
    expected_lse[:, first.token_slice] = first_lse
    _merge_attn_states_torch(
        expected[merged],
        expected[merged].clone(),
        expected_lse[:, merged].clone(),
        second_out[:num_merged],
        second_lse[:, :num_merged],
        expected_lse[:, merged],
    )
    expected[merged.stop : second.token_slice.stop] = second_out[num_merged:]
    expected_lse[:, merged.stop : second.token_slice.stop] = second_lse[:, num_merged:]

    # A busy side stream staggers the merge kernel's thread blocks, which
    # exposes the race.
    side_stream = torch.cuda.Stream()
    busy = torch.randn(8192, 8192, dtype=torch.bfloat16, device=device)
    for _ in range(20):
        output, output_lse = init_mla_context_partial(
            metadata, first_out, first_lse, num_tokens=num_tokens
        )
        accumulate_mla_context_chunk(first, first_out, first_lse, output, output_lse)
        torch.accelerator.synchronize()
        with torch.cuda.stream(side_stream):
            busy @ busy
        accumulate_mla_context_chunk(second, second_out, second_lse, output, output_lse)
        torch.accelerator.synchronize()
        torch.testing.assert_close(output, expected)
        torch.testing.assert_close(output_lse, expected_lse)


def test_prefill_holds_one_up_projection_at_a_time(dist_init, monkeypatch):
    """The up-projected K/V of a full context chunk are a prefill's largest
    transients. Neither the new tokens' nor an earlier chunk's may still be
    allocated when the next chunk is up-projected."""
    num_heads, head_dim, kv_lora_rank = 2, 8, 4
    held: list[StorageWeakRef] = []
    num_held_at_projection: list[int] = []

    kv_b_proj = ColumnParallelLinear(
        kv_lora_rank,
        num_heads * 2 * head_dim,
        bias=False,
        disable_tp=True,
        params_dtype=torch.float32,
    )
    kv_b_proj.register_forward_pre_hook(
        lambda *_: num_held_at_projection.append(sum(not ref.expired() for ref in held))
    )

    class PrefillBackend:
        def run_prefill_new_tokens(self, q, k, v, **kwargs):
            # V is a view of the `kv_b_proj` output it keeps alive.
            held.extend(StorageWeakRef(t.untyped_storage()) for t in (k, v))
            return torch.zeros_like(q), torch.zeros(num_heads, len(q))

        def run_prefill_context_chunk(self, chunk, q, k, v):
            return self.run_prefill_new_tokens(q, k, v)

    class Impl(MLACommonBaseImpl):
        _use_flashinfer_concat_mla_k = False
        dcp_world_size = 1

        def forward_mqa(self, *args, **kwargs):
            raise NotImplementedError

    monkeypatch.setattr(
        mla_attention.ops, "gather_and_maybe_dequant_cache", lambda **kwargs: None
    )
    monkeypatch.setattr(mla_attention, "merge_attn_states", lambda **kwargs: None)
    chunked_context = build_chunked_context([1024, 1024], [4, 4], 1024)
    assert chunked_context is not None
    assert len(chunked_context.chunks) == 2
    chunked_context.workspace = torch.zeros(1024, kv_lora_rank + head_dim // 2)
    impl = Impl(
        num_heads=num_heads,
        head_size=kv_lora_rank + head_dim // 2,
        scale=1.0,
        num_kv_heads=1,
        kv_cache_dtype="auto",
        kv_lora_rank=kv_lora_rank,
        qk_nope_head_dim=head_dim,
        qk_rope_head_dim=head_dim // 2,
        qk_head_dim=head_dim + head_dim // 2,
        v_head_dim=head_dim,
        kv_b_proj=kv_b_proj,
    )
    query_start_loc = torch.tensor([0, 4, 8])
    impl.forward_mha(
        q=torch.zeros(8, num_heads, head_dim + head_dim // 2),
        kv_c_normed=torch.zeros(8, kv_lora_rank),
        k_pe=torch.zeros(8, 1, head_dim // 2),
        kv_c_and_k_pe_cache=torch.empty(0),
        attn_metadata=MLACommonMetadata(
            num_reqs=2,
            max_query_len=4,
            max_seq_len=1028,
            num_actual_tokens=8,
            query_start_loc=query_start_loc,
            slot_mapping=torch.arange(8),
            num_decodes=0,
            num_decode_tokens=0,
            num_prefills=2,
            prefill=MLACommonPrefillMetadata(
                block_table=torch.zeros(2, 65, dtype=torch.int32),
                query_start_loc=query_start_loc,
                max_query_len=4,
                chunked_context=chunked_context,
                q_data_type=torch.float32,
                prefill_backend=PrefillBackend(),
            ),
        ),
        k_scale=torch.ones(1),
        output=torch.zeros(8, num_heads * head_dim),
    )

    assert num_held_at_projection == [0, 0, 0]


def test_tail_splitting_minimizes_chunks():
    """A tail request may fill one chunk and continue at the next chunk's head.

    Without tail splitting these contexts need three chunks. Splitting on the
    block boundary reduces that to the workspace lower bound of two.
    """
    metadata = build_chunked_context([768, 512, 512], [3, 5, 7], 1024)
    assert metadata is not None

    assert len(metadata.chunks) == 2
    first, second = metadata.chunks
    assert first.starts.tolist() == [0, 0]
    assert first.seq_lens.tolist() == [768, 256]
    assert not first.is_continuation

    assert second.starts.tolist() == [256, 0]
    assert second.seq_lens.tolist() == [256, 512]
    assert second.is_continuation


def test_prefills_without_context_are_skipped_and_neutralized():
    """Context-free prefills get neutral partials instead of chunk work.

    If the full-query partial leaves either an internal or trailing gap
    uninitialized, the final merge combines the suffix with undefined scratch.
    """
    metadata = build_chunked_context([64, 0, 64, 0], [4, 4, 4, 4], 1024)
    assert metadata is not None

    covered = {
        request
        for chunk in metadata.chunks
        for request in range(chunk.request_slice.start, chunk.request_slice.stop)
    }
    assert covered == {0, 2}
    assert metadata.empty_token_slices == [slice(4, 8), slice(12, 16)]

    output, output_lse = init_mla_context_partial(
        metadata,
        attn_output=torch.empty(4, 2, 3),
        attn_softmax_lse=torch.empty(2, 4),
        num_tokens=16,
    )
    assert output.shape == (16, 2, 3)
    assert output_lse.shape == (2, 16)
    for token_slice in metadata.empty_token_slices:
        assert not torch.count_nonzero(output[token_slice])
        assert torch.isneginf(output_lse[:, token_slice]).all()


def test_no_context_needs_no_chunks():
    assert build_chunked_context([0, 0], [4, 4], 1024) is None


def test_dcp_chunks_fit_the_per_rank_row_budget():
    """Under DCP each rank gathers its own shard, so the budget is 1/world.

    The local starts and lengths must tile the rank's padded context the same
    way the global ones tile the real context, since `reorg_kvcache` unpads
    using them.
    """
    dcp_world_size, interleave, workspace_size = 2, 64, 1024
    context_lens = [3000, 200, 200]
    metadata = build_chunked_context(
        context_lens,
        [4] * len(context_lens),
        workspace_size,
        block_size=128,
        dcp_world_size=dcp_world_size,
        dcp_local_block_size=interleave,
    )
    assert metadata is not None
    assert metadata.context_lens.tolist() == context_lens
    virtual_block_size = interleave * dcp_world_size

    local_cursor: dict[int, int] = {}
    for chunk in metadata.chunks:
        assert chunk.num_local_context_tokens <= workspace_size // dcp_world_size
        assert chunk.local_starts == chunk.starts.tolist()
        assert chunk.padded_local_cu_seq_lens.tolist() == [0] + list(
            torch.tensor(chunk.padded_local_seq_lens).cumsum(0)
        )
        assert (
            chunk.padded_local_token_to_seq.shape[0] == chunk.num_local_context_tokens
        )
        for offset, (start, length) in enumerate(
            zip(chunk.local_starts, chunk.padded_local_seq_lens)
        ):
            request = chunk.request_slice.start + offset
            assert start == local_cursor.get(request, 0)
            local_cursor[request] = start + length

    for request, length in enumerate(context_lens):
        padded_local = -(-length // virtual_block_size) * interleave
        assert local_cursor[request] == padded_local


def test_dcp_reorg_uses_each_chunks_local_starts():
    """Reorganization drops DCP padding at each request's own chunk offset."""
    dcp_world_size, interleave, workspace_size = 2, 64, 1024
    metadata = build_chunked_context(
        [3000, 200, 200],
        [4, 4, 4],
        workspace_size,
        block_size=128,
        dcp_world_size=dcp_world_size,
        dcp_local_block_size=interleave,
    )
    assert metadata is not None

    for chunk in metadata.chunks:
        assert chunk.padded_local_seq_lens is not None
        assert chunk.local_context_lens_allranks is not None
        assert chunk.local_starts is not None

        toks = chunk.num_local_context_tokens
        rank_buffers = [torch.full((toks, 1, 1), -1) for _ in range(dcp_world_size)]
        expected = []
        src_token_idx = 0
        for request, (padded_len, local_lens, local_start) in enumerate(
            zip(
                chunk.padded_local_seq_lens,
                chunk.local_context_lens_allranks,
                chunk.local_starts,
            )
        ):
            for rank, local_len in enumerate(local_lens):
                actual_len = min(max(0, local_len - local_start), padded_len)
                values = (
                    request * 100_000
                    + rank * 10_000
                    + torch.arange(local_start, local_start + actual_len)
                ).view(-1, 1, 1)
                rank_buffers[rank][src_token_idx : src_token_idx + actual_len] = values
                expected.append(values)
            src_token_idx += padded_len

        allgathered = torch.cat(rank_buffers)
        reorganized, _ = reorg_kvcache(
            allgathered,
            allgathered,
            padded_local_chunk_seq_lens_lst=chunk.padded_local_seq_lens,
            local_context_lens_allranks=chunk.local_context_lens_allranks,
            local_starts=chunk.local_starts,
            sum_seq_len=chunk.num_context_tokens,
            max_seq_len=chunk.max_seq_len,
            toks=toks,
        )

        torch.testing.assert_close(reorganized, torch.cat(expected))


def test_chunked_context_metadata_owns_context_lengths():
    """Reusing CPU scratch must not overwrite an earlier batch's context lengths."""
    context_lens = torch.tensor([16, 32], dtype=torch.int32)
    metadata = build_mla_chunked_context_metadata(
        context_lens_cpu=context_lens,
        prefill_query_start_loc_cpu=torch.tensor([0, 4, 8], dtype=torch.int32),
        chunked_prefill_workspace=torch.empty((64, 1)),
        chunked_prefill_workspace_size=64,
        block_size=BLOCK_SIZE,
        align_chunk_to_block=True,
        device=torch.device("cpu"),
        dcp_world_size=1,
        dcp_local_block_size=1,
        dcp_virtual_block_size=1,
    )
    context_lens.zero_()
    assert metadata is not None
    assert metadata.context_lens.tolist() == [16, 32]
