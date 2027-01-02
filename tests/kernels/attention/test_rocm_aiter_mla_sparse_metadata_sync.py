# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import contextlib
import sys
from dataclasses import replace
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from vllm.platforms import current_platform

if not current_platform.is_rocm():
    pytest.skip(
        "ROCm AITER sparse MLA metadata sync test requires ROCm.",
        allow_module_level=True,
    )

from vllm._aiter_ops import is_aiter_found_and_supported

if not is_aiter_found_and_supported():
    pytest.skip(
        "ROCm AITER sparse MLA metadata sync test requires a supported AITER "
        "installation.",
        allow_module_level=True,
    )

from vllm.config import VllmConfig
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.attention.backends.mla import rocm_aiter_mla_sparse as sparse_mod
from vllm.v1.attention.backends.mla.sparse_utils import SparseMLAPrefillRoute


class _FakeAiter(ModuleType):
    get_mla_metadata_v1: Mock
    get_mla_metadata_info_v1: Mock
    dtypes: SimpleNamespace


@pytest.mark.parametrize("block_size", [16, 64, 128])
@pytest.mark.parametrize("topk_tokens", [128, 256])
def test_rocm_index_conversion_matrix(block_size, topk_tokens):
    """Convert valid, masked, and out-of-range sparse indices exactly."""
    device = torch.device("cuda")
    num_tokens = 4
    max_blocks = 4
    req_ids = torch.tensor([0, 1, 0, 1], dtype=torch.int32, device=device)
    block_table = torch.tensor(
        [[3, 5, 7, 9], [2, 4, 6, 8]], dtype=torch.int32, device=device
    )
    token_indices = torch.arange(
        num_tokens * topk_tokens, dtype=torch.int32, device=device
    ).view(num_tokens, topk_tokens)
    token_indices %= max_blocks * block_size
    token_indices[0, 0] = -1
    token_indices[1, 1] = max_blocks * block_size
    cu_seqlens = torch.arange(
        0,
        (num_tokens + 1) * topk_tokens,
        topk_tokens,
        dtype=torch.int32,
        device=device,
    )
    output = torch.full(
        (num_tokens * topk_tokens,), -99, dtype=torch.int32, device=device
    )

    sparse_mod.triton_convert_req_index_to_global_index(
        req_ids,
        block_table,
        token_indices,
        cu_seqlens,
        output,
        BLOCK_STRIDE_ROWS=block_size,
        BLOCK_SIZE=block_size,
        NUM_TOPK_TOKENS=topk_tokens,
    )

    block_ids = token_indices // block_size
    valid = (token_indices >= 0) & (block_ids < max_blocks)
    safe_blocks = block_ids.clamp(0, max_blocks - 1)
    bases = block_table[req_ids[:, None].long(), safe_blocks.long()]
    expected = torch.where(valid, bases * block_size + token_indices % block_size, 0)
    torch.testing.assert_close(output.view_as(expected), expected, rtol=0, atol=0)


def test_rocm_index_conversion_rejects_mismatched_token_extents():
    """Reject full-batch request IDs paired with decode-subset indices."""
    with pytest.raises(AssertionError, match="must cover the same tokens"):
        sparse_mod.triton_convert_req_index_to_global_index(
            torch.zeros(3, dtype=torch.int32),
            torch.zeros(1, 4, dtype=torch.int32),
            torch.zeros(2, 128, dtype=torch.int32),
            torch.arange(3, dtype=torch.int32),
            torch.zeros(256, dtype=torch.int32),
            BLOCK_STRIDE_ROWS=64,
            NUM_TOPK_TOKENS=128,
        )


def test_rocm_index_conversion_respects_packed_valid_counts():
    """ROCm's indptr contract packs only each token's valid top-k prefix."""
    device = torch.device("cuda")
    topk_tokens = 128
    valid_counts = torch.tensor([1, 17, 128], dtype=torch.int32, device=device)
    cu_seqlens = torch.zeros(4, dtype=torch.int32, device=device)
    torch.cumsum(valid_counts, dim=0, out=cu_seqlens[1:])
    req_ids = torch.tensor([0, 0, 0], dtype=torch.int32, device=device)
    block_table = torch.tensor([[2, 3, 4]], dtype=torch.int32, device=device)
    token_indices = torch.arange(
        3 * topk_tokens, dtype=torch.int32, device=device
    ).view(3, topk_tokens)
    token_indices %= 3 * 64
    output = torch.full((int(cu_seqlens[-1]),), -99, dtype=torch.int32, device=device)

    sparse_mod.triton_convert_req_index_to_global_index(
        req_ids,
        block_table,
        token_indices,
        cu_seqlens,
        output,
        BLOCK_STRIDE_ROWS=64,
        BLOCK_SIZE=64,
        NUM_TOPK_TOKENS=topk_tokens,
    )

    expected_parts = []
    for token_id, count in enumerate(valid_counts.tolist()):
        local = token_indices[token_id, :count]
        expected_parts.append(block_table[0, (local // 64).long()] * 64 + local % 64)
    expected = torch.cat(expected_parts)
    torch.testing.assert_close(output, expected, rtol=0, atol=0)


def _cpu_token_to_req(metadata):
    return torch.repeat_interleave(
        torch.arange(metadata.num_reqs, dtype=torch.int32),
        metadata.query_start_loc_cpu.diff(),
    )


def _make_builder(max_num_batched_tokens: int = 8):
    builder = object.__new__(sparse_mod.ROCMAiterMLASparseMetadataBuilder)
    topk_tokens = 4

    builder.device = torch.device("cpu")
    builder.vllm_config = SimpleNamespace(
        attention_config=SimpleNamespace(hisparse_config=None),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
    )
    builder.kv_cache_spec = SimpleNamespace(block_size=1)
    builder.model_dtype = torch.bfloat16
    builder.kv_cache_dtype = "fp8"
    builder.mla_dims = SimpleNamespace(kv_lora_rank=512, qk_rope_head_dim=64)
    builder.topk_tokens = topk_tokens
    builder._seq_lens_ub_slack = 0

    # SparseMLACommonMetadataBuilder state consumed by its build() method.
    builder.cp_kv_cache_interleave_size = 1
    builder.use_pcp = False
    builder.use_shardq = False
    builder.dcp_shardq = None
    builder._prefill_backend = None

    builder._build_req_id_per_token = _cpu_token_to_req  # type: ignore[method-assign]
    builder.req_id_per_token_buffer = torch.zeros(
        max_num_batched_tokens, dtype=torch.int32, device="cpu"
    )
    builder.qo_indptr = torch.arange(
        max_num_batched_tokens + 1, dtype=torch.int32, device="cpu"
    )
    builder.paged_kv_last_page_len = torch.ones(
        max_num_batched_tokens, dtype=torch.int32, device="cpu"
    )
    builder.paged_kv_indices = torch.zeros(
        max_num_batched_tokens * topk_tokens, dtype=torch.int32, device="cpu"
    )
    builder.paged_kv_indptr = torch.zeros(
        max_num_batched_tokens + 1, dtype=torch.int32, device="cpu"
    )
    builder._use_persistent_metadata = True
    builder._num_attention_heads = 16
    builder._num_compute_units = current_platform.num_compute_units()
    builder._mla_q_dtype = torch.bfloat16
    builder._mla_kv_dtype = torch.bfloat16
    builder._mla_work_meta_data = torch.empty(1, dtype=torch.int32, device="cpu")
    builder._mla_work_indptr = torch.empty(1, dtype=torch.int32, device="cpu")
    builder._mla_work_info_set = torch.empty(1, dtype=torch.int32, device="cpu")
    builder._mla_reduce_indptr = torch.empty(1, dtype=torch.int32, device="cpu")
    builder._mla_reduce_final_map = torch.empty(1, dtype=torch.int32, device="cpu")
    builder._mla_reduce_partial_map = torch.empty(1, dtype=torch.int32, device="cpu")
    builder._prev_req_extent = 0
    builder._prev_indices_extent = 0
    builder._prev_metadata_key = None
    return builder


def _make_common_metadata():
    query_start_loc = torch.tensor([0, 1, 2], dtype=torch.int32, device="cpu")
    seq_lens = torch.tensor([16, 8], dtype=torch.int32, device="cpu")
    return CommonAttentionMetadata(
        query_start_loc=query_start_loc,
        query_start_loc_cpu=query_start_loc,
        seq_lens=seq_lens,
        seq_lens_cpu_upper_bound=seq_lens,
        num_reqs=2,
        num_actual_tokens=2,
        max_query_len=1,
        max_seq_len=16,
        block_table_tensor=torch.arange(16, dtype=torch.int32, device="cpu").view(2, 8),
        slot_mapping=torch.arange(2, dtype=torch.int64, device="cpu"),
    )


def _make_mixed_common_metadata():
    # req0: query_len 1 (decode), req1: query_len 4 (prefill) -> decode-first
    query_start_loc = torch.tensor([0, 1, 5], dtype=torch.int32, device="cpu")
    seq_lens = torch.tensor([16, 10], dtype=torch.int32, device="cpu")
    return CommonAttentionMetadata(
        query_start_loc=query_start_loc,
        query_start_loc_cpu=query_start_loc,
        seq_lens=seq_lens,
        seq_lens_cpu_upper_bound=seq_lens,
        num_reqs=2,
        num_actual_tokens=5,
        max_query_len=4,
        max_seq_len=16,
        block_table_tensor=torch.arange(16, dtype=torch.int32, device="cpu").view(2, 8),
        slot_mapping=torch.arange(5, dtype=torch.int64, device="cpu"),
    )


def _patch_build_deps(monkeypatch, events=None):
    """Stub the aiter kernel, triton helper and CUDA sync so `build()` runs
    on CPU."""

    def fake_generate_sparse_seqlen_triton(
        seq_lens, cu_query_lens, topk_token, num_tokens, max_query_len
    ):
        return torch.zeros(num_tokens, dtype=torch.int32, device="cpu")

    fake_aiter = _FakeAiter("aiter")
    fake_aiter.get_mla_metadata_v1 = Mock(side_effect=lambda *a, **k: None)
    monkeypatch.setitem(sys.modules, "aiter", fake_aiter)
    monkeypatch.setattr(
        sparse_mod, "generate_sparse_seqlen_triton", fake_generate_sparse_seqlen_triton
    )
    monkeypatch.setattr(
        sparse_mod.torch.cuda,
        "current_stream",
        lambda device=None: SimpleNamespace(
            synchronize=lambda: events.append("sync") if events is not None else None
        ),
    )
    return fake_aiter


def test_build_populates_decode_only_split_fields(monkeypatch):
    """Decode-only batch: all reqs count as decodes, prefill fields default."""
    builder = _make_builder()
    _patch_build_deps(monkeypatch)

    md = builder.build(
        common_prefix_len=0, common_attn_metadata=_make_common_metadata()
    )

    assert md.num_decodes == 2
    assert md.num_prefills == 0
    assert md.num_decode_tokens == 2
    assert md.prefill_max_seq_len == 0
    assert md.prefill is None


def test_build_populates_mixed_split_fields(monkeypatch):
    """Mixed decode+prefill batch: split is reported, prefill fields stay
    default because this impl always runs the MQA path."""
    builder = _make_builder()
    _patch_build_deps(monkeypatch)

    md = builder.build(
        common_prefix_len=0, common_attn_metadata=_make_mixed_common_metadata()
    )

    assert md.num_decodes == 1
    assert md.num_prefills == 1
    assert md.num_decode_tokens == 1
    assert md.prefill_max_seq_len == 0
    assert md.prefill is None


def _construct_builder(monkeypatch, impl: SimpleNamespace, cache_dtype: str):
    """Drive the real builder __init__ with a stubbed vllm_config and a fake
    aiter module, so the production persistent-metadata selection runs."""
    hf_text_config = SimpleNamespace(
        index_topk=4,
        q_lora_rank=None,
        kv_lora_rank=512,
        qk_nope_head_dim=448,
        qk_rope_head_dim=64,
        v_head_dim=512,
    )
    model_config = SimpleNamespace(
        dtype=torch.bfloat16,
        hf_text_config=hf_text_config,
        max_model_len=64,
        get_num_attention_heads=lambda parallel_config: 16,
        model_arch_config=SimpleNamespace(total_num_attention_heads=16),
    )
    # Real default configs for everything but the model and the layer.
    defaults = VllmConfig()
    defaults.cache_config.cache_dtype = cache_dtype
    defaults.cache_config.block_size = 1
    vllm_config = SimpleNamespace(
        model_config=model_config,
        cache_config=defaults.cache_config,
        parallel_config=defaults.parallel_config,
        scheduler_config=defaults.scheduler_config,
        attention_config=defaults.attention_config,
        speculative_config=None,
        compilation_config=SimpleNamespace(
            static_forward_context={
                "layers.0": SimpleNamespace(
                    impl=impl,
                    kv_cache_dtype=cache_dtype,
                    prefill_backend=None,
                    get_attn_backend=lambda: sparse_mod.ROCMAiterMLASparseBackend,
                )
            }
        ),
    )
    fake_aiter = _FakeAiter("aiter")
    fake_aiter.dtypes = SimpleNamespace(
        bf16=torch.bfloat16,
        fp8=current_platform.fp8_dtype(),
        d_dtypes={"fp8": torch.uint8, "bf16": torch.bfloat16},
    )
    fake_aiter.get_mla_metadata_info_v1 = Mock(
        return_value=tuple((1, torch.int32) for _ in range(6))
    )
    monkeypatch.setitem(sys.modules, "aiter", fake_aiter)
    return sparse_mod.ROCMAiterMLASparseMetadataBuilder(
        SimpleNamespace(block_size=1, dcp_sharded=True),
        ["layers.0"],
        vllm_config,
        torch.device("cpu"),
    )


@pytest.mark.parametrize(
    ("impl_kwargs", "expected"),
    [
        ({}, True),  # ordinary fp8 consumer: persistent metadata
        ({"kv_cache_dtype": "fp8_ds_mla"}, False),  # Triton-only reader
    ],
)
def test_persistent_metadata_selection_via_constructor(
    monkeypatch, impl_kwargs, expected
):
    """fp8_ds_mla reads through aiter's Triton sparse_mla_fwd, which never
    touches the persistent work metadata."""
    fields = dict(sinks=None, use_aiter_sparse_mla=False, kv_cache_dtype="fp8")
    fields.update(impl_kwargs)
    impl = SimpleNamespace(**fields)
    builder = _construct_builder(monkeypatch, impl, impl.kv_cache_dtype)
    assert builder._use_persistent_metadata is expected


def test_fp8_ds_mla_build_skips_persistent_planner_and_sync(monkeypatch):
    """Constructor-selected fp8_ds_mla (Triton) reader: build() must not run
    the persistent planner, its GPU->CPU seq-len copy, or the stream sync."""
    impl = SimpleNamespace(
        sinks=None, use_aiter_sparse_mla=False, kv_cache_dtype="fp8_ds_mla"
    )
    builder = _construct_builder(monkeypatch, impl, "fp8_ds_mla")
    assert not builder._use_persistent_metadata
    events: list[str] = []
    fake_aiter = _patch_build_deps(monkeypatch, events)
    builder._build_req_id_per_token = _cpu_token_to_req  # type: ignore[method-assign]

    md = builder.build(
        common_prefix_len=0, common_attn_metadata=_make_common_metadata()
    )

    fake_aiter.get_mla_metadata_v1.assert_not_called()
    assert events == []
    assert md.work_meta_data is None


def test_build_fills_paged_kv_indptr_tail(monkeypatch):
    """Rows past num_tokens must read as empty: the tail repeats the total."""
    builder = _make_builder()
    _patch_build_deps(monkeypatch)
    monkeypatch.setattr(
        sparse_mod,
        "generate_sparse_seqlen_triton",
        lambda *args, **kwargs: torch.tensor([3, 5], dtype=torch.int32),
    )
    builder.paged_kv_indptr[1:].fill_(-1)

    md = builder.build(
        common_prefix_len=0, common_attn_metadata=_make_common_metadata()
    )

    assert md.paged_kv_indptr.tolist() == [0, 3, 8]
    assert builder.paged_kv_indptr.tolist() == [0, 3, 8, 8, 8, 8, 8, 8, 8]


def test_sink_build_skips_persistent_metadata(monkeypatch):
    builder = _make_builder()
    builder._use_persistent_metadata = False
    fake_aiter = _patch_build_deps(monkeypatch)

    md = builder.build(
        common_prefix_len=0, common_attn_metadata=_make_common_metadata()
    )

    fake_aiter.get_mla_metadata_v1.assert_not_called()
    assert md.work_meta_data is None
    assert md.work_indptr is None
    assert md.work_info_set is None
    assert md.reduce_indptr is None
    assert md.reduce_final_map is None
    assert md.reduce_partial_map is None
    assert builder._prev_metadata_key is None


def test_sparse_persistent_metadata_recomputes_without_host_sync(monkeypatch):
    """The metadata kernel and its consumers share torch's current stream."""
    builder = _make_builder()
    common_metadata = _make_common_metadata()
    events: list[str] = []

    def fake_generate_sparse_seqlen_triton(*args, **kwargs):
        return torch.tensor([1, 2], dtype=torch.int32, device="cpu")

    fake_aiter = _FakeAiter("aiter")

    def fake_get_mla_metadata_v1(*args, **kwargs):
        events.append("metadata")

    fake_get_mla_metadata_v1_mock = Mock(side_effect=fake_get_mla_metadata_v1)
    fake_aiter.get_mla_metadata_v1 = fake_get_mla_metadata_v1_mock
    monkeypatch.setitem(sys.modules, "aiter", fake_aiter)
    monkeypatch.setattr(
        sparse_mod, "generate_sparse_seqlen_triton", fake_generate_sparse_seqlen_triton
    )
    monkeypatch.setattr(
        sparse_mod.torch.cuda,
        "current_stream",
        lambda device=None: SimpleNamespace(synchronize=lambda: events.append("sync")),
    )

    builder.build(common_prefix_len=0, common_attn_metadata=common_metadata)

    assert events == ["metadata"]
    assert fake_get_mla_metadata_v1_mock.call_count == 1
    assert fake_get_mla_metadata_v1_mock.call_args.kwargs["max_split_per_batch"] == 1
    assert fake_get_mla_metadata_v1_mock.call_args.kwargs["dtype_q"] == torch.bfloat16
    assert fake_get_mla_metadata_v1_mock.call_args.kwargs["dtype_kv"] == torch.bfloat16

    events.clear()

    builder.build(common_prefix_len=0, common_attn_metadata=common_metadata)

    assert events == []
    assert fake_get_mla_metadata_v1_mock.call_count == 1


@pytest.mark.parametrize(
    "slack,ub_offset,expect_sync",
    [
        # No spec decode: the upper bound is exact.
        (0, 0, False),
        # Spec decode, context upper bounds (17, 9) minus slack are >= topk (4).
        (2, 2, False),
        # Spec decode, context upper bound 7 minus slack 8 < topk: needs exact.
        (8, 0, True),
        # The lower bound reaches topk exactly, even with in-flight batches.
        (8, 5, False),
        (8, 4, True),
    ],
)
@pytest.mark.parametrize("padded", [False, True])
def test_persistent_metadata_key_from_upper_bound(
    monkeypatch, slack, ub_offset, expect_sync, padded
):
    """The metadata key skips the seq_lens D2H copy when the host upper bound
    provably gives the same key, and matches the exact key either way."""
    syncs: list[str] = []

    @contextlib.contextmanager
    def fake_gpu_sync_allowed():
        syncs.append("sync")
        yield

    _patch_build_deps(monkeypatch)
    monkeypatch.setattr(sparse_mod, "gpu_sync_allowed", fake_gpu_sync_allowed)
    common_metadata = _make_common_metadata()
    if padded:
        starts = torch.tensor([0, 1, 1], dtype=torch.int32)
        common_metadata = replace(
            common_metadata,
            query_start_loc=starts,
            query_start_loc_cpu=starts,
            seq_lens=torch.tensor([8, 8], dtype=torch.int32),
            num_actual_tokens=1,
            slot_mapping=common_metadata.slot_mapping[:1],
        )

    exact = _make_builder()
    exact.build(
        common_prefix_len=0,
        common_attn_metadata=replace(common_metadata, seq_lens_cpu_upper_bound=None),
    )
    assert syncs == ["sync"]
    syncs.clear()

    builder = _make_builder()
    builder._seq_lens_ub_slack = slack
    upper_bound = common_metadata.seq_lens + ub_offset
    if padded:
        upper_bound[-1] = 0
    builder.build(
        common_prefix_len=0,
        common_attn_metadata=replace(
            common_metadata, seq_lens_cpu_upper_bound=upper_bound
        ),
    )

    assert syncs == (["sync"] if expect_sync else [])
    assert builder._prev_metadata_key == exact._prev_metadata_key


@pytest.mark.parametrize("num_reqs", [0, 2])
def test_metadata_key_without_queries_does_not_sync(monkeypatch, num_reqs):
    """Empty and all-padding batches need no device sequence lengths."""
    builder = _make_builder()
    metadata = replace(
        _make_common_metadata(), num_reqs=num_reqs, seq_lens_cpu_upper_bound=None
    )
    monkeypatch.setattr(
        sparse_mod, "gpu_sync_allowed", Mock(side_effect=AssertionError("D2H copy"))
    )
    seq_lens = builder._metadata_key_seq_lens(
        metadata, np.zeros(num_reqs, dtype=np.int32)
    )
    np.testing.assert_array_equal(seq_lens, np.zeros(num_reqs, dtype=np.int32))


@pytest.mark.parametrize("offset", [-1, 0])
def test_build_skips_metadata_aiter_ignores(monkeypatch, offset):
    """At AITER's gfx950 BF16 16-head batch gate, AITER drops persistent
    metadata, so the builder must neither launch it nor read seq_lens."""
    aiter_mla = pytest.importorskip("aiter.mla")
    if not hasattr(aiter_mla, "_use_persistent_mla_decode"):
        pytest.skip("AITER has no persistent MLA decode batch gate")
    max_batch = aiter_mla._MLA_DECODE_PERSISTENT_MAX_BATCH_DEFAULT
    monkeypatch.setattr(aiter_mla, "get_gfx", lambda: "gfx950")
    monkeypatch.setattr(
        aiter_mla, "_persistent_mla_decode_max_batch", lambda: max_batch
    )
    num_tokens = max_batch + offset
    builder = _make_builder(max_num_batched_tokens=num_tokens)
    builder.kv_cache_dtype = "auto"
    fake_aiter = _patch_build_deps(monkeypatch)
    host_reads: list[bool] = []

    @contextlib.contextmanager
    def record_host_read():
        host_reads.append(True)
        yield

    monkeypatch.setattr(sparse_mod, "gpu_sync_allowed", record_host_read)
    query_start_loc = torch.arange(num_tokens + 1, dtype=torch.int32)
    seq_lens = torch.full((num_tokens,), 16, dtype=torch.int32)
    common_metadata = CommonAttentionMetadata(
        query_start_loc=query_start_loc,
        query_start_loc_cpu=query_start_loc,
        seq_lens=seq_lens,
        # No host upper bound, so a persistent build must read seq_lens.
        seq_lens_cpu_upper_bound=None,
        num_reqs=num_tokens,
        num_actual_tokens=num_tokens,
        max_query_len=1,
        max_seq_len=16,
        block_table_tensor=torch.arange(num_tokens * 8, dtype=torch.int32).view(
            num_tokens, 8
        ),
        slot_mapping=torch.arange(num_tokens, dtype=torch.int64),
    )

    md = builder.build(common_prefix_len=0, common_attn_metadata=common_metadata)

    uses_persistent = num_tokens < max_batch
    assert fake_aiter.get_mla_metadata_v1.called == uses_persistent
    assert bool(host_reads) == uses_persistent
    assert (md.work_meta_data is not None) == uses_persistent


def test_dense_prefill_builds_sparse_metadata_for_decode_subset(monkeypatch):
    """Dense prefill must exclude prefill tokens from AITER sparse metadata.

    A mixed batch is routed as sparse MQA for its leading decode requests and
    dense MHA for its trailing short prefill requests.  The AITER metadata
    buffers therefore must describe only the decode subset; including prefill
    tokens would mismatch the query passed to `forward_mqa`.
    """
    builder = _make_builder()
    builder.vllm_config = SimpleNamespace(
        attention_config=SimpleNamespace(sparse_mla_force_mqa=False),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
    )

    query_start_loc = torch.tensor([0, 1, 5], dtype=torch.int32)
    seq_lens = torch.tensor([16, 4], dtype=torch.int32)
    common_metadata = SimpleNamespace(
        query_start_loc=query_start_loc,
        query_start_loc_cpu=query_start_loc,
        seq_lens=seq_lens,
        seq_lens_cpu=seq_lens,
        seq_lens_cpu_upper_bound=seq_lens,
        max_query_len=4,
        max_seq_len=16,
    )
    metadata = sparse_mod.ROCMAiterMLASparseMetadata(
        num_reqs=2,
        max_query_len=4,
        max_seq_len=16,
        num_actual_tokens=5,
        query_start_loc=query_start_loc,
        slot_mapping=torch.arange(5),
        block_table=torch.arange(16, dtype=torch.int32).view(2, 8),
        req_id_per_token=torch.tensor([0, 1, 1, 1, 1], dtype=torch.int32),
        topk_tokens=4,
        num_decodes=1,
        num_prefills=1,
        num_decode_tokens=1,
        seq_lens=seq_lens,
        prefill_max_seq_len=4,
        prefill=SimpleNamespace(route=SparseMLAPrefillRoute.DENSE_MHA),
    )

    monkeypatch.setattr(
        sparse_mod.SparseMLACommonMetadataBuilder,
        "build",
        lambda *args, **kwargs: metadata,
    )
    sparse_call: dict[str, torch.Tensor] = {}

    def fake_generate_sparse_seqlen(
        sparse_seq_lens, sparse_query_start_loc, topk, num_tokens, max_q
    ):
        sparse_call.update(
            query_lens=torch.diff(sparse_query_start_loc),
            seq_lens=sparse_seq_lens.clone(),
            query_start_loc=sparse_query_start_loc.clone(),
            num_tokens=num_tokens,
        )
        return torch.ones(num_tokens, dtype=torch.int32)

    monkeypatch.setattr(
        sparse_mod, "generate_sparse_seqlen_triton", fake_generate_sparse_seqlen
    )
    fake_aiter = _FakeAiter("aiter")
    fake_aiter.get_mla_metadata_v1 = Mock()
    monkeypatch.setitem(sys.modules, "aiter", fake_aiter)
    monkeypatch.setattr(
        sparse_mod.torch.cuda,
        "current_stream",
        lambda device=None: SimpleNamespace(synchronize=lambda: None),
    )

    result = builder.build(0, common_metadata)

    assert result.prefill is metadata.prefill
    assert result.num_prefills == 1
    assert result.req_id_per_token.tolist() == [0]
    assert result.qo_indptr.numel() == 2
    assert result.paged_kv_indptr.numel() == 2
    assert sparse_call["num_tokens"] == 1
    assert sparse_call["query_lens"].tolist() == [1]
    assert sparse_call["seq_lens"].tolist() == [16]
    assert sparse_call["query_start_loc"].tolist() == [0, 1]


def test_long_prefill_shares_full_sparse_metadata_with_decode(monkeypatch):
    """A prefill longer than top-k must remain in shared sparse metadata.

    Dense MHA is only selected when the prefill sequence fits within the
    sparse top-k window.  Once it exceeds that window, both decode and prefill
    are handled by sparse MQA, so every query token must be represented by the
    same sparse paging metadata.
    """
    builder = _make_builder()
    builder.vllm_config = SimpleNamespace(
        attention_config=SimpleNamespace(sparse_mla_force_mqa=False),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
    )

    # One decode token followed by a five-token prefill.  topk_tokens is four,
    # so the prefill must not be split onto the dense-MHA path.
    query_start_loc = torch.tensor([0, 1, 6], dtype=torch.int32)
    seq_lens = torch.tensor([16, 5], dtype=torch.int32)
    common_metadata = SimpleNamespace(
        query_start_loc=query_start_loc,
        query_start_loc_cpu=query_start_loc,
        seq_lens=seq_lens,
        seq_lens_cpu=seq_lens,
        seq_lens_cpu_upper_bound=seq_lens,
        max_query_len=5,
        max_seq_len=16,
    )
    metadata = sparse_mod.ROCMAiterMLASparseMetadata(
        num_reqs=2,
        max_query_len=5,
        max_seq_len=16,
        num_actual_tokens=6,
        query_start_loc=query_start_loc,
        slot_mapping=torch.arange(6),
        block_table=torch.arange(16, dtype=torch.int32).view(2, 8),
        req_id_per_token=torch.tensor([0, 1, 1, 1, 1, 1], dtype=torch.int32),
        topk_tokens=4,
        num_decodes=1,
        num_prefills=1,
        num_decode_tokens=1,
        seq_lens=seq_lens,
        prefill_max_seq_len=5,
        prefill=SimpleNamespace(route=SparseMLAPrefillRoute.SPARSE_MQA),
    )

    monkeypatch.setattr(
        sparse_mod.SparseMLACommonMetadataBuilder,
        "build",
        lambda *args, **kwargs: metadata,
    )
    sparse_call: dict[str, torch.Tensor] = {}

    def fake_generate_sparse_seqlen(
        sparse_seq_lens, sparse_query_start_loc, topk, num_tokens, max_q
    ):
        sparse_call.update(
            query_lens=torch.diff(sparse_query_start_loc),
            seq_lens=sparse_seq_lens.clone(),
            query_start_loc=sparse_query_start_loc.clone(),
            num_tokens=num_tokens,
        )
        return torch.ones(num_tokens, dtype=torch.int32)

    monkeypatch.setattr(
        sparse_mod, "generate_sparse_seqlen_triton", fake_generate_sparse_seqlen
    )
    fake_aiter = _FakeAiter("aiter")
    get_persistent_metadata = Mock()
    fake_aiter.get_mla_metadata_v1 = get_persistent_metadata
    monkeypatch.setitem(sys.modules, "aiter", fake_aiter)
    monkeypatch.setattr(
        sparse_mod.torch.cuda,
        "current_stream",
        lambda device=None: SimpleNamespace(synchronize=lambda: None),
    )

    result = builder.build(0, common_metadata)

    assert result.num_decodes == 1
    assert result.num_prefills == 1
    assert result.req_id_per_token.tolist() == [0, 1, 1, 1, 1, 1]
    assert result.qo_indptr.numel() == 7
    assert result.paged_kv_indptr.numel() == 7
    assert result.paged_kv_indices.numel() == 6 * result.topk_tokens
    assert sparse_call["num_tokens"] == 6
    assert sparse_call["query_lens"].tolist() == [1, 5]
    assert sparse_call["seq_lens"].tolist() == [16, 5]
    assert sparse_call["query_start_loc"].tolist() == [0, 1, 6]
    get_persistent_metadata.assert_called_once()
    assert result.work_meta_data is builder._mla_work_meta_data
    assert result.reduce_indptr is builder._mla_reduce_indptr


def test_forward_mqa_slices_full_batch_metadata_to_query_tokens(monkeypatch):
    """The sparse kernel inputs must have the same token extent as its query.

    In a mixed dense-prefill batch, `forward_mqa` receives only decode query
    tokens while some metadata buffers may represent the full batch.  This
    guards the slicing that prevents the index conversion from writing beyond
    the decode-sized output.
    """
    impl = sparse_mod.ROCMAiterMLASparseImpl.__new__(sparse_mod.ROCMAiterMLASparseImpl)
    impl.kv_cache_dtype = "auto"
    impl.num_heads = 4
    impl.topk_indices_buffer = torch.arange(48, dtype=torch.int32).view(12, 4)
    impl.owns_indexer = True
    impl.index_epoch = 0
    impl.dcp_world_size = 1
    expected_output = torch.zeros(2, 4, 512, dtype=torch.bfloat16)
    forward_mla = Mock(return_value=(expected_output, None))
    monkeypatch.setattr(impl, "_forward_mla", forward_mla)

    metadata = SimpleNamespace(
        req_id_per_token=torch.tensor([0, 1] + [2] * 5 + [3] * 5, dtype=torch.int32),
        block_table=torch.arange(40, dtype=torch.int32).view(4, 10),
        paged_kv_indptr=torch.arange(3, dtype=torch.int32),
        paged_kv_indices=torch.zeros(8, dtype=torch.int32),
        block_size=1,
        topk_tokens=4,
        topk_start=0,
    )
    query = torch.zeros(2, 4, 576, dtype=torch.bfloat16)
    captured = {}

    def fake_convert(req_ids, block_table, token_indices, *args, **kwargs):
        captured["req_ids"] = req_ids.clone()
        captured["token_indices"] = token_indices.clone()

    monkeypatch.setattr(
        sparse_mod, "triton_convert_req_index_to_global_index", fake_convert
    )
    monkeypatch.setattr(
        sparse_mod.AiterMLAHelper, "get_mla_padded_q", lambda num_heads, q: q
    )

    output, lse = impl.forward_mqa(
        query,
        torch.zeros(1, 1, 576, dtype=torch.bfloat16),
        metadata,
        SimpleNamespace(),
    )

    assert output is expected_output
    assert lse is None
    assert captured["req_ids"].tolist() == [0, 1]
    assert captured["token_indices"].shape == (2, 4)
    forward_mla.assert_called_once()


@pytest.mark.parametrize("kv_cache_dtype", ["auto", "fp8"])
def test_forward_mqa_slices_decode_subset_for_bf16_and_fp8(monkeypatch, kv_cache_dtype):
    """Both cache dtypes must slice mixed-batch metadata to decode queries."""
    impl = sparse_mod.ROCMAiterMLASparseImpl.__new__(sparse_mod.ROCMAiterMLASparseImpl)
    impl.kv_cache_dtype = kv_cache_dtype
    impl.num_heads = 4
    impl.topk_indices_buffer = torch.arange(48, dtype=torch.int32).view(12, 4)
    impl.owns_indexer = True
    impl.index_epoch = 0
    impl.dcp_world_size = 1
    expected_output = torch.zeros(2, 4, 512, dtype=torch.bfloat16)
    forward_mla = Mock(return_value=(expected_output, None))
    monkeypatch.setattr(impl, "_forward_mla", forward_mla)

    metadata = SimpleNamespace(
        req_id_per_token=torch.tensor([0, 1] + [2] * 5 + [3] * 5, dtype=torch.int32),
        block_table=torch.arange(40, dtype=torch.int32).view(4, 10),
        paged_kv_indptr=torch.arange(3, dtype=torch.int32),
        paged_kv_indices=torch.zeros(8, dtype=torch.int32),
        block_size=1,
        topk_tokens=4,
        topk_start=0,
    )
    query = torch.zeros(2, 4, 576, dtype=torch.bfloat16)
    kv_cache = torch.zeros(1, 1, 576, dtype=torch.uint8)
    captured = {}

    def fake_convert(req_ids, block_table, token_indices, *args, **kwargs):
        captured["req_ids"] = req_ids.clone()
        captured["token_indices"] = token_indices.clone()

    monkeypatch.setattr(
        sparse_mod, "triton_convert_req_index_to_global_index", fake_convert
    )
    monkeypatch.setattr(
        sparse_mod.AiterMLAHelper, "get_mla_padded_q", lambda num_heads, q: q
    )
    if kv_cache_dtype == "fp8":
        fp8_dtype = current_platform.fp8_dtype()
        monkeypatch.setattr(
            sparse_mod.ops,
            "scaled_fp8_quant",
            lambda q, scale: (q.to(fp8_dtype), None),
        )

    output, lse = impl.forward_mqa(
        query,
        kv_cache,
        metadata,
        SimpleNamespace(_q_scale=torch.tensor(1.0)),
    )

    assert output is expected_output
    assert lse is None
    assert captured["req_ids"].tolist() == [0, 1]
    assert captured["token_indices"].shape == (2, 4)


@pytest.mark.parametrize(
    ("gfx942", "num_heads"), [(True, 128), (False, 32), (False, 64), (False, 128)]
)
@pytest.mark.parametrize("kv_cache_dtype", ["auto", "fp8"])
@pytest.mark.parametrize("length_relation", ["short", "long"])
@pytest.mark.parametrize("workload", ["prefill", "mixed", "decode"])
def test_sparse_metadata_workload_length_dtype_matrix(
    monkeypatch, workload, length_relation, kv_cache_dtype, gfx942, num_heads
):
    """Cover routing and persistent metadata across the ROCm support matrix.

    The matrix crosses pure prefill, mixed prefill/decode, and decode-only
    workloads with sequence lengths below/above top-k and BF16/FP8 KV cache.
    Only gfx942 drops persistent metadata for long BF16 prefills (Triton).
    """
    monkeypatch.setattr("vllm.platforms.rocm.on_gfx942", lambda: gfx942)
    builder = _make_builder()
    builder._num_attention_heads = num_heads
    builder.vllm_config = SimpleNamespace(
        attention_config=SimpleNamespace(sparse_mla_force_mqa=False),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
    )
    if kv_cache_dtype == "fp8":
        builder._mla_q_dtype = current_platform.fp8_dtype()
        builder._mla_kv_dtype = current_platform.fp8_dtype()

    is_long = length_relation == "long"
    prefill_len = 5 if is_long else 3
    decode_seq_len = 8 if is_long else 3
    if workload == "prefill":
        query_lens = [prefill_len]
        seq_lens_list = [prefill_len]
        num_decodes, num_prefills = 0, 1
    elif workload == "mixed":
        query_lens = [1, prefill_len]
        seq_lens_list = [decode_seq_len, prefill_len]
        num_decodes, num_prefills = 1, 1
    else:
        query_lens = [1, 1]
        seq_lens_list = [decode_seq_len, decode_seq_len + 1]
        num_decodes, num_prefills = 2, 0

    query_start_loc = torch.tensor(
        [0, *torch.tensor(query_lens).cumsum(0).tolist()], dtype=torch.int32
    )
    seq_lens = torch.tensor(seq_lens_list, dtype=torch.int32)
    num_tokens = sum(query_lens)
    common_metadata = SimpleNamespace(
        query_start_loc=query_start_loc,
        query_start_loc_cpu=query_start_loc,
        seq_lens=seq_lens,
        seq_lens_cpu=seq_lens,
        seq_lens_cpu_upper_bound=seq_lens,
        max_query_len=max(query_lens),
        max_seq_len=max(seq_lens_list),
    )
    metadata = sparse_mod.ROCMAiterMLASparseMetadata(
        num_reqs=len(query_lens),
        max_query_len=max(query_lens),
        max_seq_len=max(seq_lens_list),
        num_actual_tokens=num_tokens,
        query_start_loc=query_start_loc,
        slot_mapping=torch.arange(num_tokens),
        block_table=torch.arange(len(query_lens) * 8, dtype=torch.int32).view(
            len(query_lens), 8
        ),
        req_id_per_token=torch.repeat_interleave(
            torch.arange(len(query_lens), dtype=torch.int32),
            torch.tensor(query_lens),
        ),
        topk_tokens=4,
        num_decodes=num_decodes,
        num_prefills=num_prefills,
        num_decode_tokens=num_decodes,
        seq_lens=seq_lens,
        prefill_max_seq_len=prefill_len if num_prefills else 0,
        prefill=(
            SimpleNamespace(
                route=SparseMLAPrefillRoute.SPARSE_MQA
                if is_long
                else SparseMLAPrefillRoute.DENSE_MHA
            )
            if num_prefills
            else None
        ),
    )
    monkeypatch.setattr(
        sparse_mod.SparseMLACommonMetadataBuilder,
        "build",
        lambda *args, **kwargs: metadata,
    )
    monkeypatch.setattr(
        sparse_mod,
        "generate_sparse_seqlen_triton",
        lambda *args, **kwargs: torch.ones(args[3], dtype=torch.int32),
    )
    get_persistent_metadata = Mock()
    fake_aiter = _FakeAiter("aiter")
    fake_aiter.get_mla_metadata_v1 = get_persistent_metadata
    monkeypatch.setitem(sys.modules, "aiter", fake_aiter)
    monkeypatch.setattr(
        sparse_mod.torch.cuda,
        "current_stream",
        lambda device=None: SimpleNamespace(synchronize=lambda: None),
    )

    result = builder.build(0, common_metadata)

    uses_dense_prefill = workload in ("prefill", "mixed") and not is_long
    expected_sparse_tokens = num_decodes if uses_dense_prefill else num_tokens
    assert result.req_id_per_token.numel() == expected_sparse_tokens
    assert result.qo_indptr.numel() == expected_sparse_tokens + 1
    assert result.paged_kv_indptr.numel() == expected_sparse_tokens + 1

    uses_fallback = (
        gfx942 and workload == "prefill" and is_long and kv_cache_dtype == "auto"
    )
    if expected_sparse_tokens == 0 or uses_fallback:
        get_persistent_metadata.assert_not_called()
    else:
        get_persistent_metadata.assert_called_once()
    if uses_fallback or expected_sparse_tokens == 0:
        assert result.work_meta_data is None
        assert result.reduce_indptr is None
    else:
        assert result.work_meta_data is builder._mla_work_meta_data
        assert result.reduce_indptr is builder._mla_reduce_indptr


def test_padding_only_batch_rebuilds_persistent_metadata(monkeypatch):
    """A PCP rank that owns no decode request replays the FULL graph on padding
    rows only. The schedule must still be rebuilt, as one empty row, otherwise
    the replay runs the previous step's work plan."""
    builder = _make_builder()
    fake_aiter = _patch_build_deps(monkeypatch)
    query_start_loc = torch.zeros(3, dtype=torch.int32)
    seq_lens = torch.zeros(2, dtype=torch.int32)
    common_metadata = CommonAttentionMetadata(
        query_start_loc=query_start_loc,
        query_start_loc_cpu=query_start_loc,
        seq_lens=seq_lens,
        seq_lens_cpu_upper_bound=seq_lens,
        num_reqs=2,
        num_actual_tokens=2,
        max_query_len=0,
        max_seq_len=0,
        block_table_tensor=torch.zeros((2, 8), dtype=torch.int32),
        slot_mapping=torch.full((2,), -1, dtype=torch.int64),
    )

    md = builder.build(common_prefix_len=0, common_attn_metadata=common_metadata)

    args = fake_aiter.get_mla_metadata_v1.call_args.args
    assert args[0].tolist() == [0, 1]
    assert args[1].tolist() == [0, 0]
    assert args[2].tolist() == [1]
    assert md.work_meta_data is builder._mla_work_meta_data
