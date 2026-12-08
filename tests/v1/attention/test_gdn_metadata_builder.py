# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for GDNAttentionBackend.prepare() — specifically the
reclassification of non-spec decodes as prefills when spec decodes exist.
Covers the fix for https://github.com/vllm-project/vllm/issues/34845.
"""

from dataclasses import dataclass
from typing import Any

import pytest
import torch

from tests.v1.attention.utils import (
    BatchSpec,
    create_common_attn_metadata,
    create_vllm_config,
    register_mamba_layers,
)
from vllm._aiter_ops import rocm_aiter_ops
from vllm.config import SpeculativeConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.model_executor.layers.mamba.checkpoint import MambaPrefillCheckpointMetadata
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.attention.backends.gdn_attn import (
    _STEP_FIELDS,
    GDNAttentionBackend,
    build_flashinfer_kda_checkpoint_plan,
    plan_flashinfer_checkpoints,
)
from vllm.v1.attention.backends.utils import mamba_get_block_table_tensor
from vllm.v1.kv_cache_interface import MambaSpec

BLOCK_SIZE = 16
DEVICE = torch.device("cpu")


def make_gdn_step_state(**fields: Any) -> GDNAttentionBackend:
    """A `GDNAttentionBackend` holding only `fields` as its step state (others
    None), for layer and kernel tests that need no real `prepare`."""
    state = object.__new__(GDNAttentionBackend)
    state.__dict__.update(dict.fromkeys(_STEP_FIELDS), replayssm_align_block_size=0)
    for name, value in fields.items():
        assert name in _STEP_FIELDS, name
        setattr(state, name, value)
    return state


@dataclass(slots=True)
class GDNBuildTestCase:
    """Specification for a GDN backend classification test."""

    seq_lens: list[int]
    query_lens: list[int]
    num_decode_draft_tokens: list[int] | None  # None = no spec config
    num_speculative_tokens: int
    expected_num_decodes: int
    expected_num_prefills: int
    expected_num_prefill_tokens: int
    expected_num_spec_decodes: int


GDN_BUILD_TEST_CASES = {
    # The original #34845 crash: non-spec query_len=1 + spec decode
    "mixed_decode_and_spec_decode": GDNBuildTestCase(
        seq_lens=[65, 20],
        query_lens=[1, 3],
        num_decode_draft_tokens=[-1, 2],
        num_speculative_tokens=2,
        expected_num_decodes=0,
        expected_num_prefills=1,
        expected_num_prefill_tokens=1,
        expected_num_spec_decodes=1,
    ),
    # All requests are spec decodes — no reclassification needed
    "pure_spec_decode": GDNBuildTestCase(
        seq_lens=[50, 30],
        query_lens=[3, 3],
        num_decode_draft_tokens=[2, 2],
        num_speculative_tokens=2,
        expected_num_decodes=0,
        expected_num_prefills=0,
        expected_num_prefill_tokens=0,
        expected_num_spec_decodes=2,
    ),
    # Padded (CUDA graph) sequences trail the spec decodes
    "pure_spec_decode_with_padding": GDNBuildTestCase(
        seq_lens=[50, 30, 16],
        query_lens=[3, 3, 0],
        num_decode_draft_tokens=[2, 2, -1],
        num_speculative_tokens=2,
        expected_num_decodes=0,
        expected_num_prefills=0,
        expected_num_prefill_tokens=0,
        expected_num_spec_decodes=2,
    ),
    # No speculative config at all — standard decode path
    "pure_regular_decode": GDNBuildTestCase(
        seq_lens=[40, 30, 20],
        query_lens=[1, 1, 1],
        num_decode_draft_tokens=None,
        num_speculative_tokens=0,
        expected_num_decodes=3,
        expected_num_prefills=0,
        expected_num_prefill_tokens=0,
        expected_num_spec_decodes=0,
    ),
    # No speculative config, decode alongside prefill
    "regular_decode_with_prefill": GDNBuildTestCase(
        seq_lens=[40, 100],
        query_lens=[1, 50],
        num_decode_draft_tokens=None,
        num_speculative_tokens=0,
        expected_num_decodes=1,
        expected_num_prefills=1,
        expected_num_prefill_tokens=50,
        expected_num_spec_decodes=0,
    ),
    # Multi-token prefill alongside spec decode — no decode to reclassify
    "spec_decode_with_real_prefill": GDNBuildTestCase(
        seq_lens=[100, 20],
        query_lens=[50, 3],
        num_decode_draft_tokens=[-1, 2],
        num_speculative_tokens=2,
        expected_num_decodes=0,
        expected_num_prefills=1,
        expected_num_prefill_tokens=50,
        expected_num_spec_decodes=1,
    ),
    # All three types in one batch — decode gets reclassified
    "prefill_decode_and_spec_decode": GDNBuildTestCase(
        seq_lens=[100, 65, 20],
        query_lens=[50, 1, 3],
        num_decode_draft_tokens=[-1, -1, 2],
        num_speculative_tokens=2,
        expected_num_decodes=0,
        expected_num_prefills=2,
        expected_num_prefill_tokens=51,
        expected_num_spec_decodes=1,
    ),
    # Multiple non-spec query_len=1 requests all reclassified
    "multiple_decodes_reclassified": GDNBuildTestCase(
        seq_lens=[40, 50, 60, 20],
        query_lens=[1, 1, 1, 3],
        num_decode_draft_tokens=[-1, -1, -1, 2],
        num_speculative_tokens=2,
        expected_num_decodes=0,
        expected_num_prefills=3,
        expected_num_prefill_tokens=3,
        expected_num_spec_decodes=1,
    ),
    # Zero-length padded sequence excluded from counts
    "zero_length_padding_with_spec": GDNBuildTestCase(
        seq_lens=[16, 65, 20],
        query_lens=[0, 1, 3],
        num_decode_draft_tokens=[-1, -1, 2],
        num_speculative_tokens=2,
        expected_num_decodes=0,
        expected_num_prefills=1,
        expected_num_prefill_tokens=1,
        expected_num_spec_decodes=1,
    ),
}


def _create_gdn_backend(
    num_speculative_tokens: int = 0,
    full_cuda_graph: bool = False,
    adaptive_verification: bool = False,
) -> GDNAttentionBackend:
    """Create a GDNAttentionBackend with minimal config."""
    vllm_config = create_vllm_config(
        model_name="Qwen/Qwen3.5-0.8B",
        block_size=BLOCK_SIZE,
    )
    vllm_config.compilation_config.cudagraph_mode = (
        CUDAGraphMode.FULL_AND_PIECEWISE if full_cuda_graph else CUDAGraphMode.NONE
    )
    if num_speculative_tokens > 0:
        vllm_config.speculative_config = SpeculativeConfig(
            method="ngram",
            num_speculative_tokens=num_speculative_tokens,
            enable_adaptive_verification=adaptive_verification,
        )
    mamba_spec = MambaSpec(
        block_size=BLOCK_SIZE,
        shapes=((16, 64),),
        dtypes=(torch.float16,),
    )
    return GDNAttentionBackend(
        kv_cache_spec=mamba_spec,
        layer_names=["layer.0"],
        vllm_config=vllm_config,
        device=DEVICE,
    )


def _common_attn_metadata(
    backend: GDNAttentionBackend, batch_spec: BatchSpec
) -> CommonAttentionMetadata:
    """Common metadata whose block table also holds each request's draft-token
    state blocks, as the runner's block table does."""
    common = create_common_attn_metadata(batch_spec, BLOCK_SIZE, DEVICE)
    block_table = common.block_table_tensor
    num_reqs, num_extra = block_table.shape[0], backend.num_speculative_blocks
    extra = (
        block_table.max()
        + 1
        + torch.arange(
            num_reqs * num_extra, dtype=block_table.dtype, device=DEVICE
        ).view(num_reqs, num_extra)
    )
    return common.replace(block_table_tensor=torch.cat([block_table, extra], dim=1))


def _prepare(
    backend: GDNAttentionBackend, common: CommonAttentionMetadata, **kwargs
) -> GDNAttentionBackend:
    backend.prepare(common, **kwargs)
    return backend


def _build(
    backend: GDNAttentionBackend,
    batch_spec: BatchSpec,
    num_decode_draft_tokens: list[int] | None = None,
    block_table: torch.Tensor | None = None,
    aligned_state_indices: torch.Tensor | None = None,
) -> GDNAttentionBackend:
    """Prepare the GDN backend, optionally with spec-decode kwargs."""
    common = _common_attn_metadata(backend, batch_spec)
    if block_table is not None:
        common = common.replace(block_table_tensor=block_table)
    kwargs: dict = {"aligned_state_indices": aligned_state_indices}
    if num_decode_draft_tokens is not None:
        kwargs["num_decode_draft_tokens_cpu"] = torch.tensor(
            num_decode_draft_tokens, dtype=torch.int32
        )
        kwargs["num_accepted_tokens"] = torch.ones(
            batch_spec.batch_size, dtype=torch.int32, device=DEVICE
        )
    return _prepare(backend, common, **kwargs)


@pytest.mark.parametrize(
    "test_case", GDN_BUILD_TEST_CASES.values(), ids=GDN_BUILD_TEST_CASES.keys()
)
def test_gdn_build_classification(test_case: GDNBuildTestCase):
    """Test that the GDN backend classifies requests correctly."""
    backend = _create_gdn_backend(test_case.num_speculative_tokens)
    batch = BatchSpec(seq_lens=test_case.seq_lens, query_lens=test_case.query_lens)
    meta = _build(backend, batch, test_case.num_decode_draft_tokens)

    assert meta.num_decodes == test_case.expected_num_decodes
    assert meta.num_prefills == test_case.expected_num_prefills
    assert meta.num_prefill_tokens == test_case.expected_num_prefill_tokens
    assert meta.num_spec_decodes == test_case.expected_num_spec_decodes
    if meta.spec_state_indices_tensor is not None:
        assert len(meta.spec_state_indices_tensor) == meta.num_spec_decodes


@pytest.mark.parametrize("enable_prefix_caching", [False, True])
@pytest.mark.parametrize("full_cuda_graph", [False, True])
@pytest.mark.parametrize(
    "test_case", GDN_BUILD_TEST_CASES.values(), ids=GDN_BUILD_TEST_CASES.keys()
)
def test_prepare_from_matches_prepare(
    test_case: GDNBuildTestCase, full_cuda_graph: bool, enable_prefix_caching: bool
):
    """prepare_from() on another group's state matches prepare()."""
    batch = BatchSpec(seq_lens=test_case.seq_lens, query_lens=test_case.query_lens)
    src, dst, ref = (
        _create_gdn_backend(test_case.num_speculative_tokens, full_cuda_graph)
        for _ in range(3)
    )
    for backend in (src, dst, ref):
        backend.vllm_config.cache_config.enable_prefix_caching = enable_prefix_caching
    common = _common_attn_metadata(ref, batch)
    aligned = None
    if enable_prefix_caching:
        # MRV2 precomputes these for every Mamba group each step.
        aligned = mamba_get_block_table_tensor(
            common.block_table_tensor,
            common.seq_lens,
            ref.kv_cache_spec,
            True,
            ref.num_speculative_blocks,
        )
    draft_tokens = test_case.num_decode_draft_tokens
    expected = _build(ref, batch, draft_tokens, common.block_table_tensor, aligned)
    source = _build(src, batch, draft_tokens)
    fields = (
        "spec_state_indices_tensor",
        "non_spec_state_indices_tensor",
        "prefill_state_indices",
    )
    source_indices = [getattr(source, f) for f in fields]
    source_indices = [t if t is None else t.clone() for t in source_indices]
    dst.prepare_from(
        source,
        common.block_table_tensor,
        common.slot_mapping,
        aligned_state_indices=aligned,
    )

    for field, source_index in zip(fields, source_indices):
        actual = getattr(dst, field)
        torch.testing.assert_close(actual, getattr(expected, field))
        # The source group's indices are untouched.
        torch.testing.assert_close(getattr(source, field), source_index)
        # FULL graph state indices land in this group's own buffers.
        if full_cuda_graph and dst.num_prefills == 0 and actual is not None:
            assert actual.data_ptr() == getattr(dst, f"_{field}_buf").data_ptr()


def test_has_initial_state_after_reclassification():
    """After reclassification, num_prefills > 0 so the prefill kernel path
    should compute has_initial_state. For the reclassified request with
    context_lens > 0, the corresponding entry must be True."""
    backend = _create_gdn_backend(num_speculative_tokens=2)
    batch = BatchSpec(seq_lens=[65, 20], query_lens=[1, 3])
    meta = _build(backend, batch, num_decode_draft_tokens=[-1, 2])

    assert meta.num_prefills > 0, "reclassification should produce prefills"
    assert meta.has_initial_state is not None
    # req0 has context_lens = 65 - 1 = 64 > 0, so has_initial_state[0] = True
    assert meta.has_initial_state[0].item() is True


def test_full_cudagraph_spec_metadata_uses_request_count():
    """FULL cudagraph token padding must not pad request-indexed metadata."""
    num_speculative_tokens = 3
    backend = _create_gdn_backend(
        num_speculative_tokens=num_speculative_tokens,
        full_cuda_graph=True,
    )
    batch = BatchSpec(seq_lens=[80, 96], query_lens=[4, 4])
    meta = _build(backend, batch, num_decode_draft_tokens=[3, 3])

    assert meta.num_spec_decodes == batch.batch_size
    assert meta.num_spec_decode_tokens == batch.compute_num_tokens()
    assert meta.spec_state_indices_tensor is not None
    assert meta.spec_state_indices_tensor.shape == (
        batch.batch_size,
        num_speculative_tokens + 1,
    )
    assert meta.spec_sequence_masks is not None
    assert meta.spec_sequence_masks.shape == (batch.batch_size,)
    assert meta.spec_query_start_loc is not None
    assert meta.spec_query_start_loc.shape == (batch.batch_size + 1,)
    assert meta.num_accepted_tokens is not None
    assert meta.num_accepted_tokens.shape == (batch.batch_size,)


@pytest.mark.parametrize("num_speculative_tokens", [3, 15])
def test_adaptive_verification_uses_device_query_boundaries(
    num_speculative_tokens: int,
):
    """GDN keeps the CPU batch plan while executing the GPU's ragged plan."""
    backend = _create_gdn_backend(
        num_speculative_tokens=num_speculative_tokens,
        adaptive_verification=True,
    )
    batch = BatchSpec(seq_lens=[80, 96, 112], query_lens=[3, 3, 3])
    common = _common_attn_metadata(backend, batch)
    device_query_start_loc = torch.tensor([0, 1, 5, 9], dtype=torch.int32)
    common = common.replace(query_start_loc=device_query_start_loc)

    meta = _prepare(
        backend,
        common,
        num_accepted_tokens=torch.ones(3, dtype=torch.int32),
        num_decode_draft_tokens_cpu=torch.tensor([2, 2, 2], dtype=torch.int32),
    )

    assert GDNAttentionBackend.supports_device_cpu_query_lens_mismatch()
    assert backend.get_varlen_cudagraph_max_query_len() == num_speculative_tokens + 1
    torch.testing.assert_close(meta.spec_query_start_loc, device_query_start_loc)
    assert meta.num_spec_decode_tokens == 9
    assert meta.num_spec_decodes == 3
    assert meta.uniform_spec_sequence_length is None


def test_adaptive_cudagraph_capture_uses_spec_decode_path():
    """A varlen graph captured as one-token rows must replay multi-token rows."""
    backend = _create_gdn_backend(
        num_speculative_tokens=3,
        full_cuda_graph=True,
        adaptive_verification=True,
    )
    # Varlen graph capture maximizes the request count, so a four-token graph
    # is captured as four one-token dummy rows. At replay it may instead hold
    # one four-token speculative row. Capture must therefore freeze the
    # speculative path, whose padded rows can also process one-token decodes.
    batch = BatchSpec(seq_lens=[1, 1, 1, 1], query_lens=[1, 1, 1, 1])
    common = _common_attn_metadata(backend, batch)

    meta = _prepare(backend, common, for_cudagraph_capture=True)

    assert meta.num_spec_decodes == 4
    assert meta.num_decodes == 0
    assert meta.spec_query_start_loc is not None
    assert meta.spec_sequence_masks_cpu is not None
    assert meta.spec_sequence_masks_cpu.device.type == "cpu"
    torch.testing.assert_close(meta.spec_query_start_loc, common.query_start_loc)


def _build_non_spec(
    batch: BatchSpec,
    is_prefilling: list[bool] | None,
    full_cuda_graph: bool = False,
):
    common_attn_metadata = create_common_attn_metadata(
        batch, BLOCK_SIZE, DEVICE
    ).replace(
        is_prefilling=None
        if is_prefilling is None
        else torch.tensor(is_prefilling, dtype=torch.bool)
    )
    backend = _create_gdn_backend(full_cuda_graph=full_cuda_graph)
    return backend, common_attn_metadata, _prepare(backend, common_attn_metadata)


@pytest.mark.parametrize(
    ("seq_len", "query_len", "is_prefilling", "num_prefills"),
    [
        pytest.param(1, 1, True, 1, id="first-chunk"),
        pytest.param(65, 1, True, 0, id="resumed-chunk"),
        pytest.param(0, 0, True, 0, id="padding"),
        pytest.param(1, 1, None, 0, id="missing-prefill-flag"),
    ],
)
def test_one_token_chunk_classification(
    seq_len: int,
    query_len: int,
    is_prefilling: bool | None,
    num_prefills: int,
):
    """Only a real first chunk with a prefill flag needs state initialization."""
    _, _, meta = _build_non_spec(
        BatchSpec(seq_lens=[100, seq_len], query_lens=[1, query_len]),
        is_prefilling=None if is_prefilling is None else [False, is_prefilling],
    )

    assert meta.num_prefills == num_prefills
    assert meta.num_decodes == 2 - num_prefills
    assert meta.num_prefill_tokens == num_prefills
    assert meta.num_decode_tokens == 1 + query_len - num_prefills
    if num_prefills:
        assert meta.has_initial_state is not None
        assert meta.has_initial_state.tolist() == [True, False]
    else:
        assert meta.has_initial_state is None


def test_one_token_first_chunk_excludes_padding():
    """Neither padding requests nor padding tokens count as prefill work."""
    common = create_common_attn_metadata(
        BatchSpec(seq_lens=[100, 1, 0, 0], query_lens=[1, 1, 0, 0]),
        BLOCK_SIZE,
        DEVICE,
    ).replace(
        is_prefilling=torch.tensor([False, True, False, False], dtype=torch.bool),
        num_actual_tokens=4,
    )
    meta = _prepare(_create_gdn_backend(), common)

    assert meta.num_decodes == 1
    assert meta.num_prefills == 1
    assert meta.num_decode_tokens == 1
    assert meta.num_prefill_tokens == 1


def test_cudagraph_capture_batch_stays_decode_only():
    """Capture rows have no history, but must still select decode kernels."""
    batch = BatchSpec(seq_lens=[1] * 4, query_lens=[1] * 4)
    backend, common_attn_metadata, _ = _build_non_spec(
        batch, [False] * 4, full_cuda_graph=True
    )
    meta = _prepare(backend, common_attn_metadata, for_cudagraph_capture=True)

    assert meta.num_prefills == 0
    assert meta.num_decodes == 4
    assert meta.has_initial_state is None
    staged = meta.non_spec_state_indices_tensor
    assert staged is not None
    assert staged.data_ptr() == backend._non_spec_state_indices_tensor_buf.data_ptr()
    torch.testing.assert_close(staged, common_attn_metadata.block_table_tensor[:, 0])


def _create_checkpoint_backend_and_batch(
    num_spec: int,
    prefix_match_unit: int | None = 16,
    checkpoint_offset: int = 96,
    checkpoint_block_id: int = 41,
) -> tuple[GDNAttentionBackend, CommonAttentionMetadata, dict]:
    vllm_config = create_vllm_config(
        model_name="Qwen/Qwen3.5-0.8B",
        block_size=BLOCK_SIZE,
    )
    if num_spec > 0:
        vllm_config.speculative_config = SpeculativeConfig(
            method="ngram",
            num_speculative_tokens=num_spec,
        )
    vllm_config.cache_config.enable_prefix_caching = True
    vllm_config.cache_config.prefix_match_unit = prefix_match_unit
    mamba_spec = MambaSpec(
        block_size=64,
        shapes=((16, 64),),
        dtypes=(torch.float16,),
    )
    register_mamba_layers(vllm_config, ["layer.0"], 16)
    backend = GDNAttentionBackend(
        kv_cache_spec=mamba_spec,
        layer_names=["layer.0"],
        vllm_config=vllm_config,
        device=DEVICE,
    )
    vllm_config.cache_config.hash_block_size = prefix_match_unit or 64
    vllm_config.cache_config.cache_hit_alignment_tokens = prefix_match_unit or 64
    batch = BatchSpec(
        seq_lens=[65, 100, 100], query_lens=[3 if num_spec else 1, 100, 99]
    )
    common = create_common_attn_metadata(batch, 64, DEVICE, arange_block_indices=True)
    table = common.block_table_tensor + 1
    if num_spec:
        table = torch.cat([table, torch.zeros(3, num_spec, dtype=table.dtype)], dim=1)
    common = common.replace(
        block_table_tensor=table,
        mamba_prefill_checkpoints={1: (checkpoint_offset, checkpoint_block_id)},
    )
    kwargs = {}
    if num_spec:
        kwargs = dict(
            num_decode_draft_tokens_cpu=torch.tensor([2, -1, -1], dtype=torch.int32),
            num_accepted_tokens=torch.ones(3, dtype=torch.int32),
        )
    return backend, common, kwargs


@pytest.mark.parametrize("num_spec", [0, 3])
@pytest.mark.parametrize(
    "prefix_match_unit, expected_offset", [(None, 64), (16, 96), (8, 96)]
)
def test_checkpoint_metadata_preserves_non_spec_order(
    num_spec, prefix_match_unit, expected_offset
):
    """Only eligible non-spec rows get a checkpoint in their detached page."""
    from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

    backend, common, kwargs = _create_checkpoint_backend_and_batch(
        num_spec, prefix_match_unit, checkpoint_offset=expected_offset
    )
    actual = _prepare(backend, common, **kwargs)
    assert actual.checkpoint is not None
    offsets = [expected_offset, 0] if num_spec else [0, expected_offset, 0]
    slots = [41, NULL_BLOCK_ID]
    if not num_spec:
        slots.insert(0, NULL_BLOCK_ID)
    torch.testing.assert_close(
        actual.checkpoint.checkpoint_offsets, torch.tensor(offsets, dtype=torch.int32)
    )
    torch.testing.assert_close(
        actual.checkpoint.state_indices, torch.tensor(slots, dtype=torch.int32)
    )


@pytest.mark.parametrize("num_spec", [0, 3])
def test_checkpoint_chunk_indices_for_aiter_flydsl(num_spec, monkeypatch):
    """Each checkpoint row carries the 64-token chunk its checkpoint starts."""
    monkeypatch.setattr(
        rocm_aiter_ops, "build_gdn_flydsl_prefill_metadata", lambda *_, **__: None
    )
    backend, common, kwargs = _create_checkpoint_backend_and_batch(
        num_spec, prefix_match_unit=None, checkpoint_offset=64
    )
    monkeypatch.setattr(backend, "gdn_prefill_backend", "triton")
    assert _prepare(backend, common, **kwargs).aiter_checkpoint_chunk_indices is None
    monkeypatch.setattr(backend, "gdn_prefill_backend", "aiter_flydsl")

    actual = _prepare(backend, common, **kwargs).aiter_checkpoint_chunk_indices

    assert actual is not None and actual.dtype == torch.int32
    assert actual.tolist() == ([1, -1] if num_spec else [-1, 1, -1])


def _create_replayssm_gdn_backend(
    enable_prefix_caching: bool = False,
    full_cuda_graph: bool = False,
    block_size: int = BLOCK_SIZE,
) -> GDNAttentionBackend:
    """Create a GDNAttentionBackend with ReplaySSM cached decode on."""
    vllm_config = create_vllm_config(
        model_name="Qwen/Qwen3.5-0.8B",
        block_size=block_size,
    )
    if full_cuda_graph:
        vllm_config.compilation_config.cudagraph_mode = CUDAGraphMode.FULL_AND_PIECEWISE
    # Enable after config construction so validate_mamba_cached_kernel (Triton
    # only) does not run; the backend reads the flags in __init__.
    vllm_config.cache_config.use_replayssm = True
    vllm_config.cache_config.replayssm_buffer_len = 16
    vllm_config.cache_config.enable_prefix_caching = enable_prefix_caching
    mamba_spec = MambaSpec(
        block_size=block_size,
        shapes=((16, 64),),
        dtypes=(torch.float16,),
    )
    return GDNAttentionBackend(
        kv_cache_spec=mamba_spec,
        layer_names=["layer.0"],
        vllm_config=vllm_config,
        device=DEVICE,
    )


def _build_replayssm(
    backend: GDNAttentionBackend,
    seq_lens: list[int],
    query_lens: list[int],
    is_prefilling: list[bool],
) -> GDNAttentionBackend:
    batch = BatchSpec(seq_lens=seq_lens, query_lens=query_lens)
    block_size = backend.kv_cache_spec.block_size
    common = create_common_attn_metadata(batch, block_size, DEVICE).replace(
        is_prefilling=torch.tensor(is_prefilling, dtype=torch.bool),
    )
    return _prepare(backend, common)


def _assert_plans_into_persistent_buffers(
    backend: GDNAttentionBackend, meta: GDNAttentionBackend, num_rows: int
) -> None:
    # The planner writes inside the captured graph, so the cursor must live in
    # the backend's buffers, not a fresh allocation.
    assert meta.write_pos_d is not None and meta.is_flush_d is not None
    assert backend._write_pos_d_buf is not None
    assert backend._is_flush_d_buf is not None
    assert meta.write_pos_d.data_ptr() == backend._write_pos_d_buf.data_ptr()
    assert meta.is_flush_d.data_ptr() == backend._is_flush_d_buf.data_ptr()
    assert meta.write_pos_d.numel() == meta.is_flush_d.numel() == num_rows


def test_replayssm_single_token_prefill_runs_as_decode():
    # A final single-token prefill chunk continues from the state its earlier
    # chunks left, so it decodes on the ring that their prefill reset.
    backend = _create_replayssm_gdn_backend(full_cuda_graph=True)
    meta = _build_replayssm(backend, [106, 100], [1, 1], [False, True])

    assert meta.num_decodes == 2
    assert meta.num_prefills == 0
    _assert_plans_into_persistent_buffers(backend, meta, 2)


def test_replayssm_first_token_prefill_stays_prefill():
    # A first-token prefill has no prior GDN state, so it must not be pulled
    # into the decode group.
    backend = _create_replayssm_gdn_backend()
    meta = _build_replayssm(backend, [1], [1], [True])

    assert meta.num_decodes == 0
    assert meta.num_prefills == 1
    assert meta.write_pos_d is None


@pytest.mark.parametrize(
    "enable_prefix_caching", [False, True], ids=["no_prefix_caching", "prefix_caching"]
)
def test_replayssm_decode_plan_inputs(enable_prefix_caching: bool):
    """Prefix caching hands the planner each row's sequence length and the block
    size, so it restarts the ring per block and flushes on block completion."""
    backend = _create_replayssm_gdn_backend(enable_prefix_caching, block_size=64)
    seq_lens = [151, 192, 201]
    meta = _build_replayssm(backend, seq_lens, [1, 1, 1], [False, False, False])

    assert meta.num_decodes == 3
    _assert_plans_into_persistent_buffers(backend, meta, 3)
    if enable_prefix_caching:
        assert meta.replayssm_seq_lens_d is not None
        assert meta.replayssm_seq_lens_d.tolist() == seq_lens
        assert meta.replayssm_align_block_size == 64
    else:
        assert meta.replayssm_seq_lens_d is None
        assert meta.replayssm_align_block_size == 0


@pytest.mark.parametrize("num_spec", [0, 3])
def test_distinct_mamba_groups_use_own_checkpoint_block_ids(num_spec):
    """Each Mamba group consumes its own scheduler-assigned checkpoint block."""
    src, common_a, kwargs = _create_checkpoint_backend_and_batch(
        num_spec, checkpoint_block_id=41
    )
    dst, common_b, _ = _create_checkpoint_backend_and_batch(
        num_spec, checkpoint_block_id=141
    )

    meta_a = _prepare(src, common_a, **kwargs)
    meta_b = _prepare(dst, common_b, **kwargs)

    assert meta_a.checkpoint is not None and meta_b.checkpoint is not None
    torch.testing.assert_close(
        meta_a.checkpoint.checkpoint_offsets, meta_b.checkpoint.checkpoint_offsets
    )
    assert not torch.equal(
        meta_a.checkpoint.state_indices, meta_b.checkpoint.state_indices
    )


@pytest.mark.parametrize("is_kda", [False, True], ids=["gdn", "kda"])
@pytest.mark.parametrize("num_spec", [0, 3])
def test_build_packs_flashinfer_checkpoint_plan(num_spec, is_kda, monkeypatch):
    """The backend uploads the plan's cu_starts, rows and slots intact.

    Rows: a decode (spec when `num_spec`), two prefills checkpointing at
    3x and 4x block_size (7 emitted states, 2 used), and a short prefill.
    """
    block_size = 32 if is_kda else 64
    vllm_config = create_vllm_config(
        model_name="Qwen/Qwen3.5-0.8B", block_size=block_size
    )
    if is_kda:
        vllm_config.additional_config = {"kda_prefill_backend": "flashinfer"}
    if num_spec:
        vllm_config.speculative_config = SpeculativeConfig(
            method="ngram", num_speculative_tokens=num_spec
        )
    vllm_config.cache_config.enable_prefix_caching = True
    vllm_config.cache_config.prefix_match_unit = block_size
    register_mamba_layers(vllm_config, ["layer.0"], block_size)
    backend = GDNAttentionBackend(
        kv_cache_spec=MambaSpec(
            block_size=block_size, shapes=((16, 64),), dtypes=(torch.float16,)
        ),
        layer_names=["layer.0"],
        vllm_config=vllm_config,
        device=DEVICE,
    )
    if is_kda:
        assert backend.plan_flashinfer_kda_checkpoints
        assert not backend.plan_flashinfer_checkpoints
    else:
        # FlashInfer may be unavailable
        monkeypatch.setattr(backend, "plan_flashinfer_checkpoints", True)
    vllm_config.cache_config.hash_block_size = block_size
    vllm_config.cache_config.cache_hit_alignment_tokens = block_size
    seq_lens = [40, 100, 130, 25] if is_kda else [80, 200, 260, 50]
    batch = BatchSpec(seq_lens=seq_lens, query_lens=[1 + num_spec, *seq_lens[1:]])
    common = create_common_attn_metadata(
        batch, block_size, DEVICE, arange_block_indices=True
    )
    table = common.block_table_tensor + 1
    kwargs = {}
    if num_spec:
        table = torch.cat([table, torch.zeros(4, num_spec, dtype=table.dtype)], dim=1)
        kwargs = dict(
            num_decode_draft_tokens_cpu=torch.tensor(
                [num_spec, -1, -1, -1], dtype=torch.int32
            ),
            num_accepted_tokens=torch.ones(4, dtype=torch.int32),
        )
    common = common.replace(
        block_table_tensor=table,
        mamba_prefill_checkpoints={1: (3 * block_size, 41), 2: (4 * block_size, 42)},
    )

    plan = _prepare(backend, common, **kwargs).flashinfer_checkpoint_plan

    assert plan is not None
    assert plan.every_n_tokens == block_size
    assert plan.num_checkpoints == 2
    assert plan.cu_starts.dtype == torch.int64
    expected_cu_starts = [0, 0, 3, 7, 7] if is_kda and not num_spec else [0, 3, 7, 7]
    assert plan.cu_starts.tolist() == expected_cu_starts
    # The spec decode row is not a checkpoint row; a plain decode row is.
    assert plan.rows.dtype == (torch.int32 if is_kda else torch.int64)
    assert plan.rows.tolist() == ([0, 1, 0] if num_spec else [0, 0, 1, 0])
    assert plan.slots is not None
    assert plan.slots.dtype == (torch.int32 if is_kda else torch.int64)
    assert plan.slots.tolist() == [-1, -1, 0, -1, -1, -1, 1]


def test_plan_flashinfer_checkpoints_writes_only_used_states():
    """Only the 2 used of 7 emitted states are written, packed in row order.

    The leading decode row never checkpoints; the 50-token prefill emits none.
    """
    every_n_tokens, cu_starts, rows, slots = plan_flashinfer_checkpoints(
        offsets=[0, 128, 0, 192], query_lens=[200, 50, 300]
    )

    assert every_n_tokens == 64
    assert cu_starts == [0, 3, 3, 7]
    assert slots == [-1, 0, -1, -1, -1, 1, -1]
    assert rows == [0, 0, 0, 1]


def test_plan_flashinfer_checkpoints_keeps_cp_without_unused_states():
    """No slots when every emitted state is used, keeping the CP route."""
    every_n_tokens, cu_starts, rows, slots = plan_flashinfer_checkpoints(
        offsets=[5888, 5888], query_lens=[5920, 5920]
    )

    assert every_n_tokens == 5888
    assert cu_starts == [0, 1, 2]
    assert rows == [0, 1]
    assert slots is None


def test_build_flashinfer_kda_checkpoint_plan():
    """CuTe DSL KDA plans int64 cu_starts over all non-spec rows and always
    emits int32 slots so every boundary uses completed-boundary indexing."""
    mixed = MambaPrefillCheckpointMetadata(
        checkpoint_offsets=torch.tensor([0, 96, 128, 0], dtype=torch.int32),
        state_indices=torch.tensor([-1, 1, 2, -1], dtype=torch.int32),
        offsets=[0, 96, 128, 0],
        query_lens=[1, 100, 130, 25],
    )
    plan = build_flashinfer_kda_checkpoint_plan(mixed, DEVICE)
    assert plan.every_n_tokens == 32
    assert plan.num_checkpoints == 2
    assert plan.cu_starts.dtype == torch.int64
    assert plan.rows.dtype == torch.int32
    assert plan.slots is not None and plan.slots.dtype == torch.int32
    assert plan.cu_starts.tolist() == [0, 0, 3, 7, 7]
    assert plan.rows.tolist() == [0, 0, 1, 0]
    assert plan.slots.tolist() == [-1, -1, 0, -1, -1, -1, 1]

    # Even when every emitted state is used, slots must stay non-None.
    all_used = MambaPrefillCheckpointMetadata(
        checkpoint_offsets=torch.tensor([64, 64], dtype=torch.int32),
        state_indices=torch.tensor([1, 2], dtype=torch.int32),
        offsets=[64, 64],
        query_lens=[70, 70],
    )
    all_used_plan = build_flashinfer_kda_checkpoint_plan(all_used, DEVICE)
    assert all_used_plan.slots is not None
    assert all_used_plan.slots.dtype == torch.int32
    assert all_used_plan.slots.tolist() == [0, 1]


def test_flashinfer_kda_prefill_warmup_keys():
    """Prefix caching adds the checkpoint specialization to JIT warmup."""
    from vllm.model_executor.layers.mamba.kda_checkpoint import (
        FLASHINFER_KDA_PREFILL_KERNEL,
        FlashInferKDAPrefillKernel,
    )

    Key = FlashInferKDAPrefillKernel.CompileKey
    assert FLASHINFER_KDA_PREFILL_KERNEL.get_warmup_keys(
        lower_bound=-5,
        state_dtype=torch.float32,
        has_state_indices=True,
        enable_prefix_caching=False,
    ) == [Key(-5.0, torch.float32, True, False)]
    assert FLASHINFER_KDA_PREFILL_KERNEL.get_warmup_keys(
        lower_bound=-5.0,
        state_dtype=torch.bfloat16,
        has_state_indices=False,
        enable_prefix_caching=True,
    ) == [
        Key(-5.0, torch.bfloat16, False, False),
        Key(-5.0, torch.bfloat16, False, True),
    ]
