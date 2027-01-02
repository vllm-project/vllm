# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for GDNAttentionMetadataBuilder.build() — specifically the
reclassification of non-spec decodes as prefills when spec decodes exist.
Covers the fix for https://github.com/vllm-project/vllm/issues/34845.
"""

from dataclasses import dataclass
from types import SimpleNamespace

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
    GDNAttentionBackend,
    GDNAttentionMetadata,
    GDNAttentionMetadataBuilder,
    _supports_mixed_full_cuda_graph,
    build_flashinfer_kda_checkpoint_plan,
    plan_flashinfer_checkpoints,
)
from vllm.v1.attention.backends.utils import (
    NULL_BLOCK_ID,
    mamba_get_block_table_tensor,
)
from vllm.v1.kv_cache_interface import MambaSpec

BLOCK_SIZE = 16
DEVICE = torch.device("cpu")


@dataclass(slots=True)
class GDNBuildTestCase:
    """Specification for a GDN metadata builder classification test."""

    seq_lens: list[int]
    query_lens: list[int]
    num_decode_draft_tokens: list[int] | None  # None = no spec config
    num_speculative_tokens: int
    expected_num_decodes: int
    expected_num_prefills: int
    expected_num_prefill_tokens: int
    expected_num_spec_decodes: int
    expected_is_spec_prefix_contiguous: bool = False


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
    # Decode-first (spec-prefix) mixed batch hits the contiguous slice path
    "spec_prefix_with_reclassified_decode_and_padding": GDNBuildTestCase(
        seq_lens=[68, 68, 65, 50, 16],
        query_lens=[3, 3, 1, 50, 0],
        num_decode_draft_tokens=[2, 2, -1, -1, -1],
        num_speculative_tokens=2,
        expected_num_decodes=0,
        expected_num_prefills=2,
        expected_num_prefill_tokens=51,
        expected_num_spec_decodes=2,
        expected_is_spec_prefix_contiguous=True,
    ),
}


def _create_gdn_builder(
    num_speculative_tokens: int = 0,
    full_cuda_graph: bool = False,
    adaptive_verification: bool = False,
    *,
    use_replayssm: bool = False,
    enable_prefix_caching: bool = False,
    block_size: int = BLOCK_SIZE,
) -> GDNAttentionMetadataBuilder:
    """Create a GDNAttentionMetadataBuilder with minimal config."""
    vllm_config = create_vllm_config(
        model_name="Qwen/Qwen3.5-0.8B",
        block_size=block_size,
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
    if use_replayssm:
        vllm_config.cache_config.use_replayssm = True
        vllm_config.cache_config.replayssm_buffer_len = 16
        vllm_config.cache_config.enable_prefix_caching = enable_prefix_caching
    mamba_spec = MambaSpec(
        block_size=block_size,
        shapes=((16, 64),),
        dtypes=(torch.float16,),
    )
    return GDNAttentionMetadataBuilder(
        kv_cache_spec=mamba_spec,
        layer_names=["layer.0"],
        vllm_config=vllm_config,
        device=DEVICE,
    )


def _create_mixed_full_graph_builder(
    *,
    num_speculative_tokens: int = 3,
    enable_prefix_caching: bool = False,
    block_size: int = BLOCK_SIZE,
    prefix_match_unit: int | None = None,
    max_num_batched_tokens: int = 8192,
) -> GDNAttentionMetadataBuilder:
    """Create a mixed-FULL builder without model-registry/device discovery."""
    compilation_config = SimpleNamespace(
        cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
        max_cudagraph_capture_size=None,
        static_forward_context={},
    )
    vllm_config = SimpleNamespace(
        num_spec_tokens_for_verification=num_speculative_tokens,
        cache_config=SimpleNamespace(
            use_replayssm=False,
            use_kda_recoverssm=False,
            enable_prefix_caching=enable_prefix_caching,
            prefix_match_unit=prefix_match_unit,
            mamba_block_size=block_size,
            replayssm_buffer_len=None,
        ),
        speculative_config=SimpleNamespace(
            num_speculative_tokens=num_speculative_tokens,
            enable_adaptive_verification=False,
            max_num_new_slots_for_drafting=0,
        ),
        compilation_config=compilation_config,
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        scheduler_config=SimpleNamespace(
            max_num_seqs=256,
            max_num_batched_tokens=max_num_batched_tokens,
        ),
        additional_config=None,
    )
    if enable_prefix_caching:
        register_mamba_layers(vllm_config, ["layer.0"], block_size)
    return GDNAttentionMetadataBuilder(
        kv_cache_spec=MambaSpec(
            block_size=block_size,
            shapes=((16, 64),),
            dtypes=(torch.float16,),
        ),
        layer_names=["layer.0"],
        vllm_config=vllm_config,
        device=DEVICE,
    )


def _common_attn_metadata(
    builder: GDNAttentionMetadataBuilder, batch_spec: BatchSpec
) -> CommonAttentionMetadata:
    """Common metadata whose block table also holds each request's draft-token
    state blocks, as the runner's block table does."""
    common = create_common_attn_metadata(batch_spec, BLOCK_SIZE, DEVICE)
    block_table = common.block_table_tensor
    num_reqs, num_extra = block_table.shape[0], builder.num_speculative_blocks
    extra = (
        block_table.max()
        + 1
        + torch.arange(
            num_reqs * num_extra, dtype=block_table.dtype, device=DEVICE
        ).view(num_reqs, num_extra)
    )
    return common.replace(block_table_tensor=torch.cat([block_table, extra], dim=1))


def _build(
    builder: GDNAttentionMetadataBuilder,
    batch_spec: BatchSpec,
    num_decode_draft_tokens: list[int] | None = None,
    block_table: torch.Tensor | None = None,
) -> GDNAttentionMetadata:
    """Build GDN attention metadata, optionally with spec-decode kwargs."""
    common = _common_attn_metadata(builder, batch_spec)
    if block_table is not None:
        common = common.replace(block_table_tensor=block_table)
    kwargs: dict = {}
    if num_decode_draft_tokens is not None:
        kwargs["num_decode_draft_tokens_cpu"] = torch.tensor(
            num_decode_draft_tokens, dtype=torch.int32
        )
        kwargs["num_accepted_tokens"] = torch.ones(
            batch_spec.batch_size, dtype=torch.int32, device=DEVICE
        )
    return builder.build(common_prefix_len=0, common_attn_metadata=common, **kwargs)


@pytest.mark.parametrize(
    "test_case", GDN_BUILD_TEST_CASES.values(), ids=GDN_BUILD_TEST_CASES.keys()
)
def test_gdn_build_classification(test_case: GDNBuildTestCase):
    """Test that GDN metadata builder classifies requests correctly."""
    builder = _create_gdn_builder(test_case.num_speculative_tokens)
    batch = BatchSpec(seq_lens=test_case.seq_lens, query_lens=test_case.query_lens)
    meta = _build(builder, batch, test_case.num_decode_draft_tokens)

    assert meta.num_decodes == test_case.expected_num_decodes
    assert meta.num_prefills == test_case.expected_num_prefills
    assert meta.num_prefill_tokens == test_case.expected_num_prefill_tokens
    assert meta.num_spec_decodes == test_case.expected_num_spec_decodes
    assert (
        meta.is_spec_prefix_contiguous is test_case.expected_is_spec_prefix_contiguous
    )
    if meta.spec_state_indices_tensor is not None:
        assert len(meta.spec_state_indices_tensor) == meta.num_spec_decodes


@pytest.mark.parametrize("enable_prefix_caching", [False, True])
@pytest.mark.parametrize("full_cuda_graph", [False, True])
@pytest.mark.parametrize(
    "test_case", GDN_BUILD_TEST_CASES.values(), ids=GDN_BUILD_TEST_CASES.keys()
)
def test_update_block_table_matches_build(
    test_case: GDNBuildTestCase, full_cuda_graph: bool, enable_prefix_caching: bool
):
    """update_block_table() on another group's metadata matches build()."""
    batch = BatchSpec(seq_lens=test_case.seq_lens, query_lens=test_case.query_lens)
    src, dst, ref = (
        _create_gdn_builder(test_case.num_speculative_tokens, full_cuda_graph)
        for _ in range(3)
    )
    for builder in (src, dst, ref):
        builder.vllm_config.cache_config.enable_prefix_caching = enable_prefix_caching
    common = _common_attn_metadata(ref, batch)
    if enable_prefix_caching:
        # MRV2 precomputes these for every Mamba group each step.
        dst.mamba_aligned_state_indices = ref.mamba_aligned_state_indices = (
            mamba_get_block_table_tensor(
                common.block_table_tensor,
                common.seq_lens,
                ref.kv_cache_spec,
                True,
                ref.num_speculative_blocks,
            )
        )
    draft_tokens = test_case.num_decode_draft_tokens
    expected = _build(ref, batch, draft_tokens, common.block_table_tensor)
    source = _build(src, batch, draft_tokens)
    fields = (
        "spec_state_indices_tensor",
        "non_spec_state_indices_tensor",
        "prefill_state_indices",
    )
    source_indices = [getattr(source, f) for f in fields]
    source_indices = [t if t is None else t.clone() for t in source_indices]
    meta = dst.update_block_table(
        source, common.block_table_tensor, common.slot_mapping
    )

    for field, source_index in zip(fields, source_indices):
        actual = getattr(meta, field)
        torch.testing.assert_close(actual, getattr(expected, field))
        # The source group's indices are untouched.
        torch.testing.assert_close(getattr(source, field), source_index)
        # FULL graph state indices land in this group's own buffers.
        if full_cuda_graph and meta.num_prefills == 0 and actual is not None:
            assert actual.data_ptr() == getattr(dst, field).data_ptr()
    if meta.is_spec_prefix_contiguous:
        assert meta.spec_state_indices_tensor is not None
        assert meta.spec_state_indices_tensor.is_contiguous()


def test_has_initial_state_after_reclassification():
    """After reclassification, num_prefills > 0 so the prefill kernel path
    should compute has_initial_state. For the reclassified request with
    context_lens > 0, the corresponding entry must be True."""
    builder = _create_gdn_builder(num_speculative_tokens=2)
    batch = BatchSpec(seq_lens=[65, 20], query_lens=[1, 3])
    meta = _build(builder, batch, num_decode_draft_tokens=[-1, 2])

    assert meta.num_prefills > 0, "reclassification should produce prefills"
    assert meta.has_initial_state is not None
    # req0 has context_lens = 65 - 1 = 64 > 0, so has_initial_state[0] = True
    assert meta.has_initial_state[0].item() is True


def test_full_cudagraph_spec_metadata_uses_request_count():
    """FULL cudagraph token padding must not pad request-indexed metadata."""
    num_speculative_tokens = 3
    builder = _create_gdn_builder(
        num_speculative_tokens=num_speculative_tokens,
        full_cuda_graph=True,
    )
    batch = BatchSpec(seq_lens=[80, 96], query_lens=[4, 4])
    meta = _build(builder, batch, num_decode_draft_tokens=[3, 3])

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
    builder = _create_gdn_builder(
        num_speculative_tokens=num_speculative_tokens,
        adaptive_verification=True,
    )
    batch = BatchSpec(seq_lens=[80, 96, 112], query_lens=[3, 3, 3])
    common = _common_attn_metadata(builder, batch)
    device_query_start_loc = torch.tensor([0, 1, 5, 9], dtype=torch.int32)
    common = common.replace(query_start_loc=device_query_start_loc)

    meta = builder.build(
        common_prefix_len=0,
        common_attn_metadata=common,
        num_accepted_tokens=torch.ones(3, dtype=torch.int32),
        num_decode_draft_tokens_cpu=torch.tensor([2, 2, 2], dtype=torch.int32),
    )

    assert GDNAttentionBackend.supports_device_cpu_query_lens_mismatch()
    assert (
        builder.get_varlen_cudagraph_max_query_len(
            builder.vllm_config, builder.kv_cache_spec
        )
        == num_speculative_tokens + 1
    )
    torch.testing.assert_close(meta.spec_query_start_loc, device_query_start_loc)
    assert meta.num_spec_decode_tokens == 9
    assert meta.num_spec_decodes == 3
    assert meta.uniform_spec_sequence_length is None


def test_adaptive_cudagraph_capture_uses_spec_decode_path():
    """A varlen graph captured as one-token rows must replay multi-token rows."""
    builder = _create_gdn_builder(
        num_speculative_tokens=3,
        full_cuda_graph=True,
        adaptive_verification=True,
    )
    # Varlen graph capture maximizes the request count, so a four-token graph
    # is captured as four one-token dummy rows. At replay it may instead hold
    # one four-token speculative row. Capture must therefore freeze the
    # speculative path, whose padded rows can also process one-token decodes.
    batch = BatchSpec(seq_lens=[1, 1, 1, 1], query_lens=[1, 1, 1, 1])
    common = _common_attn_metadata(builder, batch)

    meta = builder.build_for_cudagraph_capture(common)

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
    builder = _create_gdn_builder(full_cuda_graph=full_cuda_graph)
    return builder, common_attn_metadata, builder.build(0, common_attn_metadata)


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
    meta = _create_gdn_builder().build(0, common)

    assert meta.num_decodes == 1
    assert meta.num_prefills == 1
    assert meta.num_decode_tokens == 1
    assert meta.num_prefill_tokens == 1


def test_cudagraph_capture_batch_stays_decode_only():
    """Capture rows have no history, but must still select decode kernels."""
    batch = BatchSpec(seq_lens=[1] * 4, query_lens=[1] * 4)
    builder, common_attn_metadata, _ = _build_non_spec(
        batch, [False] * 4, full_cuda_graph=True
    )
    meta = builder.build_for_cudagraph_capture(common_attn_metadata)

    assert meta.num_prefills == 0
    assert meta.num_decodes == 4
    assert meta.has_initial_state is None
    staged = meta.non_spec_state_indices_tensor
    assert staged is not None
    assert staged.data_ptr() == builder.non_spec_state_indices_tensor.data_ptr()
    torch.testing.assert_close(staged, common_attn_metadata.block_table_tensor[:, 0])


def test_mixed_full_cudagraph_support_includes_mtp(
    monkeypatch: pytest.MonkeyPatch,
):
    import vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn as qwen_gdn
    import vllm.v1.attention.backends.gdn_attn as gdn_attn

    vllm_config = SimpleNamespace(
        num_spec_tokens_for_verification=3,
        cache_config=SimpleNamespace(
            use_replayssm=False,
            enable_prefix_caching=False,
        ),
        model_config=SimpleNamespace(
            dtype=torch.bfloat16,
            hf_text_config=SimpleNamespace(
                linear_key_head_dim=128,
                linear_value_head_dim=128,
                linear_conv_kernel_dim=4,
                hidden_act="silu",
            ),
        ),
    )
    monkeypatch.setattr(gdn_attn.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(gdn_attn, "_has_gdn_prefill_conv", lambda: True)
    monkeypatch.setattr(
        qwen_gdn,
        "_resolve_gdn_prefill_backend",
        lambda _: ("flashinfer", "flashinfer"),
    )

    assert _supports_mixed_full_cuda_graph(vllm_config)
    mamba_spec = MambaSpec(
        block_size=BLOCK_SIZE,
        shapes=((16, 64),),
        dtypes=(torch.float16,),
    )
    assert (
        GDNAttentionMetadataBuilder.get_cudagraph_support(vllm_config, mamba_spec)
        is gdn_attn.AttentionCGSupport.ALWAYS
    )

    vllm_config.cache_config.use_replayssm = True
    assert not _supports_mixed_full_cuda_graph(vllm_config)
    assert (
        GDNAttentionMetadataBuilder.get_cudagraph_support(vllm_config, mamba_spec)
        is gdn_attn.AttentionCGSupport.UNIFORM_BATCH
    )


def test_mixed_full_cudagraph_replays_changed_compositions(
    monkeypatch: pytest.MonkeyPatch,
):
    import vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn as qwen_gdn
    import vllm.v1.attention.backends.gdn_attn as gdn_attn

    monkeypatch.setattr(gdn_attn, "_supports_mixed_full_cuda_graph", lambda _: True)
    monkeypatch.setattr(
        qwen_gdn,
        "_resolve_gdn_prefill_backend",
        lambda _: ("flashinfer", "flashinfer"),
    )
    builder = _create_mixed_full_graph_builder(
        num_speculative_tokens=3,
    )
    capture = _common_attn_metadata(
        builder,
        BatchSpec(seq_lens=[2, 2, 2], query_lens=[2, 2, 2]),
    ).replace(
        num_actual_tokens=8,
        max_query_len=8,
        is_mixed_full_cudagraph=True,
    )

    captured = builder.build_for_cudagraph_capture(capture)
    assert captured.is_mixed_full_cudagraph
    assert captured.num_prefills == 3
    assert captured.num_decodes == 0
    assert captured.num_spec_decodes == 0

    common = _common_attn_metadata(
        builder,
        BatchSpec(seq_lens=[8, 10, 0], query_lens=[3, 3, 0]),
    ).replace(
        num_actual_tokens=8,
        max_query_len=8,
        is_mixed_full_cudagraph=True,
    )
    runtime = builder.build(
        0,
        common,
        num_decode_draft_tokens_cpu=torch.tensor([2, -1, -1], dtype=torch.int32),
        num_accepted_tokens=torch.tensor([2, 1, 1], dtype=torch.int32),
    )

    assert runtime.is_mixed_full_cudagraph
    assert runtime.mixed_token_perm is not None
    assert runtime.mixed_token_inv_perm is not None
    assert runtime.mixed_non_spec_query_start_loc is not None
    assert runtime.mixed_spec_query_start_loc is not None
    assert runtime.mixed_non_spec_state_indices is not None
    assert runtime.mixed_spec_conv_state_indices is not None
    assert runtime.mixed_spec_state_indices is not None
    assert runtime.mixed_token_spec_masks is not None
    assert runtime.mixed_token_valid_masks is not None

    # Capture and replay use the same persistent buffers. The batch changes
    # from all non-spec to spec+prefill+padding without changing graph shape.
    for field in (
        "mixed_query_start_loc",
        "mixed_non_spec_query_start_loc",
        "mixed_spec_query_start_loc",
        "mixed_non_spec_state_indices",
        "mixed_spec_conv_state_indices",
        "mixed_spec_state_indices",
        "mixed_token_perm",
        "mixed_token_inv_perm",
        "mixed_token_spec_masks",
        "mixed_token_valid_masks",
    ):
        assert getattr(captured, field).data_ptr() == getattr(runtime, field).data_ptr()

    # The spec row precedes the prefill row in the input. Compaction puts the
    # non-spec tokens first, then spec tokens, then two tail padding tokens.
    torch.testing.assert_close(
        runtime.mixed_token_perm,
        torch.tensor([3, 4, 5, 0, 1, 2, 6, 7], dtype=torch.int64),
    )
    torch.testing.assert_close(
        runtime.mixed_token_inv_perm,
        torch.argsort(runtime.mixed_token_perm),
    )
    torch.testing.assert_close(
        runtime.mixed_non_spec_query_start_loc,
        torch.tensor([0, 0, 3, 3], dtype=torch.int32),
    )
    torch.testing.assert_close(
        runtime.mixed_spec_query_start_loc,
        torch.tensor([3, 6, 6, 6], dtype=torch.int32),
    )
    assert runtime.mixed_token_spec_masks.tolist() == [
        False,
        False,
        False,
        True,
        True,
        True,
        False,
        False,
    ]
    assert runtime.mixed_token_valid_masks.tolist() == [
        True,
        True,
        True,
        True,
        True,
        True,
        False,
        False,
    ]

    table = common.block_table_tensor
    torch.testing.assert_close(
        runtime.mixed_non_spec_state_indices,
        torch.tensor([NULL_BLOCK_ID, table[1, 0], NULL_BLOCK_ID], dtype=torch.int32),
    )
    torch.testing.assert_close(
        runtime.mixed_spec_conv_state_indices,
        torch.tensor([table[0, 0], NULL_BLOCK_ID, NULL_BLOCK_ID], dtype=torch.int32),
    )
    expected_spec_states = torch.full((3, 4), NULL_BLOCK_ID, dtype=torch.int32)
    expected_spec_states[0] = table[0, :4]
    torch.testing.assert_close(
        runtime.mixed_spec_state_indices,
        expected_spec_states,
    )
    assert runtime.num_accepted_tokens.tolist() == [2, 1, 1]
    assert runtime.prefill_has_initial_state.tolist() == [True, True, False]


def test_mixed_full_cudagraph_stages_checkpoint_plan(
    monkeypatch: pytest.MonkeyPatch,
):
    import vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn as qwen_gdn
    import vllm.v1.attention.backends.gdn_attn as gdn_attn

    monkeypatch.setattr(gdn_attn, "_supports_mixed_full_cuda_graph", lambda _: True)
    monkeypatch.setattr(
        qwen_gdn,
        "_resolve_gdn_prefill_backend",
        lambda _: ("flashinfer", "flashinfer"),
    )
    builder = _create_mixed_full_graph_builder(
        num_speculative_tokens=3,
        enable_prefix_caching=True,
        block_size=64,
        prefix_match_unit=64,
    )
    assert builder.plan_flashinfer_checkpoints

    common = create_common_attn_metadata(
        BatchSpec(seq_lens=[200, 100, 140, 0], query_lens=[130, 4, 70, 0]),
        64,
        DEVICE,
        arange_block_indices=True,
    )
    table = common.block_table_tensor + 1
    extra = 1000 + torch.arange(4 * 3, dtype=table.dtype).view(4, 3)
    common = common.replace(
        block_table_tensor=torch.cat([table, extra], dim=1),
        num_actual_tokens=206,
        max_query_len=130,
        is_mixed_full_cudagraph=True,
        mamba_prefill_checkpoints={
            0: (128, 41),
            1: (64, 99),
            2: (64, 42),
        },
    )

    captured = builder.build_for_cudagraph_capture(
        common.replace(mamba_prefill_checkpoints=None)
    )
    actual = builder.build(
        0,
        common,
        num_decode_draft_tokens_cpu=torch.tensor([-1, 3, -1, -1], dtype=torch.int32),
        num_accepted_tokens=torch.ones(4, dtype=torch.int32),
    )
    assert actual.is_mixed_full_cudagraph
    assert actual.checkpoint is not None
    plan = actual.flashinfer_checkpoint_plan
    assert plan is not None
    assert plan.every_n_tokens == 64
    assert plan.num_checkpoints == (8192 + 63) // 64
    assert plan.num_checkpoints == captured.flashinfer_checkpoint_plan.num_checkpoints

    torch.testing.assert_close(
        actual.checkpoint.checkpoint_offsets,
        torch.tensor([128, 0, 64, 0], dtype=torch.int32),
    )
    torch.testing.assert_close(
        actual.checkpoint.state_indices,
        torch.tensor([41, NULL_BLOCK_ID, 42, NULL_BLOCK_ID], dtype=torch.int32),
    )
    torch.testing.assert_close(
        plan.cu_starts,
        torch.tensor([0, 2, 2, 3, 3], dtype=torch.int64),
    )
    assert plan.rows.tolist() == [0, 0, 1, 0]
    assert plan.slots is not None
    # Emitted states 0 and 2 belong to the checkpoint rows; the spec row and
    # padding row scatter only into the trailing sentinel slots.
    assert plan.slots[:3].tolist() == [-1, 0, 1]
    assert torch.count_nonzero(plan.slots != -1) == 2
    assert plan.slots.numel() >= 8192 // 64 + 4


def test_mixed_full_cudagraph_forward_routes_compact_partitions(
    monkeypatch: pytest.MonkeyPatch,
):
    """CPU-only dispatch check for the two routines and output permutation."""
    import vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn as qwen_gdn

    monkeypatch.setattr(
        qwen_gdn,
        "gdn_prefill_conv_supported",
        lambda *args, **kwargs: True,
    )
    monkeypatch.setattr(qwen_gdn, "is_conv_state_dim_first", lambda: True)

    calls: dict[str, dict] = {}
    H, HV, D, T = 1, 2, 4, 5

    def fake_gdn_prefill_conv(x, weight, conv_state, **kwargs):
        calls["non_spec"] = kwargs
        v = torch.arange(T, dtype=x.dtype)[:, None, None].expand(T, HV, D)
        return (
            torch.zeros(T, H, D, dtype=x.dtype),
            torch.zeros(T, H, D, dtype=x.dtype),
            v,
            torch.zeros(T, HV, dtype=torch.float32),
            torch.zeros(T, HV, dtype=torch.float32),
        )

    def fake_causal_conv1d_update(x, *args, **kwargs):
        calls["spec_conv"] = kwargs
        return x.clone()

    def fake_fused_post_conv_prep(*, conv_output, **kwargs):
        calls["spec_prep"] = kwargs
        t = conv_output.shape[0]
        v = torch.arange(t, dtype=conv_output.dtype)[:, None, None].expand(t, HV, D)
        return (
            torch.zeros(t, H, D, dtype=conv_output.dtype),
            torch.zeros(t, H, D, dtype=conv_output.dtype),
            v + 100,
            torch.zeros(t, HV, dtype=torch.float32),
            torch.zeros(t, HV, dtype=torch.float32),
        )

    def fake_fi_chunk_gated_delta_rule(*, v, **kwargs):
        calls["non_spec_recurrent"] = kwargs
        return v + 10, None

    def fake_fused_sigmoid_gating_delta_rule_update(*, v, **kwargs):
        calls["spec_recurrent"] = kwargs
        return v + 20, None

    monkeypatch.setattr(qwen_gdn, "gdn_prefill_conv", fake_gdn_prefill_conv)
    monkeypatch.setattr(qwen_gdn, "causal_conv1d_update", fake_causal_conv1d_update)
    monkeypatch.setattr(qwen_gdn, "fused_post_conv_prep", fake_fused_post_conv_prep)
    monkeypatch.setattr(
        qwen_gdn, "fi_chunk_gated_delta_rule", fake_fi_chunk_gated_delta_rule
    )
    monkeypatch.setattr(
        qwen_gdn,
        "fused_sigmoid_gating_delta_rule_update",
        fake_fused_sigmoid_gating_delta_rule_update,
    )

    layer = SimpleNamespace(
        conv1d=SimpleNamespace(
            weight=torch.zeros((2 * H + HV) * D, 1, 4),
            bias=None,
        ),
        kv_cache=(
            torch.zeros(8, (2 * H + HV) * D, 3),
            torch.zeros(8, HV, D, D),
        ),
        head_k_dim=D,
        head_v_dim=D,
        num_k_heads=H,
        num_v_heads=HV,
        A_log=torch.zeros(HV),
        dt_bias=torch.zeros(HV),
        tp_size=1,
        beta_scale=1.0,
        activation="silu",
    )
    metadata = GDNAttentionMetadata(
        num_prefills=2,
        num_prefill_tokens=T,
        num_decodes=0,
        num_decode_tokens=0,
        num_spec_decodes=0,
        num_spec_decode_tokens=0,
        num_actual_tokens=T,
        is_mixed_full_cudagraph=True,
        mixed_non_spec_query_start_loc=torch.tensor([0, 0, 2], dtype=torch.int32),
        mixed_spec_query_start_loc=torch.tensor([2, 4, 4], dtype=torch.int32),
        mixed_non_spec_state_indices=torch.tensor(
            [NULL_BLOCK_ID, 9], dtype=torch.int32
        ),
        mixed_spec_conv_state_indices=torch.tensor(
            [5, NULL_BLOCK_ID], dtype=torch.int32
        ),
        mixed_spec_state_indices=torch.tensor(
            [[5, 6, 7], [0, 0, 0]], dtype=torch.int32
        ),
        mixed_spec_query_len=3,
        mixed_token_perm=torch.tensor([2, 3, 0, 1, 4], dtype=torch.int64),
        mixed_token_spec_masks=torch.tensor([False, False, True, True, False]),
        mixed_token_valid_masks=torch.tensor([True, True, True, True, False]),
        prefill_has_initial_state=torch.tensor([True, True]),
        num_accepted_tokens=torch.tensor([2, 1], dtype=torch.int32),
    )
    mixed_qkv = torch.arange(T * (2 * H + HV) * D, dtype=torch.float32).view(
        T, (2 * H + HV) * D
    )
    a = torch.zeros(T, HV)
    b = torch.zeros(T, HV)
    core_attn_out = torch.empty(T, HV, D)

    qwen_gdn.QwenGatedDeltaNetAttention._forward_core_mixed_full_graph(
        layer,
        mixed_qkv,
        b,
        a,
        core_attn_out,
        metadata,
    )

    assert calls["non_spec"]["query_start_loc"].tolist() == [0, 0, 2]
    assert calls["non_spec"]["cache_indices"].tolist() == [NULL_BLOCK_ID, 9]
    assert calls["non_spec"]["output_g_exp"] is True
    assert calls["spec_conv"]["query_start_loc"].tolist() == [2, 4, 4]
    assert calls["spec_conv"]["conv_state_indices"].tolist() == [
        5,
        NULL_BLOCK_ID,
    ]
    assert calls["spec_conv"]["max_query_len"] == 3
    assert calls["spec_conv"]["num_accepted_tokens"].tolist() == [2, 1]
    assert calls["non_spec_recurrent"]["use_qk_l2norm_in_kernel"] is False
    assert calls["non_spec_recurrent"]["use_cp"] is False
    assert calls["non_spec_recurrent"]["state_indices"].tolist() == [-1, 9]
    assert calls["non_spec_recurrent"]["output_state_indices"].tolist() == [-1, 9]
    assert calls["spec_recurrent"]["use_qk_l2norm_in_kernel"] is False
    assert calls["spec_recurrent"]["cu_seqlens"].tolist() == [2, 4, 4]
    assert calls["spec_recurrent"]["ssm_state_indices"].tolist() == [
        [5, 6, 7],
        [0, 0, 0],
    ]

    # Compact order is non-spec [2, 3], spec [0, 1], invalid [4]. Non-spec
    # output is compact_index + 10; spec is compact_index + 120.
    expected = torch.tensor([122.0, 123.0, 10.0, 11.0, 0.0])
    torch.testing.assert_close(core_attn_out[:, 0, 0], expected)
    torch.testing.assert_close(core_attn_out[:, 1, 3], expected)


def _create_checkpoint_builder_and_batch(
    num_spec: int,
    prefix_match_unit: int | None = 16,
    checkpoint_offset: int = 96,
    checkpoint_block_id: int = 41,
) -> tuple[GDNAttentionMetadataBuilder, CommonAttentionMetadata, dict]:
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
    builder = GDNAttentionMetadataBuilder(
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
    return builder, common, kwargs


@pytest.mark.parametrize("num_spec", [0, 3])
@pytest.mark.parametrize(
    "prefix_match_unit, expected_offset", [(None, 64), (16, 96), (8, 96)]
)
def test_checkpoint_metadata_preserves_non_spec_order(
    num_spec, prefix_match_unit, expected_offset
):
    """Only eligible non-spec rows get a checkpoint in their detached page."""
    from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

    builder, common, kwargs = _create_checkpoint_builder_and_batch(
        num_spec, prefix_match_unit, checkpoint_offset=expected_offset
    )
    actual = builder.build(0, common, **kwargs)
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
    builder, common, kwargs = _create_checkpoint_builder_and_batch(
        num_spec, prefix_match_unit=None, checkpoint_offset=64
    )
    builder.gdn_prefill_backend = "triton"
    assert builder.build(0, common, **kwargs).aiter_checkpoint_chunk_indices is None
    builder.gdn_prefill_backend = "aiter_flydsl"

    actual = builder.build(0, common, **kwargs).aiter_checkpoint_chunk_indices

    assert actual is not None and actual.dtype == torch.int32
    assert actual.tolist() == ([1, -1] if num_spec else [-1, 1, -1])


def _build_replayssm(
    builder: GDNAttentionMetadataBuilder,
    seq_lens: list[int],
    query_lens: list[int],
    is_prefilling: list[bool],
) -> GDNAttentionMetadata:
    batch = BatchSpec(seq_lens=seq_lens, query_lens=query_lens)
    block_size = builder.kv_cache_spec.block_size
    common = create_common_attn_metadata(batch, block_size, DEVICE).replace(
        is_prefilling=torch.tensor(is_prefilling, dtype=torch.bool),
    )
    return builder.build(common_prefix_len=0, common_attn_metadata=common)


def _assert_plans_into_persistent_buffers(
    builder: GDNAttentionMetadataBuilder, meta: GDNAttentionMetadata, num_rows: int
) -> None:
    plan = meta.replay_decode_plan
    assert plan is not None
    assert plan.write_pos.data_ptr() == builder.decode_write_pos_d.data_ptr()
    assert plan.is_flush.data_ptr() == builder.decode_is_flush_d.data_ptr()
    assert plan.write_pos.numel() == plan.is_flush.numel() == num_rows


@pytest.mark.parametrize("full_cuda_graph", [False, True])
@pytest.mark.parametrize("prefix", [False, True])
def test_replayssm_update_block_table(prefix, full_cuda_graph):
    src, dst, ref = (
        _create_gdn_builder(
            use_replayssm=True,
            enable_prefix_caching=prefix,
            full_cuda_graph=full_cuda_graph,
        )
        for _ in range(3)
    )
    for size in (2, 1, 2):
        batch = BatchSpec(seq_lens=[12] * size, query_lens=[1] * size)
        slots = torch.tensor([[7], [5]], dtype=torch.int32)[:size]
        other = slots + 1
        if prefix:
            dst.mamba_aligned_state_indices = ref.mamba_aligned_state_indices = other
        source = _build(src, batch, block_table=slots)
        expected = _build(ref, batch, block_table=other)
        meta = dst.update_block_table(source, other, torch.empty(0))

        torch.testing.assert_close(source.non_spec_state_indices_tensor, slots[:, 0])
        torch.testing.assert_close(
            meta.non_spec_state_indices_tensor, expected.non_spec_state_indices_tensor
        )
        _assert_plans_into_persistent_buffers(src, source, size)
        plan = meta.replay_decode_plan
        expected_plan = expected.replay_decode_plan
        assert plan is not None and expected_plan is not None
        assert plan is source.replay_decode_plan
        assert plan.align_block_size == expected_plan.align_block_size
        torch.testing.assert_close(plan.seq_lens, expected_plan.seq_lens)


def test_replayssm_mixed_decode_plans_only_decode_slots():
    builder = _create_gdn_builder(use_replayssm=True)
    batch = BatchSpec(seq_lens=[12, 13, 6], query_lens=[1, 1, 6])
    slots = torch.tensor([[7], [5], [9]], dtype=torch.int32)
    meta = _build(builder, batch, block_table=slots)
    assert (meta.num_decodes, meta.num_prefills) == (2, 1)
    _assert_plans_into_persistent_buffers(builder, meta, 3)
    assert meta.non_spec_state_indices_tensor is not None
    assert meta.non_spec_state_indices_tensor[: meta.num_decodes].tolist() == [7, 5]
    assert meta.prefill_state_indices is not None
    assert meta.prefill_state_indices.tolist() == [9]


@pytest.mark.parametrize(
    "query_lens,drafts,slots,offsets",
    [
        ([4, 1, 2], [3, -1, 1], [7, 9, 5], [0, 4, 6]),
        ([1, 1], [0, 0], [7, 5], [0, 1, 2]),
    ],
)
def test_replayssm_spec_rows_keep_verify_offsets(query_lens, drafts, slots, offsets):
    builder = _create_gdn_builder(use_replayssm=True, num_speculative_tokens=3)
    assert builder.num_spec == 3 and builder.num_speculative_blocks == 0
    batch = BatchSpec(seq_lens=[12] * len(slots), query_lens=query_lens)
    table = torch.tensor(slots, dtype=torch.int32)[:, None]
    meta = _build(builder, batch, drafts, table)
    assert meta.num_decodes == 0 and meta.num_spec_decodes == 2
    assert meta.replay_decode_plan is None
    dst = _create_gdn_builder(use_replayssm=True, num_speculative_tokens=3)
    rebound = dst.update_block_table(meta, table + 1, torch.empty(0))
    assert rebound.replay_decode_plan is None
    assert rebound.spec_state_indices_tensor is not None
    assert rebound.spec_state_indices_tensor[:, 0].tolist() == [8, 6]
    assert meta.spec_state_indices_tensor is not None
    assert meta.spec_state_indices_tensor[:, 0].tolist() == [7, 5]
    assert meta.spec_query_start_loc is not None
    assert meta.spec_query_start_loc.tolist() == offsets
    assert meta.num_prefills == len(slots) - 2
    if meta.num_prefills:
        assert meta.prefill_state_indices is not None
        assert meta.prefill_state_indices.tolist() == [9]
        assert meta.spec_token_indx is not None
        assert meta.spec_token_indx.tolist() == [0, 1, 2, 3, 5, 6]


def test_replayssm_single_token_prefill_runs_as_decode():
    # A final single-token prefill chunk continues from the state its earlier
    # chunks left, so it decodes on the ring that their prefill reset.
    builder = _create_gdn_builder(use_replayssm=True, full_cuda_graph=True)
    meta = _build_replayssm(builder, [106, 100], [1, 1], [False, True])

    assert meta.num_decodes == 2
    assert meta.num_prefills == 0
    _assert_plans_into_persistent_buffers(builder, meta, 2)


def test_replayssm_first_token_prefill_stays_prefill():
    # A first-token prefill has no prior GDN state, so it must not be pulled
    # into the decode group.
    builder = _create_gdn_builder(use_replayssm=True)
    meta = _build_replayssm(builder, [1], [1], [True])

    assert meta.num_decodes == 0
    assert meta.num_prefills == 1
    assert meta.replay_decode_plan is None


@pytest.mark.parametrize(
    "enable_prefix_caching,match_unit,alignment",
    [(False, None, 0), (True, None, 64), (True, 16, 16)],
)
def test_replayssm_decode_plan_inputs(enable_prefix_caching, match_unit, alignment):
    """Prefix caching hands the planner each row's sequence length and the block
    size, so it restarts the ring per block and flushes on block completion."""
    builder = _create_gdn_builder(
        use_replayssm=True, enable_prefix_caching=enable_prefix_caching, block_size=64
    )
    builder.vllm_config.cache_config.prefix_match_unit = match_unit
    seq_lens = [151, 192, 201]
    meta = _build_replayssm(builder, seq_lens, [1, 1, 1], [False, False, False])

    assert meta.num_decodes == 3
    _assert_plans_into_persistent_buffers(builder, meta, 3)
    plan = meta.replay_decode_plan
    assert plan is not None
    assert plan.align_block_size == alignment
    if enable_prefix_caching:
        assert plan.seq_lens is not None
        assert plan.seq_lens.tolist() == seq_lens
    else:
        assert plan.seq_lens is None


@pytest.mark.parametrize("num_spec", [0, 3])
def test_distinct_mamba_groups_use_own_checkpoint_block_ids(num_spec):
    """Each Mamba group consumes its own scheduler-assigned checkpoint block."""
    src, common_a, kwargs = _create_checkpoint_builder_and_batch(
        num_spec, checkpoint_block_id=41
    )
    dst, common_b, _ = _create_checkpoint_builder_and_batch(
        num_spec, checkpoint_block_id=141
    )

    meta_a = src.build(0, common_a, **kwargs)
    meta_b = dst.build(0, common_b, **kwargs)

    assert meta_a.checkpoint is not None and meta_b.checkpoint is not None
    torch.testing.assert_close(
        meta_a.checkpoint.checkpoint_offsets, meta_b.checkpoint.checkpoint_offsets
    )
    assert not torch.equal(
        meta_a.checkpoint.state_indices, meta_b.checkpoint.state_indices
    )


@pytest.mark.parametrize("is_kda", [False, True], ids=["gdn", "kda"])
@pytest.mark.parametrize("num_spec", [0, 3])
def test_build_packs_flashinfer_checkpoint_plan(num_spec, is_kda):
    """The builder uploads the plan's cu_starts, rows and slots intact.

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
    builder = GDNAttentionMetadataBuilder(
        kv_cache_spec=MambaSpec(
            block_size=block_size, shapes=((16, 64),), dtypes=(torch.float16,)
        ),
        layer_names=["layer.0"],
        vllm_config=vllm_config,
        device=DEVICE,
    )
    if is_kda:
        assert builder.plan_flashinfer_kda_checkpoints
        assert not builder.plan_flashinfer_checkpoints
    else:
        builder.plan_flashinfer_checkpoints = True  # FlashInfer may be unavailable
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

    plan = builder.build(0, common, **kwargs).flashinfer_checkpoint_plan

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
