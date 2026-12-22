# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

from tests.v1.attention.utils import BatchSpec, create_common_attn_metadata
from vllm.config import CUDAGraphMode
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.platforms import current_platform
from vllm.v1.attention.backends.triton_attn import TritonAttentionMetadataBuilder
from vllm.v1.attention.backends.triton_attn_diffkv import (
    TritonAttentionDiffKVMetadataBuilder,
)
from vllm.v1.attention.backends.triton_attn_tuning import get_split_kv_segments
from vllm.v1.kv_cache_interface import AttentionSpec


# 64 segments only while num_seqs * num_kv_heads * 16 < 188 SMs on SM12.0 and
# the 64-segment scratch holds every query token (e.g. multi-query verify).
@pytest.mark.parametrize(
    "builder_cls",
    [TritonAttentionMetadataBuilder, TritonAttentionDiffKVMetadataBuilder],
)
@pytest.mark.parametrize(
    "capability,num_kv_heads,num_seqs,query_len,segments",
    [
        ((12, 0), 1, 11, 1, 64),
        ((12, 0), 1, 12, 1, 16),
        ((12, 0), 8, 1, 1, 64),
        ((12, 0), 8, 2, 1, 16),
        ((9, 0), 1, 1, 1, 16),
        ((12, 0), 1, 2, 4, 64),
        ((12, 0), 1, 10, 4, 16),
    ],
)
def test_split_k_segments_follow_sm_occupancy(
    monkeypatch, builder_cls, capability, num_kv_heads, num_seqs, query_len, segments
):
    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(current_platform, "is_rocm", lambda: False)
    monkeypatch.setattr(
        current_platform, "is_device_capability", lambda cap: cap == capability
    )
    monkeypatch.setattr(current_platform, "num_compute_units", lambda: 188)
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            get_num_attention_heads=lambda _: 8,
            get_num_kv_heads=lambda _: num_kv_heads,
            get_head_size=lambda: 128,
            rswa_window=None,
        ),
        parallel_config=None,
        scheduler_config=SimpleNamespace(max_num_seqs=16),
        speculative_config=None,
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.NONE, static_forward_context={}
        ),
    )
    spec = AttentionSpec(
        block_size=16, num_kv_heads=num_kv_heads, head_size=128, dtype=torch.bfloat16
    )
    builder = builder_cls(spec, ["layer.0"], config, "cpu")
    batch = BatchSpec(seq_lens=[128] * num_seqs, query_lens=[query_len] * num_seqs)
    metadata = builder.build(0, create_common_attn_metadata(batch, 16, "cpu"))
    assert metadata.num_par_softmax_segments == segments
    assert metadata.softmax_segm_output.shape[2] == segments
    assert metadata.softmax_segm_max.shape[0] >= num_seqs * query_len
    # DiffKV re-allocates the output; it must stay sized like the base buffers.
    assert builder.softmax_segm_output.shape[0] == builder.softmax_segm_max.shape[0]
    assert (
        metadata.softmax_segm_output.data_ptr()
        == builder.softmax_segm_output.data_ptr()
    )


TRITON_BUILDERS = [TritonAttentionMetadataBuilder, TritonAttentionDiffKVMetadataBuilder]
# A ROCm backend can only be imported with a ROCm build of torch.
ROCM_DRAFT_UPDATE_BUILDERS: list[type] = []
if current_platform.is_rocm():
    from vllm.v1.attention.backends.rocm_aiter_unified_attn import (
        RocmAiterUnifiedAttentionMetadataBuilder,
    )

    ROCM_DRAFT_UPDATE_BUILDERS.append(RocmAiterUnifiedAttentionMetadataBuilder)


def _draft_builder(builder_cls, rswa_window: int | None):
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            get_num_attention_heads=lambda _: 8,
            get_num_kv_heads=lambda _: 1,
            get_head_size=lambda: 128,
            rswa_window=rswa_window,
        ),
        parallel_config=None,
        scheduler_config=SimpleNamespace(max_num_seqs=16),
        speculative_config=None,
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.NONE, static_forward_context={}
        ),
    )
    spec = AttentionSpec(
        block_size=16, num_kv_heads=1, head_size=128, dtype=torch.bfloat16
    )
    return builder_cls(spec, ["layer.0"], config, "cpu")


def _draft_decode_batch(seq_lens: list[int]):
    batch = BatchSpec(seq_lens=seq_lens, query_lens=[1] * len(seq_lens))
    return create_common_attn_metadata(batch, 16, "cpu")


# Only the Triton backends support RSWA.
@pytest.mark.parametrize(
    "builder_cls,rswa_window",
    [(cls, rswa) for cls in TRITON_BUILDERS for rswa in (None, 64)]
    + [(cls, None) for cls in ROCM_DRAFT_UPDATE_BUILDERS],
)
def test_draft_decode_update_flag_matches_build_writes(builder_cls, rswa_window):
    """The update is a no-op, so the builder may claim support only when
    build() writes no builder-owned tensor that a captured graph reads."""
    builder = _draft_builder(builder_cls, rswa_window)
    common_metadata = _draft_decode_batch([5, 9])
    common_metadata.rswa_prefix_lens = torch.tensor([3, 7], dtype=torch.int32)

    def owned_bytes():
        # Bytes, not values: uninitialized scratch may hold NaNs.
        return {
            name: value.view(torch.uint8).clone()
            for name, value in vars(builder).items()
            if isinstance(value, torch.Tensor)
        }

    before = owned_bytes()
    builder.build(0, common_metadata)
    after = owned_bytes()

    written = [name for name in before if not torch.equal(before[name], after[name])]
    assert builder.supports_draft_decode_metadata_update is (not written)
    assert builder.supports_draft_decode_metadata_update is (rswa_window is None)


@pytest.mark.parametrize("builder_cls", TRITON_BUILDERS + ROCM_DRAFT_UPDATE_BUILDERS)
def test_draft_decode_update_matches_fresh_build(builder_cls):
    """A replayed graph reads metadata built at capture; after an in-place
    update it must match a fresh build of the replayed batch."""
    torch.manual_seed(0)
    builder = _draft_builder(builder_cls, rswa_window=None)
    captured = _draft_decode_batch([100, 120])
    metadata = builder.build(0, captured)

    replayed = _draft_decode_batch([128, 30])
    # The replayed batch arrives through the same persistent input buffers.
    captured.seq_lens.copy_(replayed.seq_lens)
    captured.block_table_tensor.copy_(replayed.block_table_tensor)
    builder.update_draft_decode_metadata(metadata)

    expected = _draft_builder(builder_cls, rswa_window=None).build(0, replayed)
    assert torch.equal(metadata.seq_lens, expected.seq_lens)
    assert torch.equal(metadata.block_table, expected.block_table)
    assert torch.equal(metadata.query_start_loc, expected.query_start_loc)


# CDNA3 uses 64 segments until the 16-segment grid reaches about two programs per
# CU: (2 * 304 - 1) // (16 * num_kv_heads) requests.
@pytest.mark.skipif(
    not current_platform.is_cuda_alike(),
    reason="Imports vllm.platforms.rocm, whose module init requires a CUDA or "
    "ROCm torch build; not importable on XPU/CPU/TPU.",
)
@pytest.mark.parametrize(
    "builder_cls",
    [TritonAttentionMetadataBuilder, TritonAttentionDiffKVMetadataBuilder],
)
@pytest.mark.parametrize(
    "cdna_version,num_kv_heads,num_seqs,query_len,segments",
    [
        (3, 8, 1, 1, 64),
        (3, 8, 4, 1, 64),
        (3, 8, 5, 1, 16),
        (3, 2, 18, 1, 64),
        (3, 2, 19, 1, 16),
        (3, 2, 4, 4, 64),
        (4, 8, 1, 1, 16),  # CDNA4 remains untested
        (2, 8, 1, 1, 16),  # CDNA2 keeps 16
    ],
)
def test_split_k_segments_follow_cu_occupancy_cdna3(
    monkeypatch, builder_cls, cdna_version, num_kv_heads, num_seqs, query_len, segments
):
    monkeypatch.setattr(current_platform, "is_cuda", lambda: False)
    monkeypatch.setattr(current_platform, "is_rocm", lambda: True)
    monkeypatch.setattr("vllm.platforms.rocm.get_cdna_version", lambda: cdna_version)
    monkeypatch.setattr(current_platform, "num_compute_units", lambda: 304)
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            get_num_attention_heads=lambda _: 16,
            get_num_kv_heads=lambda _: num_kv_heads,
            get_head_size=lambda: 128,
            rswa_window=None,
        ),
        parallel_config=None,
        scheduler_config=SimpleNamespace(max_num_seqs=32),
        speculative_config=None,
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.NONE, static_forward_context={}
        ),
    )
    spec = AttentionSpec(
        block_size=16, num_kv_heads=num_kv_heads, head_size=128, dtype=torch.bfloat16
    )
    builder = builder_cls(spec, ["layer.0"], config, "cpu")
    batch = BatchSpec(seq_lens=[128] * num_seqs, query_lens=[query_len] * num_seqs)
    metadata = builder.build(0, create_common_attn_metadata(batch, 16, "cpu"))
    assert metadata.num_par_softmax_segments == segments
    assert metadata.softmax_segm_output.shape[2] == segments
    assert metadata.softmax_segm_max.shape[0] >= num_seqs * query_len
    # DiffKV re-allocates the output; it must stay sized like the base buffers.
    assert builder.softmax_segm_output.shape[0] == builder.softmax_segm_max.shape[0]
    assert (
        metadata.softmax_segm_output.data_ptr()
        == builder.softmax_segm_output.data_ptr()
    )


def test_whisper_block_pooling_preserves_expanded_slot_mapping():
    """The wrapper's cache writer needs pooled slots, including padding."""
    from tests.v1.attention.utils import create_vllm_config
    from vllm.model_executor.models.whisper_causal import (
        create_whisper_attention_backend_with_block_pooling,
    )
    from vllm.v1.attention.backends.triton_attn import TritonAttentionBackend

    config = create_vllm_config(max_num_seqs=2, max_num_batched_tokens=16)
    spec = AttentionSpec(
        block_size=16, num_kv_heads=1, head_size=128, dtype=torch.bfloat16
    )
    backend = create_whisper_attention_backend_with_block_pooling(
        TritonAttentionBackend, block_pool_size=4
    )
    builder = backend.get_builder_cls()(spec, ["layer.0"], config, torch.device("cpu"))
    common = _draft_decode_batch([2, 3])
    common.slot_mapping = torch.tensor([2, -1], dtype=torch.int64)

    metadata = builder.build(0, common)

    assert torch.equal(
        metadata.slot_mapping, torch.tensor([8, 9, 10, 11, -1, -1, -1, -1])
    )


class _RDNAAttentionLayer(AttentionLayerBase):
    """The attributes the TRITON_ATTN builder reads from an attention layer."""

    def __init__(self, num_heads: int, sliding_window: int | None, sinks=None):
        self.impl = SimpleNamespace(num_heads=num_heads, sinks=sinks)
        self.sliding_window = sliding_window

    def get_attn_backend(self):
        raise NotImplementedError

    def get_kv_cache_config(self, vllm_config):
        raise NotImplementedError


def _rdna_builder(
    monkeypatch,
    arch: str,
    num_heads: int,
    num_kv_heads: int,
    sliding_window: int = 0,
    num_speculative_tokens: int | None = None,
    capture_sizes: list[int] | None = None,
    layers: list[_RDNAAttentionLayer] | None = None,
) -> TritonAttentionMetadataBuilder:
    if layers is None:
        layers = [_RDNAAttentionLayer(num_heads, sliding_window or None)]
    named_layers = {f"layer.{i}": layer for i, layer in enumerate(layers)}
    monkeypatch.setattr(current_platform, "is_cuda", lambda: False)
    monkeypatch.setattr(current_platform, "is_rocm", lambda: True)
    monkeypatch.setattr("vllm.platforms.rocm.get_cdna_version", lambda: None)
    monkeypatch.setattr("vllm.platforms.rocm.on_gfx1201", lambda: arch == "gfx1201")
    monkeypatch.setattr("vllm.platforms.rocm.on_gfx1100", lambda: arch == "gfx1100")
    monkeypatch.setattr(current_platform, "num_compute_units", lambda device_id=0: 64)
    speculative_config = None
    if num_speculative_tokens is not None:
        speculative_config = SimpleNamespace(
            num_speculative_tokens=num_speculative_tokens,
            speculator_config=SimpleNamespace(parallel_drafting=False),
        )
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            get_num_attention_heads=lambda _: num_heads,
            get_num_kv_heads=lambda _: num_kv_heads,
            get_head_size=lambda: 64,
            rswa_window=None,
        ),
        parallel_config=None,
        scheduler_config=SimpleNamespace(max_num_seqs=128),
        speculative_config=speculative_config,
        compilation_config=SimpleNamespace(
            cudagraph_mode=(
                CUDAGraphMode.FULL_AND_PIECEWISE
                if capture_sizes
                else CUDAGraphMode.NONE
            ),
            cudagraph_capture_sizes=capture_sizes,
            static_forward_context=named_layers,
        ),
    )
    spec = AttentionSpec(
        block_size=16, num_kv_heads=num_kv_heads, head_size=64, dtype=torch.bfloat16
    )
    return TritonAttentionMetadataBuilder(spec, list(named_layers), config, "cpu")


requires_rocm_platform = pytest.mark.skipif(
    not current_platform.is_cuda_alike(),
    reason="Importing vllm.platforms.rocm requires a CUDA or ROCm torch build.",
)


@requires_rocm_platform
@pytest.mark.parametrize("arch", ["gfx1201", "gfx1100"])
@pytest.mark.parametrize("num_kv_heads", [1, 8])
@pytest.mark.parametrize("sliding_window", [0, 1024])
@pytest.mark.parametrize("num_speculative_tokens", [None, 3])
def test_split_kv_scratch_holds_every_tuned_batch(
    monkeypatch, arch, num_kv_heads, sliding_window, num_speculative_tokens
):
    builder = _rdna_builder(
        monkeypatch,
        arch,
        4 * num_kv_heads,
        num_kv_heads,
        sliding_window,
        num_speculative_tokens,
    )
    kinds = [("decode", builder.seq_threshold_3D_decode, 1)]
    if num_speculative_tokens is not None:
        kinds.append(("spec_decode", builder.seq_threshold_3D_spec_decode, 4))
    for kind, threshold, query_len in kinds:
        for num_seqs in range(1, threshold + 1):
            batch = BatchSpec(
                seq_lens=[256] * num_seqs, query_lens=[query_len] * num_seqs
            )
            metadata = builder.build(0, create_common_attn_metadata(batch, 16, "cpu"))
            segments = get_split_kv_segments(
                builder.tuned_device, builder.layer_shape, kind, num_seqs
            )
            assert metadata.num_par_softmax_segments == segments
            assert metadata.softmax_segm_output.shape[2] == segments
            assert metadata.softmax_segm_max.shape[0] >= num_seqs * query_len


@requires_rocm_platform
@pytest.mark.parametrize("arch", ["gfx1201", "gfx1100"])
@pytest.mark.parametrize("num_kv_heads", [1, 3, 8])
@pytest.mark.parametrize("sliding_window", [0, 1024])
def test_split_kv_threshold_is_a_cudagraph_capture_size(
    monkeypatch, arch, num_kv_heads, sliding_window
):
    """Otherwise a batch and the larger graph it replays could differ in 2D/3D."""
    capture_sizes = [1, 2, 4] + list(range(8, 129, 8))
    builder = _rdna_builder(
        monkeypatch,
        arch,
        4 * num_kv_heads,
        num_kv_heads,
        sliding_window,
        capture_sizes=capture_sizes,
    )
    assert builder.seq_threshold_3D_decode in [0, *capture_sizes]


@requires_rocm_platform
@pytest.mark.parametrize("arch", ["gfx1201", "gfx1100"])
@pytest.mark.parametrize(
    "other_layer,tuned",
    [
        ({"sliding_window": None, "sinks": torch.ones(4)}, True),
        # Only possible when the hybrid KV cache manager is disabled.
        ({"sliding_window": 4096}, False),
    ],
)
def test_split_kv_tuning_of_mixed_layer_groups(monkeypatch, arch, other_layer, tuned):
    """A group is tuned unless its layers have different sliding windows."""
    layers = [_RDNAAttentionLayer(4, None), _RDNAAttentionLayer(4, **other_layer)]
    builder = _rdna_builder(monkeypatch, arch, 4, 1, layers=layers)
    assert builder.split_kv_decode == tuned
