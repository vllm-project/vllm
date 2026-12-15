# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Draft selection when the DSpark target KV cache is UltraQuant.

With AITER MHA, the default draft kernel is AITER FA on the UltraQuant layout,
reading the first KV page as a sink plus the last `dspark_draft_window` tokens
(2048 by default).
"""

from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch

from tests.v1.attention.utils import BatchSpec, create_common_attn_metadata
from vllm.model_executor.models.qwen3_dspark import Qwen3DSparkDecoderLayer
from vllm.v1.attention.backend import max_decode_query_len
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.attention.backends.rocm_aiter_fa import (
    AiterFlashAttentionBackend,
    AiterFlashAttentionMetadataBuilder,
)
from vllm.v1.attention.backends.rocm_aiter_fa_dspark import (
    AiterFlashAttentionDSparkBackend,
    AiterFlashAttentionDSparkImpl,
    AiterFlashAttentionDSparkMetadataBuilder,
)
from vllm.v1.attention.backends.utils import split_decodes_prefills_and_extends
from vllm.v1.attention.ops.dspark_draft_window import (
    DSPARK_DRAFT_SINK,
    DSPARK_DRAFT_WINDOW,
    build_draft_window_sink_tables,
    draft_window_table_width,
)
from vllm.v1.worker.gpu.spec_decode.dspark import utils as dspark_utils
from vllm.v1.worker.gpu.spec_decode.dspark.config import DSparkSpeculatorConfig
from vllm.v1.worker.gpu.spec_decode.dspark.utils import (
    _resolve_draft_kv_cache_dtype,
    _resolve_dspark_attention_backend,
)

pytestmark = pytest.mark.cpu_test


def _draft(model_type: str) -> SimpleNamespace:
    return SimpleNamespace(hf_config=SimpleNamespace(model_type=model_type))


@pytest.mark.parametrize(
    ("mha_enabled", "expected"),
    [
        (True, AttentionBackendEnum.ROCM_AITER_FA_DSPARK),
        # No AITER MHA (e.g. not gfx9): the platform default, full context.
        (False, None),
    ],
)
def test_qwen_ultraquant_target_selects_windowed_draft_with_aiter_mha(
    monkeypatch, mha_enabled, expected
):
    monkeypatch.setattr(dspark_utils, "on_gfx9", lambda: True)
    monkeypatch.setattr(
        dspark_utils.rocm_aiter_ops, "is_mha_enabled", lambda: mha_enabled
    )
    backend = _resolve_dspark_attention_backend(
        _draft("qwen3"),
        None,
        AttentionBackendEnum.ULTRAQUANT,
        "ultraquant_4bit",
    )
    assert backend is expected


def test_non_gfx9_ultraquant_target_keeps_platform_default(monkeypatch):
    # AITER FA is CDNA-only, so the AITER default must not apply elsewhere even
    # when AITER MHA reports enabled.
    monkeypatch.setattr(dspark_utils, "on_gfx9", lambda: False)
    monkeypatch.setattr(dspark_utils.rocm_aiter_ops, "is_mha_enabled", lambda: True)
    backend = _resolve_dspark_attention_backend(
        _draft("qwen3"),
        None,
        AttentionBackendEnum.ULTRAQUANT,
        "ultraquant_4bit",
    )
    assert backend is None


def test_explicit_zero_window_is_rejected_with_ultraquant_target():
    # Full-context draft pages do not fit the UltraQuant hybrid page and corrupt
    # the target's KV, so an explicit 0 fails at model init.
    with pytest.raises(ValueError, match="dspark_draft_window=0"):
        dspark_utils.validate_dspark_draft_window(0, "ultraquant_4bit")


@pytest.mark.parametrize(
    ("window", "cache_dtype"),
    [(None, "ultraquant_4bit"), (2048, "ultraquant_4bit"), (0, "auto")],
)
def test_allowed_window_passes_validation(window, cache_dtype):
    dspark_utils.validate_dspark_draft_window(window, cache_dtype)


def test_explicit_draft_backend_is_kept():
    backend = _resolve_dspark_attention_backend(
        _draft("qwen3"),
        AttentionBackendEnum.TRITON_ATTN,
        AttentionBackendEnum.ULTRAQUANT,
        "ultraquant_4bit",
    )
    assert backend is AttentionBackendEnum.TRITON_ATTN


def test_non_ultraquant_target_keeps_platform_default():
    backend = _resolve_dspark_attention_backend(
        _draft("qwen3"),
        None,
        AttentionBackendEnum.ROCM_AITER_FA,
        "fp8",
    )
    assert backend is None


def test_deepseek_draft_keeps_the_target_backend():
    backend = _resolve_dspark_attention_backend(
        _draft("deepseek_v4"),
        None,
        AttentionBackendEnum.ULTRAQUANT,
        "ultraquant_4bit",
    )
    assert backend is AttentionBackendEnum.ULTRAQUANT


def test_ultraquant_target_draft_defaults_to_auto_cache():
    # The measured UltraQuant DSpark config: 4-bit target, unquantized draft.
    assert _resolve_draft_kv_cache_dtype(None, "ultraquant_4bit", False) == "auto"


def test_explicit_draft_kv_cache_dtype_wins():
    assert _resolve_draft_kv_cache_dtype("fp8", "ultraquant_4bit", False) == "fp8"
    assert _resolve_draft_kv_cache_dtype("auto", "fp8", False) == "auto"


def test_deepseek_draft_keeps_the_target_cache_dtype():
    assert _resolve_draft_kv_cache_dtype(None, "ultraquant_4bit", True) is None


def test_fp8_target_draft_inherits_the_target_cache_dtype():
    assert _resolve_draft_kv_cache_dtype(None, "fp8", False) is None


def _vllm_config(backend, window=None, cache_dtype="auto") -> SimpleNamespace:
    return SimpleNamespace(
        attention_config=SimpleNamespace(backend=backend),
        cache_config=SimpleNamespace(cache_dtype=cache_dtype),
        speculative_config=SimpleNamespace(dspark_draft_window=window),
    )


@pytest.mark.parametrize(
    ("backend", "window", "layer_window", "expected"),
    [
        # The default window and one sink page on the windowed backend.
        (AttentionBackendEnum.ROCM_AITER_FA_DSPARK, None, None, (2048, 4)),
        (AttentionBackendEnum.ROCM_AITER_FA_DSPARK, 512, None, (512, 4)),
        # Window off: a full-attention draft cache and no sink.
        (AttentionBackendEnum.ROCM_AITER_FA_DSPARK, 0, None, (None, 0)),
        # A checkpoint that already slides keeps its own window, with no sink.
        (AttentionBackendEnum.ROCM_AITER_FA_DSPARK, None, 4096, (4096, 0)),
        # Another backend has no gather, so the config value is ignored.
        (AttentionBackendEnum.ROCM_AITER_FA, 512, None, (None, 0)),
        (None, None, None, (None, 0)),
    ],
)
def test_draft_layer_window_is_set_before_the_layer_is_built(
    backend, window, layer_window, expected
):
    got = Qwen3DSparkDecoderLayer.resolve_draft_window(
        _vllm_config(backend, window), layer_window
    )
    assert got == (expected[0], expected[1])
    assert DSPARK_DRAFT_WINDOW == 2048 and DSPARK_DRAFT_SINK > 0


def _impl(sliding_window, kv_sink_len):
    return AiterFlashAttentionDSparkImpl(
        num_heads=48,
        head_size=256,
        scale=256**-0.5,
        num_kv_heads=8,
        alibi_slopes=None,
        sliding_window=sliding_window,
        kv_cache_dtype="auto",
        kv_sink_len=kv_sink_len,
    )


def test_windowed_impl_gathers_instead_of_using_the_kernel_window():
    impl = _impl(2048, DSPARK_DRAFT_SINK)
    assert impl.draft_window == 2048
    assert impl.kv_sink_len == DSPARK_DRAFT_SINK
    # The kernel must not apply the window to the already packed table.
    assert impl.sliding_window == (-1, -1)


def test_sinkless_sliding_layer_keeps_the_kernel_window():
    impl = _impl(4096, 0)
    assert impl.draft_window == 0
    assert impl.sliding_window == (4095, 0)


def test_full_context_impl_has_no_window():
    impl = _impl(None, 0)
    assert impl.draft_window == 0
    assert impl.sliding_window == (-1, -1)


@dataclass
class _BuiltMetadata:
    num_decodes: int
    num_prefills: int
    num_extends: int
    block_table: torch.Tensor
    seq_lens: torch.Tensor


_BLOCK = 784


def _window_builder(monkeypatch, metadata, max_num_reqs=4):
    """The DSpark builder over a stubbed parent build."""
    builder = AiterFlashAttentionDSparkMetadataBuilder.__new__(
        AiterFlashAttentionDSparkMetadataBuilder
    )
    builder.block_size = _BLOCK
    builder.draft_window = DSPARK_DRAFT_WINDOW
    builder.draft_sink = DSPARK_DRAFT_SINK
    width = draft_window_table_width(_BLOCK, DSPARK_DRAFT_WINDOW, DSPARK_DRAFT_SINK)
    builder._window_block_table = torch.full(
        (max_num_reqs, width), -1, dtype=torch.int32
    )
    builder._window_seq_lens = torch.zeros(max_num_reqs, dtype=torch.int32)
    monkeypatch.setattr(
        AiterFlashAttentionMetadataBuilder,
        "build",
        lambda self, *args, **kwargs: metadata,
    )
    return builder


def _built(num_reqs, num_prefills=0, num_extends=0, seq_len=10_000, num_decodes=None):
    num_blocks = seq_len // _BLOCK + 1
    return _BuiltMetadata(
        num_decodes=num_reqs if num_decodes is None else num_decodes,
        num_prefills=num_prefills,
        num_extends=num_extends,
        block_table=torch.arange(num_reqs * num_blocks, dtype=torch.int32).view(
            num_reqs, num_blocks
        )
        + 1,
        seq_lens=torch.full((num_reqs,), seq_len, dtype=torch.int32),
    )


def test_builder_packs_the_window_once_into_persistent_buffers(monkeypatch):
    """Every draft layer of the group reads the one table the builder packs."""
    metadata = _built(num_reqs=3)
    builder = _window_builder(monkeypatch, metadata)
    first = builder.build(0, None)
    second = builder.build(0, None)
    expected_table, expected_lens = build_draft_window_sink_tables(
        metadata.block_table,
        metadata.seq_lens,
        block_size=_BLOCK,
        window=DSPARK_DRAFT_WINDOW,
        sink=DSPARK_DRAFT_SINK,
    )
    assert torch.equal(first.block_table, expected_table)
    assert torch.equal(first.seq_lens, expected_lens)
    # Same storage every step, so a captured CUDA graph reads the new table.
    assert first.block_table.data_ptr() == second.block_table.data_ptr()
    assert first.block_table.data_ptr() == builder._window_block_table.data_ptr()
    # The sink is the first page; the window starts past it.
    assert first.block_table[:, 0].tolist() == metadata.block_table[:, 0].tolist()


def test_windowed_draft_windows_only_the_decode_rows(monkeypatch):
    """CUDA graph capture builds metadata for every attention group from dummy
    batches, and a mixed graph's dummy batch is one prefill row plus short
    rows, all over zeroed block tables. The window gather covers the decode
    rows; the rest of the table is left untouched."""
    metadata = _built(4, num_prefills=2, num_decodes=2)
    builder = _window_builder(monkeypatch, metadata)
    built = builder.build(0, None)
    # The two decode rows are windowed into the persistent buffer.
    assert built.block_table.data_ptr() == builder._window_block_table.data_ptr()
    assert built.block_table.shape[0] == 2
    assert builder._window_block_table[2:].eq(-1).all()


def _fp8_metadata():
    return SimpleNamespace(
        causal=False,
        num_decodes=2,
        num_prefills=0,
        num_extends=0,
        decode_metadata=SimpleNamespace(max_query_len=8),
    )


@pytest.mark.parametrize(
    ("sliding_window", "kv_sink_len"), [(None, 0), (2048, DSPARK_DRAFT_SINK)]
)
def test_fp8_draft_takes_the_noncausal_path_with_or_without_the_window(
    sliding_window, kv_sink_len
):
    impl = AiterFlashAttentionDSparkImpl(
        num_heads=48,
        head_size=256,
        scale=256**-0.5,
        num_kv_heads=8,
        alibi_slopes=None,
        sliding_window=sliding_window,
        kv_cache_dtype="fp8",
        kv_sink_len=kv_sink_len,
    )
    assert impl._fp8_noncausal_decode(_fp8_metadata())


def test_only_the_dspark_backend_declares_a_kv_sink_window():
    # The model asks the backend for this capability. It does not compare
    # the backend's name, so the declaration has to live on the backend.
    assert AiterFlashAttentionDSparkBackend.supports_kv_sink_window() is True
    assert AiterFlashAttentionBackend.supports_kv_sink_window() is False


def _split_draft_batch(query_len, seq_len, threshold, num_reqs=3):
    metadata = create_common_attn_metadata(
        BatchSpec(seq_lens=[seq_len] * num_reqs, query_lens=[query_len] * num_reqs),
        block_size=16,
        device=torch.device("cpu"),
    )
    return split_decodes_prefills_and_extends(metadata, threshold)


def _decode_threshold(num_speculative_tokens):
    # The AITER FA builder takes its decode threshold from this. DSpark adds
    # no drafting slots of its own.
    extra_slots = DSparkSpeculatorConfig.max_num_new_slots_for_drafting.fget(None)
    spec = SimpleNamespace(
        num_speculative_tokens=num_speculative_tokens,
        max_num_new_slots_for_drafting=extra_slots,
    )
    return max_decode_query_len(SimpleNamespace(speculative_config=spec))


@pytest.mark.parametrize("seq_len", [1_000, DSPARK_DRAFT_WINDOW + 784 + 8, 200_000])
@pytest.mark.parametrize("query_len", [7, 8])
def test_draft_step_rows_are_decodes_at_any_context(query_len, seq_len):
    """A DSpark draft step is N = num_speculative_tokens query tokens per request
    (1 + N for a speculators-format checkpoint). The builder's decode threshold
    is 1 + N, so no draft row is a prefill or extend, whatever its context. That
    is why the windowed draft can assert it never sees one."""
    threshold = _decode_threshold(7)
    assert threshold == 8
    assert _split_draft_batch(query_len, seq_len, threshold) == (
        3,
        0,
        0,
        3 * query_len,
        0,
        0,
    )


def test_a_query_longer_than_the_threshold_is_an_extend():
    # The other side of the rule: past the threshold a row with context is an
    # extend, which the windowed draft would refuse.
    threshold = _decode_threshold(7)
    assert _split_draft_batch(threshold + 1, 200_000, threshold) == (
        0,
        3,
        0,
        0,
        3 * (threshold + 1),
        0,
    )
