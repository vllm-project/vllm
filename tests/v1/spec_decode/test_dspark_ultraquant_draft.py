# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Draft selection when the DSpark target KV cache is UltraQuant.

The default draft kernel is AITER FA on the UltraQuant layout, reading the
first KV page as a sink plus the last ``dspark_draft_window`` tokens (2048 by
default).
"""

from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch

from tests.v1.attention.utils import BatchSpec, create_common_attn_metadata
from vllm.model_executor.models.qwen3_dspark import Qwen3DSparkDecoderLayer
from vllm.v1.attention.backend import max_decode_query_len
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.attention.backends.rocm_aiter_fa import AiterFlashAttentionBackend
from vllm.v1.attention.backends.rocm_aiter_fa_dspark import (
    AiterFlashAttentionDSparkBackend,
    AiterFlashAttentionDSparkImpl,
    _window_decode_metadata,
)
from vllm.v1.attention.backends.utils import split_decodes_prefills_and_extends
from vllm.v1.attention.ops.dspark_draft_window import (
    DSPARK_DRAFT_SINK,
    DSPARK_DRAFT_WINDOW,
)
from vllm.v1.worker.gpu.spec_decode.dspark.config import DSparkSpeculatorConfig
from vllm.v1.worker.gpu.spec_decode.dspark.utils import (
    _resolve_draft_kv_cache_dtype,
    _resolve_dspark_attention_backend,
)

pytestmark = pytest.mark.cpu_test


def _draft(model_type: str) -> SimpleNamespace:
    return SimpleNamespace(hf_config=SimpleNamespace(model_type=model_type))


def test_qwen_ultraquant_target_selects_windowed_draft():
    backend = _resolve_dspark_attention_backend(
        _draft("qwen3"),
        None,
        AttentionBackendEnum.ULTRAQUANT,
        "ultraquant_4bit",
    )
    assert backend is AttentionBackendEnum.ROCM_AITER_FA_DSPARK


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


def _vllm_config(backend, window=None) -> SimpleNamespace:
    return SimpleNamespace(
        attention_config=SimpleNamespace(backend=backend),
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


def _metadata(num_decodes, num_prefills=0, num_extends=0):
    return SimpleNamespace(
        num_decodes=num_decodes,
        num_prefills=num_prefills,
        num_extends=num_extends,
        block_table=torch.zeros((num_decodes + num_prefills + num_extends, 4)),
        seq_lens=torch.ones(num_decodes + num_prefills + num_extends),
    )


@pytest.mark.parametrize(
    ("decodes", "prefills", "extends"),
    [(2, 1, 0), (2, 0, 1), (2, 2, 3), (0, 1, 0), (0, 0, 2)],
)
def test_windowed_draft_refuses_prefill_and_extend_rows(decodes, prefills, extends):
    """The window gather rewrites only decode rows, and the cache manager frees
    the middle of the draft's pages, so a prefill or extend row would read
    freed blocks. The draft layers never receive them (a stress run with
    chunked 32k prefills saw only decode rows), so say so loudly. That holds
    for a batch with no decode rows too."""
    impl = _impl(2048, DSPARK_DRAFT_SINK)
    with pytest.raises(AssertionError, match="prefill/extend rows"):
        impl.forward(
            layer=None,
            query=None,
            key=None,
            value=None,
            kv_cache=None,
            attn_metadata=_metadata(decodes, prefills, extends),
            output=None,
        )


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


@dataclass
class _RowMetadata:
    block_table: torch.Tensor
    seq_lens: torch.Tensor


def test_window_metadata_refuses_seq_lens_on_another_device():
    """The decode rows are pointed at the packed window. A seq_lens tensor on
    another device (the CPU during capture) must raise, not return the
    unwindowed metadata."""
    metadata = _RowMetadata(
        block_table=torch.zeros((3, 0), dtype=torch.int32),
        seq_lens=torch.ones(3, dtype=torch.int32),
    )
    page_win = torch.empty((2, 4), dtype=torch.int32, device="meta")
    seq_win = torch.empty(2, dtype=torch.int32, device="meta")
    with pytest.raises(AssertionError, match="seq_lens is on"):
        _window_decode_metadata(metadata, 2, page_win, seq_win)
