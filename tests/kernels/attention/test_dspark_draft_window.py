# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DSpark draft window: sink pages packed in front of the recent tokens."""

from types import SimpleNamespace

import pytest
import torch

from vllm.v1.attention.ops.dspark_draft_window import (
    DSPARK_DRAFT_SINK,
    DSPARK_DRAFT_WINDOW,
    build_draft_window_sink_tables,
    dense_draft_block,
    resolve_draft_window,
)


def test_short_sequence_keeps_its_real_pages():
    block = 64
    table = torch.arange(8, dtype=torch.int32).view(1, -1)
    seq_lens = torch.tensor([100], dtype=torch.int32)
    pages, packed = build_draft_window_sink_tables(
        table,
        seq_lens,
        block_size=block,
        window=DSPARK_DRAFT_WINDOW,
        sink=DSPARK_DRAFT_SINK,
    )
    assert int(packed[0]) == 100
    assert int(pages[0, 0]) == 0
    assert int(pages[0, 1]) == 1


def test_long_sequence_keeps_the_sink_and_the_recent_window():
    block = 64
    n_blocks = 200
    table = torch.arange(n_blocks, dtype=torch.int32).view(1, -1)
    seq_len = 10_000
    pages, packed = build_draft_window_sink_tables(
        table,
        torch.tensor([seq_len], dtype=torch.int32),
        block_size=block,
        window=DSPARK_DRAFT_WINDOW,
        sink=DSPARK_DRAFT_SINK,
    )
    # One sink page (4 tokens round up to 64) plus the tokens from the window.
    win_start = max(1, (seq_len - DSPARK_DRAFT_WINDOW) // block)
    expect = block + (seq_len - win_start * block)
    assert int(packed[0]) == expect
    assert int(pages[0, 0]) == 0
    assert int(pages[0, 1]) == win_start
    used = (seq_len + block - 1) // block
    assert int(pages[0, used - win_start]) == used - 1


def _target_page_config(page_bytes: int | None) -> SimpleNamespace:
    return SimpleNamespace(
        cache_config=SimpleNamespace(mamba_page_size_padded=page_bytes)
    )


def _customize(monkeypatch, *, page_bytes, head_size=128, block_size=3136):
    from vllm.v1.attention.backends import rocm_aiter_fa_dspark as backend
    from vllm.v1.kv_cache_interface import AttentionSpec

    monkeypatch.setattr(
        backend,
        "get_current_vllm_config_or_none",
        lambda: _target_page_config(page_bytes),
    )
    spec = AttentionSpec(
        block_size=block_size,
        num_kv_heads=8,
        head_size=head_size,
        dtype=torch.bfloat16,
    )
    return backend.AiterFlashAttentionDSparkBackend.customize_spec(spec)


# One UltraQuant block: 3136 tokens at 1088 B/token/layer.
_UQ_PAGE = 3136 * 1088


def test_draft_block_is_derived_from_the_ultraquant_page(monkeypatch):
    # A bf16 draft token is 4096 B here, so 784 tokens is the largest divisor of
    # 3136 that fits under the UltraQuant page.
    assert _customize(monkeypatch, page_bytes=_UQ_PAGE).block_size == 784
    assert dense_draft_block(3136, 4096, _UQ_PAGE) == 784


def test_draft_block_follows_the_target_page(monkeypatch):
    # A smaller target page gives a smaller draft block, not a fixed 784.
    assert dense_draft_block(3136, 4096, _UQ_PAGE // 2) == 224
    assert dense_draft_block(3136, 4096, 16 * 4096 - 1) is None


def test_no_target_page_leaves_the_draft_block(monkeypatch):
    assert _customize(monkeypatch, page_bytes=None).block_size == 3136


def test_unsupported_derived_block_keeps_the_manager_block(monkeypatch):
    # A narrower head makes a 1568-token page fit, which no kernel is listed for.
    spec = _customize(monkeypatch, page_bytes=_UQ_PAGE, head_size=64)
    assert spec.block_size == 3136


@pytest.mark.parametrize(
    ("requested", "windowed", "expected"),
    [
        (None, True, DSPARK_DRAFT_WINDOW),
        (0, True, 0),
        (512, True, 512),
        (None, False, 0),
        (0, False, 0),
        (512, False, 0),
    ],
)
def test_resolve_draft_window(requested, windowed, expected):
    spec = SimpleNamespace(dspark_draft_window=requested)
    assert resolve_draft_window(spec, windowed_backend=windowed) == expected


def test_resolve_draft_window_without_speculative_config():
    assert resolve_draft_window(None, windowed_backend=True) == DSPARK_DRAFT_WINDOW
    assert resolve_draft_window(None, windowed_backend=False) == 0


def test_window_tables_refuse_seq_lens_on_another_device():
    """A silent return would hand the kernel an unwindowed table."""
    table = torch.empty((1, 8), dtype=torch.int32, device="meta")
    with pytest.raises(AssertionError, match="seq_lens is on"):
        build_draft_window_sink_tables(
            table,
            torch.tensor([100], dtype=torch.int32),
            block_size=64,
            window=DSPARK_DRAFT_WINDOW,
            sink=DSPARK_DRAFT_SINK,
        )


def test_sink_window_reserves_the_leading_block():
    from vllm.utils.math_utils import cdiv
    from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager

    config = SlidingWindowManager.config(sliding_window=2048, sink_len=4)
    blocks = SlidingWindowManager.max_admission_blocks(
        config,
        block_size=784,
        max_in_flight_tokens=8192,
        max_model_len=262144,
    )
    assert blocks == cdiv(2048 - 1 + 8192, 784) + 1 + 1
    assert SlidingWindowManager.prefix_cacheable(config) is False


def test_sink_group_is_not_masked_by_the_worker():
    """The worker nulls every block before `reach`. That would null the pinned
    sink page, and a large null page of zero keys dilutes the softmax of the
    whole draft. A sink group must opt out of the mask."""
    from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager

    plain = SlidingWindowManager.config(sliding_window=DSPARK_DRAFT_WINDOW)
    sink = SlidingWindowManager.config(
        sliding_window=DSPARK_DRAFT_WINDOW, sink_len=DSPARK_DRAFT_SINK
    )
    assert SlidingWindowManager.sliding_window_reach(plain) == DSPARK_DRAFT_WINDOW - 1
    assert SlidingWindowManager.sliding_window_reach(sink) == 0
