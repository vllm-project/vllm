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
    draft_window_table_width,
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


def test_table_width_covers_the_sink_and_an_unaligned_window():
    # One sink page, 2048 / 784 -> 3 window pages, plus one for the offset.
    assert draft_window_table_width(784, DSPARK_DRAFT_WINDOW, DSPARK_DRAFT_SINK) == 5
    assert draft_window_table_width(64, DSPARK_DRAFT_WINDOW, 0) == 33


def test_any_multiple_of_16_is_a_kernel_block():
    from vllm.v1.attention.backend import MultipleOf
    from vllm.v1.attention.backends.rocm_aiter_fa_dspark import (
        AiterFlashAttentionDSparkBackend as backend,
    )

    assert backend.get_supported_kernel_block_sizes() == [MultipleOf(16)]
    for block in (16, 112, 448, 784, 1568, 3136):
        assert backend.supports_block_size(block)
    assert not backend.supports_block_size(17)


def test_swa_layer_block_divides_the_manager_block():
    """The sliding-window path picks its block from the kernel sizes, so a
    backend that lists no fixed size must still get a block that divides the
    manager block."""
    from vllm.model_executor.layers.attention.attention import (
        _largest_kernel_block_within,
    )
    from vllm.v1.attention.backends.rocm_aiter_fa_dspark import (
        AiterFlashAttentionDSparkBackend as backend,
    )

    block = _largest_kernel_block_within(
        backend, 4096, 4096 * 3136, 64, None, divisor_of=3136
    )
    assert block == 3136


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


@pytest.mark.parametrize("window", [0, -1])
def test_window_tables_refuse_a_missing_window(window):
    """A silent passthrough would hand the kernel an unwindowed table."""
    with pytest.raises(AssertionError, match="positive window"):
        build_draft_window_sink_tables(
            torch.arange(8, dtype=torch.int32).view(1, -1),
            torch.tensor([100], dtype=torch.int32),
            block_size=64,
            window=window,
            sink=DSPARK_DRAFT_SINK,
        )
