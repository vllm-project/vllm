# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GPU-free checks of the ROCm relative-attention launch selection."""

import pytest

pytest.importorskip("triton")

import vllm.platforms.rocm as rocm  # noqa: E402
from vllm.models.inkling.amd.ops import (  # noqa: E402
    fa4_rel_attention as rel_attention,
)


def test_verify_split_count():
    count = rel_attention.verify_split_count
    # Up to 32 (request, KV head) pairs target 256 programs, capped at 32.
    assert count(batch=1, num_kv_heads=4, max_kv_len=65536) == 32
    assert count(batch=8, num_kv_heads=4, max_kv_len=65536) == 8
    # Larger batches target 1024 programs.
    assert count(batch=16, num_kv_heads=4, max_kv_len=65536) == 16
    assert count(batch=256, num_kv_heads=4, max_kv_len=65536) == 1
    # At least 256 keys per split.
    assert count(batch=1, num_kv_heads=4, max_kv_len=1024) == 4
    assert count(batch=1, num_kv_heads=4, max_kv_len=1) == 1


def test_verify_split_dispatch(monkeypatch: pytest.MonkeyPatch):
    use = rel_attention.use_verify_split_kv
    monkeypatch.delenv("INKLING_VERIFY_SPLIT_KV", raising=False)
    assert use(max_query_len=2, window_left=-1, num_splits=8)
    assert use(max_query_len=4, window_left=-1, num_splits=2)
    # Single-query decode and prefill have their own paths.
    assert not use(max_query_len=1, window_left=-1, num_splits=8)
    assert not use(max_query_len=8, window_left=-1, num_splits=8)
    # Local layers and unsplit launches stay on the single-pass kernel.
    assert not use(max_query_len=2, window_left=511, num_splits=8)
    assert not use(max_query_len=2, window_left=-1, num_splits=1)

    monkeypatch.setenv("INKLING_VERIFY_SPLIT_KV", "0")
    assert not use(max_query_len=2, window_left=-1, num_splits=8)


def test_prefill_bq16_mode(monkeypatch: pytest.MonkeyPatch):
    mode = rel_attention.prefill_attn_bq16_mode
    monkeypatch.delenv("INKLING_PREFILL_ATTN_BQ16", raising=False)

    monkeypatch.setattr(rocm, "on_gfx90a", lambda: True)
    assert mode(4) == 0
    assert mode(2047) == 0
    assert mode(2048) == 2
    monkeypatch.setenv("INKLING_PREFILL_ATTN_BQ16", "0")
    assert mode(2048) == 0
    monkeypatch.setenv("INKLING_PREFILL_ATTN_BQ16", "1")
    assert mode(2048) == 1

    monkeypatch.delenv("INKLING_PREFILL_ATTN_BQ16")
    monkeypatch.setattr(rocm, "on_gfx90a", lambda: False)
    assert mode(2048) == 0
