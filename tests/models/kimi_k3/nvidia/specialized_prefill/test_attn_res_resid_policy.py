# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-shape policy of prefill AttnRes dataflow C (attn_res_resid, CPU): a
prefill forward runs it from `MIN_ROWS` rows per rank only (below that the
reduce-store GEMM is slower than the stock GEMM + AttnRes with a delta), the
decoder layer asks the policy before enabling the attention-side producer (the
KDA o_proj), and the AttnRes after it then reads the prefix alone."""

from types import SimpleNamespace

import pytest
import torch

pytestmark = pytest.mark.cpu_test


def test_use_for_threshold():
    from vllm.models.kimi_k3.nvidia.specialized_prefill import attn_res_resid as rr

    # Short prefix-hit steps (1K / 2K rows) and the 4K-6K wave step stay on
    # the stock GEMM + AttnRes with a delta (measured crossover: 8K rows).
    assert rr.MIN_ROWS == 8192
    assert not rr.use_for(0)
    assert not rr.use_for(1024)
    assert not rr.use_for(6144)
    assert not rr.use_for(rr.MIN_ROWS - 1)
    assert rr.use_for(rr.MIN_ROWS)
    assert rr.use_for(16384)


def test_decoder_layer_gates_the_attention_producer_on_rows(monkeypatch):
    from vllm.models.kimi_k3.nvidia import model as km
    from vllm.models.kimi_k3.nvidia.specialized_prefill import (
        attn_res_dielocal,
        attn_res_lp,
    )
    from vllm.models.kimi_k3.nvidia.specialized_prefill import attn_res_resid as rr

    # A planned attn_res_lp forward whose prefix is the die-local buffer: only
    # the capability and the row count decide.
    monkeypatch.setattr(attn_res_lp, "active", lambda *a: True)
    monkeypatch.setattr(attn_res_dielocal, "is_prefix", lambda *a: True)
    producer = km.KimiDecoderLayer._resid_attention
    for cap in (True, False):
        layer = SimpleNamespace(specialized_prefill=True, _resid_attn_cap=cap)
        for rows, want in (
            (1024, False),
            (2048, False),
            (6144, False),
            (rr.MIN_ROWS - 1, False),
            (rr.MIN_ROWS, cap),
            (16384, cap),
        ):
            prefix = torch.empty(rows, 8, dtype=torch.bfloat16)
            assert producer(layer, prefix, prefix) is want, (cap, rows)
    big = torch.empty(16384, 8, dtype=torch.bfloat16)
    # Without the backend: never (and no specialized_prefill import needed).
    layer = SimpleNamespace(specialized_prefill=False, _resid_attn_cap=True)
    assert producer(layer, big, big) is False
    # No prefix / no residual: never.
    layer = SimpleNamespace(specialized_prefill=True, _resid_attn_cap=True)
    assert producer(layer, None, big) is False
    assert producer(layer, big, None) is False
    # No planned forward / no die-local prefix: never, at any row count.
    monkeypatch.setattr(attn_res_dielocal, "is_prefix", lambda *a: False)
    assert producer(layer, big, big) is False
    monkeypatch.setattr(attn_res_dielocal, "is_prefix", lambda *a: True)
    monkeypatch.setattr(attn_res_lp, "active", lambda *a: False)
    assert producer(layer, big, big) is False


@pytest.mark.parametrize("block_write", [False, True])
def test_post_attention_attn_res_reads_the_prefix_alone(block_write):
    """Dataflow C: the KDA o_proj already added (or, at a block-write layer,
    stored) its output into the prefix buffer and returned it, so the
    post-attention AttnRes runs without a delta on that buffer; otherwise the
    stock prefix / delta assignment is unchanged."""
    from vllm.models.kimi_k3.nvidia import model as km

    seen = {}

    def attn_res(prefix, delta, blocks, *args, call, **kwargs):
        seen.update(prefix=prefix, delta=delta, call=call)
        return torch.zeros_like(prefix), prefix

    norm = SimpleNamespace(weight=torch.ones(8), variance_epsilon=1e-6)
    proj = SimpleNamespace(weight=torch.ones(1, 8))
    layer = SimpleNamespace(
        use_attn_res=True,
        is_block_write_layer=block_write,
        prev_valid_blocks=1,
        layer_idx=3,
        mlp_res_norm=norm,
        mlp_res_proj=proj,
        post_attention_layernorm=norm,
        _attn_res=attn_res,
    )
    prefix_buffer = torch.randn(16, 8)
    residual = torch.randn(16, 2, 8)
    old_prefix = torch.randn(16, 8)
    # Dataflow C: hidden_states is the prefix buffer itself.
    km.KimiDecoderLayer._post_attn_norm(
        layer, prefix_buffer, residual, prefix_buffer, attn_resid=True
    )
    assert seen["prefix"] is prefix_buffer and seen["delta"] is None
    assert seen["call"] == 2 * 3 + 1
    # Stock assignment.
    attn_out = torch.randn(16, 8)
    km.KimiDecoderLayer._post_attn_norm(layer, attn_out, residual, old_prefix)
    if block_write:
        assert seen["prefix"] is attn_out and seen["delta"] is None
    else:
        assert seen["prefix"] is old_prefix and seen["delta"] is attn_out
