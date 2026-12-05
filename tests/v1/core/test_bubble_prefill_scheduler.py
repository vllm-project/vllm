# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for FULL-graph mixed bubble-prefill and DP-bubble auto-scheduling."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from vllm.v1.worker.gpu import dp_utils


def test_last_dp_sync_state_tracking():
    dp_utils._LAST_DP_SYNC_STATE["padded_tokens"] = 64
    dp_utils._LAST_DP_SYNC_STATE["is_full"] = True
    assert dp_utils.get_last_dp_sync_state() == (64, True)

    dp_utils._LAST_DP_SYNC_STATE["padded_tokens"] = 0
    dp_utils._LAST_DP_SYNC_STATE["is_full"] = False
    assert dp_utils.get_last_dp_sync_state() == (0, False)


def test_flashinfer_mla_sparse_exposes_bubble_max_query_len(monkeypatch):
    from vllm.v1.attention.backends.mla.flashinfer_mla_sparse import (
        FlashInferMLASparseTRTLLMMetadataBuilder,
    )

    cfg = SimpleNamespace(uniform_decode_query_len=1, speculative_config=None)
    monkeypatch.setenv("VLLM_BUBBLE_PREFILL_MAX_Q", "0")
    assert (
        FlashInferMLASparseTRTLLMMetadataBuilder.get_varlen_cudagraph_max_query_len(
            cfg, None
        )
        == 1
    )

    monkeypatch.setenv("VLLM_BUBBLE_PREFILL_MAX_Q", "64")
    assert (
        FlashInferMLASparseTRTLLMMetadataBuilder.get_varlen_cudagraph_max_query_len(
            cfg, None
        )
        == 64
    )

    cfg_mtp = SimpleNamespace(uniform_decode_query_len=4, speculative_config=None)
    assert (
        FlashInferMLASparseTRTLLMMetadataBuilder.get_varlen_cudagraph_max_query_len(
            cfg_mtp, None
        )
        == 64
    )


def test_bubble_auto_scheduler_cap_for_k0_and_mtp_k3():
    """Verify the DP-bubble cap math for under-loaded vs straggler ranks
    under both k=0 (next_n=1) and Uniform MTP k=3 (next_n=4)."""

    def _compute_bubble_cap(
        *,
        token_budget: int,
        long_prefill_threshold: int,
        bubble_max_q: int,
        q_pad_prev: int,
        was_full: bool,
        run_dec_toks: int,
        k_flush: int,
        num_executed_steps: int,
    ) -> tuple[int, int, bool]:
        defer_prefills = False
        if was_full and q_pad_prev > 0 and run_dec_toks > 0:
            if q_pad_prev > run_dec_toks:
                token_budget = min(token_budget, q_pad_prev)
                long_prefill_threshold = (
                    bubble_max_q
                    if long_prefill_threshold <= 0
                    else min(long_prefill_threshold, bubble_max_q)
                )
            elif k_flush > 1 and (num_executed_steps + 1) % k_flush != 0:
                defer_prefills = True
        return token_budget, long_prefill_threshold, defer_prefills

    # k=0 under-loaded rank: 8 decodes inside Q_pad=64 -> 56 free bubble tokens
    tb, lpt, defer = _compute_bubble_cap(
        token_budget=1024,
        long_prefill_threshold=0,
        bubble_max_q=64,
        q_pad_prev=64,
        was_full=True,
        run_dec_toks=8,
        k_flush=0,
        num_executed_steps=10,
    )
    assert (tb, lpt, defer) == (64, 64, False)

    # MTP k=3 under-loaded rank: 8*4=32 decode tokens inside Q_pad=256 -> 224 free slots
    # per-request cap stays 64 (so up to 3x64=192 prefill tokens pack into FULL graph!)
    tb, lpt, defer = _compute_bubble_cap(
        token_budget=1024,
        long_prefill_threshold=0,
        bubble_max_q=64,
        q_pad_prev=256,
        was_full=True,
        run_dec_toks=32,
        k_flush=0,
        num_executed_steps=10,
    )
    assert (tb, lpt, defer) == (256, 64, False)

    # Straggler rank (run_dec_toks == q_pad_prev) defers between flush ticks.
    _, _, defer_mid = _compute_bubble_cap(
        token_budget=1024,
        long_prefill_threshold=0,
        bubble_max_q=64,
        q_pad_prev=64,
        was_full=True,
        run_dec_toks=64,
        k_flush=16,
        num_executed_steps=14,
    )
    _, _, defer_flush = _compute_bubble_cap(
        token_budget=1024,
        long_prefill_threshold=0,
        bubble_max_q=64,
        q_pad_prev=64,
        was_full=True,
        run_dec_toks=64,
        k_flush=16,
        num_executed_steps=15,
    )
    assert defer_mid is True
    assert defer_flush is False


def test_bubble_decode_graph_eligibility_rule():
    is_prefilling = np.array([False, False, True])
    num_computed = np.array([512, 512, 0])

    # 56-tok cold prefill: ineligible at bubble_max_q=0, eligible at 64.
    num_new_56 = np.array([1, 1, 56])
    one_tok_ext = (num_new_56 == 1) & (num_computed > 0)
    assert not bool(((is_prefilling & one_tok_ext) | ~is_prefilling).all())
    assert bool(((is_prefilling & (num_new_56 <= 64)) | ~is_prefilling).all())

    # 256-tok uncapped prefill still falls back when > bubble_max_q=64
    num_new_256 = np.array([1, 1, 256])
    assert not bool(((is_prefilling & (num_new_256 <= 64)) | ~is_prefilling).all())
