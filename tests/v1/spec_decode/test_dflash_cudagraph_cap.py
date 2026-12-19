# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for DFlash multi-token drafter CUDA graph capture cap alignment."""

import copy
from types import SimpleNamespace

from vllm.config.compilation import (
    CompilationConfig,
    CUDAGraphMode,
    decode_cudagraph_capture_max_tokens,
    decode_cudagraph_capture_shapes,
)
from vllm.v1.attention.backend import AttentionCGSupport
from vllm.v1.worker.gpu.spec_decode.dflash import speculator as dflash_mod
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator


def _make_fake_speculator(
    *,
    num_query_per_req: int = 8,
    max_num_reqs: int = 16,
    decode_sizes: list[int] | None = None,
    target_max_capture: int = 48,
    max_decode_tokens: int | None = None,
    max_num_batched_tokens: int = 8192,
    cudagraph_mode: CUDAGraphMode = CUDAGraphMode.FULL_DECODE_ONLY,
    context_kv_only: bool = False,
    replicated_pcp_draft: bool = False,
) -> SimpleNamespace:
    if decode_sizes is None:
        decode_sizes = [1, 2, 4, 8, 12, 16]
    cc = CompilationConfig(
        cudagraph_mode=cudagraph_mode,
        decode_cudagraph_capture_request_sizes=list(decode_sizes),
        max_decode_cudagraph_capture_tokens=max_decode_tokens,
    )
    cc.cudagraph_capture_sizes = [
        n * 3 for n in decode_sizes if n * 3 <= target_max_capture
    ]
    cc.max_cudagraph_capture_size = target_max_capture
    vllm_config = SimpleNamespace(
        compilation_config=cc,
        scheduler_config=SimpleNamespace(max_num_batched_tokens=max_num_batched_tokens),
    )
    return SimpleNamespace(
        vllm_config=vllm_config,
        device="cpu",
        num_query_per_req=num_query_per_req,
        max_num_reqs=max_num_reqs,
        context_kv_only=context_kv_only,
        _replicated_pcp_draft=replicated_pcp_draft,
        _speculator_name="DFlash",
        attn_cg_support=SimpleNamespace(
            min_cg_support=AttentionCGSupport.UNIFORM_BATCH,
            min_cg_attn_backend="fake",
        ),
    )


def test_dflash_lifts_draft_cudagraph_cap_without_mutating_target() -> None:
    spec = _make_fake_speculator(
        num_query_per_req=8,
        max_num_reqs=16,
        decode_sizes=[1, 2, 4, 8, 12, 16],
        target_max_capture=48,
    )
    orig_cc = spec.vllm_config.compilation_config

    lifted = DFlashSpeculator._with_draft_cudagraph_cap(
        spec, copy.copy(spec.vllm_config)
    )

    assert orig_cc.max_cudagraph_capture_size == 48
    assert spec.vllm_config.compilation_config is orig_cc

    draft_cc = lifted.compilation_config
    assert draft_cc is not orig_cc
    assert draft_cc.max_cudagraph_capture_size == 128
    assert decode_cudagraph_capture_max_tokens(draft_cc) == 128
    shapes = decode_cudagraph_capture_shapes(
        draft_cc.decode_cudagraph_capture_request_sizes,
        {spec.num_query_per_req: spec.max_num_reqs},
        decode_cudagraph_capture_max_tokens(draft_cc),
    )
    assert shapes == [(1, 8), (2, 8), (4, 8), (8, 8), (12, 8), (16, 8)]


def test_dflash_respects_max_decode_cudagraph_capture_tokens() -> None:
    spec = _make_fake_speculator(
        num_query_per_req=8,
        max_num_reqs=16,
        decode_sizes=[1, 2, 4, 8, 12, 16],
        target_max_capture=48,
        max_decode_tokens=64,
    )
    lifted = DFlashSpeculator._with_draft_cudagraph_cap(
        spec, copy.copy(spec.vllm_config)
    )
    draft_cc = lifted.compilation_config
    assert draft_cc.max_cudagraph_capture_size == 64
    assert decode_cudagraph_capture_max_tokens(draft_cc) == 64


def test_dflash_skips_cap_lift_for_context_kv_only_or_non_full() -> None:
    for kw in (
        {"context_kv_only": True},
        {"replicated_pcp_draft": True},
        {"cudagraph_mode": CUDAGraphMode.NONE},
        {"target_max_capture": 256},
    ):
        spec = _make_fake_speculator(**kw)
        orig_cc = spec.vllm_config.compilation_config
        out = DFlashSpeculator._with_draft_cudagraph_cap(
            spec, copy.copy(spec.vllm_config)
        )
        assert out.compilation_config is orig_cc


def test_dflash_init_cudagraph_manager_uses_lifted_cap(monkeypatch) -> None:
    spec = _make_fake_speculator()
    spec._with_draft_cudagraph_cap = (
        lambda cfg: DFlashSpeculator._with_draft_cudagraph_cap(spec, cfg)
    )
    captured = {}

    class _FakeManager:
        def __init__(self, vllm_config, device, cudagraph_mode, decode_query_lens):
            captured["max_cap"] = (
                vllm_config.compilation_config.max_cudagraph_capture_size
            )
            captured["mode"] = cudagraph_mode
            captured["query_lens"] = decode_query_lens

    monkeypatch.setattr(dflash_mod, "DFlashCudaGraphManager", _FakeManager)
    DFlashSpeculator.init_cudagraph_manager(spec, CUDAGraphMode.FULL_DECODE_ONLY)

    assert captured["max_cap"] == 128
    assert captured["mode"] == CUDAGraphMode.FULL_DECODE_ONLY
    assert captured["query_lens"] == {8: 16}
    assert spec.vllm_config.compilation_config.max_cudagraph_capture_size == 48
