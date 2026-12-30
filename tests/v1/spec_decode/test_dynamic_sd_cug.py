#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from vllm.config import (
    CompilationConfig,
    CUDAGraphMode,
    ParallelConfig,
    SchedulerConfig,
    VllmConfig,
)
from vllm.v1.worker.gpu import cudagraph_utils as gpu_cudagraph_utils
from vllm.v1.worker.utils import get_uniform_decode_token_count

pytestmark = pytest.mark.cpu_test


def _create_vllm_config_for_dsd(
    max_num_seqs: int,
    max_spec_tokens: int,
    *,
    cudagraph_mode: CUDAGraphMode = CUDAGraphMode.FULL_AND_PIECEWISE,
    use_dynamic_sd: bool = True,
    num_spec_per_batch_size: list[tuple[int, int, int]] | None = None,
) -> MagicMock:
    """Create a minimal config that exercises DSD cudagraph dispatch.

    The test uses an exact capture-size grid so that every valid uniform decode
    shape has a directly matching FULL graph candidate.

    `num_spec_per_batch_size` lets a test supply an explicit DSD schedule of
    `(range_start, range_end, num_speculative_tokens)` tuples. When omitted,
    a schedule covering every query length in `[1, max_decode_query_len]` is
    generated.
    """
    max_decode_query_len = max_spec_tokens + 1
    max_capture_tokens = max_num_seqs * max_decode_query_len

    compilation_config = CompilationConfig(
        cudagraph_mode=cudagraph_mode,
        cudagraph_capture_sizes=list(range(1, max_capture_tokens + 1)),
    )
    compilation_config.max_cudagraph_capture_size = max_capture_tokens
    compilation_config.post_init_cudagraph_sizes()

    vllm_config = MagicMock(spec=VllmConfig)
    vllm_config.compilation_config = compilation_config
    vllm_config.model_config.max_model_len = 8192
    vllm_config.scheduler_config = SchedulerConfig.default_factory(
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=max_capture_tokens,
    )
    vllm_config.parallel_config = ParallelConfig()
    vllm_config.cache_config = SimpleNamespace(use_kda_recoverssm=False)
    # num_speculative_tokens is the max K (num_speculative_steps). The manager
    # recovers num_new_sampled_tokens_per_step as
    # decode_query_len - num_speculative_tokens; with decode_query_len =
    # max_spec_tokens + 1 this yields the normal per-step bonus of 1.
    vllm_config.num_speculative_tokens = max_spec_tokens

    speculative_config = MagicMock()
    speculative_config.uses_dynamic_speculative_decoding.return_value = use_dynamic_sd
    speculative_config.enable_adaptive_verification = False
    if use_dynamic_sd:
        # DSD reads the per-batch-size schedule; a schedule entry with K
        # speculative tokens maps to decode query length K + 1. By default
        # provide every query length in [1, max_decode_query_len] (i.e. K in
        # [0, max_spec_tokens]) so the manager captures a FULL decode graph for
        # each uniform shape.
        if num_spec_per_batch_size is None:
            num_spec_per_batch_size = [
                (qlen, qlen, qlen - 1) for qlen in range(1, max_decode_query_len + 1)
            ]
        speculative_config.num_speculative_tokens_per_batch_size = (
            num_spec_per_batch_size
        )
    else:
        speculative_config.num_speculative_tokens_per_batch_size = None
    vllm_config.speculative_config = speculative_config
    # Resolve both kinds of sizes from the deprecated shared ones.
    vllm_config.uniform_decode_query_len = max_decode_query_len
    VllmConfig._split_cudagraph_capture_sizes(
        vllm_config,
        legacy_sizes=True,
        target_query_lens=VllmConfig.get_decode_cudagraph_query_lens(
            vllm_config, max_decode_query_len
        ),
    )
    compilation_config.post_init_cudagraph_sizes()

    return vllm_config


def test_dynamic_sd_full_cudagraph_covers_all_uniform_decode_shapes(monkeypatch):
    """Dynamic SD should create FULL decode candidates for every k in [1, K+1].

    The plan should match each uniform decode batch DSD produces, up to the
    largest batch the schedule drafts k - 1 tokens for.
    """
    max_num_seqs = 512
    max_spec_tokens = 7
    max_decode_query_len = max_spec_tokens + 1

    # CudaGraphManager consults PP rank helpers during initialization even
    # though this test only exercises CPU-side candidate generation.
    monkeypatch.setattr(
        gpu_cudagraph_utils,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )

    vllm_config = _create_vllm_config_for_dsd(
        max_num_seqs=max_num_seqs,
        max_spec_tokens=max_spec_tokens,
    )
    query_lens = VllmConfig.get_decode_cudagraph_query_lens(
        vllm_config, max_decode_query_len
    )
    assert sorted(query_lens) == list(range(1, max_decode_query_len + 1))
    manager = gpu_cudagraph_utils.CudaGraphManager(
        vllm_config=vllm_config,
        device=torch.device("cpu"),
        cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
        decode_query_lens=query_lens,
    )
    plan = manager.prepare_capture()

    for max_query_len, max_reqs in query_lens.items():
        for num_reqs in range(1, max_reqs + 1):
            # Uniform decode means every request contributes the same number of
            # tokens, so the total token count is exactly num_reqs * query_len.
            num_tokens = num_reqs * max_query_len
            uniform_tok_count = get_uniform_decode_token_count(
                num_reqs,
                num_tokens,
                max_query_len,
                decode_graph_eligible=True,
            )

            # The scheduler should mark every one of these shapes as a uniform
            # decode batch, which is what enables FULL decode graph selection.
            assert uniform_tok_count == max_query_len

            desc = plan.match(
                num_reqs=num_reqs,
                num_tokens=num_tokens,
                uniform_token_count=uniform_tok_count,
                effective_num_loras=0,
            )

            # With DSD enabled, MRv2 should have captured a FULL candidate for
            # every k in [1, K+1], so dispatch should stay on the FULL path.
            assert desc.cg_mode == CUDAGraphMode.FULL
            assert desc.uniform_token_count == max_query_len
            assert desc.num_tokens == num_tokens
            assert desc.num_reqs == num_reqs
            assert desc.num_active_loras == 0


def test_dynamic_sd_cudagraphs_use_clamped_query_length(monkeypatch):
    """Clamp configured K=5 to K=3, yielding query length 4 rather than 6."""
    monkeypatch.setattr(
        gpu_cudagraph_utils,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )
    monkeypatch.setattr(
        gpu_cudagraph_utils.current_platform,
        "get_global_graph_pool",
        lambda: None,
    )

    vllm_config = _create_vllm_config_for_dsd(
        max_num_seqs=16,
        max_spec_tokens=3,
        num_spec_per_batch_size=[(1, 16, 5)],
    )
    manager = gpu_cudagraph_utils.CudaGraphManager(
        vllm_config=vllm_config,
        device=torch.device("cpu"),
        cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
        decode_query_lens=VllmConfig.get_decode_cudagraph_query_lens(vllm_config, 4),
    )
    plan = manager.prepare_capture()

    full_query_lens = {
        desc.uniform_token_count for desc in plan.capture_descs[CUDAGraphMode.FULL]
    }
    assert full_query_lens == {4}


def test_dynamic_sd_non_uniform_batch_falls_back_to_piecewise(monkeypatch):
    """DSD should use PIECEWISE when the batch is not a uniform decode batch.

    FULL DSD graphs are captured separately for each decode query length k.
    When runtime tokens are not uniform, uniform_token_count is None and those
    FULL candidates should be skipped in favor of the mixed-batch PIECEWISE
    graph under FULL_AND_PIECEWISE mode.
    """
    max_spec_tokens = 4

    monkeypatch.setattr(
        gpu_cudagraph_utils,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )

    vllm_config = _create_vllm_config_for_dsd(
        max_num_seqs=512,
        max_spec_tokens=max_spec_tokens,
        cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
        use_dynamic_sd=True,
    )
    manager = gpu_cudagraph_utils.CudaGraphManager(
        vllm_config=vllm_config,
        device=torch.device("cpu"),
        cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
        decode_query_lens=VllmConfig.get_decode_cudagraph_query_lens(
            vllm_config, max_spec_tokens + 1
        ),
    )
    plan = manager.prepare_capture()

    # This shape is intentionally non-uniform: 3 tokens across 2 requests
    # cannot correspond to a single per-request query length.
    desc = plan.match(
        num_reqs=2,
        num_tokens=3,
        uniform_token_count=None,
        effective_num_loras=0,
    )

    assert desc.cg_mode == CUDAGraphMode.PIECEWISE
    assert desc.uniform_token_count is None
    assert desc.num_reqs is None
    assert desc.num_tokens == 3
    assert desc.num_active_loras == 0


def test_prompt_chunks_shaped_like_spec_decode_miss_the_full_graph(monkeypatch):
    """A batch holding K+1-token prompt chunks must not replay a decode graph.

    Prompt chunks of exactly K + 1 tokens give the batch a spec-decode shape
    by coincidence; replaying the FULL graph over them corrupts every request
    in the batch. See https://github.com/vllm-project/vllm/issues/49918.
    """
    max_spec_tokens = 7
    decode_query_len = max_spec_tokens + 1

    monkeypatch.setattr(
        gpu_cudagraph_utils,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )

    vllm_config = _create_vllm_config_for_dsd(
        max_num_seqs=64,
        max_spec_tokens=max_spec_tokens,
        use_dynamic_sd=False,
    )
    manager = gpu_cudagraph_utils.CudaGraphManager(
        vllm_config=vllm_config,
        device=torch.device("cpu"),
        cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
        decode_query_lens=VllmConfig.get_decode_cudagraph_query_lens(
            vllm_config, decode_query_len
        ),
    )
    plan = manager.prepare_capture()

    num_decodes, num_chunks = 6, 2
    num_reqs = num_decodes + num_chunks
    num_tokens = num_reqs * decode_query_len

    # The batch shape is indistinguishable from a full batch of spec decodes.
    assert (
        get_uniform_decode_token_count(
            num_reqs, num_tokens, decode_query_len, decode_graph_eligible=True
        )
        == decode_query_len
    )

    # Two of the requests are decode_query_len tokens into a longer prompt.
    uniform_tok_count = get_uniform_decode_token_count(
        num_reqs, num_tokens, decode_query_len, decode_graph_eligible=False
    )
    assert uniform_tok_count is None
    desc = plan.match(
        num_reqs=num_reqs,
        num_tokens=num_tokens,
        uniform_token_count=uniform_tok_count,
        effective_num_loras=0,
    )
    assert desc.cg_mode == CUDAGraphMode.PIECEWISE
    assert desc.uniform_token_count is None

    # The same shape with every request decoding still gets its FULL graph.
    uniform_tok_count = get_uniform_decode_token_count(
        num_reqs, num_tokens, decode_query_len, decode_graph_eligible=True
    )
    assert uniform_tok_count == decode_query_len
    desc = plan.match(
        num_reqs=num_reqs,
        num_tokens=num_tokens,
        uniform_token_count=uniform_tok_count,
        effective_num_loras=0,
    )
    assert desc.cg_mode == CUDAGraphMode.FULL
    assert desc.uniform_token_count == decode_query_len


def test_basic_sd_does_not_capture_shorter_full_decode_shapes(monkeypatch):
    """Without DSD, only the max decode query length should get FULL graphs.

    Basic SD captures FULL decode graphs only for decode_query_len = K + 1.
    Uniform batches with smaller query lengths should therefore miss the FULL
    path entirely when using FULL_AND_PIECEWISE.
    """
    max_num_seqs = 512
    max_spec_tokens = 7
    max_decode_query_len = max_spec_tokens + 1

    monkeypatch.setattr(
        gpu_cudagraph_utils,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )

    vllm_config = _create_vllm_config_for_dsd(
        max_num_seqs=max_num_seqs,
        max_spec_tokens=max_spec_tokens,
        cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
        use_dynamic_sd=False,
    )
    manager = gpu_cudagraph_utils.CudaGraphManager(
        vllm_config=vllm_config,
        device=torch.device("cpu"),
        cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
        decode_query_lens=VllmConfig.get_decode_cudagraph_query_lens(
            vllm_config, max_decode_query_len
        ),
    )
    plan = manager.prepare_capture()

    for num_reqs in range(1, max_num_seqs + 1):
        for max_query_len in range(1, max_decode_query_len):
            # These are still uniform decode batches, but basic SD should only
            # have FULL graphs for query_len == max_decode_query_len.
            num_tokens = num_reqs * max_query_len
            uniform_tok_count = get_uniform_decode_token_count(
                num_reqs,
                num_tokens,
                max_query_len,
                decode_graph_eligible=True,
            )
            assert uniform_tok_count == max_query_len

            desc = plan.match(
                num_reqs=num_reqs,
                num_tokens=num_tokens,
                uniform_token_count=uniform_tok_count,
                effective_num_loras=0,
            )

            assert desc.cg_mode == CUDAGraphMode.PIECEWISE
            assert desc.uniform_token_count is None
            assert desc.num_tokens == num_tokens
            assert desc.num_reqs is None
            assert desc.num_active_loras == 0


def test_dynamic_sd_only_captures_scheduled_query_lengths(monkeypatch):
    """DSD should only capture FULL graphs for query lengths in the schedule.

    With a partial schedule of `(1, 31, 4)` and `(32, 128, 3)`, only the
    scheduled speculative-token counts (K = 4 and K = 3) become decode query
    lengths (K + 1 = 5 and 4). Uniform batches at those query lengths should get
    FULL graphs, while every other query length (e.g. the lower values 1, 2, 3)
    must fall back to the mixed-batch PIECEWISE graph.
    """
    max_num_seqs = 128
    max_spec_tokens = 7
    max_decode_query_len = max_spec_tokens + 1

    # (range_start, range_end, num_speculative_tokens): K = 4 and K = 3 are
    # scheduled in non-overlapping tiers, so FULL decode graphs should exist
    # for query lengths K + 1, i.e. exactly {5, 4}.
    num_spec_per_batch_size = [(1, 31, 4), (32, 128, 3)]
    scheduled_query_lens = {entry[2] + 1 for entry in num_spec_per_batch_size}

    monkeypatch.setattr(
        gpu_cudagraph_utils,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )

    vllm_config = _create_vllm_config_for_dsd(
        max_num_seqs=max_num_seqs,
        max_spec_tokens=max_spec_tokens,
        cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
        use_dynamic_sd=True,
        num_spec_per_batch_size=num_spec_per_batch_size,
    )
    query_lens = VllmConfig.get_decode_cudagraph_query_lens(
        vllm_config, max_decode_query_len
    )
    manager = gpu_cudagraph_utils.CudaGraphManager(
        vllm_config=vllm_config,
        device=torch.device("cpu"),
        cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
        decode_query_lens=query_lens,
    )
    plan = manager.prepare_capture()

    for max_query_len in range(1, max_decode_query_len + 1):
        # A query length's batches have at most its schedule tier's requests.
        for num_reqs in range(1, query_lens.get(max_query_len, max_num_seqs) + 1):
            num_tokens = num_reqs * max_query_len
            uniform_tok_count = get_uniform_decode_token_count(
                num_reqs,
                num_tokens,
                max_query_len,
                decode_graph_eligible=True,
            )
            assert uniform_tok_count == max_query_len

            desc = plan.match(
                num_reqs=num_reqs,
                num_tokens=num_tokens,
                uniform_token_count=uniform_tok_count,
                effective_num_loras=0,
            )

            if max_query_len in scheduled_query_lens:
                # Scheduled query lengths get a dedicated FULL decode graph.
                assert desc.cg_mode == CUDAGraphMode.FULL
                assert desc.uniform_token_count == max_query_len
                assert desc.num_tokens == num_tokens
                assert desc.num_reqs == num_reqs
            else:
                # Unscheduled query lengths (including the lower values 1 and 2)
                # have no FULL candidate and must fall back to PIECEWISE.
                assert desc.cg_mode == CUDAGraphMode.PIECEWISE
                assert desc.uniform_token_count is None
                assert desc.num_tokens == num_tokens
                assert desc.num_reqs is None
            assert desc.num_active_loras == 0


@pytest.mark.parametrize(
    "shapes,limits,expected",
    [
        ([(4, 4), (10, 2)], {4: 4, 2: 16}, [20]),
        ([(4, 4), (9, 2), (11, 2)], {4: 4, 2: 16}, [18]),
        ([(4, 4), (11, 2)], {4: 4, 2: 16}, []),
        ([(4, 4), (2, 6), (7, 2), (9, 2)], {4: 4, 6: 2, 2: 16}, [18]),
        ([(4, 4), (8, 3), (10, 2), (14, 2), (13, 2)], {4: 4, 3: 8, 2: 16}, [20, 26]),
        ([(4, 4), (16, 4)], {4: 16}, []),
    ],
)
def test_dynamic_sd_varlen_sizes(shapes, limits, expected):
    assert (
        gpu_cudagraph_utils._dynamic_sd_fallback_sizes(shapes, limits, 16) == expected
    )


@pytest.mark.parametrize("enable", [False, True])
def test_dynamic_sd_varlen_dispatch(monkeypatch, enable):
    cg = gpu_cudagraph_utils
    monkeypatch.setattr(
        cg,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )
    monkeypatch.setattr(cg.current_platform, "get_global_graph_pool", lambda: None)
    mode = CUDAGraphMode.FULL_AND_PIECEWISE
    config = _create_vllm_config_for_dsd(
        16, 3, num_spec_per_batch_size=[(1, 4, 3), (5, 16, 1)]
    )
    manager = cg.CudaGraphManager(
        config, torch.device("cpu"), mode, {4: 4, 2: 16}, varlen_fallback=enable
    )
    plan = manager.prepare_capture()
    # A uniform graph still wins even when a token-keyed graph fits.
    for n, q in [(4, 4), (5, 2), (10, 2)]:
        assert (
            plan.match(
                n, n * q, q, effective_num_loras=0, max_query_len=q
            ).uniform_token_count
            == q
        )
    for n, t, q in [(5, 17, None), (4, 13, None), (5, 20, 4)]:
        d = plan.match(n, t, q, effective_num_loras=0, max_query_len=4)
        if enable:
            assert d.cg_mode == CUDAGraphMode.FULL
            assert (d.num_tokens, d.max_query_len, d.uniform_token_count) == (
                20,
                4,
                None,
            )
        else:
            assert d.cg_mode == CUDAGraphMode.PIECEWISE
    # Ineligible prefill, excess width and excess tokens.
    for t, bound in [(17, None), (17, 5), (21, 4)]:
        assert (
            plan.match(6, t, None, effective_num_loras=0, max_query_len=bound).cg_mode
            == CUDAGraphMode.PIECEWISE
        )


@pytest.mark.parametrize(
    "method", ["mtp", "dspark", "dflash", "dfly", "eagle", "eagle3", "ngram", "suffix"]
)
def test_dynamic_sd_varlen_opt_in(method):
    from vllm.config import SpeculativeConfig

    spec = MagicMock(spec=SpeculativeConfig)
    spec.uses_dynamic_speculative_decoding.return_value = True
    spec.enable_adaptive_verification = False
    spec.method = method
    spec.custom_method = None
    spec.enable_dynamic_sd_varlen = False
    enabled = SpeculativeConfig.uses_dynamic_sd_varlen
    assert not enabled(spec)
    spec.enable_dynamic_sd_varlen = True
    assert enabled(spec)
    spec.uses_dynamic_speculative_decoding.return_value = False
    assert not enabled(spec)
    spec.uses_dynamic_speculative_decoding.return_value = True
    spec.enable_adaptive_verification = True
    assert not enabled(spec)


@pytest.mark.parametrize(
    ("method", "custom_method"),
    [("ngram_gpu", None), ("draft_model", None), ("eagle", "custom_eagle")],
)
def test_dynamic_sd_varlen_unsupported_method(method, custom_method):
    from vllm.config import SpeculativeConfig

    spec = MagicMock(spec=SpeculativeConfig)
    spec.method = method
    spec.custom_method = custom_method
    spec.enable_dynamic_sd_varlen = True
    spec.uses_dynamic_speculative_decoding.return_value = True
    spec.enable_adaptive_verification = False
    assert not SpeculativeConfig.uses_dynamic_sd_varlen(spec)


def test_dynamic_sd_varlen_backend_gate(monkeypatch):
    from vllm.v1.attention.backend import AttentionCGSupport as Support
    from vllm.v1.worker.gpu import attn_utils

    cfg = MagicMock(spec=VllmConfig)
    enabled = attn_utils.can_capture_dynamic_sd_varlen
    cfg.speculative_config.uses_dynamic_sd_varlen.return_value = True
    assert enabled(cfg, [], 4, None, (Support.ALWAYS, None))
    assert not enabled(cfg, [], 4, None, (Support.UNIFORM_BATCH, "extra"))
    check = MagicMock(return_value=("limited", 3))
    monkeypatch.setattr(attn_utils, "get_varlen_cudagraph_unsupported_backend", check)
    assert not enabled(cfg, [], 4, {"target"}, (Support.ALWAYS, None))
    check.assert_called_once_with([], cfg, 4, checked_layer_names={"target"})
