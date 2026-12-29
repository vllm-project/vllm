# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for unified {Tree, Chain, Skip} verification planning,
independent multi-token drafter CUDA graph grids, factorized cost surfaces,
2-bank linear chain acceptance estimation, and single-reduction DP consensus."""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any
from unittest import mock

import numpy as np
import pytest
import torch

import vllm.envs as envs
from vllm.config.compilation import CompilationConfig, CUDAGraphMode
from vllm.config.vllm import VllmConfig
from vllm.v1.worker.gpu import cudagraph_utils as cgu
from vllm.v1.worker.gpu import dp_utils
from vllm.v1.worker.gpu.async_utils import StepTimingSample
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.model_states.default import DefaultModelState
from vllm.v1.worker.gpu.model_states.interface import TreeKV
from vllm.v1.worker.gpu.spec_decode.acceptance_estimator import (
    OnlineAcceptanceEstimator,
)
from vllm.v1.worker.gpu.spec_decode.adaptive_verification import (
    AdaptiveVerificationManager,
    _LiveTimingSlot,
)
from vllm.v1.worker.gpu.spec_decode.cost_surface import (
    ChainVerifySurface,
    CostSurface2D,
    _solve_work_span_dp,
    build_cost_surface_2d,
)
from vllm.v1.worker.gpu.spec_decode.dspark.speculator import (
    DSparkSpeculator,
    _cumulative_product_last_dim,
)
from vllm.v1.worker.gpu.spec_decode.tree_core import (
    SpecTreeInputs,
    TreeSpecConfig,
)
from vllm.v1.worker.gpu.spec_decode.verification_plan import (
    ALL_MODES_MASK,
    DEFAULT_PROBE_INTERVAL_MAX,
    DEFAULT_PROBE_INTERVAL_MIN,
    DEFAULT_SWITCH_ENTER_STREAK,
    MODE_BIT_CHAIN,
    MODE_BIT_SKIP,
    MODE_BIT_TREE,
    DPModeForecast,
    ModePolicyState,
    ProposalMode,
    ProposalSlotLedger,
    VerifyLayout,
    parse_forced_proposal_mode,
    resolve_dp_mode_consensus,
)


@contextmanager
def _make_cpu_av_manager(
    *,
    max_num_reqs: int = 16,
    max_num_batched_tokens: int = 1024,
    num_speculative_steps: int = 12,
    max_total_logits: int | None = None,
    num_computed_tokens_np: np.ndarray | None = None,
    prefill_len_np: np.ndarray | None = None,
    supports_skip_drafts: bool = True,
    is_tree_mode: bool = True,
    dp_size: int = 1,
    supports_chain_mode: bool = True,
    chain_num_drafts: int = 5,
    supports_mixed_prefill_tree_verify: bool = True,
    tp_group: SimpleNamespace | None = None,
):
    """Build a CPU `AdaptiveVerificationManager` with mocked TP/D2H seams."""
    req_states = SimpleNamespace(
        max_num_reqs=max_num_reqs,
        max_num_batched_tokens=max_num_batched_tokens,
        max_model_len=None,
        num_speculative_steps=num_speculative_steps,
        device=torch.device("cpu"),
        num_computed_tokens_np=(
            num_computed_tokens_np
            if num_computed_tokens_np is not None
            else np.full(max_num_reqs, 64, dtype=np.int32)
        ),
        prefill_len=SimpleNamespace(
            np=(
                prefill_len_np
                if prefill_len_np is not None
                else np.full(max_num_reqs, 32, dtype=np.int32)
            )
        ),
    )
    tp = (
        tp_group
        if tp_group is not None
        else SimpleNamespace(
            rank_in_group=0,
            world_size=1,
            broadcast_object=lambda obj, src=0: obj,
        )
    )
    with (
        mock.patch(
            "vllm.v1.worker.gpu.spec_decode.adaptive_verification.new_d2h_stream",
            return_value=None,
        ),
        mock.patch(
            "vllm.v1.worker.gpu.spec_decode.adaptive_verification.get_tp_group",
            return_value=tp,
        ),
    ):
        yield AdaptiveVerificationManager(
            req_states=req_states,
            query_start_loc=torch.zeros(max_num_reqs + 1, dtype=torch.int32),
            num_bonus_tokens=1,
            max_total_logits=(
                max_total_logits
                if max_total_logits is not None
                else max_num_batched_tokens
            ),
            supports_skip_drafts=supports_skip_drafts,
            is_tree_mode=is_tree_mode,
            dp_size=dp_size,
            supports_chain_mode=supports_chain_mode,
            chain_num_drafts=chain_num_drafts,
            supports_mixed_prefill_tree_verify=supports_mixed_prefill_tree_verify,
        )


def test_slot_ledger_deferred_ab_counterexample_never_mixes_tree_and_chain():
    """Deferred older Tree slot must yield eligible=0 on a Chain step."""
    ledger = ProposalSlotLedger(max_num_reqs=8, strict_round_check=True)

    # Round 1: slots A=0 and B=1 receive TREE drafts (width 15).
    ledger.publish(
        np.array([0, 1]),
        producer_round=1,
        kind=ProposalMode.TREE,
        valid_widths=np.array([15, 15], dtype=np.int32),
    )

    # Round 2: only slot A=0 runs and receives CHAIN drafts (width 7).
    elig_r2, layout_r2 = ledger.compute_eligible(
        np.array([0]), np.array([15]), np.array([False])
    )
    assert layout_r2 == VerifyLayout.TREE
    assert elig_r2.tolist() == [15]
    ledger.publish(
        np.array([0]),
        producer_round=2,
        kind=ProposalMode.CHAIN,
        valid_widths=np.array([7], dtype=np.int32),
    )

    # Round 3: both A=0 and deferred B=1 are scheduled together.
    # B=1 still holds stale round-1 TREE drafts; it MUST be zeroed out so the
    # step executes purely homogeneous ORDINARY_CHAIN over A=0.
    elig_r3, layout_r3 = ledger.compute_eligible(
        np.array([0, 1]), np.array([7, 15]), np.array([False, False])
    )
    assert layout_r3 == VerifyLayout.ORDINARY_CHAIN
    assert elig_r3.tolist() == [7, 0]


def test_slot_ledger_reset_skip_and_prefill_guards():
    ledger = ProposalSlotLedger(max_num_reqs=4, strict_round_check=True)
    ledger.publish(
        np.array([0, 1, 2]),
        producer_round=5,
        kind=ProposalMode.TREE,
        valid_widths=np.array([15, 15, 15], dtype=np.int32),
    )

    # Slot 1 finishes/preempts -> generation bumps, drafts invalidated.
    gen_before = int(ledger.generation[1])
    ledger.reset_slot(1)
    assert int(ledger.generation[1]) == gen_before + 1

    # Slot 2 is prefilling -> ineligible even with raw_scheduled_drafts > 0.
    elig, layout = ledger.compute_eligible(
        np.array([0, 1, 2]),
        np.array([15, 15, 15]),
        np.array([False, False, True]),
    )
    assert layout == VerifyLayout.TREE
    assert elig.tolist() == [15, 0, 0]

    # Round 6 publishes SKIP -> next step admits zero drafts.
    ledger.publish(
        np.array([0, 1, 2]),
        producer_round=6,
        kind=ProposalMode.SKIP,
        valid_widths=np.zeros(3, dtype=np.int32),
    )
    elig_skip, layout_skip = ledger.compute_eligible(
        np.array([0, 1, 2]), np.array([15, 15, 15]), np.array([False, False, False])
    )
    assert layout_skip == VerifyLayout.ORDINARY_ZERO
    assert elig_skip.tolist() == [0, 0, 0]


def test_dp_mode_consensus_skewed_ranks_hysteresis_and_exploration():
    """Exact integer cross-product consensus agrees identically across ranks."""
    state_a = ModePolicyState(incumbent=ProposalMode.TREE)
    state_b = ModePolicyState(incumbent=ProposalMode.TREE)

    # Rank 0: heavy batch (B=64) where CHAIN is much faster than TREE.
    f_heavy = DPModeForecast(
        is_active_demand=1,
        legal_mode_mask=ALL_MODES_MASK,
        y_skip_bits=DPModeForecast.encode_y(64.0),
        y_chain_bits=DPModeForecast.encode_y(210.0),
        y_tree_bits=DPModeForecast.encode_y(220.0),
        w_skip_bits=DPModeForecast.encode_w(20.0),
        w_chain_bits=DPModeForecast.encode_w(35.0),
        w_tree_bits=DPModeForecast.encode_w(60.0),
    )
    assert DEFAULT_PROBE_INTERVAL_MAX == 256
    # Rank 1: idle dummy rank (zero demand, small latency).
    f_idle = DPModeForecast.neutral(legal_mode_mask=ALL_MODES_MASK)

    # Require 3 confirmation steps (hysteresis) before switching TREE -> CHAIN.
    for step in range(2):
        mode_a, probe_a = resolve_dp_mode_consensus([f_heavy, f_idle], state_a)
        mode_b, probe_b = resolve_dp_mode_consensus([f_idle, f_heavy], state_b)
        assert mode_a == mode_b == ProposalMode.TREE
        assert probe_a is None and probe_b is None
        assert state_a.challenger_streak == step + 1

    mode_a, probe_a = resolve_dp_mode_consensus([f_heavy, f_idle], state_a)
    mode_b, probe_b = resolve_dp_mode_consensus([f_idle, f_heavy], state_b)
    assert mode_a == mode_b == ProposalMode.CHAIN
    assert probe_a is None and probe_b is None
    assert state_a.incumbent == state_b.incumbent == ProposalMode.CHAIN

    # Stay in CHAIN until periodic exploration probe fires at probe_interval=32.
    probes = []
    for _ in range(32):
        m, p = resolve_dp_mode_consensus([f_heavy, f_idle], state_a)
        if p is not None:
            probes.append((m, p))
    assert probes == [(ProposalMode.TREE, ProposalMode.TREE)]
    assert state_a.probe_interval == 64
    assert state_a.probe_warmup_steps == 2

    # Unanimous scheduler skip always produces SKIP regardless of forecasts.
    m_skip, p_skip = resolve_dp_mode_consensus(
        [f_heavy, f_idle], state_a, unanimous_scheduler_skip=True
    )
    assert m_skip == ProposalMode.SKIP and p_skip is None


def test_parse_forced_proposal_mode(monkeypatch):
    monkeypatch.delenv("VLLM_SPEC_DECODE_MODE", raising=False)
    assert parse_forced_proposal_mode() is None
    monkeypatch.setenv("VLLM_SPEC_DECODE_MODE", "auto")
    assert parse_forced_proposal_mode() is None
    monkeypatch.setenv("VLLM_SPEC_DECODE_MODE", "chain")
    assert parse_forced_proposal_mode() == ProposalMode.CHAIN
    monkeypatch.setenv("VLLM_SPEC_DECODE_MODE", "tree")
    assert parse_forced_proposal_mode() == ProposalMode.TREE
    monkeypatch.setenv("VLLM_SPEC_DECODE_MODE", "skip")
    assert parse_forced_proposal_mode() == ProposalMode.SKIP
    monkeypatch.setenv("VLLM_SPEC_DECODE_MODE", "bogus")
    with pytest.raises(ValueError, match="VLLM_SPEC_DECODE_MODE"):
        parse_forced_proposal_mode()


def test_multitoken_draft_cudagraph_request_sizes_widening_and_explicit_cap():
    """Widens auto-derived tree cap (R=32) to drafter Qd=7 cap (R=64), survives
    second config resolution, and strictly respects explicit user caps."""
    comp = CompilationConfig()
    comp.decode_cudagraph_capture_request_sizes = [1, 2, 4, 8, 16, 24, 32]
    comp.max_cudagraph_capture_size = 512
    comp.max_decode_cudagraph_capture_tokens = None
    comp.has_explicit_decode_request_cap = False

    cfg = SimpleNamespace(
        compilation_config=comp,
        scheduler_config=SimpleNamespace(max_num_seqs=64, max_num_batched_tokens=2048),
    )
    widened = VllmConfig.get_multitoken_draft_decode_cudagraph_request_sizes(cfg, 7)
    assert max(widened) == 64
    assert all(r * 7 <= 512 for r in widened)

    # Exercise actual second-pass _split_cudagraph_capture_sizes behavior
    # (as in replace(vllm_config, ...) during draft loading): sentinel starts
    # None on first resolution, becomes False, and stays False on re-entry.
    comp2 = CompilationConfig(
        cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
        cudagraph_capture_sizes=[1, 2, 4, 8, 16, 32, 64, 128, 256, 512],
        max_cudagraph_capture_size=512,
    )
    cfg2 = SimpleNamespace(
        compilation_config=comp2,
        scheduler_config=SimpleNamespace(max_num_seqs=64, max_num_batched_tokens=2048),
        speculative_config=None,
        performance_mode="balanced",
        uniform_decode_query_len=16,
        get_draft_decode_cudagraph_request_sizes=lambda: [],
    )
    VllmConfig._split_cudagraph_capture_sizes(
        cfg2, legacy_sizes=True, target_query_lens={16: 64}
    )
    assert comp2.has_explicit_decode_request_cap is False
    assert max(comp2.decode_cudagraph_capture_request_sizes or [0]) == 32
    # Second pass after fields are already populated must NOT flip the flag.
    VllmConfig._split_cudagraph_capture_sizes(
        cfg2, legacy_sizes=True, target_query_lens={16: 64}
    )
    assert comp2.has_explicit_decode_request_cap is False
    widened2 = VllmConfig.get_multitoken_draft_decode_cudagraph_request_sizes(cfg2, 7)
    assert max(widened2) == 64

    # Explicit user cap MUST be respected without widening and clamped to budget.
    comp.has_explicit_decode_request_cap = True
    capped = VllmConfig.get_multitoken_draft_decode_cudagraph_request_sizes(cfg, 7)
    assert capped == [1, 2, 4, 8, 16, 24, 32]
    comp.max_cudagraph_capture_size = 128
    clamped = VllmConfig.get_multitoken_draft_decode_cudagraph_request_sizes(cfg, 7)
    assert clamped == [1, 2, 4, 8, 16]


def _make_dual_mode_samples(max_b: int = 128) -> list[StepTimingSample]:
    """Synthetic dual-mode probes mimicking a realistic weight-bound low-B /
    tree-steep high-B backend:
      - B=1: Tree wins (weight-bound verify ~2.2ms vs ~2.1ms, MAL 5.5 vs 3.8)
      - B=64: Chain wins (steep tree verify+commit+draft vs shallow chain)
      - B=128 collapsed acceptance: Skip wins."""
    samples: list[StepTimingSample] = []
    # Tree verify + Tree draft probes (FULL up to T=512, Eager above).
    for b, t in [
        (1, 16),
        (2, 32),
        (4, 64),
        (8, 128),
        (16, 256),
        (32, 512),
        (64, 512),
        (128, 512),
        (64, 1024),
        (128, 1024),
    ]:
        if b > max_b:
            continue
        full_cg = t <= 512
        fwd_ms = 2.0 + 0.35 * (b - 1) + 0.015 * t + (0.0 if full_cg else 4.0)
        draft_ms = 0.72 + 0.14 * (b - 1)
        commit_ms = 0.08 + 0.05 * (b - 1) + 0.005 * (3.0 * b)
        samples.append(
            StepTimingSample(
                forward_ms=fwd_ms,
                drafter_ms=draft_ms,
                num_target_tokens=t,
                num_reqs=b,
                full_cudagraph=full_cg,
                context_len=64,
                skip_drafts=False,
                commit_ms=commit_ms,
                committed_tokens=int(3 * b),
                tree_verify=True,
                proposal_mode=ProposalMode.TREE,
                draft_full_cudagraph=b <= 64,
            )
        )
    # Ordinary Chain verify + Chain draft probes (near-zero-G + full-width).
    for b, t in [
        (1, 8),
        (2, 16),
        (4, 32),
        (8, 64),
        (16, 128),
        (32, 256),
        (64, 256),
        (64, 512),
        (128, 256),
        (128, 512),
        (128, 1024),
    ]:
        if b > max_b:
            continue
        full_cg = t <= 512
        fwd_ms = 1.95 + 0.14 * (b - 1) + 0.010 * t + (0.0 if full_cg else 2.5)
        draft_ms = 0.65 + 0.05 * (b - 1)
        samples.append(
            StepTimingSample(
                forward_ms=fwd_ms,
                drafter_ms=draft_ms,
                num_target_tokens=t,
                num_reqs=b,
                full_cudagraph=full_cg,
                context_len=64,
                skip_drafts=False,
                commit_ms=0.0,
                committed_tokens=0,
                tree_verify=False,
                proposal_mode=ProposalMode.CHAIN,
                draft_full_cudagraph=b <= 64,
            )
        )
    # Ordinary G=0 + Skip draft probes.
    for b in [1, 2, 4, 8, 16, 32, 64, 128]:
        if b > max_b:
            continue
        samples.append(
            StepTimingSample(
                forward_ms=1.85 + 0.12 * (b - 1),
                drafter_ms=0.15 + 0.005 * (b - 1),
                num_target_tokens=b,
                num_reqs=b,
                full_cudagraph=b <= 512,
                context_len=64,
                skip_drafts=True,
                commit_ms=0.0,
                committed_tokens=0,
                tree_verify=False,
                proposal_mode=ProposalMode.SKIP,
                draft_full_cudagraph=False,
            )
        )
    return samples


def test_factorized_cost_surface_and_three_state_crossover():
    samples = _make_dual_mode_samples(max_b=128)
    draft_active = np.linspace(0.9, 18.0, 129, dtype=np.float64)
    caps = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]
    surface = build_cost_surface_2d(
        samples,
        draft_active,
        max_num_reqs=128,
        cudagraph_limit=512,
        capture_sizes=caps,
    )
    assert surface is not None
    assert surface.has_chain_surface
    assert surface.has_skip_draft_probes
    assert surface.draft_chain_ms is not None

    # At B=64, T=512: ordinary chain verify + draft MUST be cheaper than tree.
    v_tree = surface.estimate_verify_ms_for_layout(
        64, 64, 448, 64.0, verify_layout=VerifyLayout.TREE
    )
    v_chain = surface.estimate_verify_ms_for_layout(
        64, 64, 448, 64.0, verify_layout=VerifyLayout.ORDINARY_CHAIN
    )
    assert float(v_chain[-1]) < float(v_tree[-1]) * 0.65

    d_tree = surface.estimate_draft_ms_for_mode(
        64, 64.0, proposal_mode=ProposalMode.TREE
    )
    d_chain = surface.estimate_draft_ms_for_mode(
        64, 64.0, proposal_mode=ProposalMode.CHAIN
    )
    d_skip = surface.estimate_draft_ms_for_mode(
        64, 64.0, proposal_mode=ProposalMode.SKIP
    )
    assert d_skip < d_chain < d_tree

    # Wire into a CPU AdaptiveVerificationManager and verify {TREE -> CHAIN -> SKIP}
    # automatic transitions!
    req_states = SimpleNamespace(
        max_num_reqs=128,
        max_num_batched_tokens=2048,
        num_speculative_steps=15,
        device=torch.device("cpu"),
        num_computed_tokens_np=np.full(128, 64, dtype=np.int32),
        prefill_len=SimpleNamespace(np=np.full(128, 32, dtype=np.int32)),
    )
    qsl = torch.zeros(129, dtype=torch.int32)
    with (
        mock.patch(
            "vllm.v1.worker.gpu.spec_decode.adaptive_verification.new_d2h_stream",
            return_value=None,
        ),
        mock.patch(
            "vllm.v1.worker.gpu.spec_decode.adaptive_verification.get_tp_group",
            return_value=SimpleNamespace(
                rank_in_group=0, world_size=1, broadcast_object=lambda obj, src=0: obj
            ),
        ),
    ):
        mgr = AdaptiveVerificationManager(
            req_states=req_states,
            query_start_loc=qsl,
            num_bonus_tokens=1,
            max_total_logits=4096,
            supports_skip_drafts=True,
            is_tree_mode=True,
            dp_size=1,
            supports_chain_mode=True,
            chain_num_drafts=7,
        )
        mgr._cost_surface = surface
        mgr.cost_tables = (draft_active, np.ones(2049, dtype=np.float64))
        mgr._cudagraph_limit = 512

        # Populate observed Tree (~5.5 MAL) and Chain (~3.8 MAL) survivals.
        tree_row = np.array(
            [
                0.90,
                0.82,
                0.70,
                0.58,
                0.46,
                0.36,
                0.28,
                0.22,
                0.17,
                0.13,
                0.10,
                0.08,
                0.06,
                0.05,
                0.04,
            ],
            dtype=np.float32,
        )
        chain_row = np.array(
            [0.82, 0.65, 0.50, 0.36, 0.25, 0.16, 0.10], dtype=np.float32
        )
        for slot in mgr._stale_confidences:
            slot.np[:] = tree_row
        for obs in mgr._stale_observed or []:
            obs[:] = True
        assert mgr._chain_ring is not None
        for slot in mgr._chain_ring.stale_confidences:
            slot.np[:] = chain_row
        for obs in mgr._chain_ring.stale_observed:
            obs[:] = True
        mgr.record_mode_graded(VerifyLayout.TREE)
        mgr.record_mode_graded(VerifyLayout.ORDINARY_CHAIN)

        # 1) Low concurrency B=1: TREE beats CHAIN strictly by rate.
        f1 = mgr.prepare_mode_forecast(
            num_reqs=1,
            slots=np.array([0]),
            num_non_draft_tokens=np.array([1], dtype=np.int32),
            ctx_lens_np=np.array([64], dtype=np.int32),
            prefill_lens_np=np.array([32], dtype=np.int32),
            scheduler_skip_drafts=False,
            num_spec_tokens_to_schedule=15,
        )
        assert f1.y_for(ProposalMode.TREE) * f1.w_for(ProposalMode.CHAIN) > f1.y_for(
            ProposalMode.CHAIN
        ) * f1.w_for(ProposalMode.TREE)
        for _ in range(4):
            m1, _, _ = mgr.resolve_local_mode(f1)
        assert m1 == ProposalMode.TREE

        # 2) High concurrency B=64: switches smoothly to CHAIN after 3 steps!
        slots64 = np.arange(64, dtype=np.intp)
        f64 = mgr.prepare_mode_forecast(
            num_reqs=64,
            slots=slots64,
            num_non_draft_tokens=np.ones(64, dtype=np.int32),
            ctx_lens_np=np.full(64, 64, dtype=np.int32),
            prefill_lens_np=np.full(64, 32, dtype=np.int32),
            scheduler_skip_drafts=False,
            num_spec_tokens_to_schedule=15,
        )
        for _ in range(3):
            m64, _, _ = mgr.resolve_local_mode(f64)
        assert m64 == ProposalMode.CHAIN

        # 3) Collapsed acceptance at B=128: switches cleanly to SKIP!
        for slot in mgr._stale_confidences:
            slot.np[:] = 0.02
        for slot in mgr._chain_ring.stale_confidences:
            slot.np[:] = 0.02
        slots128 = np.arange(128, dtype=np.intp)
        f128 = mgr.prepare_mode_forecast(
            num_reqs=128,
            slots=slots128,
            num_non_draft_tokens=np.ones(128, dtype=np.int32),
            ctx_lens_np=np.full(128, 64, dtype=np.int32),
            prefill_lens_np=np.full(128, 32, dtype=np.int32),
            scheduler_skip_drafts=False,
            num_spec_tokens_to_schedule=15,
        )
        for _ in range(3):
            m128, _, _ = mgr.resolve_local_mode(f128)
        assert m128 == ProposalMode.SKIP


def test_local_skip_never_abandons_agreed_dp_forward():
    """On DP>1, an active rank with local_skip_drafts=True still executes the
    agreed collective-bearing drafter forward while suppressing publication."""
    req_states = SimpleNamespace(
        max_num_reqs=16,
        max_num_batched_tokens=512,
        num_speculative_steps=15,
        device=torch.device("cpu"),
    )
    with (
        mock.patch(
            "vllm.v1.worker.gpu.spec_decode.adaptive_verification.new_d2h_stream",
            return_value=None,
        ),
        mock.patch(
            "vllm.v1.worker.gpu.spec_decode.adaptive_verification.get_tp_group",
            return_value=SimpleNamespace(rank_in_group=0, world_size=1),
        ),
    ):
        mgr = AdaptiveVerificationManager(
            req_states=req_states,
            query_start_loc=torch.zeros(17, dtype=torch.int32),
            num_bonus_tokens=1,
            max_total_logits=512,
            supports_skip_drafts=True,
            is_tree_mode=True,
            dp_size=2,
            supports_chain_mode=True,
            chain_num_drafts=7,
        )
        plan_rank0 = mgr.build_step_verification_plan(
            agreed_mode=ProposalMode.CHAIN,
            probe_mode=None,
            serving_round=1,
            local_skip_drafts=False,
            num_spec_tokens_to_schedule=15,
        )
        plan_rank1 = mgr.build_step_verification_plan(
            agreed_mode=ProposalMode.CHAIN,
            probe_mode=None,
            serving_round=1,
            local_skip_drafts=True,
            num_spec_tokens_to_schedule=0,
        )
    assert plan_rank0.proposal_mode == ProposalMode.CHAIN
    assert plan_rank0.proposal_width == 7
    assert plan_rank0.effective_publish_width == 7
    # Rank 1 MUST run the same physical CHAIN forward (width 7) to keep DP
    # collectives aligned, while publishing 0 drafts locally.
    assert plan_rank1.proposal_mode == ProposalMode.CHAIN
    assert plan_rank1.proposal_width == 7
    assert plan_rank1.effective_publish_width == 0


def test_zero_budget_tree_refill_never_converts_to_chain():
    """A zero-budget TREE step must reject refill on an ordinary FULL graph
    and never reinterpret tree siblings as ORDINARY_CHAIN."""
    req_states = SimpleNamespace(
        max_num_reqs=8,
        max_num_batched_tokens=512,
        num_speculative_steps=6,
        device=torch.device("cpu"),
        num_computed_tokens_np=np.full(8, 32, dtype=np.int32),
        prefill_len=SimpleNamespace(np=np.full(8, 16, dtype=np.int32)),
    )
    with (
        mock.patch(
            "vllm.v1.worker.gpu.spec_decode.adaptive_verification.new_d2h_stream",
            return_value=None,
        ),
        mock.patch(
            "vllm.v1.worker.gpu.spec_decode.adaptive_verification.get_tp_group",
            return_value=SimpleNamespace(
                rank_in_group=0, world_size=1, broadcast_object=lambda obj, src=0: obj
            ),
        ),
    ):
        mgr = AdaptiveVerificationManager(
            req_states=req_states,
            query_start_loc=torch.zeros(9, dtype=torch.int32),
            num_bonus_tokens=1,
            max_total_logits=64,
            is_tree_mode=True,
            dp_size=1,
            supports_chain_mode=True,
            chain_num_drafts=4,
        )
        mgr.cost_tables = (np.ones(9), np.arange(1, 514, dtype=np.float64))
        assert mgr._slot_ledger is not None
        mgr._slot_ledger.publish(
            np.array([0, 1]),
            1,
            ProposalMode.TREE,
            np.array([6, 6], dtype=np.int32),
        )
        for slot in mgr._stale_confidences:
            slot.np[:] = 0.0
        toks = mgr.get_num_tokens(
            np.array([7, 7], dtype=np.int32),
            np.array([6, 6], dtype=np.int32),
            np.array([0, 1], dtype=np.intp),
            decode_graph_eligible=True,
        )
        assert toks == 2
        assert mgr._batch_budget is not None
        assert mgr._batch_budget.incoming_layout == VerifyLayout.TREE
        assert mgr._batch_budget.verify_layout == VerifyLayout.ORDINARY_ZERO

        # Ordinary FULL descriptor (tree_verify=False) MUST NOT refill TREE!
        ord_desc = BatchExecutionDescriptor(
            cg_mode=CUDAGraphMode.FULL,
            num_tokens=16,
            num_reqs=2,
            max_query_len=7,
            tree_verify=False,
        )
        fake_sync = dp_utils.DPSyncState(
            num_tokens_across_dp=torch.tensor([16, 16], dtype=torch.int32),
            uniform_token_count=None,
            max_query_len=7,
            eager=False,
            num_reqs=2,
        )
        refilled = mgr.refill_draft_budget(
            ord_desc, fake_sync, toks, decode_graph_eligible=True
        )
        assert refilled == 2
        assert mgr._batch_budget.verify_layout == VerifyLayout.ORDINARY_ZERO


def test_elastic_reconfig_and_linear_estimator_validation():
    req_states = SimpleNamespace(
        max_num_reqs=8,
        max_num_batched_tokens=256,
        num_speculative_steps=7,
        device=torch.device("cpu"),
    )
    with (
        mock.patch(
            "vllm.v1.worker.gpu.spec_decode.adaptive_verification.new_d2h_stream",
            return_value=None,
        ),
        mock.patch(
            "vllm.v1.worker.gpu.spec_decode.adaptive_verification.get_tp_group",
            return_value=SimpleNamespace(rank_in_group=0, world_size=1),
        ),
    ):
        mgr = AdaptiveVerificationManager(
            req_states=req_states,
            query_start_loc=torch.zeros(9, dtype=torch.int32),
            num_bonus_tokens=1,
            max_total_logits=256,
            supports_skip_drafts=True,
            is_tree_mode=False,
            dp_size=1,
        )
        assert not mgr.uses_unified_mode_policy
        mgr.on_dp_reconfigured(new_dp_size=4)
        assert mgr._dp_size == 4
        assert mgr.uses_unified_mode_policy
        assert mgr.mode_policy_state.serving_round == 0

    with pytest.raises(ValueError, match="num_cells"):
        OnlineAcceptanceEstimator(
            max_num_reqs=4,
            num_speculative_steps=4,
            device=torch.device("cpu"),
            num_cells=4,
            num_banks=2,
            is_tree=False,
        )


def test_batches_to_profile_emits_chain_and_skip_probes_only_in_dual_mode():
    req_states = SimpleNamespace(
        max_num_reqs=64,
        max_num_batched_tokens=2048,
        max_model_len=None,
        num_speculative_steps=15,
        device=torch.device("cpu"),
    )
    qsl = torch.zeros(65, dtype=torch.int32)
    with (
        mock.patch(
            "vllm.v1.worker.gpu.spec_decode.adaptive_verification.new_d2h_stream",
            return_value=None,
        ),
        mock.patch(
            "vllm.v1.worker.gpu.spec_decode.adaptive_verification.get_tp_group",
            return_value=SimpleNamespace(rank_in_group=0, world_size=1),
        ),
    ):
        mgr = AdaptiveVerificationManager(
            req_states=req_states,
            query_start_loc=qsl,
            num_bonus_tokens=1,
            max_total_logits=4096,
            supports_skip_drafts=True,
            is_tree_mode=True,
            dp_size=2,
            supports_chain_mode=True,
            chain_num_drafts=7,
        )
        probes = list(
            mgr.batches_to_profile(
                [1, 2, 4, 8, 16, 32, 64, 128, 256, 512],
                enable_skip_probes=True,
            )
        )
    modes = {p.get("probe_proposal_mode") for p in probes}
    assert modes == {
        int(ProposalMode.TREE),
        int(ProposalMode.CHAIN),
        int(ProposalMode.SKIP),
    }
    chain_probes = [
        p for p in probes if p.get("probe_proposal_mode") == int(ProposalMode.CHAIN)
    ]
    assert chain_probes
    assert all(p.get("probe_tree_verify") is False for p in chain_probes)
    assert any(p["num_tokens"] > p["num_reqs"] for p in chain_probes)
    # Verify within-bucket fixed-B pairs exist so chain_identified_caps is non-empty.
    caps = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]
    by_cap_b: dict[tuple[int, int], set[int]] = {}
    for p in chain_probes:
        t = int(p["num_tokens"])
        b = int(p["num_reqs"])
        cap = next((c for c in caps if c >= t), t)
        by_cap_b.setdefault((cap, b), set()).add(t)
    assert any(len(ts) >= 2 for ts in by_cap_b.values())


def test_dp_sync_single_all_reduce_17_row_mode_consensus():
    """Verify DP mode consensus rides on the existing single cpu_all_reduce_."""
    policy = ModePolicyState(incumbent=ProposalMode.TREE)
    f_rank0 = DPModeForecast(
        is_active_demand=1,
        legal_mode_mask=ALL_MODES_MASK,
        y_skip_bits=DPModeForecast.encode_y(64.0),
        y_chain_bits=DPModeForecast.encode_y(200.0),
        y_tree_bits=DPModeForecast.encode_y(210.0),
        w_skip_bits=DPModeForecast.encode_w(20.0),
        w_chain_bits=DPModeForecast.encode_w(35.0),
        w_tree_bits=DPModeForecast.encode_w(60.0),
    )
    f_rank1 = DPModeForecast.neutral(legal_mode_mask=ALL_MODES_MASK)
    call_shapes: list[tuple[int, ...]] = []

    def fake_all_reduce(tensor: torch.Tensor) -> None:
        call_shapes.append(tuple(tensor.shape))
        tensor[0][1] = 1
        tensor[1][1] = 0
        tensor[2][1] = 0
        tensor[3][1] = -1
        tensor[4][1] = 0
        tensor[5][1] = 1
        tensor[6][1] = 0
        tensor[7][1] = 0  # idle neutral vote
        for offset, val in enumerate(f_rank1.to_int32_tuple()):
            tensor[8 + offset][1] = val

    with mock.patch.object(dp_utils, "get_dp_group") as mock_group:
        mock_group.return_value.cpu_all_reduce_ = fake_all_reduce
        mock_group.return_value.dead_dp_ranks = set()
        for _ in range(3):
            _, sync = dp_utils.sync_cudagraph_and_dp_padding(
                cudagraph_manager=None,
                num_tokens=64,
                num_reqs=64,
                uniform_token_count=None,
                dp_size=2,
                dp_rank=0,
                mode_forecast=f_rank0,
                mode_policy_state=policy,
            )
    assert len(call_shapes) == 3
    assert all(s == (17, 2) for s in call_shapes)
    assert sync is not None
    assert sync.agreed_proposal_mode == ProposalMode.CHAIN
    assert sync.serving_round == 3
    assert not sync.skip_drafts


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_two_bank_linear_chain_estimator_temperature_isolation():
    """Verify 2-bank linear estimator separates T==0 vs T>0 slopes/intercepts."""
    device = torch.device("cuda")
    est = OnlineAcceptanceEstimator(
        max_num_reqs=8,
        num_speculative_steps=4,
        device=device,
        num_cells=8,
        num_banks=2,
        is_tree=False,
        identity_init=False,
    )
    est.warmup()
    temps = torch.zeros(8, dtype=torch.float32, device=device)
    temps[1] = 0.8  # slot 1 is stochastic (bank 1), slot 0 is greedy (bank 0)
    idx_map = torch.tensor([0, 1], dtype=torch.int64, device=device)
    conf_out = torch.zeros((2, 4), dtype=torch.float32, device=device)

    # Identical moderate logits for both requests, opposite acceptance outcomes:
    # slot 0 (greedy) accepts all 4 drafts; slot 1 (stochastic) rejects step 0.
    logits = torch.zeros((2, 64), dtype=torch.float32, device=device)
    logits[:, 0] = 3.0
    num_sampled = torch.tensor([5, 1], dtype=torch.int32, device=device)
    num_rejected = torch.tensor([0, 4], dtype=torch.int32, device=device)

    for _ in range(25):
        for step in range(4):
            est.predict(
                logits,
                idx_map,
                torch.tensor(step, dtype=torch.int32, device=device),
                conf_out,
                temps,
            )
        est.step(idx_map, num_sampled, num_rejected, use_warmup=True)

    # Run one final predict to compare bank 0 vs bank 1 predictions on identical logits.
    for step in range(4):
        est.predict(
            logits,
            idx_map,
            torch.tensor(step, dtype=torch.int32, device=device),
            conf_out,
            temps,
        )
    assert float(conf_out[0, 0]) > float(conf_out[1, 0]) + 0.15
    assert est.cell_ids is not None
    assert int(est.cell_ids[0, 0]) == 0  # bank 0, step 0
    assert int(est.cell_ids[1, 0]) == 4  # bank 1, step 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_dspark_dual_chain_head_matches_linear_markov_and_pads_tail():
    """Chain head inside Tree-configured DSpark produces exact K_chain linear
    Markov tokens, pads [K_chain:N_tree] with -1, emits monotone cumulative
    survival probs, and never mutates tree_acceptance_estimator."""
    device = torch.device("cuda")
    torch.manual_seed(0)
    num_reqs, k_pred, n_tree, vocab, hidden, rank = 3, 5, 12, 32, 16, 8

    class _FakeDraftModel:
        draft_id_to_target_id = None

        def __init__(self) -> None:
            self.w_lm = torch.randn(hidden, vocab, device=device)
            self.emb = torch.randn(vocab, rank, device=device)
            self.w_bias = torch.randn(rank, vocab, device=device)

        def compute_draft_logits(self, h: torch.Tensor) -> torch.Tensor:
            return h @ self.w_lm

        def markov_embed(self, ids: torch.Tensor) -> torch.Tensor:
            return self.emb[ids.clamp(min=0, max=vocab - 1)]

        def markov_bias(self, emb: torch.Tensor) -> torch.Tensor:
            return emb @ self.w_bias

        def map_draft_to_target(self, ids: torch.Tensor) -> torch.Tensor:
            return ids

    spec = DSparkSpeculator.__new__(DSparkSpeculator)
    spec.model = _FakeDraftModel()
    spec._output_logit_transform = None
    spec.device = device
    spec.max_num_reqs = num_reqs
    spec.num_speculative_steps = n_tree
    spec._num_draft_positions = k_pred
    spec.chain_num_drafts = k_pred
    spec.supports_dual_chain_mode = True
    spec.tree_spec_config = TreeSpecConfig(
        tree_num_drafts=n_tree, beam_widths=(2, 2, 2, 2)
    )
    spec.enable_adaptive_verification = True
    spec.use_confidence_head = False
    spec._fuse_markov_bias = False
    spec.draft_logits = None
    spec._d2t_scatter_index = None
    spec.draft_watermarker = None
    spec.acceptance_estimator = None
    spec._step_cols = torch.arange(n_tree, dtype=torch.int32, device=device)
    spec._anchor_idx = torch.arange(num_reqs, dtype=torch.int64, device=device) * k_pred
    spec.input_buffers = SimpleNamespace(
        input_ids=torch.randint(0, vocab, (num_reqs * k_pred,), device=device)
    )
    spec.sample_idx_mapping = (
        torch.arange(num_reqs, dtype=torch.int64, device=device)
        .unsqueeze(1)
        .expand(num_reqs, k_pred)
        .reshape(-1)
        .contiguous()
    )
    spec.sample_pos = torch.arange(num_reqs * k_pred, dtype=torch.int64, device=device)
    spec.temperature = torch.zeros(num_reqs, dtype=torch.float32, device=device)
    spec.seeds = torch.zeros(num_reqs, dtype=torch.int64, device=device)
    spec.draft_tokens = torch.zeros(
        (num_reqs, n_tree), dtype=torch.int64, device=device
    )
    spec.draft_token_confidence_probs = torch.zeros(
        (num_reqs, n_tree), dtype=torch.float32, device=device
    )
    spec._shared_sample_hidden = torch.randn((num_reqs * k_pred, hidden), device=device)
    spec.tree_acceptance_estimator = OnlineAcceptanceEstimator(
        max_num_reqs=num_reqs,
        num_speculative_steps=n_tree,
        device=device,
        num_cells=2 * 10,
        num_banks=2,
        max_path_len=k_pred + 1,
    )
    spec.chain_acceptance_estimator = OnlineAcceptanceEstimator(
        max_num_reqs=num_reqs,
        num_speculative_steps=k_pred,
        device=device,
        num_cells=2 * k_pred,
        num_banks=2,
        is_tree=False,
        identity_init=False,
    )
    spec._chain_cond_probs = torch.ones(
        (num_reqs, k_pred), dtype=torch.float32, device=device
    )
    tree_feats_before = spec.tree_acceptance_estimator.features.clone()

    spec._run_chain_head_from_staged(num_reqs)

    # Reference linear Markov chain on the exact same staged hidden states.
    base_logits = spec.model.compute_draft_logits(spec._shared_sample_hidden).view(
        num_reqs, k_pred, vocab
    )
    prev = spec.input_buffers.input_ids[spec._anchor_idx]
    expected = torch.empty((num_reqs, k_pred), dtype=torch.int64, device=device)
    for i in range(k_pred):
        bias = spec.model.markov_bias(spec.model.markov_embed(prev))
        tok = (base_logits[:, i] + bias).argmax(dim=-1)
        expected[:, i] = tok
        prev = tok

    assert torch.equal(spec.draft_tokens[:, :k_pred], expected)
    assert torch.all(spec.draft_tokens[:, k_pred:n_tree] == -1)
    # Cumulative survival probabilities are monotone non-increasing on [:k_pred]
    # and strictly zero on [k_pred:n_tree].
    probs = spec.draft_token_confidence_probs
    assert torch.all(probs[:, :k_pred] > 0.0)
    assert torch.all(probs[:, :k_pred] <= 1.0)
    assert torch.all(probs[:, 1:k_pred] <= probs[:, : k_pred - 1] + 1e-6)
    assert torch.all(probs[:, k_pred:n_tree] == 0.0)
    # Tree estimator was never touched.
    assert torch.equal(spec.tree_acceptance_estimator.features, tree_feats_before)
    assert torch.all(spec.chain_acceptance_estimator.valid)


def test_elastic_non_reuse_recapture_clears_cost_tables_for_8row_metadata():
    """On non-reuse elastic scale-up, pre-calibrated existing workers clear AV
    cost_tables before warm_and_capture dummy runs so both existing and joining
    workers emit 8-row metadata until re-calibration."""
    from contextlib import nullcontext

    from vllm.distributed.elastic_ep.elastic_execute import ElasticEPScalingExecutor

    class _FakeWorker:
        def __init__(self, runner, on_compile):
            self.model_runner = runner
            self.randomize_dummy_inputs = False
            self._on_compile = on_compile

        def compile_or_warm_up_model(self):
            self._on_compile()

    class _MockAV:
        def __init__(self, cost_tables, cost_surface) -> None:
            self.cost_tables = cost_tables
            self._cost_surface = cost_surface
            self.on_dp_reconfigured = mock.MagicMock()
            self.sync_forced_proposal_mode = mock.MagicMock()

        def clear_cost_surface(self) -> None:
            self.cost_tables = None
            self._cost_surface = None

    existing_av = _MockAV((np.ones(8), np.ones(8)), object())
    joining_av = _MockAV(None, None)
    seen_tables_during_compile: list[object] = []

    for av in (existing_av, joining_av):
        runner = SimpleNamespace(
            adaptive_verification=av,
            max_num_tokens=64,
            _dummy_run=lambda *a, **kw: None,
        )
        worker = _FakeWorker(
            runner,
            lambda av_ref=av: seen_tables_during_compile.append(av_ref.cost_tables),
        )
        ex = ElasticEPScalingExecutor(worker)
        ex._release_cuda_graphs = lambda: None
        ex._can_reuse_fused_moe_kernel = lambda: False
        ex._disable_flashinfer_autotune = lambda: nullcontext()
        ex._suppress_eplb = lambda: nullcontext()
        ep_a2a_patch = (
            "vllm.distributed.elastic_ep.elastic_execute.get_ep_all2all_manager"
        )
        try:
            with (
                mock.patch(
                    "vllm.distributed.elastic_ep.elastic_execute.unlock_workspace",
                    return_value=None,
                ),
                mock.patch(
                    "vllm.distributed.elastic_ep.elastic_execute.lock_workspace",
                    return_value=None,
                ),
                mock.patch(
                    ep_a2a_patch,
                    return_value=SimpleNamespace(
                        mask_remote_ranks=lambda: nullcontext()
                    ),
                ),
                mock.patch(
                    "vllm.v1.worker.gpu.warmup.preserve_serving_state",
                    return_value=nullcontext(),
                ),
            ):
                ex.warm_and_capture()
        finally:
            ex.shutdown()

    assert seen_tables_during_compile == [None, None]
    assert existing_av.cost_tables is None
    assert existing_av._cost_surface is None


def test_async_confidence_read_never_blocks_and_preserves_cold_chain_prior():
    """Verify non-blocking confidence ring reads on pending copy & wraparound,
    unbiased cold CHAIN 0.8^k prior (no geometric TREE projection), and
    conservative non-flat treatment when chain_identified_caps is empty."""
    req_states = SimpleNamespace(
        max_num_reqs=4,
        max_num_batched_tokens=512,
        num_speculative_steps=8,
        device=torch.device("cpu"),
    )
    qsl = torch.zeros(5, dtype=torch.int32)
    with (
        mock.patch(
            "vllm.v1.worker.gpu.spec_decode.adaptive_verification.new_d2h_stream",
            return_value=None,
        ),
        mock.patch(
            "vllm.v1.worker.gpu.spec_decode.adaptive_verification.get_tp_group",
            return_value=SimpleNamespace(rank_in_group=0, world_size=1),
        ),
    ):
        mgr = AdaptiveVerificationManager(
            req_states=req_states,
            query_start_loc=qsl,
            num_bonus_tokens=1,
            max_total_logits=1024,
            supports_skip_drafts=True,
            is_tree_mode=True,
            dp_size=1,
            supports_chain_mode=True,
            chain_num_drafts=4,
        )

    class _PendingEvent:
        def __init__(self, ready: bool) -> None:
            self.ready = ready
            self.sync_calls = 0

        def query(self) -> bool:
            return self.ready

        def synchronize(self) -> None:
            self.sync_calls += 1

    # First copy pending on slot 0 -> non-blocking cold fallback.
    n_slots = len(mgr._stale_confidences)
    t_evs = [_PendingEvent(False) for _ in range(n_slots)]
    ev0, ev1 = t_evs[0], t_evs[1]
    mgr._copy_events = t_evs
    mgr._stale_synced = [False] + [True] * (n_slots - 1)
    mgr._stale_write_seq = [1] + [0] * (n_slots - 1)
    mgr._stale_seq_counter = 1
    surv, n_obs = mgr._get_mode_survival_matrix(np.array([0]), ProposalMode.TREE, 4)
    assert all(ev.sync_calls == 0 for ev in t_evs)
    assert n_obs == 0 and surv.shape == (1, 4)

    # Land slot 0 on TREE ring, then mark ALL ring slots pending (wraparound)
    # -> TREE reads preserved snapshot without syncing, and unobserved CHAIN
    # falls back cleanly to its 0.8^k prior without biased TREE projection.
    mgr._stale_confidences[0].np[0, :] = np.array(
        [0.95, 0.80, 0.70, 0.60, 0.50, 0.40, 0.30, 0.20], dtype=np.float32
    )
    assert mgr._stale_observed is not None
    mgr._stale_observed[0][0] = True
    ev0.ready = True
    assert mgr._latest_ready_stale_slot() == 0

    # Now simulate ring wraparound where every slot is pending again.
    for ev in t_evs:
        ev.ready = False
    mgr._stale_synced = [False] * n_slots
    mgr._stale_write_seq = [2 + i for i in range(n_slots)]
    mgr._stale_seq_counter = 1 + n_slots
    assert mgr._chain_ring is not None
    c_slots = len(mgr._chain_ring.stale_confidences)
    mgr._chain_ring.copy_events = [_PendingEvent(False) for _ in range(c_slots)]
    mgr._chain_ring.stale_synced = [False] + [True] * (c_slots - 1)
    mgr._chain_ring.stale_write_seq = [1] + [0] * (c_slots - 1)
    mgr._chain_ring.stale_seq_counter = 1

    tree_wrap, tree_obs = mgr._get_mode_survival_matrix(
        np.array([0]), ProposalMode.TREE, 4
    )
    assert all(ev.sync_calls == 0 for ev in t_evs)
    assert tree_obs == 1 and abs(float(tree_wrap[0, 0]) - 0.95) < 1e-4

    chain_surv, chain_obs = mgr._get_mode_survival_matrix(
        np.array([0]), ProposalMode.CHAIN, 4
    )
    assert all(ev.sync_calls == 0 for ev in t_evs)
    assert chain_obs == 0
    assert abs(float(chain_surv[0, 0]) - 0.80) < 1e-4
    assert abs(float(chain_surv[0, 1]) - 0.64) < 1e-4

    # Reclaiming an older ring slot (seq=2) must NOT overwrite a newer
    # preserved fallback snapshot (seq=3), AND reading after slot 1 is reused
    # for in-flight seq=4 while slot 0 holds seq=2 MUST still return seq=3.
    mgr._stale_confidences[1].np[0, :] = 0.88
    mgr._stale_write_seq = [2, 3] + [0] * (n_slots - 2)
    mgr._stale_synced = [False, False] + [True] * (n_slots - 2)
    ev0.ready = False
    ev1.ready = True
    assert mgr._latest_ready_stale_slot() == 1
    assert mgr._last_completed_stale_seq == 3
    mgr._stale_confidences[0].np[0, :] = 0.11
    ev0.ready = True
    mgr._ensure_stale_synced(0)
    assert mgr._last_completed_stale_seq == 3
    assert mgr._last_completed_stale_conf is not None
    assert abs(float(mgr._last_completed_stale_conf[0, 0]) - 0.88) < 1e-4
    # Reuse slot 1 for an in-flight newer copy (seq=4); slot 0 is ready at seq=2.
    # Reader must prefer cached seq=3 (0.88) over older resident seq=2 (0.11).
    ev1.ready = False
    mgr._stale_synced[1] = False
    mgr._stale_write_seq[1] = 4
    mgr._stale_seq_counter = 4
    snap_conf, _, _, _, snap_seq = mgr._read_stale_tree_snapshot_with_seq(np.array([0]))
    assert snap_seq == 3
    assert abs(float(snap_conf[0, 0]) - 0.88) < 1e-4

    # Empty chain_identified_caps must return True (non-flat) for CHAIN.
    surf = CostSurface2D(
        req_grid=np.array([1.0, 16.0]),
        token_grid=np.array([1.0, 64.0]),
        base_grid_ms=np.ones((2, 2)),
        ref_context_len=0.0,
        ctx_slope_per_req_tok_ms=0.0,
        draft_active_ms=np.ones(17),
        draft_skip_ms=np.zeros(17),
        cudagraph_limit=512,
        chain_verify=ChainVerifySurface(
            full_graph_lines={64: (np.array([1.0, 16.0]), np.array([1.0, 2.0]), 0.0)},
            identified_caps=frozenset(),
        ),
    )
    assert (
        surf.has_active_token_cost_in_graph(
            64, verify_layout=VerifyLayout.ORDINARY_CHAIN
        )
        is True
    )


def test_varlen_decode_token_sizes_preserve_budget_and_mixed_prefill_routes_chain():
    """Verify upstream backend-agnostic contracts:
    1. Auto varlen decode token ceiling preserves full 640-token budget at N=12
       (not shrunk to 40*13=520) while respecting explicit user request caps.
    2. Decode-only tree backends (`supports_mixed_prefill_tree_verify=False`)
       proactively route continuing chunked prefills to CHAIN and strip arrival
       mixed-prefill TREE drafts safely to ORDINARY_ZERO.
    3. Unrolled `_cumulative_product_last_dim` matches `torch.cumprod`.
    """
    comp = CompilationConfig(
        max_cudagraph_capture_size=640,
        max_decode_cudagraph_capture_requests=40,
    )
    comp.has_explicit_decode_request_cap = False
    cfg = SimpleNamespace(
        compilation_config=comp,
        scheduler_config=SimpleNamespace(max_num_seqs=64, max_num_batched_tokens=1024),
        performance_mode="balanced",
    )
    sizes = VllmConfig.get_varlen_decode_cudagraph_token_sizes(cfg, 13)
    assert max(sizes) == 640
    comp.has_explicit_decode_request_cap = True
    capped_sizes = VllmConfig.get_varlen_decode_cudagraph_token_sizes(cfg, 13)
    assert max(capped_sizes) == 520

    # Mixed prefill routing for decode-only tree backends
    req_states = SimpleNamespace(
        max_num_reqs=8,
        max_num_batched_tokens=1024,
        num_speculative_steps=12,
        device=torch.device("cpu"),
        num_computed_tokens_np=np.array([0, 64, 0, 0, 0, 0, 0, 0], dtype=np.int32),
        prefill_len=SimpleNamespace(
            np=np.array([512, 32, 0, 0, 0, 0, 0, 0], dtype=np.int32)
        ),
    )
    qsl = torch.zeros(9, dtype=torch.int32)
    with (
        mock.patch(
            "vllm.v1.worker.gpu.spec_decode.adaptive_verification.new_d2h_stream",
            return_value=None,
        ),
        mock.patch(
            "vllm.v1.worker.gpu.spec_decode.adaptive_verification.get_tp_group",
            return_value=SimpleNamespace(
                rank_in_group=0,
                world_size=1,
                broadcast_object=lambda obj, src=0: obj,
            ),
        ),
    ):
        mgr = AdaptiveVerificationManager(
            req_states=req_states,
            query_start_loc=qsl,
            num_bonus_tokens=1,
            max_total_logits=1024,
            supports_skip_drafts=True,
            is_tree_mode=True,
            dp_size=1,
            supports_chain_mode=True,
            chain_num_drafts=5,
            supports_mixed_prefill_tree_verify=False,
        )
        mgr.cost_tables = (np.ones(16), np.ones(1025))
        # Req 0 has unfinished chunked prefill (0 + 256 < 512), Req 1 is decoding.
        pkt = mgr.prepare_mode_forecast(
            num_reqs=2,
            slots=np.array([0, 1], dtype=np.intp),
            num_non_draft_tokens=np.array([256, 1], dtype=np.int32),
            ctx_lens_np=np.array([0, 64], dtype=np.int32),
            prefill_lens_np=np.array([512, 32], dtype=np.int32),
            scheduler_skip_drafts=False,
            num_spec_tokens_to_schedule=12,
        )
        assert (pkt.legal_mode_mask & MODE_BIT_TREE) == 0
        assert (pkt.legal_mode_mask & MODE_BIT_CHAIN) != 0

        # Arrival-step safety: pending TREE on req 1 alongside prefill req 0
        # safely strips to ORDINARY_ZERO instead of running tree verify.
        assert mgr._slot_ledger is not None
        mgr._slot_ledger.publish(
            np.array([1]),
            1,
            ProposalMode.TREE,
            np.array([12], dtype=np.int32),
        )
        toks = mgr.get_num_tokens(
            scheduled_tokens=np.array([256, 13], dtype=np.int32),
            scheduled_drafts=np.array([0, 12], dtype=np.int32),
            slots=np.array([0, 1], dtype=np.intp),
        )
        assert toks == 257
        assert mgr.pending_verify_layout == VerifyLayout.ORDINARY_ZERO

    # Unrolled prefix product parity
    src = torch.tensor([[0.9, 0.8, 0.7, 0.6, 0.5], [0.5, 0.4, 0.3, 0.2, 0.1]])
    out = torch.empty_like(src)
    _cumulative_product_last_dim(src, out)
    assert torch.allclose(out, torch.cumprod(src, dim=1))


def test_prefill_override_does_not_inflate_varlen_on_re_resolution():
    """Prefill-only token sizes must not inflate decode varlen/drafter budgets
    across config re-resolution (e.g. `replace(vllm_config, ...)`)."""
    from vllm.config.compilation import CUDAGraphCaptureDefaults

    cc = CompilationConfig(
        cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
        prefill_cudagraph_capture_token_sizes=[1024],
    )
    cc.cudagraph_capture_sizes = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]
    cc.max_cudagraph_capture_size = 512
    cfg = SimpleNamespace(
        compilation_config=cc,
        scheduler_config=SimpleNamespace(max_num_seqs=64, max_num_batched_tokens=1024),
        speculative_config=SimpleNamespace(enable_adaptive_verification=True),
        uniform_decode_query_len=13,
        performance_mode="balanced",
    )
    cfg.get_draft_decode_cudagraph_request_sizes = lambda: [1, 2, 4, 8, 16, 32]
    cfg.get_varlen_decode_cudagraph_token_sizes = lambda q: (
        VllmConfig.get_varlen_decode_cudagraph_token_sizes(cfg, q)
    )
    with mock.patch(
        "vllm.config.vllm.current_platform.get_cudagraph_capture_defaults",
        return_value=CUDAGraphCaptureDefaults(),
    ):
        VllmConfig._split_cudagraph_capture_sizes(cfg, False, {13: 64})
        first_varlen = list(cfg.get_varlen_decode_cudagraph_token_sizes(13))
        first_sizes = list(cc.cudagraph_capture_sizes)
        assert max(first_varlen) == 512
        assert cc.max_cudagraph_capture_size == 1024
        # Re-resolve (as during draft model replace()): stays identical.
        VllmConfig._split_cudagraph_capture_sizes(cfg, True, {13: 64})
        assert cfg.get_varlen_decode_cudagraph_token_sizes(13) == first_varlen
        assert cc.cudagraph_capture_sizes == first_sizes

    # Auto-empty uniform target grid (ceiling=8 < width=13) still preserves
    # feasible B=1 drafter graph for Qd=5.
    cc_small = CompilationConfig(cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY)
    cc_small.cudagraph_capture_sizes = [1, 2, 4, 8]
    cc_small.max_cudagraph_capture_size = 8
    cfg_small = SimpleNamespace(
        compilation_config=cc_small,
        scheduler_config=SimpleNamespace(max_num_seqs=8, max_num_batched_tokens=64),
        speculative_config=SimpleNamespace(enable_adaptive_verification=True),
        uniform_decode_query_len=13,
        performance_mode="balanced",
    )
    cfg_small.get_draft_decode_cudagraph_request_sizes = lambda: []
    cfg_small.get_varlen_decode_cudagraph_token_sizes = lambda q: (
        VllmConfig.get_varlen_decode_cudagraph_token_sizes(cfg_small, q)
    )
    with mock.patch(
        "vllm.config.vllm.current_platform.get_cudagraph_capture_defaults",
        return_value=CUDAGraphCaptureDefaults(),
    ):
        VllmConfig._split_cudagraph_capture_sizes(cfg_small, True, {13: 8})
    assert cc_small.decode_cudagraph_capture_request_sizes == []
    assert VllmConfig.get_multitoken_draft_decode_cudagraph_request_sizes(
        cfg_small, 5
    ) == [1]


def test_tree_kv_protocol_and_no_model_state_retention():
    """SpecTreeInputs must not retain model_state, and TreeKV ABC enforces
    all four methods at instantiation."""
    import gc
    import weakref

    class _CompleteTreeKV(TreeKV):
        def validate_tree_kv(self, vllm_config, dtype, draft_layer_names) -> None:
            pass

        def tree_kv_scratch_bytes(self, max_num_tokens, dtype) -> int:
            return max_num_tokens * 64

        def allocate_tree_kv_scratch(self, max_num_tokens, dtype, device) -> None:
            pass

        def commit_accepted_tree_kv(
            self, input_batch, attn_metadata, block_tables, commit_path_len
        ) -> None:
            pass

    class _IncompleteTreeKV(TreeKV):
        def validate_tree_kv(self, vllm_config, dtype, draft_layer_names) -> None:
            pass

    incomplete_cls: Any = _IncompleteTreeKV
    with pytest.raises(TypeError) as exc_info:
        incomplete_cls()
    msg = str(exc_info.value)
    assert "tree_kv_scratch_bytes" in msg
    assert "allocate_tree_kv_scratch" in msg
    assert "commit_accepted_tree_kv" in msg
    assert "validate_tree_kv" not in msg

    class _CompleteState(DefaultModelState):
        tree_kv: TreeKV | None = None

    state = object.__new__(_CompleteState)
    state.tree_kv = _CompleteTreeKV()
    ref = weakref.ref(state)
    sti = SpecTreeInputs(4, 13, torch.device("cpu"))
    assert sti.scratch_bytes(16, torch.bfloat16, model_state=state) == 1024
    del state
    gc.collect()
    assert ref() is None


def test_chain_l1_context_surface_and_decoupled_kappa_ctx():
    """CostSurface2D fits CHAIN L1 ctx separately, and online `_kappa_ctx`
    remains isolated from `_kappa_ctx_chain` across TREE vs CHAIN kernels."""
    samples: list[StepTimingSample] = []
    for b in (1, 8, 16):
        # TREE L0=64 & L1=4096 with steep tree ctx slope 0.002 ms/(req*tok)
        for ctx in (64, 4096):
            tree_t = b * 8
            tree_ms = 5.0 + 0.1 * tree_t + 0.002 * b * (ctx - 64)
            samples.append(
                StepTimingSample(
                    num_reqs=b,
                    num_target_tokens=tree_t,
                    forward_ms=tree_ms,
                    drafter_ms=2.0,
                    context_len=ctx,
                    full_cudagraph=True,
                    draft_full_cudagraph=True,
                    tree_verify=True,
                    proposal_mode=ProposalMode.TREE,
                )
            )
            # CHAIN L0=64 & L1=4096 with 4x gentler chain ctx slope 0.0005 ms/(req*tok)
            chain_t = b * 4
            chain_ms = 4.0 + 0.08 * chain_t + 0.0005 * b * (ctx - 64)
            samples.append(
                StepTimingSample(
                    num_reqs=b,
                    num_target_tokens=chain_t,
                    forward_ms=chain_ms,
                    drafter_ms=1.5,
                    context_len=ctx,
                    full_cudagraph=True,
                    draft_full_cudagraph=True,
                    tree_verify=False,
                    proposal_mode=ProposalMode.CHAIN,
                )
            )
    surf = build_cost_surface_2d(
        samples,
        max_num_reqs=16,
        draft_active_table=np.full(17, 2.0),
        cudagraph_limit=256,
        capture_sizes=[8, 16, 32, 64, 128, 256],
    )
    assert surf is not None
    assert surf.has_chain_surface
    assert surf.chain_verify is not None
    assert surf.chain_verify.ctx_slope_per_req_tok_ms is not None
    assert (
        surf.chain_verify.ctx_slope_per_req_tok_ms < surf.ctx_slope_per_req_tok_ms * 0.5
    )
    _, tree_ctx = surf.estimate_verify_components_for_layout(
        8, 8, 8, 4096.0, verify_layout=VerifyLayout.TREE
    )
    _, chain_ctx = surf.estimate_verify_components_for_layout(
        8, 8, 8, 4096.0, verify_layout=VerifyLayout.ORDINARY_CHAIN
    )
    _, zero_ctx = surf.estimate_verify_components_for_layout(
        8, 8, 0, 4096.0, verify_layout=VerifyLayout.ORDINARY_ZERO
    )
    assert float(chain_ctx[0]) < float(tree_ctx[0]) * 0.5
    assert abs(float(zero_ctx[0]) - float(chain_ctx[0])) < 1e-6

    # Verify _kappa_ctx vs _kappa_ctx_chain isolation and symmetric cold priors.
    req_states = SimpleNamespace(
        max_num_reqs=16,
        max_num_batched_tokens=1024,
        num_speculative_steps=12,
        device=torch.device("cpu"),
        num_computed_tokens_np=np.full(16, 4096, dtype=np.int32),
        prefill_len=SimpleNamespace(np=np.full(16, 32, dtype=np.int32)),
    )
    with (
        mock.patch(
            "vllm.v1.worker.gpu.spec_decode.adaptive_verification.new_d2h_stream",
            return_value=None,
        ),
        mock.patch(
            "vllm.v1.worker.gpu.spec_decode.adaptive_verification.get_tp_group",
            return_value=SimpleNamespace(
                rank_in_group=0,
                world_size=1,
                broadcast_object=lambda obj, src=0: obj,
            ),
        ),
    ):
        mgr = AdaptiveVerificationManager(
            req_states=req_states,
            query_start_loc=torch.zeros(17, dtype=torch.int32),
            num_bonus_tokens=1,
            max_total_logits=1024,
            supports_skip_drafts=True,
            is_tree_mode=True,
            dp_size=1,
            supports_chain_mode=True,
            chain_num_drafts=5,
        )
        assert mgr._cold_prior is not None and mgr._chain_cold_prior is not None
        assert abs(float(mgr._cold_prior[0]) - float(mgr._chain_cold_prior[0])) < 1e-6
        assert abs(float(mgr._cold_prior[0]) - 0.8) < 1e-6
        mgr.cost_tables = (np.ones(17), np.ones(1025))
        mgr._cost_surface = surf
        mgr._kappa_ctx = 2.0
        mgr._kappa_ctx_chain = 1.0
        v_chain_base, _, _ = mgr._estimate_step_costs(
            8, 8, 4, 4096.0, verify_layout=VerifyLayout.ORDINARY_CHAIN
        )
        mgr._kappa_ctx = 5.0  # TREE drift must not move CHAIN estimate
        v_chain_after, _, _ = mgr._estimate_step_costs(
            8, 8, 4, 4096.0, verify_layout=VerifyLayout.ORDINARY_CHAIN
        )
        assert np.allclose(v_chain_base, v_chain_after)

    # VLLM_SPEC_DECODE_MODE must be excluded from torch.compile cache factors
    # and read through vllm.envs.
    assert "VLLM_SPEC_DECODE_MODE" not in envs.compile_factors()
    with mock.patch.object(envs, "VLLM_SPEC_DECODE_MODE", "chain"):
        assert parse_forced_proposal_mode() == ProposalMode.CHAIN


def test_cold_dual_forecast_and_cross_rank_mixed_dp_intersection():
    """Fresh cold dual-mode forecast must not raise (no missing policy attr),
    and mixed+decode+idle cross-rank DP mask intersection must retain CHAIN
    even when dedicated chain probes are absent."""
    req_states = SimpleNamespace(
        max_num_reqs=8,
        max_num_batched_tokens=1024,
        num_speculative_steps=12,
        device=torch.device("cpu"),
        num_computed_tokens_np=np.array([0, 64, 64, 0, 0, 0, 0, 0], dtype=np.int32),
        prefill_len=SimpleNamespace(
            np=np.array([512, 32, 32, 0, 0, 0, 0, 0], dtype=np.int32)
        ),
    )
    qsl = torch.zeros(9, dtype=torch.int32)
    with (
        mock.patch(
            "vllm.v1.worker.gpu.spec_decode.adaptive_verification.new_d2h_stream",
            return_value=None,
        ),
        mock.patch(
            "vllm.v1.worker.gpu.spec_decode.adaptive_verification.get_tp_group",
            return_value=SimpleNamespace(
                rank_in_group=0,
                world_size=1,
                broadcast_object=lambda obj, src=0: obj,
            ),
        ),
    ):
        mgr = AdaptiveVerificationManager(
            req_states=req_states,
            query_start_loc=qsl,
            num_bonus_tokens=1,
            max_total_logits=1024,
            supports_skip_drafts=True,
            is_tree_mode=True,
            dp_size=2,
            supports_chain_mode=True,
            chain_num_drafts=5,
            supports_mixed_prefill_tree_verify=False,
        )
        mgr.cost_tables = (np.ones(16), np.ones(1025))
        # Build a real non-null CostSurface2D with TREE-only probes
        # (`has_chain_surface=False`) to verify executable CHAIN legality is
        # decoupled from probe completeness across decode, mixed, and idle ranks.
        tree_only_samples = [
            StepTimingSample(
                num_reqs=b,
                num_target_tokens=b * 4,
                forward_ms=4.0 + 0.1 * b * 4,
                drafter_ms=2.0,
                context_len=64,
                full_cudagraph=True,
                draft_full_cudagraph=True,
                tree_verify=True,
                proposal_mode=ProposalMode.TREE,
            )
            for b in (1, 2, 4, 8)
        ]
        surf_no_chain = build_cost_surface_2d(
            tree_only_samples,
            max_num_reqs=8,
            draft_active_table=np.full(9, 2.0),
            cudagraph_limit=64,
            capture_sizes=[4, 8, 16, 32, 64],
        )
        assert surf_no_chain is not None
        assert not surf_no_chain.has_chain_surface
        mgr._cost_surface = surf_no_chain
        # Cold rank 0: pure decode (0 observations) -> must not raise and must
        # emit bounded cold CHAIN probe request under DP>1.
        pkt_dec = mgr.prepare_mode_forecast(
            num_reqs=2,
            slots=np.array([1, 2], dtype=np.intp),
            num_non_draft_tokens=np.array([1, 1], dtype=np.int32),
            ctx_lens_np=np.array([64, 64], dtype=np.int32),
            prefill_lens_np=np.array([32, 32], dtype=np.int32),
            scheduler_skip_drafts=False,
            num_spec_tokens_to_schedule=12,
        )
        assert pkt_dec.probe_request == int(ProposalMode.CHAIN)
        # Rank 1: continuing prefill + decode -> TREE masked out, CHAIN legal
        pkt_mix = mgr.prepare_mode_forecast(
            num_reqs=2,
            slots=np.array([0, 1], dtype=np.intp),
            num_non_draft_tokens=np.array([256, 1], dtype=np.int32),
            ctx_lens_np=np.array([0, 64], dtype=np.int32),
            prefill_lens_np=np.array([512, 32], dtype=np.int32),
            scheduler_skip_drafts=False,
            num_spec_tokens_to_schedule=12,
        )
        # Rank 2: idle neutral packet
        pkt_idle = DPModeForecast.neutral(legal_mode_mask=mgr.engine_legal_mode_mask)
        inter = (
            pkt_dec.legal_mode_mask & pkt_mix.legal_mode_mask & pkt_idle.legal_mode_mask
        )
        assert inter & MODE_BIT_CHAIN
        assert not (inter & MODE_BIT_TREE)
        policy = ModePolicyState(incumbent=ProposalMode.TREE)
        agreed, _ = resolve_dp_mode_consensus([pkt_dec, pkt_mix, pkt_idle], policy)
        assert agreed == ProposalMode.CHAIN


def test_should_skip_next_drafts_tp_asymmetric_readiness_never_diverges():
    """TP rank 0 owns the entire skip decision + early exits so an in-flight
    D2H event on rank 1 can never skip the TP collective and hang."""
    broadcasts_r0: list[object] = []
    broadcasts_r1: list[object] = []

    class _FakeTP:
        def __init__(self, rank: int, log: list[object]) -> None:
            self.rank_in_group = rank
            self.world_size = 2
            self._log = log
            self.payload: object = None

        def broadcast_object(self, obj: object, src: int = 0) -> object:
            self._log.append(obj)
            if self.rank_in_group == src:
                self.payload = obj
            return self.payload

    tp0 = _FakeTP(0, broadcasts_r0)
    tp1 = _FakeTP(1, broadcasts_r1)

    surf = CostSurface2D(
        req_grid=np.array([2.0, 64.0]),
        token_grid=np.array([2.0, 10.0, 64.0, 320.0]),
        base_grid_ms=np.array([[4.0, 4.2, 5.0, 8.0], [10.0, 10.0, 10.0, 30.0]]),
        ref_context_len=64.0,
        ctx_slope_per_req_tok_ms=0.0,
        draft_active_ms=np.linspace(0.5, 6.0, 65),
        draft_skip_ms=np.full(65, 0.5),
        cudagraph_limit=320,
        has_skip_draft_probes=True,
    )

    class _PendingEvent:
        def __init__(self, ready: bool) -> None:
            self.ready = ready

        def query(self) -> bool:
            return self.ready

        def synchronize(self) -> None:
            self.ready = True

    with (
        _make_cpu_av_manager(
            max_num_reqs=64,
            max_num_batched_tokens=512,
            num_speculative_steps=4,
            is_tree_mode=False,
            supports_chain_mode=False,
            chain_num_drafts=0,
            tp_group=tp0,
        ) as mgr0,
        _make_cpu_av_manager(
            max_num_reqs=64,
            max_num_batched_tokens=512,
            num_speculative_steps=4,
            is_tree_mode=False,
            supports_chain_mode=False,
            chain_num_drafts=0,
            tp_group=tp1,
        ) as mgr1,
    ):
        for mgr in (mgr0, mgr1):
            mgr._cost_surface = surf
            mgr.cost_tables = (np.ones(65), np.ones(513))
        # Rank 0 has landed observed low-confidence scores; Rank 1's copy event
        # is still in flight (would previously hit early `num_obs * 2 < B` exit).
        mgr0._stale_confidences[0].np[:] = 0.20
        assert mgr0._stale_observed is not None
        mgr0._stale_observed[0][:] = True
        mgr0._stale_synced = [True, True]
        mgr1._copy_events = [_PendingEvent(False), _PendingEvent(False)]
        mgr1._stale_synced = [False, False]
        mgr1._stale_write_seq = [1, 2]
        mgr1._stale_seq_counter = 2

        slots = np.arange(64, dtype=np.intp)
        for _ in range(3):
            with mock.patch(
                "vllm.v1.worker.gpu.spec_decode.adaptive_verification.get_tp_group",
                return_value=tp0,
            ):
                d0 = mgr0.should_skip_next_drafts(64, slots, 64)
            tp1.payload = tp0.payload
            with mock.patch(
                "vllm.v1.worker.gpu.spec_decode.adaptive_verification.get_tp_group",
                return_value=tp1,
            ):
                d1 = mgr1.should_skip_next_drafts(64, slots, 64)
            assert d0 == d1
        assert d0 is True and d1 is True
        assert len(broadcasts_r0) == 3 and len(broadcasts_r1) == 3
        assert mgr0._skipping_drafts == mgr1._skipping_drafts is True
        assert mgr0._skip_enter_streak == mgr1._skip_enter_streak

        # Guard absent skip probes: never auto-skip without measured skip cost.
        mgr0._cost_surface = CostSurface2D(
            req_grid=surf.req_grid,
            token_grid=surf.token_grid,
            base_grid_ms=surf.base_grid_ms,
            ref_context_len=64.0,
            ctx_slope_per_req_tok_ms=0.0,
            draft_active_ms=surf.draft_active_ms,
            draft_skip_ms=np.zeros(65),
            cudagraph_limit=320,
            has_skip_draft_probes=False,
        )
        with mock.patch(
            "vllm.v1.worker.gpu.spec_decode.adaptive_verification.get_tp_group",
            return_value=tp0,
        ):
            assert mgr0.should_skip_next_drafts(64, slots, 64) is False


def test_cudagraph_ordinary_query_len_and_mixed_regime_memory_extrapolation():
    """Ordinary varlen FULL descriptors honor `ordinary_decode_query_len`
    (keeping 3D split-KV eligibility <= 8) while tree descriptors keep full
    `decode_query_len`; profiling separates both regime baselines."""
    mib = 1 << 20
    # 56 total FULL graphs: ord baseline 120 MiB, first tree baseline 40 MiB,
    # steady per-graph delta 2 MiB -> 120 + 40 + 54 * 2 = 268 MiB (not 120 + 55 * 40!).
    est = cgu._extrapolate_full_graph_memory(
        [120 * mib, 40 * mib, 2 * mib], 56, baseline_samples=2
    )
    assert est == (120 + 40 + 54 * 2) * mib

    descs = [
        BatchExecutionDescriptor(CUDAGraphMode.FULL, 512, 64, max_query_len=8),
        BatchExecutionDescriptor(
            CUDAGraphMode.FULL, 512, 64, max_query_len=16, tree_verify=True
        ),
        BatchExecutionDescriptor(CUDAGraphMode.FULL, 448, 64, max_query_len=8),
        BatchExecutionDescriptor(
            CUDAGraphMode.FULL, 448, 64, max_query_len=16, tree_verify=True
        ),
    ]
    picked = cgu._select_profiling_full_descs(descs, 3)
    assert len(picked) == 3
    assert picked[0].tree_verify is False
    assert picked[1].tree_verify is True
    assert picked[2].num_tokens == 448

    # Dispatch check: ordinary CHAIN (q=8) matches ordinary FULL graph (cap=8),
    # while TREE (q=16) matches tree FULL graph (cap=16).
    assert cgu._is_compatible(descs[0], 1, 8, None, 0, 8, 1, tree_verify=False)
    assert not cgu._is_compatible(descs[0], 1, 16, None, 0, 16, 1, tree_verify=False)
    assert cgu._is_compatible(descs[1], 1, 16, None, 0, 16, 1, tree_verify=True)

    # Bound ordinary varlen FULL shapes to T <= max_num_seqs * Q_ord while
    # retaining full TREE grid (max_num_seqs=32, Q_ord=8, Q_tree=16 -> ord<=256).
    assert cgu._select_profiling_full_descs(descs[:2], 2) == descs[:2]

    comp = CompilationConfig(
        cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
        max_cudagraph_capture_size=512,
        max_decode_cudagraph_capture_requests=32,
    )
    comp.has_explicit_decode_request_cap = False
    vllm_cfg = SimpleNamespace(
        compilation_config=comp,
        scheduler_config=SimpleNamespace(max_num_seqs=32, max_num_batched_tokens=512),
        model_config=SimpleNamespace(max_model_len=2048),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            data_parallel_size=1,
            dbo_schedule="none",
        ),
        performance_mode="balanced",
        get_varlen_decode_cudagraph_token_sizes=lambda q: [
            16,
            64,
            128,
            256,
            320,
            384,
            448,
            512,
        ],
    )
    with (
        mock.patch.object(
            cgu,
            "get_pp_group",
            return_value=SimpleNamespace(is_first_rank=True, is_last_rank=True),
        ),
        mock.patch.object(
            cgu.current_platform,
            "get_global_graph_pool",
            return_value=None,
        ),
    ):
        mgr = cgu.CudaGraphManager(
            vllm_cfg,  # type: ignore[arg-type]
            torch.device("cpu"),
            CUDAGraphMode.FULL_DECODE_ONLY,
            decode_query_lens={16: 32},
            varlen_decode=True,
            enable_tree_verify=True,
            ordinary_decode_query_len=8,
        )
    full_descs = mgr._capture_descs[CUDAGraphMode.FULL]
    ord_toks = [d.num_tokens for d in full_descs if not d.tree_verify]
    tree_toks = [d.num_tokens for d in full_descs if d.tree_verify]
    assert max(ord_toks) == 256
    assert all(
        d.num_tokens <= (d.num_reqs or 0) * (d.max_query_len or 0) for d in full_descs
    )
    assert max(tree_toks) == 512


def test_compilation_config_compile_factors_invariant_to_decode_cap_bookkeeping():
    """Internal decode-cap bookkeeping fields must not perturb compile_factors
    or `__repr__` when mutated lazily during capture size resolution."""
    comp = VllmConfig(
        compilation_config=CompilationConfig(max_cudagraph_capture_size=512)
    ).compilation_config
    before = comp.compile_factors()
    comp.has_explicit_decode_request_cap = True
    comp.resolved_decode_cudagraph_token_limit = 512
    assert comp.compile_factors() == before
    comp.has_explicit_decode_request_cap = False
    comp.resolved_decode_cudagraph_token_limit = 1024
    assert comp.compile_factors() == before
    rep = repr(comp)
    assert "has_explicit_decode_request_cap" not in rep
    assert "resolved_decode_cudagraph_token_limit" not in rep


def test_mixed_prefill_forecast_draft_ctx_and_continuing_prefill_only_rank():
    """Draft context scaling must use all `num_reqs` post-chunk contexts (not
    rescaling sampling-only subsets), and continuing prefill-only ranks must
    report measured draft work with `Y=0` instead of a 10 us stub."""
    surf = CostSurface2D(
        req_grid=np.array([1.0, 16.0]),
        token_grid=np.array([1.0, 256.0]),
        base_grid_ms=np.array([[2.0, 5.0], [6.0, 12.0]]),
        ref_context_len=64.0,
        ctx_slope_per_req_tok_ms=0.0,
        draft_active_ms=np.full(17, 5.0),
        draft_chain_ms=np.full(17, 2.5),
        draft_skip_ms=np.full(17, 1.0),
        cudagraph_limit=256,
        draft_ctx_slope_per_req_tok_ms=0.001,
        has_skip_draft_probes=True,
    )
    with _make_cpu_av_manager(
        max_num_reqs=16,
        max_num_batched_tokens=1024,
        num_speculative_steps=12,
        chain_num_drafts=5,
        dp_size=2,
    ) as mgr:
        mgr._cost_surface = surf
        mgr.cost_tables = (np.full(17, 5.0), np.ones(1025))
        # Continuing prefill-only rank: 4 prefill rows at ctx=100+256 < 1024.
        # Matches scheduler.py which sets skip_drafts=True for nonfinal prefill.
        pkt_pf = mgr.prepare_mode_forecast(
            num_reqs=4,
            slots=np.arange(4, dtype=np.intp),
            num_non_draft_tokens=np.full(4, 256, dtype=np.int32),
            ctx_lens_np=np.full(4, 100, dtype=np.int32),
            prefill_lens_np=np.full(4, 1024, dtype=np.int32),
            scheduler_skip_drafts=True,
            num_spec_tokens_to_schedule=12,
        )
        assert pkt_pf.is_active_demand == 0
        assert pkt_pf.y_for(ProposalMode.TREE) == 0.0
        # Real measured draft latency (~5.0 + 4*(356-64)*0.001 = 6.17ms > 5ms).
        assert pkt_pf.w_for(ProposalMode.TREE) > 5.0
        assert (
            pkt_pf.w_for(ProposalMode.SKIP)
            < pkt_pf.w_for(ProposalMode.CHAIN)
            < pkt_pf.w_for(ProposalMode.TREE)
        )

        # Mixed batch with positive verify budget: 1 long decode (ctx=2000) +
        # 15 short continuing prefills (rem=10 each -> 150 prefill tokens).
        # Draft context delta must NOT multiply 2000 by 16x (~31ms -> w_tree>35ms)!
        ctx_mix = np.full(16, 64, dtype=np.int32)
        ctx_mix[0] = 2000
        non_draft_mix = np.full(16, 10, dtype=np.int32)
        non_draft_mix[0] = 1
        prefill_mix = np.full(16, 84, dtype=np.int32)
        prefill_mix[0] = 32
        pkt_mix = mgr.prepare_mode_forecast(
            num_reqs=16,
            slots=np.arange(16, dtype=np.intp),
            num_non_draft_tokens=non_draft_mix,
            ctx_lens_np=ctx_mix,
            prefill_lens_np=prefill_mix,
            scheduler_skip_drafts=False,
            num_spec_tokens_to_schedule=12,
        )
        assert pkt_mix.is_active_demand == 1
        assert pkt_mix.y_for(ProposalMode.TREE) > 1.0
        # Real draft ctx delta is ~(1937 + 15*10)*0.001 ≈ 2.09ms (total W < 25ms).
        assert pkt_mix.w_for(ProposalMode.TREE) < 25.0

        # Saturated mixed batch (rem_prefill fills entire 1024 budget -> G=0):
        # each mode still earns the sampling bonus (Y=1.0) and pays its own
        # executed draft latency (W_skip < W_chain < W_tree).
        prefill_sat = np.full(16, 500, dtype=np.int32)
        prefill_sat[0] = 32
        pkt_sat = mgr.prepare_mode_forecast(
            num_reqs=16,
            slots=np.arange(16, dtype=np.intp),
            num_non_draft_tokens=non_draft_mix,
            ctx_lens_np=ctx_mix,
            prefill_lens_np=prefill_sat,
            scheduler_skip_drafts=False,
            num_spec_tokens_to_schedule=12,
        )
        assert pkt_sat.y_for(ProposalMode.SKIP) == pytest.approx(1.0)
        assert pkt_sat.y_for(ProposalMode.CHAIN) == pytest.approx(1.0)
        assert pkt_sat.y_for(ProposalMode.TREE) == pytest.approx(1.0)
        assert (
            pkt_sat.w_for(ProposalMode.SKIP)
            < pkt_sat.w_for(ProposalMode.CHAIN)
            < pkt_sat.w_for(ProposalMode.TREE)
        )


def test_sparse_chain_l1_avoids_overfitting_and_deduplicates_l0_pairs():
    """Sparse 3-point L1 across 3 distinct caps collapses to at most 1 shared
    serial plateau (never 3 independent slopes), and L0 chain probes deduplicate
    within-bucket lower-T anchors per capture bucket."""
    alpha, caps, gamma = _solve_work_span_dp(
        [(1, 8, 2.0e-4), (8, 64, 8.0e-5), (64, 512, 6.4e-4)],
        noise_rss=0.0,
    )
    assert len(caps) == 3
    # Collapsed single shared plateau: all caps share one scalar gamma value.
    assert np.allclose(gamma, gamma[0])
    assert alpha > 0.0

    # 2 points in 2 distinct caps have 0 residual DoF -> pure bandwidth null.
    _, _, gamma2 = _solve_work_span_dp([(1, 8, 2.0e-4), (8, 64, 8.0e-5)])
    assert np.all(gamma2 == 0.0)

    caps_list = [1, 2, 4, 8, 10, 12, 16, 20, 32, 64, 128, 256, 512]
    with _make_cpu_av_manager(
        max_num_reqs=128,
        max_num_batched_tokens=2048,
        num_speculative_steps=15,
        chain_num_drafts=7,
    ) as mgr:
        probes = list(mgr.batches_to_profile(caps_list, enable_skip_probes=True))
    chain_l0 = [
        (int(p["num_reqs"]), int(p["num_tokens"]))
        for p in probes
        if p.get("probe_proposal_mode") == ProposalMode.CHAIN and p["context_len"] <= 64
    ]
    # Covers FULL capture buckets + reachable eager decode tail cleanly bounded.
    assert len(set(chain_l0)) < 64
    assert any(t > 512 for _b, t in chain_l0)
    # Bounded CHAIN L1: geometric FULL anchors plus up to 2 matched eager pairs.
    chain_l1 = [
        (int(p["num_reqs"]), int(p["num_tokens"]))
        for p in probes
        if p.get("probe_proposal_mode") == ProposalMode.CHAIN and p["context_len"] > 64
    ]
    assert 1 <= len(set(chain_l1)) <= 32
    assert any(t == 513 for _b, t in chain_l1)


def test_probe_starvation_forced_illegal_fallback_and_ledger_validation():
    """Verify:
    1. Reading a landed chain ring copy never prematurely latches EMA; cold
       chain probe remains eligible until real CHAIN EMA is populated.
    2. `ProposalSlotLedger.publish` rejects short `valid_widths`.
    3. `resolve_dp_mode_consensus` falls back safely if `forced_mode` is illegal.
    """
    with _make_cpu_av_manager(
        max_num_reqs=4,
        max_num_batched_tokens=512,
        num_speculative_steps=8,
        chain_num_drafts=4,
    ) as mgr:
        assert mgr._chain_ring is not None
        c_slots = len(mgr._chain_ring.stale_confidences)
        mgr._chain_ring.stale_confidences[0].np[0, :] = 0.75
        mgr._chain_ring.stale_observed[0][0] = True
        mgr._chain_ring.stale_synced = [True] * c_slots
        mgr._chain_ring.stale_write_seq = [1] + [0] * (c_slots - 1)
        mgr._chain_ring.stale_seq_counter = 1
        _ = mgr._read_stale_chain_snapshot(np.array([0]), 4)
        # Ring snapshot copy alone must NOT latch `_chain_mean_survival_ema`,
        # and even a G=0 admission that updates EMA cannot certify real grading;
        # cold CHAIN probe stays eligible until `record_mode_graded(CHAIN)`.
        assert mgr._chain_mean_survival_ema is None
        mgr._dp_size = 2
        # Rising verify costs make G=0 optimal even at 0.75 survival, proving
        # EMA updates from a G=0 admission do NOT certify real rejection grading.
        verify_rising = np.arange(1, 514, dtype=np.float64) ** 2
        mgr.cost_tables = (np.ones(8), verify_rising)
        pkt_deferred = mgr.prepare_mode_forecast(
            num_reqs=1,
            slots=np.array([0], dtype=np.intp),
            num_non_draft_tokens=np.array([1], dtype=np.int32),
            ctx_lens_np=np.array([64], dtype=np.int32),
            prefill_lens_np=np.array([32], dtype=np.int32),
            scheduler_skip_drafts=False,
            num_spec_tokens_to_schedule=8,
        )
        assert pkt_deferred.probe_request == int(ProposalMode.CHAIN)
        assert mgr._slot_ledger is not None
        mgr._slot_ledger.publish(
            np.array([0]), 1, ProposalMode.CHAIN, np.array([4], dtype=np.int32)
        )
        mgr.get_num_tokens(
            np.array([5], dtype=np.int32),
            np.array([4], dtype=np.int32),
            np.array([0], dtype=np.intp),
        )
        assert mgr._batch_budget is not None
        assert mgr._batch_budget.draft_budget == 0
        assert mgr._chain_mean_survival_ema is not None
        # Before real positive-draft rejection grading, cold probe still active.
        pkt_pre_grade = mgr.prepare_mode_forecast(
            num_reqs=1,
            slots=np.array([0], dtype=np.intp),
            num_non_draft_tokens=np.array([1], dtype=np.int32),
            ctx_lens_np=np.array([64], dtype=np.int32),
            prefill_lens_np=np.array([32], dtype=np.int32),
            scheduler_skip_drafts=False,
            num_spec_tokens_to_schedule=8,
        )
        assert pkt_pre_grade.probe_request == int(ProposalMode.CHAIN)
        mgr.record_mode_graded(VerifyLayout.ORDINARY_CHAIN)
        pkt_sampled = mgr.prepare_mode_forecast(
            num_reqs=1,
            slots=np.array([0], dtype=np.intp),
            num_non_draft_tokens=np.array([1], dtype=np.int32),
            ctx_lens_np=np.array([64], dtype=np.int32),
            prefill_lens_np=np.array([32], dtype=np.int32),
            scheduler_skip_drafts=False,
            num_spec_tokens_to_schedule=8,
        )
        assert pkt_sampled.probe_request == -1

    ledger = ProposalSlotLedger(max_num_reqs=4, strict_round_check=True)
    with pytest.raises(ValueError, match="valid_widths length"):
        ledger.publish(np.array([0, 1, 2]), 5, ProposalMode.CHAIN, np.array([4, 4]))
    # Rejected publish must not advance ledger round/kind state.
    assert ledger.last_completed_round == 0
    assert ledger.last_completed_kind == ProposalMode.SKIP

    policy = ModePolicyState(incumbent=ProposalMode.TREE)
    pkt = DPModeForecast(
        is_active_demand=1,
        legal_mode_mask=MODE_BIT_CHAIN | MODE_BIT_SKIP,
        y_skip_bits=DPModeForecast.encode_y(1.0),
        y_chain_bits=DPModeForecast.encode_y(3.0),
        y_tree_bits=DPModeForecast.encode_y(5.0),
        w_skip_bits=DPModeForecast.encode_w(1.0),
        w_chain_bits=DPModeForecast.encode_w(1.5),
        w_tree_bits=DPModeForecast.encode_w(1.5),
    )
    agreed, _ = resolve_dp_mode_consensus([pkt], policy, forced_mode=ProposalMode.TREE)
    assert agreed == ProposalMode.CHAIN


def test_poll_live_timing_slot_isolates_verify_ctx_and_draft_kappas():
    """Verify `_poll_live_timing_slot` isolates TREE, CHAIN, ORDINARY_ZERO, and
    SKIP kappas without cross-contaminating sibling modes."""

    class _Ev:
        def __init__(self, ms: float) -> None:
            self._ms = ms

        def query(self) -> bool:
            return True

        def elapsed_time(self, other: _Ev) -> float:
            return other._ms

    surf = CostSurface2D(
        req_grid=np.array([1.0, 8.0]),
        token_grid=np.array([1.0, 64.0]),
        base_grid_ms=np.ones((2, 2)),
        ref_context_len=64.0,
        ctx_slope_per_req_tok_ms=0.0,
        draft_active_ms=np.ones(9),
        draft_skip_ms=np.full(9, 0.5),
        cudagraph_limit=64,
        has_skip_draft_probes=True,
    )
    with _make_cpu_av_manager(max_num_reqs=8, chain_num_drafts=4) as mgr:
        mgr._cost_surface = surf
        mgr._live_step_count = 100
        # 1) CHAIN verify + CHAIN draft -> moves only _kappa_verify_chain,
        #    _kappa_ctx_chain, and _kappa_draft_chain.
        slot_chain = _LiveTimingSlot(
            verify_start=_Ev(0.0),  # type: ignore[arg-type]
            verify_end=_Ev(4.0),  # type: ignore[arg-type]
            commit_start=_Ev(0.0),  # type: ignore[arg-type]
            commit_end=_Ev(0.0),  # type: ignore[arg-type]
            draft_start=_Ev(0.0),  # type: ignore[arg-type]
            draft_end=_Ev(2.0),  # type: ignore[arg-type]
            actual_commit_tokens_cpu=torch.zeros(1, dtype=torch.int32),
            pred_verify_ms=2.0,
            pred_verify_base_ms=1.0,
            pred_verify_ctx_ms=1.0,
            pred_draft_ms=1.0,
            skipped_drafts=False,
            verify_recorded=True,
            commit_recorded=False,
            armed=True,
            verify_layout=VerifyLayout.ORDINARY_CHAIN,
            proposal_mode=ProposalMode.CHAIN,
        )
        mgr._poll_live_timing_slot(slot_chain)
        assert mgr._kappa_verify_chain > 1.0
        assert mgr._kappa_ctx_chain > 1.0
        assert mgr._kappa_draft_chain > 1.0
        assert mgr._kappa_verify == 1.0
        assert mgr._kappa_verify_zero == 1.0
        assert mgr._kappa_ctx == 1.0
        assert mgr._kappa_draft == 1.0
        assert mgr._kappa_draft_skip == 1.0

        # 2) ORDINARY_ZERO verify + SKIP draft -> moves only _kappa_verify_zero
        #    and _kappa_draft_skip.
        slot_skip = _LiveTimingSlot(
            verify_start=_Ev(0.0),  # type: ignore[arg-type]
            verify_end=_Ev(3.0),  # type: ignore[arg-type]
            commit_start=_Ev(0.0),  # type: ignore[arg-type]
            commit_end=_Ev(0.0),  # type: ignore[arg-type]
            draft_start=_Ev(0.0),  # type: ignore[arg-type]
            draft_end=_Ev(1.0),  # type: ignore[arg-type]
            actual_commit_tokens_cpu=torch.zeros(1, dtype=torch.int32),
            pred_verify_ms=1.5,
            pred_verify_base_ms=1.5,
            pred_verify_ctx_ms=0.0,
            pred_draft_ms=0.5,
            skipped_drafts=True,
            verify_recorded=True,
            commit_recorded=False,
            armed=True,
            verify_layout=VerifyLayout.ORDINARY_ZERO,
            proposal_mode=ProposalMode.SKIP,
        )
        mgr._poll_live_timing_slot(slot_skip)
        assert mgr._kappa_verify_zero > 1.0
        assert mgr._kappa_draft_skip > 1.0
        assert mgr._kappa_verify == 1.0
        assert mgr._kappa_draft == 1.0


def test_partial_tree_kv_subclass_names_only_missing_methods():
    """Partial `TreeKV` subclass reports only un-implemented abstract methods."""

    class _PartialTreeKV(TreeKV):
        def validate_tree_kv(
            self,
            vllm_config,
            dtype,
            draft_layer_names,
        ) -> None:
            pass

        def tree_kv_scratch_bytes(
            self,
            max_num_tokens: int,
            dtype: torch.dtype,
        ) -> int:
            return 0

    partial_cls: Any = _PartialTreeKV
    with pytest.raises(TypeError) as exc_info:
        partial_cls()
    msg = str(exc_info.value)
    assert "allocate_tree_kv_scratch" in msg
    assert "commit_accepted_tree_kv" in msg
    assert "validate_tree_kv" not in msg
    assert "tree_kv_scratch_bytes" not in msg


def test_dual_chain_estimator_first_positive_fit_and_slope_cap():
    """2-bank linear CHAIN estimator runs its first damped fit on the first
    positive-request batch (never on empty batches), then follows ordinary
    cadence, and bounds slope updates at saturated features."""
    est = OnlineAcceptanceEstimator(
        max_num_reqs=4,
        num_speculative_steps=4,
        device=torch.device("cpu"),
        num_cells=8,
        num_banks=2,
        is_tree=False,
        identity_init=True,
        use_trust_region=True,
    )
    assert est.use_trust_region is True
    assert float(est.slope[0]) == pytest.approx(1.0)
    assert float(est.intercepts[0]) == pytest.approx(0.0)
    refitted_calls: list[int] = []
    est._refit = lambda: refitted_calls.append(1)  # type: ignore[method-assign]
    # Empty batch (num_reqs=0) must NOT spend the first fit.
    assert not est._maybe_refit(use_warmup=True, num_reqs=0)
    assert len(refitted_calls) == 0
    # First positive-request batch triggers damped first refit (refits 0->1).
    assert est._maybe_refit(use_warmup=True, num_reqs=4)
    assert len(refitted_calls) == 1
    assert est._refits == 1
    # Subsequent batch after first calibration respects ordinary schedule.
    assert not est._maybe_refit(use_warmup=True, num_reqs=4)
    assert len(refitted_calls) == 1

    # Single-bank linear estimator retains standard warmup cadence.
    est_single = OnlineAcceptanceEstimator(
        max_num_reqs=4,
        num_speculative_steps=4,
        device=torch.device("cpu"),
        num_cells=4,
        num_banks=1,
        is_tree=False,
    )
    single_calls: list[int] = []
    est_single._refit = lambda: single_calls.append(1)  # type: ignore[method-assign]
    assert not est_single._maybe_refit(use_warmup=True, num_reqs=4)
    assert len(single_calls) == 0

    if torch.cuda.is_available():
        device = torch.device("cuda")
        est_gpu = OnlineAcceptanceEstimator(
            max_num_reqs=4,
            num_speculative_steps=2,
            device=device,
            num_cells=4,
            num_banks=2,
            is_tree=False,
            identity_init=True,
            use_trust_region=True,
        )
        est_gpu.warmup()
        # Saturated f=+40 rejection on first fit must bound |Δlogit| <= 2.0
        # (MAX_SLOPE_STEP = 0.025 -> Δw >= -0.025, not -0.5 -> Δlogit = -20.0).
        est_gpu.features[0, 0] = 40.0
        est_gpu.predictions[0, 0] = 0.999
        est_gpu.valid[0, 0] = True
        assert est_gpu.cell_ids is not None
        est_gpu.cell_ids[0, 0] = 0
        idx = torch.tensor([0], dtype=torch.int64, device=device)
        est_gpu.step(
            idx,
            torch.tensor([1], dtype=torch.int32, device=device),
            torch.tensor([2], dtype=torch.int32, device=device),
            use_warmup=True,
            num_eligible_reqs=1,
        )
        new_slope = float(est_gpu.slope[0].item())
        new_b = float(est_gpu.intercepts[0].item())
        assert new_slope >= 1.0 - 0.025 - 1e-4
        delta_logit = (new_slope - 1.0) * 40.0 + new_b
        assert abs(delta_logit) <= 2.01


def test_mixed_chain_common_work_cancels_and_positive_price_matches_scalar():
    """Verify:
    1. Mixed-prefill ORDINARY_CHAIN marginal verify cost is invariant to
       `_kappa_verify_zero` (zero common-work repricing).
    2. Positive-budget ORDINARY_CHAIN base cost from a vector query equals
       its scalar query even when `ordinary_verify_ms[B]` exceeds `G=1`.
    """
    chain_grid = ChainVerifySurface(
        full_graph_lines={
            16: (np.array([1.0, 16.0]), np.array([1.0, 2.0]), 0.05),
            64: (np.array([1.0, 64.0]), np.array([2.0, 4.0]), 0.05),
        },
        eager_grid=(
            np.array([1.0, 128.0]),
            np.array([65.0, 1024.0]),
            np.array([[6.0, 30.0], [10.0, 40.0]]),
            0.03,
        ),
        identified_caps=frozenset({16, 64}),
        ref_context_len=64.0,
    )
    surf = CostSurface2D(
        req_grid=np.array([1.0, 128.0]),
        token_grid=np.array([1.0, 64.0, 1024.0]),
        base_grid_ms=np.array([[2.0, 5.0, 35.0], [4.0, 9.0, 50.0]]),
        ref_context_len=64.0,
        ctx_slope_per_req_tok_ms=0.0,
        draft_active_ms=np.full(129, 2.0),
        draft_skip_ms=np.full(129, 0.2),
        draft_chain_ms=np.full(129, 1.5),
        cudagraph_limit=64,
        capture_sizes=np.array([16, 64], dtype=np.int64),
        ordinary_verify_ms=np.full(129, 9.5),  # Deliberately > G=1 chain cost
        chain_verify=chain_grid,
    )

    # Scalar vs vector equality at G=1..4 when ordinary_verify_ms[B] > base(G=1).
    vec_base, _ = surf.estimate_verify_components_for_layout(
        4, 4, 4, 64.0, verify_layout=VerifyLayout.ORDINARY_CHAIN
    )
    for g in range(1, 5):
        scalar_base, _ = surf.estimate_verify_components_for_layout(
            4, 4 + g, 0, 64.0, verify_layout=VerifyLayout.ORDINARY_CHAIN
        )
        assert float(vec_base[g]) == pytest.approx(float(scalar_base[0]), rel=1e-9)

    # Mixed-prefill ORDINARY_CHAIN: changing _kappa_verify_zero must never
    # inject a spurious surcharge into `verify_ms - verify_ms[0]`.
    num_decode = 32
    num_reqs = num_decode + 1
    ctx = np.array([128] * num_decode + [0], dtype=np.int32)
    prefill = np.array([64] * num_decode + [256], dtype=np.int32)
    with _make_cpu_av_manager(
        max_num_reqs=64,
        max_num_batched_tokens=1024,
        num_speculative_steps=8,
        chain_num_drafts=4,
        num_computed_tokens_np=ctx,
        prefill_len_np=prefill,
    ) as mgr:
        mgr._cost_surface = surf
        mgr.cost_tables = (np.ones(65), np.ones(1025))
        assert mgr._slot_ledger is not None
        assert mgr._chain_ring is not None
        mgr._slot_ledger.publish(
            np.arange(num_decode, dtype=np.intp),
            1,
            ProposalMode.CHAIN,
            np.full(num_decode, 4, dtype=np.int32),
        )
        mgr._chain_ring.stale_confidences[0].np[:num_decode, :] = 0.85
        mgr._chain_ring.stale_observed[0][:num_decode] = True
        mgr._chain_ring.stale_write_seq = [1, 0]
        mgr._chain_ring.stale_seq_counter = 1

        for pf_len in (8, 225):
            scheduled = np.array([5] * num_decode + [pf_len], dtype=np.int32)
            drafts = np.array([4] * num_decode + [0], dtype=np.int32)
            slots = np.arange(num_reqs, dtype=np.intp)
            budgets = []
            for k_zero in (1.0, 1.051, 1.25):
                mgr._kappa_verify_zero = k_zero
                mgr._kappa_verify_chain = 1.15
                mgr._kappa_verify_chain_eager = 1.0
                mgr.get_num_tokens(scheduled, drafts, slots)
                assert mgr._batch_budget is not None
                budgets.append(mgr._batch_budget.draft_budget)
            assert budgets[0] > 0
            assert budgets[0] == budgets[1] == budgets[2]


def test_unobserved_stale_rows_filled_and_sample_weighted_ema():
    """Verify:
    1. Unobserved rows in `get_num_tokens` are filled from observed rows rather
       than sorting raw stale junk (0.0 vs 1.0 yields identical draft_budget).
    2. Sample-count-weighted EMA resists 1-req tail stragglers and skips
       re-counting the same landed snapshot `snap_seq`.
    """
    surf = CostSurface2D(
        req_grid=np.array([1.0, 128.0]),
        token_grid=np.array([1.0, 128.0, 1024.0]),
        base_grid_ms=np.array([[2.0, 10.0, 60.0], [3.0, 12.0, 70.0]]),
        ref_context_len=64.0,
        ctx_slope_per_req_tok_ms=0.0,
        draft_active_ms=np.full(129, 1.0),
        draft_skip_ms=np.zeros(129),
        cudagraph_limit=128,
        tail_slope_ms_per_tok=0.08,
    )
    with _make_cpu_av_manager(
        max_num_reqs=128,
        max_num_batched_tokens=1024,
        num_speculative_steps=4,
        chain_num_drafts=4,
    ) as mgr:
        mgr._cost_surface = surf
        mgr.cost_tables = (np.ones(129), np.ones(1025))
        assert mgr._slot_ledger is not None
        assert mgr._chain_ring is not None
        slots = np.arange(15, dtype=np.intp)
        mgr._slot_ledger.publish(
            slots, 1, ProposalMode.CHAIN, np.full(15, 4, dtype=np.int32)
        )
        mgr._chain_ring.stale_confidences[0].np[:10, :] = np.array(
            [0.85, 0.70, 0.55, 0.40], dtype=np.float32
        )
        mgr._chain_ring.stale_observed[0][:10] = True
        mgr._chain_ring.stale_observed[0][10:15] = False
        mgr._chain_ring.stale_write_seq = [1, 0]
        mgr._chain_ring.stale_seq_counter = 1

        mgr._chain_ring.stale_confidences[0].np[10:15, :] = 0.0
        mgr.get_num_tokens(
            np.full(15, 5, dtype=np.int32), np.full(15, 4, dtype=np.int32), slots
        )
        assert mgr._batch_budget is not None
        g_zero = mgr._batch_budget.draft_budget

        mgr._chain_ring.stale_confidences[0].np[10:15, :] = 1.0
        mgr.get_num_tokens(
            np.full(15, 5, dtype=np.int32), np.full(15, 4, dtype=np.int32), slots
        )
        assert mgr._batch_budget is not None
        g_one = mgr._batch_budget.draft_budget
        assert g_zero == g_one

        # Sample-count-weighted EMA + fresh-seq guard:
        # Feed 4 steady B=128 snapshots at 0.85, then re-read same seq (no-op),
        # then feed 1 single-req straggler at 0.05.
        ema: np.ndarray | None = None
        ema_cnt: np.ndarray | None = None
        last_seq = 0
        cold = np.array([0.8, 0.64, 0.512, 0.4096], dtype=np.float32)
        big = np.full((128, 4), 0.85, dtype=np.float32)
        big_mask = np.ones((128, 4), dtype=bool)
        for seq in range(1, 5):
            _, ema, ema_cnt, last_seq = mgr._update_survival_ema_and_blend(
                big, big_mask, big_mask, 128, ema, ema_cnt, last_seq, seq, cold
            )
        assert ema is not None and ema_cnt is not None
        cnt_before_dup = ema_cnt.copy()
        # Same snap_seq=4 with different data must be ignored (no double-count).
        _, ema_dup, ema_cnt_dup, last_seq_dup = mgr._update_survival_ema_and_blend(
            np.full((128, 4), 0.1, dtype=np.float32),
            big_mask,
            big_mask,
            128,
            ema,
            ema_cnt,
            last_seq,
            4,
            cold,
        )
        assert ema_dup is not None and np.allclose(ema_dup, ema)
        assert ema_cnt_dup is not None and np.allclose(ema_cnt_dup, cnt_before_dup)
        assert last_seq_dup == 4

        # Single-request straggler at seq=5 must barely perturb B=128 steady EMA.
        straggler = np.full((1, 4), 0.05, dtype=np.float32)
        s_mask = np.ones((1, 4), dtype=bool)
        _, ema_after, _, _ = mgr._update_survival_ema_and_blend(
            straggler, s_mask, s_mask, 1, ema, ema_cnt, last_seq, 5, cold
        )
        assert ema_after is not None
        assert float(ema_after[0]) > 0.84  # < 1% drop vs 20% unweighted cliff


def test_symmetric_bidirectional_exploration_two_step_hold_and_exact_int_agg():
    """Verify:
    1. Periodic exploration fires symmetrically from TREE -> CHAIN even when
       TREE is top-ranked, and holds the probed mode for a 2nd calibration step.
    2. Exact `2^-149` integer `_aggregate_group_metrics` matches `Fraction`
       bit-for-bit across normal, tiny, and subnormal float32 payloads.
    """
    from fractions import Fraction

    from vllm.v1.worker.gpu.spec_decode.verification_plan import (
        _aggregate_group_metrics,
    )

    # 1) Cold-start eligible request fires immediately without bumping backoff,
    #    holds for 1 round with `(CHAIN, None)`, warms up 1 round, then counts.
    cold_state = ModePolicyState(incumbent=ProposalMode.TREE)
    f_cold_req = DPModeForecast(
        is_active_demand=1,
        legal_mode_mask=ALL_MODES_MASK,
        y_skip_bits=DPModeForecast.encode_y(8.0),
        y_chain_bits=DPModeForecast.encode_y(24.0),
        y_tree_bits=DPModeForecast.encode_y(32.0),
        w_skip_bits=DPModeForecast.encode_w(10.0),
        w_chain_bits=DPModeForecast.encode_w(15.0),
        w_tree_bits=DPModeForecast.encode_w(16.0),
        probe_request=int(ProposalMode.CHAIN),
    )
    m0, p0 = resolve_dp_mode_consensus([f_cold_req], cold_state)
    assert m0 == ProposalMode.CHAIN and p0 == ProposalMode.CHAIN
    assert cold_state.probe_interval == 32  # cold probe preserves backoff base
    assert cold_state.probe_hold_steps == 1
    assert cold_state.probe_warmup_steps == 2
    # Hold round returns `(CHAIN, None)` and consumes one warmup tick.
    m1, p1 = resolve_dp_mode_consensus([f_cold_req], cold_state)
    assert m1 == ProposalMode.CHAIN and p1 is None
    assert cold_state.probe_hold_steps == 0
    assert cold_state.probe_warmup_steps == 1
    # One post-hold warmup round returns incumbent while calibrated copy lands.
    m2, p2 = resolve_dp_mode_consensus([f_cold_req], cold_state)
    assert m2 == ProposalMode.TREE and p2 is None
    assert cold_state.probe_warmup_steps == 0
    # Cold request does not fire a second immediate probe on round 4.
    m3, p3 = resolve_dp_mode_consensus([f_cold_req], cold_state)
    assert m3 == ProposalMode.TREE and p3 is None

    # 2) Periodic exploration fires symmetrically from TREE -> CHAIN even when
    #    TREE is top-ranked and probe_request == -1.
    state = ModePolicyState(incumbent=ProposalMode.TREE)
    f_tree_top = DPModeForecast(
        is_active_demand=1,
        legal_mode_mask=ALL_MODES_MASK,
        y_skip_bits=DPModeForecast.encode_y(8.0),
        y_chain_bits=DPModeForecast.encode_y(24.0),
        y_tree_bits=DPModeForecast.encode_y(32.0),
        w_skip_bits=DPModeForecast.encode_w(10.0),
        w_chain_bits=DPModeForecast.encode_w(15.0),
        w_tree_bits=DPModeForecast.encode_w(16.0),
    )
    probe_round = -1
    for step in range(1, 35):
        mode, probe = resolve_dp_mode_consensus([f_tree_top], state)
        if probe is not None:
            probe_round = step
            assert mode == ProposalMode.CHAIN
            assert probe == ProposalMode.CHAIN
            assert state.probe_hold_mode == ProposalMode.CHAIN
            assert state.probe_hold_steps == 1
            break
    assert probe_round == 32

    # Next round MUST hold CHAIN with `(CHAIN, None)` without re-firing probe.
    mode_hold, probe_hold = resolve_dp_mode_consensus([f_tree_top], state)
    assert mode_hold == ProposalMode.CHAIN
    assert probe_hold is None
    assert state.probe_hold_steps == 0
    assert state.probe_hold_mode is None
    assert state.probe_warmup_steps == 1

    # Subsequent round returns to incumbent TREE while warmup absorbs landed copy.
    mode_back, probe_back = resolve_dp_mode_consensus([f_tree_top], state)
    assert mode_back == ProposalMode.TREE
    assert probe_back is None
    assert state.probe_warmup_steps == 0

    # 3) Exact bit-equivalence of 2^-149 integer aggregation vs Fraction
    #    including subnormal float32 and all-zero-W 1e-6 fallback across all ranks.
    rng = np.random.default_rng(7)
    modes = [ProposalMode.TREE, ProposalMode.CHAIN, ProposalMode.SKIP]
    for trial in range(30):
        forecasts = []
        for idx in range(4):
            ys = rng.uniform(0.0, 500.0, size=3)
            ws = rng.uniform(0.0, 200.0, size=3)
            if trial % 3 == 0:
                ws[0] = 0.0  # all ranks zero W for SKIP -> 1e-6 fallback
            if idx == 0:
                ys[1] = float(np.float32(1e-40))  # subnormal float32
            forecasts.append(
                DPModeForecast(
                    is_active_demand=int(idx != 3),
                    legal_mode_mask=ALL_MODES_MASK,
                    y_skip_bits=DPModeForecast.encode_y(float(ys[0])),
                    y_chain_bits=DPModeForecast.encode_y(float(ys[1])),
                    y_tree_bits=DPModeForecast.encode_y(float(ys[2])),
                    w_skip_bits=DPModeForecast.encode_w(float(ws[0])),
                    w_chain_bits=DPModeForecast.encode_w(float(ws[1])),
                    w_tree_bits=DPModeForecast.encode_w(float(ws[2])),
                )
            )
        gy, gw = _aggregate_group_metrics(forecasts, modes)
        frac_y: dict[ProposalMode, Fraction] = {}
        frac_w: dict[ProposalMode, Fraction] = {}
        for m in modes:
            y_acc = Fraction(0)
            w_acc = Fraction(0)
            for f in forecasts:
                if f.is_active_demand:
                    y_acc += Fraction(f.y_for(m))
                w_val = Fraction(f.w_for(m))
                if w_val > w_acc:
                    w_acc = w_val
            frac_y[m] = y_acc
            frac_w[m] = w_acc if w_acc > 0 else Fraction(1, 1_000_000)
        for a in modes:
            for b in modes:
                lhs_int = gy[a] * gw[b]
                rhs_int = gy[b] * gw[a]
                lhs_f = frac_y[a] * frac_w[b]
                rhs_f = frac_y[b] * frac_w[a]
                assert (lhs_int > rhs_int) == (lhs_f > rhs_f)
                assert (lhs_int == rhs_int) == (lhs_f == rhs_f)


def test_nonblocking_rings_and_dp1_deferred_plan_binding():
    """Verify:
    1. Both TREE and CHAIN rings skip advisory CPU D2H copies with zero
       `.synchronize()` calls when all ring slots are in flight.
    2. Deferred DP=1 `on_step_start(..., defer_proposal_plan=True)` +
       `bind_live_proposal_plan` populates live proposal timing cleanly after
       `reallocate_drafts()` pops `_batch_budget`.
    """

    class _BusyEv:
        def __init__(self) -> None:
            self.sync_calls = 0
            self.records = 0

        def query(self) -> bool:
            return False

        def synchronize(self) -> None:
            self.sync_calls += 1

        def record(self) -> None:
            self.records += 1

    with _make_cpu_av_manager(
        max_num_reqs=4,
        max_num_batched_tokens=512,
        num_speculative_steps=4,
        chain_num_drafts=4,
    ) as mgr:
        n_tree_slots = len(mgr._stale_confidences)
        t_evs = [_BusyEv() for _ in range(n_tree_slots)]
        mgr._copy_events = t_evs  # type: ignore[assignment]
        mgr._stale_synced = [False] * n_tree_slots
        assert mgr._chain_ring is not None
        n_chain_slots = len(mgr._chain_ring.stale_confidences)
        c_evs = [_BusyEv() for _ in range(n_chain_slots)]
        mgr._chain_ring.copy_events = c_evs  # type: ignore[assignment]
        mgr._chain_ring.stale_synced = [False] * n_chain_slots

        fake_batch = SimpleNamespace(
            num_reqs=2,
            idx_mapping=torch.tensor([0, 1], dtype=torch.int64),
            idx_mapping_np=np.array([0, 1], dtype=np.intp),
            num_computed_tokens_np=np.array([64, 64], dtype=np.int32),
            num_scheduled_tokens=np.array([1, 1], dtype=np.int32),
            num_draft_tokens_per_req=None,
            prefill_len_np=np.array([32, 32], dtype=np.int32),
            has_prefill=False,
            num_tokens=2,
        )
        probs = torch.full((2, 4), 0.77, dtype=torch.float32)
        mgr.record_confidences(
            probs,
            fake_batch,  # type: ignore[arg-type]
            proposal_mode=ProposalMode.TREE,
        )
        mgr.record_confidences(
            probs,
            fake_batch,  # type: ignore[arg-type]
            proposal_mode=ProposalMode.CHAIN,
        )
        assert all(ev.sync_calls == 0 for ev in t_evs + c_evs)
        assert torch.allclose(mgr._confidence_probs[:2], probs)
        assert mgr._chain_confidence_probs is not None
        assert torch.allclose(mgr._chain_confidence_probs[:2], probs)

        # Deferred DP=1 binding populates live slot after real budget pop via
        # reallocate_drafts(), and a subsequent draft-free prefill step cleanly
        # resolves ORDINARY_ZERO without inheriting stale verify_layout.
        surf = CostSurface2D(
            req_grid=np.array([1.0, 4.0]),
            token_grid=np.array([1.0, 16.0]),
            base_grid_ms=np.array([[1.0, 4.0], [2.0, 6.0]]),
            ref_context_len=64.0,
            ctx_slope_per_req_tok_ms=0.0,
            draft_active_ms=np.full(5, 2.5),
            draft_skip_ms=np.full(5, 0.3),
            draft_chain_ms=np.full(5, 1.2),
            cudagraph_limit=16,
            has_skip_draft_probes=True,
        )
        mgr._cost_surface = surf
        mgr.cost_tables = (np.ones(5), np.ones(17))
        assert mgr._slot_ledger is not None
        mgr._slot_ledger.publish(
            np.array([0, 1], dtype=np.intp),
            1,
            ProposalMode.CHAIN,
            np.array([4, 4], dtype=np.int32),
        )
        mgr._chain_ring.stale_confidences[0].np[:2, :] = 0.9
        mgr._chain_ring.stale_observed[0][:2] = True
        mgr._chain_ring.stale_synced = [True] * n_chain_slots
        mgr._chain_ring.stale_write_seq = [1] + [0] * (n_chain_slots - 1)
        mgr._chain_ring.stale_seq_counter = 1
        mgr.get_num_tokens(
            np.array([5, 5], dtype=np.int32),
            np.array([4, 4], dtype=np.int32),
            np.array([0, 1], dtype=np.intp),
        )
        step_layout = mgr.pending_verify_layout or VerifyLayout.ORDINARY_ZERO
        step_forced_zero = mgr.pending_dp_forced_tree_zero
        assert step_layout == VerifyLayout.ORDINARY_CHAIN
        mgr.reallocate_drafts(
            torch.tensor([0, 1], dtype=torch.int64),
            cu_num_logits=torch.tensor([0, 5, 10], dtype=torch.int32),
        )
        assert mgr._batch_budget is None
        slot = _LiveTimingSlot(
            verify_start=_BusyEv(),  # type: ignore[arg-type]
            verify_end=_BusyEv(),  # type: ignore[arg-type]
            commit_start=_BusyEv(),  # type: ignore[arg-type]
            commit_end=_BusyEv(),  # type: ignore[arg-type]
            draft_start=_BusyEv(),  # type: ignore[arg-type]
            draft_end=_BusyEv(),  # type: ignore[arg-type]
            actual_commit_tokens_cpu=torch.zeros(1, dtype=torch.int32),
        )
        mgr._live_slots = [slot]
        mgr._live_slot_idx = 0
        mgr._cudagraph_limit = 16
        desc = BatchExecutionDescriptor(
            cg_mode=CUDAGraphMode.FULL,
            num_tokens=4,
            num_reqs=2,
            max_query_len=2,
            tree_verify=False,
        )
        av_skip = mgr.on_step_start(
            fake_batch,  # type: ignore[arg-type]
            desc,
            None,
            scheduler_skip_drafts=False,
            num_spec_tokens_to_schedule=4,
            tree_verify=False,
            verify_layout=step_layout,
            defer_proposal_plan=True,
        )
        assert av_skip is False
        assert mgr._active_live_slot is slot
        assert slot.verify_layout == VerifyLayout.ORDINARY_CHAIN
        assert slot.is_full_cudagraph is True
        assert slot.pred_draft_ms == 0.0

        plan = mgr.build_step_verification_plan(
            agreed_mode=ProposalMode.CHAIN,
            probe_mode=None,
            serving_round=1,
            local_skip_drafts=False,
            num_spec_tokens_to_schedule=4,
            verify_layout=step_layout,
            is_dp_forced_tree_zero=step_forced_zero,
        )
        mgr.bind_live_proposal_plan(
            plan,
            input_batch=fake_batch,  # type: ignore[arg-type]
            scheduler_skip_drafts=False,
            num_spec_tokens_to_schedule=4,
        )
        assert plan.verify_layout == VerifyLayout.ORDINARY_CHAIN
        assert slot.proposal_mode == ProposalMode.CHAIN
        assert slot.skipped_drafts is False
        assert slot.pred_draft_ms == pytest.approx(1.2)

        # Next step is draft-free prefill (get_num_tokens bypassed):
        # pending_verify_layout is None -> resolves cleanly to ORDINARY_ZERO.
        next_layout = mgr.pending_verify_layout or VerifyLayout.ORDINARY_ZERO
        assert next_layout == VerifyLayout.ORDINARY_ZERO
        prefill_plan = mgr.build_step_verification_plan(
            agreed_mode=ProposalMode.CHAIN,
            probe_mode=None,
            serving_round=2,
            local_skip_drafts=True,
            num_spec_tokens_to_schedule=4,
            verify_layout=next_layout,
            is_dp_forced_tree_zero=mgr.pending_dp_forced_tree_zero,
        )
        assert prefill_plan.verify_layout == VerifyLayout.ORDINARY_ZERO
        assert not prefill_plan.run_tree_verify

        # An expired round-specific probe interrupted by a draft-free prefill
        # must NOT suppress a due deadzone recovery probe on the 32nd G=0 step.
        mgr._cost_surface = None
        mgr.cost_tables = (np.ones(5), np.arange(1, 18, dtype=np.float64) ** 2)
        mgr._slot_ledger.publish(
            np.array([0], dtype=np.intp),
            33,
            ProposalMode.CHAIN,
            np.array([4], dtype=np.int32),
        )
        mgr._verify_probe_pending = True
        mgr._pending_probe_mode = ProposalMode.CHAIN
        mgr._pending_probe_round = 32  # superseded by round 33
        mgr._consecutive_zero_verify_steps = mgr._skip_probe_interval - 1
        mgr.get_num_tokens(
            np.array([5], dtype=np.int32),
            np.array([4], dtype=np.int32),
            np.array([0], dtype=np.intp),
        )
        assert mgr._batch_budget is not None
        assert mgr._batch_budget.draft_budget == 1
        assert mgr._batch_budget.uniform_probe_one is True
        assert mgr._batch_budget.is_probe_verify is False
        assert mgr._consecutive_zero_verify_steps == 0


def test_chain_eager_surface_full_vs_eager_kappa_and_static_lut():
    """Verify:
    1. Separate FULL vs eager CHAIN L0/L1 context slopes and 2D eager grid
       differentiate B=128 vs B=256 above cg_limit.
    2. Static FULL LUTs match fallback exact evaluation to machine precision.
    3. `_poll_live_timing_slot` isolates FULL vs non-FULL eager kappas.
    """
    samples: list[StepTimingSample] = []
    # TREE L0=62 & L1=1024
    for b, t in ((1, 8), (8, 64), (32, 256), (64, 512)):
        for ctx in (62, 1024):
            samples.append(
                StepTimingSample(
                    num_reqs=b,
                    num_target_tokens=t,
                    forward_ms=4.0 + 0.05 * t + 0.02 * b + 0.001 * b * (ctx - 62),
                    drafter_ms=2.0,
                    context_len=ctx,
                    full_cudagraph=True,
                    draft_full_cudagraph=True,
                    tree_verify=True,
                    proposal_mode=ProposalMode.TREE,
                )
            )
    # CHAIN FULL (<=512) at L0=64 & L1=1024 (slope 0.0004)
    for b, t in ((1, 8), (8, 64), (64, 256), (64, 512), (128, 512)):
        for ctx in (64, 1024):
            samples.append(
                StepTimingSample(
                    num_reqs=b,
                    num_target_tokens=t,
                    forward_ms=3.0 + 0.04 * t + 0.01 * b + 0.0004 * b * (ctx - 64),
                    drafter_ms=1.0,
                    context_len=ctx,
                    full_cudagraph=True,
                    draft_full_cudagraph=True,
                    tree_verify=False,
                    proposal_mode=ProposalMode.CHAIN,
                )
            )
    # CHAIN EAGER (>512) at L0=64 & L1=1024 (distinct slope 0.0009, B-sensitive!)
    for b, t in ((128, 513), (256, 513), (128, 768), (256, 768), (256, 1024)):
        for ctx in (64, 1024):
            if t > 513 and ctx > 64:
                continue
            samples.append(
                StepTimingSample(
                    num_reqs=b,
                    num_target_tokens=t,
                    forward_ms=6.0 + 0.03 * t + 0.025 * b + 0.0009 * b * (ctx - 64),
                    drafter_ms=1.5,
                    context_len=ctx,
                    full_cudagraph=False,
                    draft_full_cudagraph=True,
                    tree_verify=False,
                    proposal_mode=ProposalMode.CHAIN,
                )
            )

    surf = build_cost_surface_2d(
        samples,
        max_num_reqs=256,
        draft_active_table=np.full(257, 2.0),
        cudagraph_limit=512,
        capture_sizes=[8, 64, 256, 512],
    )
    assert surf is not None and surf.chain_verify is not None
    assert surf.ref_context_len == pytest.approx(62.0)
    assert surf.chain_verify.ref_context_len == pytest.approx(64.0)
    assert surf.chain_verify.eager_ctx_slope_per_req_tok_ms is not None
    assert surf.chain_verify.ctx_slope_per_req_tok_ms is not None
    assert (
        surf.chain_verify.eager_ctx_slope_per_req_tok_ms
        > surf.chain_verify.ctx_slope_per_req_tok_ms * 1.5
    )

    # Eager 2D chain grid must distinguish B=128 vs B=256 at T=768.
    v_128, _ = surf.estimate_verify_components_for_layout(
        128, 768, 0, 64.0, verify_layout=VerifyLayout.ORDINARY_CHAIN
    )
    v_256, _ = surf.estimate_verify_components_for_layout(
        256, 768, 0, 64.0, verify_layout=VerifyLayout.ORDINARY_CHAIN
    )
    assert float(v_256[0]) > float(v_128[0]) + 1.5

    # Static FULL LUTs must match fallback exact evaluation identically.
    assert surf._main_lut is not None and surf._chain_lut is not None
    saved_main, saved_chain = surf._main_lut, surf._chain_lut
    for layout in (VerifyLayout.TREE, VerifyLayout.ORDINARY_CHAIN):
        for b in (1, 17, 64, 128):
            fast = surf.estimate_verify_ms_for_layout(
                b, b, 32, 256.0, verify_layout=layout
            )
            surf._main_lut = None
            surf._chain_lut = None
            slow = surf.estimate_verify_ms_for_layout(
                b, b, 32, 256.0, verify_layout=layout
            )
            surf._main_lut, surf._chain_lut = saved_main, saved_chain
            assert np.allclose(fast, slow, rtol=1e-12, atol=1e-12)

    # FULL vs eager kappa isolation in `_poll_live_timing_slot` + vector pricing.
    class _Ev:
        def __init__(self, ms: float) -> None:
            self._ms = ms

        def query(self) -> bool:
            return True

        def elapsed_time(self, other: _Ev) -> float:
            return other._ms

    with _make_cpu_av_manager(max_num_reqs=256, chain_num_drafts=4) as mgr:
        mgr._cost_surface = surf
        mgr._live_step_count = 100
        eager_slot = _LiveTimingSlot(
            verify_start=_Ev(0.0),  # type: ignore[arg-type]
            verify_end=_Ev(40.0),  # type: ignore[arg-type]
            commit_start=_Ev(0.0),  # type: ignore[arg-type]
            commit_end=_Ev(0.0),  # type: ignore[arg-type]
            draft_start=_Ev(0.0),  # type: ignore[arg-type]
            draft_end=_Ev(2.0),  # type: ignore[arg-type]
            actual_commit_tokens_cpu=torch.zeros(1, dtype=torch.int32),
            pred_verify_ms=20.0,
            pred_verify_base_ms=12.0,
            pred_verify_ctx_ms=8.0,
            pred_draft_ms=1.5,
            skipped_drafts=False,
            verify_recorded=True,
            commit_recorded=False,
            armed=True,
            is_full_cudagraph=False,
            verify_layout=VerifyLayout.ORDINARY_CHAIN,
            proposal_mode=ProposalMode.CHAIN,
        )
        mgr._poll_live_timing_slot(eager_slot)
        assert mgr._kappa_verify_chain_eager > 1.0
        assert mgr._kappa_ctx_chain_eager > 1.0
        assert mgr._kappa_verify_chain == 1.0
        assert mgr._kappa_ctx_chain == 1.0
        assert mgr._kappa_verify == 1.0
        assert mgr._kappa_verify_eager == 1.0

        # Boundary vector spanning FULL (<=512) and eager (>512) applies each
        # regime's kappa cleanly per element.
        v_mix = surf.estimate_verify_ms_for_layout(
            128,
            510,
            5,
            512.0,
            verify_layout=VerifyLayout.ORDINARY_CHAIN,
            kappa_verify=1.0,
            kappa_ctx=1.0,
            kappa_verify_eager=2.0,
            kappa_ctx_eager=2.0,
        )
        v_unit = surf.estimate_verify_ms_for_layout(
            128,
            510,
            5,
            512.0,
            verify_layout=VerifyLayout.ORDINARY_CHAIN,
            kappa_verify=1.0,
            kappa_ctx=1.0,
        )
        assert np.allclose(v_mix[:3], v_unit[:3])  # T = 510, 511, 512 (FULL)
        assert np.allclose(v_mix[3:], 2.0 * v_unit[3:])  # T = 513, 514, 515 (eager)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_online_estimator_predict_from_probs_and_greedy_temp_isolation():
    """Verify:
    1. `predict_from_probs` honors non-unit `idx_mapping.stride(0)` (matching
       `idx_map[:, 0]` in DSpark), permuted slots, `-1` graph padding, mixed
       temperatures, and `temperature=None`.
    2. First damped MAP refit moves observed cell probabilities strictly down
       on rejection without corrupting untouched padded/unobserved slots.
    3. `predict(..., apply_temperature=False)` produces temperature-invariant
       logit features on greedy drafting.
    """
    device = torch.device("cuda")
    k_chain = 4
    est = OnlineAcceptanceEstimator(
        max_num_reqs=6,
        num_speculative_steps=k_chain,
        device=device,
        num_cells=2 * k_chain,
        num_banks=2,
        is_tree=False,
        identity_init=True,
        use_trust_region=True,
    )
    est.warmup()
    raw_probs = torch.tensor(
        [
            [0.9, 0.7, 0.5, 0.3],
            [0.8, 0.6, 0.4, 0.2],
            [0.95, 0.85, 0.75, 0.65],
        ],
        dtype=torch.float32,
        device=device,
    )
    # Strided non-contiguous view `idx_map[:, 0]` (stride == k_chain) with
    # permuted slots [4, 1, -1] (padded trailing row).
    idx_2d = (
        torch.tensor([4, 1, -1], dtype=torch.int64, device=device)
        .unsqueeze(1)
        .expand(3, k_chain)
        .contiguous()
    )
    strided_idx = idx_2d[:, 0]
    assert strided_idx.stride(0) == k_chain
    temp = torch.zeros(6, dtype=torch.float32, device=device)
    temp[4] = 0.0  # bank 0 (greedy)
    temp[1] = 0.7  # bank 1 (stochastic)
    out = torch.zeros_like(raw_probs)
    est.predict_from_probs(raw_probs, strided_idx, out, temperature=temp)
    assert torch.allclose(out[:2], raw_probs[:2], atol=1e-4)
    # Slot 4 got bank 0 cells [0..3], slot 1 got bank 1 cells [4..7], slot 0 untouched.
    assert est.cell_ids is not None
    assert est.cell_ids[4].tolist() == [0, 1, 2, 3]
    assert est.cell_ids[1].tolist() == [4, 5, 6, 7]
    assert not bool(est.valid[0].any().item())
    assert torch.allclose(est.predictions[4], raw_probs[0], atol=1e-4)
    assert torch.allclose(est.predictions[1], raw_probs[1], atol=1e-4)

    # Reject all drafts on the two live slots -> immediate damped MAP refit
    # strictly lowers calibrated probability at observed position 0 for BOTH banks.
    live_idx = torch.tensor([4, 1], dtype=torch.int64, device=device)
    num_sampled = torch.tensor([1, 1], dtype=torch.int32, device=device)
    num_rejected = torch.tensor([k_chain, k_chain], dtype=torch.int32, device=device)
    assert est.step(
        live_idx,
        num_sampled,
        num_rejected,
        use_warmup=True,
        num_eligible_reqs=2,
        force_probe_refit=True,
    )
    out_after = torch.zeros_like(raw_probs)
    est.predict_from_probs(raw_probs, strided_idx, out_after, temperature=temp)
    assert float(out_after[0, 0].item()) < float(raw_probs[0, 0].item()) - 1e-4
    assert float(out_after[1, 0].item()) < float(raw_probs[1, 0].item()) - 1e-4
    # Distinguish force_probe_refit=True after the initial refit has completed:
    # ordinary cadence does not refit on step 2, whereas force_probe_refit does.
    assert not est.step(
        live_idx,
        num_sampled,
        num_rejected,
        use_warmup=True,
        num_eligible_reqs=2,
        force_probe_refit=False,
    )
    assert est.step(
        live_idx,
        num_sampled,
        num_rejected,
        use_warmup=True,
        num_eligible_reqs=2,
        force_probe_refit=True,
    )

    # Optional `temperature=None` selects bank 0 cleanly in 2-bank mode.
    est.reset_state()
    out_none = torch.zeros_like(raw_probs)
    est.predict_from_probs(raw_probs, strided_idx, out_none, temperature=None)
    assert torch.allclose(out_none[:2], raw_probs[:2], atol=1e-4)
    assert est.cell_ids[1].tolist() == [0, 1, 2, 3]

    # apply_temperature=False ignores non-zero temperature on logit features.
    est.reset_state()
    logits = torch.randn((2, 64), dtype=torch.float32, device=device)
    step_t = torch.tensor(0, dtype=torch.int32, device=device)
    out_t0 = torch.empty((2, k_chain), dtype=torch.float32, device=device)
    out_t1 = torch.empty((2, k_chain), dtype=torch.float32, device=device)
    est.predict(
        logits,
        live_idx,
        step_t,
        out_t0,
        torch.zeros(6, dtype=torch.float32, device=device),
        apply_temperature=False,
    )
    feats_t0 = est.features[live_idx, 0].clone()
    est.predict(
        logits,
        live_idx,
        step_t,
        out_t1,
        torch.full((6,), 0.8, dtype=torch.float32, device=device),
        apply_temperature=False,
    )
    feats_t1 = est.features[live_idx, 0].clone()
    assert torch.allclose(feats_t0, feats_t1, atol=1e-6)


def test_large_page_size_anchors_tree_g0_continuity_and_forecast_admission_parity():
    """Verify:
    1. Large KV page size (TREE L0=126 > CHAIN L0=64) keeps TREE and CHAIN
       surfaces strictly isolated instead of substituting CHAIN timings for TREE.
    2. TREE G=0 verify latency is continuous at equal kappas (no jump between
       kappa=1.0 and kappa=1.00001).
    3. Forecast `_get_mode_survival_matrix` matches admission `get_num_tokens`
       on `slot_valid` masking and B=1 EMA blending.
    """
    # 1) Large KV page size: TREE L0=126 (10ms) vs CHAIN L0=64 (2ms).
    samples: list[StepTimingSample] = []
    for b, t in ((1, 4), (4, 16), (16, 64)):
        for ctx in (126, 1024):
            samples.append(
                StepTimingSample(
                    num_reqs=b,
                    num_target_tokens=t,
                    forward_ms=10.0 + 0.01 * b * (ctx - 126),
                    drafter_ms=2.0,
                    context_len=ctx,
                    full_cudagraph=True,
                    draft_full_cudagraph=True,
                    tree_verify=True,
                    proposal_mode=ProposalMode.TREE,
                )
            )
        for ctx in (64, 1024):
            samples.append(
                StepTimingSample(
                    num_reqs=b,
                    num_target_tokens=min(t, b * 4),
                    forward_ms=2.0 + 0.001 * b * (ctx - 64),
                    drafter_ms=1.0,
                    context_len=ctx,
                    full_cudagraph=True,
                    draft_full_cudagraph=True,
                    tree_verify=False,
                    proposal_mode=ProposalMode.CHAIN,
                )
            )
        samples.append(
            StepTimingSample(
                num_reqs=b,
                num_target_tokens=b,
                forward_ms=1.0,
                drafter_ms=0.2,
                context_len=64,
                full_cudagraph=True,
                draft_full_cudagraph=True,
                skip_drafts=True,
                tree_verify=False,
                proposal_mode=ProposalMode.SKIP,
            )
        )
    surf = build_cost_surface_2d(
        samples,
        max_num_reqs=16,
        draft_active_table=np.full(17, 2.0),
        cudagraph_limit=64,
        capture_sizes=[4, 16, 64],
    )
    assert surf is not None and surf.chain_verify is not None
    assert surf.ref_context_len == pytest.approx(126.0)
    assert surf.chain_verify.ref_context_len == pytest.approx(64.0)
    v_tree, _ = surf.estimate_verify_components_for_layout(
        1, 4, 0, 126.0, verify_layout=VerifyLayout.TREE
    )
    v_chain, _ = surf.estimate_verify_components_for_layout(
        1, 4, 0, 64.0, verify_layout=VerifyLayout.ORDINARY_CHAIN
    )
    assert float(v_tree[0]) == pytest.approx(10.0, abs=0.5)
    assert float(v_chain[0]) == pytest.approx(2.0, abs=0.5)

    # 2) TREE G=0 continuity across equal vs slightly perturbed kappas.
    with _make_cpu_av_manager(max_num_reqs=16, chain_num_drafts=4) as mgr:
        mgr._cost_surface = surf
        mgr.cost_tables = (np.ones(17), np.ones(65))
        mgr._kappa_verify = 1.0
        mgr._kappa_verify_zero = 1.0
        mgr._kappa_ctx = 1.0
        mgr._kappa_ctx_chain = 1.0
        v_eq, _, _ = mgr._estimate_step_costs(
            1, 1, 2, 1064.0, verify_layout=VerifyLayout.TREE
        )
        mgr._kappa_verify = 1.00001
        v_eps, _, _ = mgr._estimate_step_costs(
            1, 1, 2, 1064.0, verify_layout=VerifyLayout.TREE
        )
        assert float(v_eq[0]) == pytest.approx(float(v_eps[0]), rel=1e-4)

        # 3) Forecast `_get_mode_survival_matrix` honors slot_valid & B=1 EMA.
        mgr._stale_confidences[0].np[0, :4] = np.array(
            [0.2, 0.1, 0.8, 0.8], dtype=np.float32
        )
        assert mgr._stale_observed is not None and mgr._stale_valid_steps is not None
        mgr._stale_observed[0][0] = True
        mgr._stale_valid_steps[0][0] = 2
        mgr._mean_survival_ema = np.array(
            [0.9, 0.81, 0.7, 0.6] + [0.5] * (mgr.num_speculative_steps - 4),
            dtype=np.float32,
        )
        surv_fc, n_obs = mgr._get_mode_survival_matrix(
            np.array([0], dtype=np.intp), ProposalMode.TREE, 4
        )
        assert n_obs == 1
        assert float(surv_fc[0, 0]) == pytest.approx(0.55, abs=1e-5)
        assert float(surv_fc[0, 1]) == pytest.approx(0.455, abs=1e-5)
        assert float(surv_fc[0, 2]) == 0.0
        assert float(surv_fc[0, 3]) == 0.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_batched_commit_accepted_tree_kv_matches_per_layer():
    """Batched 1-launch tree KV commit matches per-layer reference bit-for-bit
    across multi-page boundaries and prefill masking."""
    from vllm.v1.attention.ops.triton_tree_attention import commit_accepted_tree_kv
    from vllm.v1.worker.gpu.spec_decode.tree_core import commit_accepted_tree_states

    device = torch.device("cuda")
    torch.manual_seed(42)
    num_layers = 6
    num_reqs = 4
    num_kv_heads = 4
    head_dim = 64
    block_size = 16
    num_blocks = 32

    # Variable query lengths including a prefilling row (row 3) to test masking.
    qsl = torch.tensor([0, 6, 12, 17, 21], dtype=torch.int32, device=device)
    total_toks = int(qsl[-1].item())
    # Prefix lengths straddling page boundaries (14 + path_len=4 crosses block 0->1!).
    seq_lens = torch.tensor([20, 35, 19, 4], dtype=torch.int32, device=device)
    block_table = torch.arange(num_reqs * 4, dtype=torch.int32, device=device).view(
        num_reqs, 4
    )
    spec_tree_path = torch.tensor(
        [
            [0, 2, 4, 5, -1],
            [0, 1, 3, -1, -1],
            [0, 2, -1, -1, -1],
            [0, 1, 2, -1, -1],
        ],
        dtype=torch.int32,
        device=device,
    )
    spec_tree_path_len = torch.tensor([4, 3, 2, 3], dtype=torch.int32, device=device)
    positions = torch.zeros(total_toks, dtype=torch.int64, device=device)
    positions[0] = 14
    positions[6] = 29
    positions[12] = 14
    positions[17] = 0  # prefill row: root_pos (0) < prefill_len (4)
    prefill_len_gpu = torch.tensor([10, 10, 10, 4], dtype=torch.int32, device=device)
    idx_mapping = torch.arange(num_reqs, dtype=torch.int64, device=device)

    class _FakeLayerImpl:
        def __init__(self) -> None:
            self.k_s = torch.randn(
                (total_toks + 4, num_kv_heads, head_dim),
                dtype=torch.bfloat16,
                device=device,
            )
            self.v_s = torch.randn_like(self.k_s)
            self.kc_batched = torch.zeros(
                (num_blocks, block_size, num_kv_heads, head_dim),
                dtype=torch.bfloat16,
                device=device,
            )
            self.vc_batched = torch.zeros_like(self.kc_batched)
            self.kc_ref = self.kc_batched.clone()
            self.vc_ref = self.vc_batched.clone()
            self.fallback_calls = 0

        def tree_kv_commit_tensors(self):
            return self.k_s, self.v_s, self.kc_batched, self.vc_batched

        def commit_accepted_tree_kv(self, *args):
            self.fallback_calls += 1

    impls = [_FakeLayerImpl() for _ in range(num_layers)]
    fake_group = SimpleNamespace(map_to_kernel_block_table=lambda bt: bt)
    tree_attn_layers = [
        (0, f"layer_{i}", fake_group, impls[i]) for i in range(num_layers)
    ]
    fake_input_batch = SimpleNamespace(
        num_reqs=num_reqs,
        has_prefill=True,
        positions=positions,
        query_start_loc=qsl,
        seq_lens=seq_lens,
        idx_mapping=idx_mapping,
        spec_tree_path=spec_tree_path,
        spec_tree_path_len=spec_tree_path_len,
    )

    commit_len = commit_accepted_tree_states(
        tree_attn_layers,
        fake_input_batch,  # type: ignore[arg-type]
        attn_metadata=None,
        block_tables=(block_table,),
        prefill_len_gpu=prefill_len_gpu,
        draft_hidden_states=None,
        spec_hidden_states=None,
        aux_hidden_states=None,
        drafter_consumes_only_aux=False,
        mask_prefill=True,
    )
    assert commit_len.tolist() == [4, 3, 2, 0]
    for impl in impls:
        assert impl.fallback_calls == 0
        commit_accepted_tree_kv(
            impl.k_s,
            impl.v_s,
            impl.kc_ref,
            impl.vc_ref,
            block_table,
            qsl,
            seq_lens,
            spec_tree_path,
            commit_len,
        )
        assert torch.equal(impl.kc_batched, impl.kc_ref)
        assert torch.equal(impl.vc_batched, impl.vc_ref)


def test_sunk_prefill_cancellation_and_tree_fixed_overhead():
    """Mixed-prefill forecast cancels sunk prefill latency on DP=1 across
    SKIP/CHAIN/TREE while preserving Tree's fixed eager overhead over Ordinary
    and keeping full latency on DP > 1."""
    from vllm.v1.worker.gpu.spec_decode.cost_surface import ChainVerifySurface

    req_grid = np.array([1.0, 2.0])
    token_grid = np.array([1.0, 4.0, 64.0, 72.0])
    chain_grid_ms = np.array(
        [
            [1.0, 1.5, 50.0, 50.5],
            [1.0, 1.5, 50.0, 50.5],
        ]
    )
    surf = CostSurface2D(
        req_grid=req_grid,
        token_grid=token_grid,
        # Tree eager mixed verify adds +2.0ms fixed overhead over Ordinary zero.
        base_grid_ms=np.array(
            [
                [1.0, 2.0, 52.0, 53.0],
                [1.0, 2.0, 52.0, 53.0],
            ]
        ),
        ordinary_verify_ms=np.array([1.0] * 64 + [50.0] * 16),
        chain_verify=ChainVerifySurface(
            base_grid=(req_grid, token_grid, chain_grid_ms, 0.0),
            eager_grid=(req_grid, token_grid, chain_grid_ms, 0.0),
            ref_context_len=64.0,
            ctx_slope_per_req_tok_ms=0.0,
        ),
        ref_context_len=64.0,
        ctx_slope_per_req_tok_ms=0.0,
        draft_active_ms=np.full(4, 1.0),
        draft_chain_ms=np.full(4, 1.0),
        draft_skip_ms=np.full(4, 0.0),
        cudagraph_limit=8,
        has_skip_draft_probes=True,
    )
    with _make_cpu_av_manager(
        max_num_reqs=4, max_num_batched_tokens=128, chain_num_drafts=4
    ) as mgr:
        mgr._cost_surface = surf
        mgr.cost_tables = (np.ones(4), np.ones(129))
        # Req 0: decode (ctx=64, prefill=16); Req 1: continuing prefill (rem=63).
        ctx = mgr._build_forecast_context(
            num_reqs=2,
            slots=np.array([0, 1], dtype=np.intp),
            num_non_draft_tokens=np.array([1, 1], dtype=np.int32),
            ctx_lens_np=np.array([64, 1], dtype=np.int32),
            prefill_lens_np=np.array([16, 65], dtype=np.int32),
            draft_ctx_lens=np.array([65, 2], dtype=np.int32),
            sampling_mask=np.array([True, False]),
            num_sampling_reqs=1,
            num_spec_tokens_to_schedule=4,
        )
        assert ctx.verify_use_cg is False
        # Sunk prefill (~50ms) is stripped on DP=1: SKIP baseline stays ~1.0ms.
        assert ctx.w_skip == pytest.approx(1.0, abs=1e-4)
        surv = np.full((1, 4), 0.5, dtype=np.float32)
        _, w_chain, _, _, _ = mgr._score_forecast_mode(
            ProposalMode.CHAIN, ctx, compute_rate_ub=False, surv_override=(surv, 1)
        )
        _, w_tree, _, _, _ = mgr._score_forecast_mode(
            ProposalMode.TREE, ctx, compute_rate_ub=False, surv_override=(surv, 1)
        )
        # Neither mode is diluted by 50ms sunk prefill, and Tree remains > Chain
        # because Tree's +2.0ms fixed verify overhead over Ordinary is preserved.
        assert w_chain < 5.0
        assert w_tree > w_chain + 1.0

        # On DP > 1, full straggler latency is preserved for max_r W_r consensus.
        mgr._dp_size = 2
        ctx_dp2 = mgr._build_forecast_context(
            num_reqs=2,
            slots=np.array([0, 1], dtype=np.intp),
            num_non_draft_tokens=np.array([1, 1], dtype=np.int32),
            ctx_lens_np=np.array([64, 1], dtype=np.int32),
            prefill_lens_np=np.array([16, 65], dtype=np.int32),
            draft_ctx_lens=np.array([65, 2], dtype=np.int32),
            sampling_mask=np.array([True, False]),
            num_sampling_reqs=1,
            num_spec_tokens_to_schedule=4,
        )
        assert ctx_dp2.w_skip > 40.0


def test_symmetric_kappa_inheritance_and_tree_eager_ctx_slope():
    """Visiting one mode propagates live kappa to unvisited sibling modes
    (preferring ORDINARY_ZERO over TREE for CHAIN), TREE eager retains its own
    eager_ctx_slope, and --enforce-eager preserves verify ctx cost."""
    from vllm.v1.worker.gpu.async_utils import StepTimingSample
    from vllm.v1.worker.gpu.spec_decode.cost_surface import build_cost_surface_2d

    with _make_cpu_av_manager(max_num_reqs=4, chain_num_drafts=4) as mgr:
        mgr._tree_full_timed = True
        mgr._kappa_verify = 1.30
        mgr._kappa_ctx = 1.25
        mgr._tree_draft_timed = True
        mgr._kappa_draft = 1.20
        kv_c, kc_c, _, _, kd_c, _, _ = mgr._resolve_kappas(
            VerifyLayout.ORDINARY_CHAIN, ProposalMode.CHAIN, True
        )
        kv_z, _, _, _, _, _, kd_skip = mgr._resolve_kappas(
            VerifyLayout.ORDINARY_ZERO, ProposalMode.SKIP, True
        )
        assert kv_c == pytest.approx(1.30)
        assert kc_c == pytest.approx(1.25)
        assert kd_c == pytest.approx(1.20)
        assert kv_z == pytest.approx(1.0)
        assert kd_skip == pytest.approx(1.0)

        # Timing ORDINARY_ZERO shares FA3/ordinary drift with unvisited CHAIN
        # ahead of TREE's Triton drift without marking CHAIN itself as timed.
        mgr._zero_full_timed = True
        mgr._kappa_verify_zero = 1.40
        kv_z2, _, _, _, _, _, _ = mgr._resolve_kappas(
            VerifyLayout.ORDINARY_ZERO, ProposalMode.SKIP, True
        )
        kv_c2, _, _, _, _, _, _ = mgr._resolve_kappas(
            VerifyLayout.ORDINARY_CHAIN, ProposalMode.CHAIN, True
        )
        assert kv_z2 == pytest.approx(1.40)
        assert kv_c2 == pytest.approx(1.40)

    surf = CostSurface2D(
        req_grid=np.array([1.0, 2.0]),
        token_grid=np.array([1.0, 8.0]),
        base_grid_ms=np.array([[2.0, 4.0], [3.0, 6.0]]),
        ref_context_len=64.0,
        ctx_slope_per_req_tok_ms=1e-4,
        eager_ctx_slope_per_req_tok_ms=3e-4,
        draft_active_ms=np.ones(4),
        draft_skip_ms=np.zeros(4),
        cudagraph_limit=4,
    )
    _, ctx_full = surf.estimate_verify_components_for_layout(
        1, 2, 0, 1064.0, verify_layout=VerifyLayout.TREE, use_cudagraph=True
    )
    _, ctx_eager = surf.estimate_verify_components_for_layout(
        1, 6, 0, 1064.0, verify_layout=VerifyLayout.TREE, use_cudagraph=False
    )
    assert float(ctx_eager[0]) == pytest.approx(3.0 * float(ctx_full[0]), rel=1e-5)

    # --enforce-eager (capture_sizes=[], cudagraph_limit=0) must retain verify
    # context KV slope even when callers pass default use_cudagraph=True.
    eager_only_samples = [
        StepTimingSample(
            num_target_tokens=2,
            forward_ms=2.0,
            drafter_ms=0.5,
            num_reqs=1,
            full_cudagraph=False,
            context_len=64,
        ),
        StepTimingSample(
            num_target_tokens=2,
            forward_ms=4.0,
            drafter_ms=0.5,
            num_reqs=1,
            full_cudagraph=False,
            context_len=10064,
        ),
        StepTimingSample(
            num_target_tokens=8,
            forward_ms=3.0,
            drafter_ms=0.6,
            num_reqs=4,
            full_cudagraph=False,
            context_len=64,
        ),
        StepTimingSample(
            num_target_tokens=8,
            forward_ms=11.0,
            drafter_ms=0.6,
            num_reqs=4,
            full_cudagraph=False,
            context_len=10064,
        ),
    ]
    eager_surf = build_cost_surface_2d(
        eager_only_samples,
        np.full(5, 0.5),
        max_num_reqs=4,
        cudagraph_limit=0,
        capture_sizes=None,
    )
    assert eager_surf is not None
    assert eager_surf.ctx_slope_per_req_tok_ms > 0.0
    _, ctx_e = eager_surf.estimate_verify_components_for_layout(
        4, 8, 0, 10064.0, verify_layout=VerifyLayout.TREE, use_cudagraph=True
    )
    assert float(ctx_e[0]) > 5.0


def test_mean_preserving_dispersion_transfer_eliminates_jensen_bias():
    """Under asymmetric observation coverage, dispersion transfer gives the
    unobserved sibling matched per-request difficulty ranking with exact column
    means without handicapping the observed incumbent against SKIP."""
    from vllm.v1.worker.gpu.spec_decode.cost_surface import ChainVerifySurface

    req_grid = np.array([1.0, 2.0])
    token_grid = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    grid_ms = np.array(
        [
            [1.0, 1.0, 1.1, 1.2, 10.0, 10.0],
            [1.0, 1.0, 1.1, 1.2, 10.0, 10.0],
        ]
    )
    surf = CostSurface2D(
        req_grid=req_grid,
        token_grid=token_grid,
        base_grid_ms=grid_ms,
        chain_verify=ChainVerifySurface(
            base_grid=(req_grid, token_grid, grid_ms, 0.0),
            eager_grid=(req_grid, token_grid, grid_ms, 0.0),
            ref_context_len=64.0,
            ctx_slope_per_req_tok_ms=0.0,
        ),
        ref_context_len=64.0,
        ctx_slope_per_req_tok_ms=0.0,
        draft_active_ms=np.full(4, 0.5),
        draft_chain_ms=np.full(4, 0.5),
        draft_skip_ms=np.full(4, 0.0),
        cudagraph_limit=6,
    )
    with _make_cpu_av_manager(
        max_num_reqs=4, num_speculative_steps=2, chain_num_drafts=2
    ) as mgr:
        mgr._cost_surface = surf
        mgr.cost_tables = (np.ones(4), np.ones(16))
        ctx = mgr._build_forecast_context(
            num_reqs=2,
            slots=np.array([0, 1], dtype=np.intp),
            num_non_draft_tokens=np.array([1, 1], dtype=np.int32),
            ctx_lens_np=np.array([64, 64], dtype=np.int32),
            prefill_lens_np=np.array([16, 16], dtype=np.int32),
            draft_ctx_lens=np.array([65, 65], dtype=np.int32),
            sampling_mask=np.array([True, True]),
            num_sampling_reqs=2,
            num_spec_tokens_to_schedule=2,
        )
        # Heterogeneous rows: mean [0.5, 0.5], row 0=[0.95, 0.95], row 1=[0.05, 0.05].
        het = np.array([[0.95, 0.95], [0.05, 0.05]], dtype=np.float32)
        mean_only = np.full((2, 2), 0.50, dtype=np.float32)
        transferred = mgr._transfer_dispersion_mean_preserving(het, mean_only)
        assert np.allclose(transferred.mean(axis=0), mean_only.mean(axis=0), atol=1e-5)
        y_tree, _, _, _, _ = mgr._score_forecast_mode(
            ProposalMode.TREE, ctx, compute_rate_ub=False, surv_override=(het, 2)
        )
        y_chain_raw, _, _, _, _ = mgr._score_forecast_mode(
            ProposalMode.CHAIN, ctx, compute_rate_ub=False, surv_override=(mean_only, 0)
        )
        y_chain_matched, _, _, _, _ = mgr._score_forecast_mode(
            ProposalMode.CHAIN,
            ctx,
            compute_rate_ub=False,
            surv_override=(transferred, 0),
        )
        # Unmatched mean-only suffered Jensen deficit; dispersion transfer
        # matches TREE exactly while keeping TREE's full ranked yield vs SKIP.
        assert y_tree > y_chain_raw + 0.1
        assert y_chain_matched == pytest.approx(y_tree, abs=1e-5)


def test_probe_gating_switch_before_probe_decisive_and_flipflop_cooldown():
    """Dominated alternatives suppress futile periodic probes, hysteresis
    switch runs before periodic probe, decisive post-probe margin switches in 1
    step, and A->B->A flip-flop dampens probe_interval backoff."""
    from vllm.v1.worker.gpu.spec_decode.verification_plan import (
        PROBE_REQUEST_DOMINATED,
    )

    # 1) Dominated alternative suppresses steady-state periodic probe indefinitely.
    dom_state = ModePolicyState(incumbent=ProposalMode.TREE)
    f_dom = DPModeForecast(
        is_active_demand=1,
        legal_mode_mask=ALL_MODES_MASK,
        y_skip_bits=DPModeForecast.encode_y(1.0),
        y_chain_bits=DPModeForecast.encode_y(2.0),
        y_tree_bits=DPModeForecast.encode_y(4.0),
        w_skip_bits=DPModeForecast.encode_w(1.0),
        w_chain_bits=DPModeForecast.encode_w(2.0),
        w_tree_bits=DPModeForecast.encode_w(1.0),
        probe_request=PROBE_REQUEST_DOMINATED,
    )
    for _ in range(80):
        mode, probe = resolve_dp_mode_consensus([f_dom], dom_state)
        assert mode == ProposalMode.TREE and probe is None

    # 2) Switch runs BEFORE periodic probe even on step 32.
    sw_state = ModePolicyState(incumbent=ProposalMode.TREE)
    sw_state.steps_in_incumbent = 31
    sw_state.challenger = ProposalMode.CHAIN
    sw_state.challenger_streak = 2
    f_chain_wins = DPModeForecast(
        is_active_demand=1,
        legal_mode_mask=ALL_MODES_MASK,
        y_skip_bits=DPModeForecast.encode_y(1.0),
        y_chain_bits=DPModeForecast.encode_y(3.0),
        y_tree_bits=DPModeForecast.encode_y(2.0),
        w_skip_bits=DPModeForecast.encode_w(1.0),
        w_chain_bits=DPModeForecast.encode_w(1.0),
        w_tree_bits=DPModeForecast.encode_w(1.0),
    )
    mode_sw, probe_sw = resolve_dp_mode_consensus([f_chain_wins], sw_state)
    assert mode_sw == ProposalMode.CHAIN and probe_sw is None

    # 3) Decisive post-probe margin (> 2x hyst) switches in 1 step, and
    #    A->B->A flip-flop dampens probe_interval (>= 64) instead of resetting to 32.
    ff_state = ModePolicyState(
        incumbent=ProposalMode.CHAIN,
        prev_incumbent=ProposalMode.TREE,
        just_probed_mode=ProposalMode.TREE,
        probe_interval=32,
    )
    f_tree_decisive = DPModeForecast(
        is_active_demand=1,
        legal_mode_mask=ALL_MODES_MASK,
        y_skip_bits=DPModeForecast.encode_y(1.0),
        y_chain_bits=DPModeForecast.encode_y(2.0),
        y_tree_bits=DPModeForecast.encode_y(2.5),
        w_skip_bits=DPModeForecast.encode_w(1.0),
        w_chain_bits=DPModeForecast.encode_w(1.0),
        w_tree_bits=DPModeForecast.encode_w(1.0),
    )
    mode_ff, probe_ff = resolve_dp_mode_consensus([f_tree_decisive], ff_state)
    assert mode_ff == ProposalMode.TREE and probe_ff is None
    assert ff_state.probe_interval >= 64


def test_post_step_draft_ctx_and_forced_skip_fail_closed():
    """bind_live_proposal_plan uses post-step draft_ctx_lens and splits
    draft base/ctx components; VLLM_SPEC_DECODE_MODE=skip fails closed
    when supports_skip_drafts=False."""
    from vllm.v1.worker.gpu.spec_decode.verification_plan import (
        StepVerificationPlan,
    )

    class _StubEv:
        def query(self) -> bool:
            return False

        def record(self) -> None:
            pass

    # Post-step draft_ctx_lens advances by num_non_draft tokens in
    # bind_live_proposal_plan and records decoupled pred_draft_base/ctx_ms.
    surf = CostSurface2D(
        req_grid=np.array([1.0, 4.0]),
        token_grid=np.array([1.0, 16.0]),
        base_grid_ms=np.array([[1.0, 2.0], [2.0, 4.0]]),
        ref_context_len=64.0,
        ctx_slope_per_req_tok_ms=0.0,
        draft_ctx_slope_per_req_tok_ms=1e-3,
        draft_active_ms=np.full(5, 1.0),
        draft_chain_ms=np.full(5, 1.0),
        draft_skip_ms=np.full(5, 0.0),
        cudagraph_limit=16,
    )
    with _make_cpu_av_manager(max_num_reqs=4, chain_num_drafts=4) as mgr:
        mgr._cost_surface = surf
        slot = _LiveTimingSlot(
            verify_start=_StubEv(),  # type: ignore[arg-type]
            verify_end=_StubEv(),  # type: ignore[arg-type]
            commit_start=_StubEv(),  # type: ignore[arg-type]
            commit_end=_StubEv(),  # type: ignore[arg-type]
            draft_start=_StubEv(),  # type: ignore[arg-type]
            draft_end=_StubEv(),  # type: ignore[arg-type]
            actual_commit_tokens_cpu=torch.zeros(1, dtype=torch.int32),
        )
        mgr._active_live_slot = slot
        batch = SimpleNamespace(
            num_reqs=1,
            num_computed_tokens_np=np.array([64], dtype=np.int32),
            num_scheduled_tokens=np.array([104], dtype=np.int32),
            num_draft_tokens_per_req=np.array([4], dtype=np.int32),
            prefill_len_np=np.array([16], dtype=np.int32),
            has_prefill=False,
        )
        plan = StepVerificationPlan(
            verify_layout=VerifyLayout.ORDINARY_CHAIN,
            proposal_mode=ProposalMode.CHAIN,
            proposal_width=4,
        )
        mgr.bind_live_proposal_plan(
            plan,
            input_batch=batch,  # type: ignore[arg-type]
            scheduler_skip_drafts=False,
            num_spec_tokens_to_schedule=4,
        )
        # num_non_draft = 104 - 4 = 100 -> draft_ctx_lens = 164 -> delta = 100
        assert slot.pred_draft_base_ms == pytest.approx(1.0, abs=1e-5)
        assert slot.pred_draft_ctx_ms == pytest.approx(0.1, abs=1e-5)
        assert slot.pred_draft_ms == pytest.approx(1.1, abs=1e-5)

    # Forced VLLM_SPEC_DECODE_MODE=skip must fail closed when
    # supports_skip_drafts=False.
    with (
        mock.patch.object(envs, "VLLM_SPEC_DECODE_MODE", "skip"),
        pytest.raises(ValueError, match="VLLM_SPEC_DECODE_MODE"),
        _make_cpu_av_manager(supports_skip_drafts=False),
    ):
        pass


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_refit_kernel_preserves_idle_bank_and_relaxes_active_censored_cell():
    """_refit_kernel decays censored cells (n == 0) only on banks with
    observations this round (total_n > 0), leaving idle temperature banks intact."""
    from vllm.v1.worker.gpu.spec_decode.acceptance_estimator import (
        OnlineAcceptanceEstimator,
    )

    device = torch.device("cuda")
    est = OnlineAcceptanceEstimator(
        max_num_reqs=4,
        num_speculative_steps=2,
        device=device,
        num_banks=2,
        use_trust_region=True,
    )
    est.intercepts.copy_(torch.tensor([-2.0, -2.0, -2.0, -2.0], device=device))
    # Bank 0: cell 0 observed (n=5), cell 1 censored (n=0) -> cell 1 relaxes *0.98.
    # Bank 1: both cells idle (n=0, total_n=0) -> both cells stay exact -2.0.
    est.counts.copy_(torch.tensor([5.0, 0.0, 0.0, 0.0], device=device))
    est.info.zero_()
    est.grad.zero_()
    est._refit()
    got = est.intercepts.cpu().tolist()
    assert got[1] == pytest.approx(-2.0 * 0.98, abs=1e-5)
    assert got[2] == pytest.approx(-2.0, abs=1e-6)
    assert got[3] == pytest.approx(-2.0, abs=1e-6)


def test_per_bank_warmup_straggler_ema_and_steady_regime_shift():
    """Verify per-bank independent warmup, sample-count EMA resistance to
    draining B=1 stragglers, and probe_interval reset after steady regimes."""
    # Bank 0 consuming all WARMUP_REFITS must not starve Bank 1 warmup.
    est = OnlineAcceptanceEstimator(
        max_num_reqs=4,
        num_speculative_steps=2,
        device=torch.device("cpu"),
        num_banks=2,
        num_cells=4,
        is_tree=True,
    )
    refit_calls = 0

    def _fake_refit() -> None:
        nonlocal refit_calls
        refit_calls += 1

    est._refit = _fake_refit  # type: ignore[method-assign]
    # Exhaust Bank 0's 3 warmup refits.
    for _ in range(3):
        assert est._maybe_refit(use_warmup=True, num_reqs=64, bank_obs_counts=(64, 0))
        for _ in range(OnlineAcceptanceEstimator.WARMUP_REFIT_INTERVAL - 1):
            est._maybe_refit(use_warmup=True, num_reqs=1, bank_obs_counts=(1, 0))
    assert est._bank_refits[0] >= OnlineAcceptanceEstimator.WARMUP_REFITS
    assert est._bank_refits[1] == 0
    # Bank 1 arrives for the first time with >= 8 obs -> immediate warmup refit!
    before = refit_calls
    assert est._maybe_refit(use_warmup=True, num_reqs=64, bank_obs_counts=(0, 64))
    assert refit_calls == before + 1
    assert est._bank_refits[1] == 1

    # 10 draining B=1 straggler steps must not erase a B=64 population EMA.
    with _make_cpu_av_manager(supports_skip_drafts=True) as mgr:
        cold = np.full(4, 0.5, dtype=np.float32)
        pop = np.full((64, 4), 0.8, dtype=np.float32)
        v_pop = np.ones((64, 4), dtype=bool)
        _, ema, cnt, seq = mgr._update_survival_ema_and_blend(
            pop, v_pop, v_pop, 64, None, None, 0, 1, cold
        )
        assert ema is not None and ema[0] == pytest.approx(0.8, abs=1e-5)
        straggler = np.full((1, 4), 0.2, dtype=np.float32)
        v_one = np.ones((1, 4), dtype=bool)
        for s in range(2, 12):
            _, ema, cnt, seq = mgr._update_survival_ema_and_blend(
                straggler, v_one, v_one, 1, ema, cnt, seq, s, cold
            )
        assert ema is not None and float(ema[0]) > 0.70
        # Fresh B=64 batch at 0.3 adapts immediately (>70% weight on step 1).
        fresh = np.full((64, 4), 0.3, dtype=np.float32)
        _, ema, cnt, seq = mgr._update_survival_ema_and_blend(
            fresh, v_pop, v_pop, 64, ema, cnt, seq, 12, cold
        )
        assert ema is not None and float(ema[0]) < 0.45

    # Returning to prev_incumbent after >=32 steady steps resets probe_interval.
    steady_state = ModePolicyState(
        incumbent=ProposalMode.CHAIN,
        prev_incumbent=ProposalMode.TREE,
        steps_in_incumbent=DEFAULT_PROBE_INTERVAL_MIN,
        probe_interval=128,
    )
    f_tree = DPModeForecast(
        is_active_demand=1,
        legal_mode_mask=ALL_MODES_MASK,
        y_skip_bits=DPModeForecast.encode_y(1.0),
        y_chain_bits=DPModeForecast.encode_y(2.0),
        y_tree_bits=DPModeForecast.encode_y(2.5),
        w_skip_bits=DPModeForecast.encode_w(1.0),
        w_chain_bits=DPModeForecast.encode_w(1.0),
        w_tree_bits=DPModeForecast.encode_w(1.0),
    )
    for _ in range(DEFAULT_SWITCH_ENTER_STREAK):
        m, _ = resolve_dp_mode_consensus([f_tree], steady_state)
    assert m == ProposalMode.TREE
    assert steady_state.probe_interval == DEFAULT_PROBE_INTERVAL_MIN


def test_l1_probe_buckets_geometric_coverage_tree_and_chain():
    """L1 context probe bucket selection covers powers of 2 and 1.5x geometric
    buckets for both tree and chain verification modes."""
    from vllm.v1.worker.gpu.spec_decode.adaptive_mode_policy import (
        emit_chain_l1_probes,
        select_l1_probe_buckets,
    )

    caps = [
        1,
        2,
        4,
        8,
        12,
        16,
        24,
        32,
        40,
        48,
        56,
        64,
        80,
        96,
        128,
        192,
        256,
        512,
    ]
    graphs = [(c, [(1, c, c)]) for c in caps]
    selected = select_l1_probe_buckets(graphs, decode_width=6)
    expected = {1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 512}
    assert expected.issubset(selected), (expected - selected, sorted(selected))

    emitted: list[int] = []

    def _emit(t, b, ctx, replays, **kw):
        if ctx > 64:
            emitted.append(t)
        return iter(())

    list(
        emit_chain_l1_probes(
            max_num_reqs=128,
            max_num_tokens=2048,
            chain_width=7,
            l0=64,
            l_mid=64,
            l1=8192,
            l1_serial=8192,
            capture_sizes=caps,
            replays=1,
            max_query_len_fn=lambda b, ctx: 7,
            emit_once=_emit,
        )
    )
    for cap in (8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 512):
        assert any(cap - 7 < t <= cap for t in emitted), (cap, sorted(set(emitted)))


def test_base_speculator_does_not_shadow_attn_groups_list_default():
    """BaseSpeculator must not define a tuple `attn_groups` default that breaks
    upstream `list + getattr(speculator, 'attn_groups', [])` concatenation."""
    from vllm.v1.worker.gpu.spec_decode.speculator import BaseSpeculator

    assert not hasattr(BaseSpeculator, "attn_groups")
    assert [] + getattr(BaseSpeculator, "attn_groups", []) == []


def test_async_chain_and_zero_verify_tight_ub_and_full_cg_max_query_len(
    monkeypatch,
):
    """Under AsyncScheduler (raw width 1 + N_tree = 16), ORDINARY_CHAIN (K=6)
    and ORDINARY_ZERO (G=0) must use batch_desc.max_query_len (7) on FULL graph
    replay (preserving FA3 tile-scheduler capture parity) and tight_scheduled_ub
    (<= 7 or 1) on eager/piecewise steps (preserving Triton 3D split-KV and
    tight seq_lens_cpu_upper_bound)."""
    from vllm.v1.worker.gpu.spec_decode import adaptive_verification as av_mod

    monkeypatch.setattr(
        av_mod,
        "async_tensor_h2d",
        lambda array, *, out: out.copy_(torch.from_numpy(array)),
    )
    with _make_cpu_av_manager(
        max_num_reqs=4,
        max_num_batched_tokens=128,
        num_speculative_steps=15,
        num_computed_tokens_np=np.array([100, 200, 64, 64], dtype=np.int32),
        prefill_len_np=np.array([16, 16, 16, 16], dtype=np.int32),
        is_tree_mode=True,
        supports_chain_mode=True,
        chain_num_drafts=6,
    ) as mgr:
        mgr.cost_tables = (
            np.zeros(5, dtype=np.float64),
            np.linspace(1.0, 2.0, 65, dtype=np.float64),
        )
        assert mgr._chain_ring is not None
        for slot in mgr._chain_ring.stale_confidences:
            slot.np[:, :] = 0.9
        for obs in mgr._chain_ring.stale_observed:
            obs[:] = True
        mgr._chain_ring.stale_synced = [True] * len(mgr._chain_ring.stale_confidences)
        mgr._chain_ring.stale_write_seq = [1] + [0] * (
            len(mgr._chain_ring.stale_confidences) - 1
        )
        mgr._chain_ring.stale_seq_counter = 1

        slots = np.array([0, 1], dtype=np.intp)
        mgr._slot_ledger.publish(
            slots, 1, ProposalMode.CHAIN, np.array([6, 6], dtype=np.int32)
        )

        # AsyncScheduler schedules 16 tokens (15 placeholder drafts) per row.
        sched = np.array([16, 16], dtype=np.int32)
        raw_drafts = np.array([15, 15], dtype=np.int32)
        tot = mgr.get_num_tokens(sched, raw_drafts, slots, decode_graph_eligible=True)
        assert tot == 14  # 2 base + 12 eligible chain drafts (6 per req)
        assert mgr.pending_verify_layout == VerifyLayout.ORDINARY_CHAIN
        cu_in = np.array([0, 16, 32], dtype=np.int32)
        mgr.compact_batch(raw_drafts, sched, cu_in)
        mgr.reallocate_drafts(
            torch.tensor([0, 1], dtype=torch.int64),
            cu_num_logits=torch.from_numpy(cu_in),
        )
        assert mgr.last_per_req_draft_ub is not None
        assert mgr.last_per_req_draft_ub.tolist() == [6, 6]
        tight_ub = sched - raw_drafts + mgr.last_per_req_draft_ub
        assert tight_ub.tolist() == [7, 7]
        assert (np.array([100, 200], dtype=np.int32) + tight_ub).tolist() == [107, 207]

        full_ord_desc = SimpleNamespace(cg_mode=CUDAGraphMode.FULL, max_query_len=7)
        pw_desc = SimpleNamespace(cg_mode=CUDAGraphMode.PIECEWISE, max_query_len=None)
        assert (
            full_ord_desc.max_query_len
            if full_ord_desc.cg_mode == CUDAGraphMode.FULL
            and full_ord_desc.max_query_len is not None
            else int(tight_ub.max())
        ) == 7
        assert (
            pw_desc.max_query_len
            if pw_desc.cg_mode == CUDAGraphMode.FULL
            and pw_desc.max_query_len is not None
            else int(tight_ub.max())
        ) == 7

        # ORDINARY_ZERO (SKIP ledger): FULL ordinary replay still receives 7
        # (matching captured FA3 scheduler_metadata), while eager receives 1.
        mgr._slot_ledger.publish(
            slots, 2, ProposalMode.SKIP, np.array([0, 0], dtype=np.int32)
        )
        assert (
            mgr.get_num_tokens(sched, raw_drafts, slots, decode_graph_eligible=True)
            == 2
        )
        assert mgr.pending_verify_layout == VerifyLayout.ORDINARY_ZERO
        mgr.compact_batch(raw_drafts, sched, cu_in)
        mgr.reallocate_drafts(
            torch.tensor([0, 1], dtype=torch.int64),
            cu_num_logits=torch.from_numpy(cu_in),
        )
        assert mgr.last_per_req_draft_ub.tolist() == [0, 0]
        tight_zero = sched - raw_drafts + mgr.last_per_req_draft_ub
        assert tight_zero.tolist() == [1, 1]
        assert (
            full_ord_desc.max_query_len
            if full_ord_desc.cg_mode == CUDAGraphMode.FULL
            and full_ord_desc.max_query_len is not None
            else int(tight_zero.max())
        ) == 7
        assert (
            pw_desc.max_query_len
            if pw_desc.cg_mode == CUDAGraphMode.FULL
            and pw_desc.max_query_len is not None
            else int(tight_zero.max())
        ) == 1


def test_continuing_prefill_with_placeholder_drafts_excluded_from_sampling_masks(
    monkeypatch,
):
    """Continuing prefill chunks whose stripped placeholder drafts would push
    num_computed + raw num_scheduled_tokens >= prefill_len must be excluded from
    early-exit budgets, skip sampling masks, and confidence observation rings."""
    from vllm.v1.worker.gpu.spec_decode import adaptive_verification as av_mod

    class _DummyStreamCtx:
        def __enter__(self):
            return None

        def __exit__(self, *args):
            return False

    from vllm.v1.worker.gpu.spec_decode import adaptive_mode_policy as amp_mod

    monkeypatch.setattr(av_mod, "stream", lambda *args: _DummyStreamCtx())
    monkeypatch.setattr(amp_mod, "stream", lambda *args: _DummyStreamCtx())
    monkeypatch.setattr(
        torch.accelerator,
        "current_stream",
        lambda *args: SimpleNamespace(wait_stream=lambda *a: None),
    )

    with _make_cpu_av_manager(
        max_num_reqs=4,
        max_num_batched_tokens=128,
        num_speculative_steps=15,
        num_computed_tokens_np=np.array([32, 10, 0, 0], dtype=np.int32),
        prefill_len_np=np.array([16, 20, 1, 1], dtype=np.int32),
        is_tree_mode=True,
        supports_chain_mode=True,
        chain_num_drafts=6,
        supports_skip_drafts=True,
    ) as mgr:
        mgr.cost_tables = (
            np.zeros(5, dtype=np.float64),
            np.linspace(1.0, 4.0, 65, dtype=np.float64),
        )
        mgr._copy_stream = SimpleNamespace(wait_stream=lambda *a: None)  # type: ignore[assignment]
        assert mgr._chain_ring is not None

        recorded_ee: list[tuple[float, int]] = []
        mgr._early_exit = SimpleNamespace(  # type: ignore[assignment]
            set_stop_params=lambda thr, bud: recorded_ee.append((thr, bud)),
            num_drafted_per_req=torch.full((4,), 15, dtype=torch.int32),
        )
        # Row 0: decode (32 >= 16, non_draft=1, drafts=15 -> raw sched=16).
        # Row 1: continuing prefill (10 + 4 = 14 < 20, but raw 10 + 19 = 29 >= 20!).
        ib = SimpleNamespace(
            num_reqs=2,
            has_prefill=True,
            idx_mapping=torch.tensor([0, 1], dtype=torch.int64),
            idx_mapping_np=np.array([0, 1], dtype=np.intp),
            num_computed_tokens_np=np.array([32, 10], dtype=np.int32),
            prefill_len_np=np.array([16, 20], dtype=np.int32),
            num_scheduled_tokens=np.array([16, 19], dtype=np.int32),
            num_draft_tokens_per_req=np.array([15, 15], dtype=np.int32),
            num_tokens=20,
        )
        mgr._refresh_early_exit_params(
            ib,  # type: ignore[arg-type]
            scheduler_skip_drafts=False,
            av_skip_drafts=False,
            num_spec_tokens_to_schedule=15,
        )
        # Only row 0 samples (1 * 15 = 15), NOT 2 * 15 = 30.
        assert recorded_ee[-1] == (0.0, 15)

        recorded_ee.clear()
        desc = SimpleNamespace(
            cg_mode=CUDAGraphMode.NONE,
            max_query_len=None,
            num_tokens=20,
        )
        mgr.on_step_start(
            ib,  # type: ignore[arg-type]
            desc,  # type: ignore[arg-type]
            None,
            scheduler_skip_drafts=False,
            num_spec_tokens_to_schedule=15,
        )
        assert recorded_ee[-1] == (0.0, 15)

        # record_confidences in both TREE and CHAIN must only mark slot 0 observed.
        mgr._early_exit = None
        dummy_ev = SimpleNamespace(record=lambda *a: None, query=lambda: True)
        mgr._copy_events = [dummy_ev for _ in mgr._stale_confidences]  # type: ignore[assignment]
        mgr._chain_ring.copy_events = [  # type: ignore[assignment]
            dummy_ev for _ in mgr._chain_ring.stale_confidences
        ]
        confs_gpu = torch.full((2, 15), 0.7, dtype=torch.float32)
        mgr.record_confidences(
            confs_gpu,
            ib,  # type: ignore[arg-type]
            proposal_mode=ProposalMode.TREE,
        )
        assert bool(mgr._gpu_confidence_observed[0]) is True
        assert bool(mgr._gpu_confidence_observed[1]) is False
        mgr.record_confidences(
            confs_gpu,
            ib,  # type: ignore[arg-type]
            proposal_mode=ProposalMode.CHAIN,
        )
        assert bool(mgr._chain_ring.gpu_observed[0]) is True
        assert bool(mgr._chain_ring.gpu_observed[1]) is False


def test_precision_shrinkage_fresh_probe_preserved_and_greedy_b8_no_chain_inflation():
    """Verify:
    1. Precision shrinkage (1 pseudo-obs) in `fill_unobserved_survival` + non-tree
       ordinary CHAIN `dp_size > 1` `np.cumprod` guard.
    2. Freshly probed `tree_surv_obs` / `chain_surv_obs` is NEVER overwritten by a
       counterfactual estimate.
    3. Greedy `T=0` `B=8` batch NEVER inflates `Y_chain` toward multi-branch
       `Y_tree` (both when freshly probed and when stale).
    4. Consecutive `SKIP` steps do not evict `MODE_BIT_SKIP`, and `on_dp_reconfigured`
       resets scalar mode-round counters cleanly.
    """
    from vllm.v1.worker.gpu.spec_decode.adaptive_mode_policy import (
        fill_unobserved_survival,
    )
    from vllm.v1.worker.gpu.spec_decode.cost_surface import ChainVerifySurface

    # 1. Precision shrinkage: 1 straggler shrinks 50/50 toward prior instead of
    #    overwriting an entire fresh batch.
    raw = np.array([[0.2, 0.1], [0.0, 0.0], [0.0, 0.0]], dtype=np.float32)
    obs = np.array([True, False, False], dtype=bool)
    ema = np.array([0.8, 0.6], dtype=np.float32)
    filled, n_obs = fill_unobserved_survival(
        raw, obs, ema, np.array([0.8, 0.64], dtype=np.float32), monotone=True
    )
    assert n_obs == 1
    assert float(filled[1, 0]) == pytest.approx(0.5, abs=1e-5)
    assert float(filled[1, 1]) == pytest.approx(0.35, abs=1e-5)

    # Non-tree ordinary CHAIN DP>1 unified forecast applies cumprod to conditional
    # confidences (matching admission's survival definition).
    with _make_cpu_av_manager(
        max_num_reqs=4,
        max_num_batched_tokens=64,
        num_speculative_steps=4,
        is_tree_mode=False,
        supports_chain_mode=False,
        dp_size=2,
    ) as lin_mgr:
        lin_mgr._stale_confidences[0].np[0] = np.array(
            [0.5, 0.5, 0.5, 0.5], dtype=np.float32
        )
        lin_mgr._stale_observed[0][0] = True
        lin_mgr._stale_write_seq[0] = 1
        lin_mgr._stale_seq_counter = 1
        surv, n_obs_lin = lin_mgr._get_mode_survival_matrix(
            np.array([0], dtype=np.intp), ProposalMode.CHAIN, 4
        )
        assert n_obs_lin == 1
        assert surv[0].tolist() == pytest.approx([0.5, 0.25, 0.125, 0.0625])

    # 2 & 3. Freshly probed observations are never overwritten, and a greedy
    #        T=0 B=8 batch never inflates Y_chain toward multi-branch Y_tree.
    req_grid = np.array([1.0, 8.0], dtype=np.float64)
    tok_grid = np.array([1.0, 8.0, 64.0, 128.0], dtype=np.float64)
    v_grid = np.full((2, 4), 5.0, dtype=np.float64)
    surf = CostSurface2D(
        req_grid=req_grid,
        token_grid=tok_grid,
        base_grid_ms=v_grid,
        chain_verify=ChainVerifySurface(
            base_grid=(req_grid, tok_grid, v_grid, 0.0),
            eager_grid=(req_grid, tok_grid, v_grid, 0.0),
            ref_context_len=64.0,
            ctx_slope_per_req_tok_ms=0.0,
        ),
        ref_context_len=64.0,
        ctx_slope_per_req_tok_ms=0.0,
        draft_active_ms=np.full(9, 1.5, dtype=np.float64),
        draft_chain_ms=np.full(9, 1.4, dtype=np.float64),
        draft_skip_ms=np.full(9, 0.2, dtype=np.float64),
        cudagraph_limit=128,
    )
    with _make_cpu_av_manager(
        max_num_reqs=8,
        max_num_batched_tokens=256,
        num_speculative_steps=15,
        chain_num_drafts=7,
    ) as mgr:
        assert mgr._chain_ring is not None
        mgr._cost_surface = surf
        mgr.cost_tables = (surf.draft_active_ms, np.full(257, 5.0, dtype=np.float64))

        # Multi-branch TREE arrival probabilities across 15 nodes (high sum ~5.6/req)
        # vs single-path greedy CHAIN survival across 7 steps (sum ~1.95/req).
        tree_row = np.array(
            [
                0.92,
                0.55,
                0.35,
                0.78,
                0.48,
                0.32,
                0.62,
                0.38,
                0.25,
                0.42,
                0.22,
                0.14,
                0.10,
                0.06,
                0.03,
            ],
            dtype=np.float32,
        )
        chain_probed_row = np.array(
            [0.92, 0.50, 0.26, 0.14, 0.07, 0.04, 0.02], dtype=np.float32
        )
        slots = np.arange(8, dtype=np.intp)
        for s in range(8):
            scale = 1.0 - 0.02 * s
            mgr._stale_confidences[0].np[s] = tree_row * scale
            mgr._stale_observed[0][s] = True
            mgr._chain_ring.stale_confidences[0].np[s] = chain_probed_row * scale
            mgr._chain_ring.stale_observed[0][s] = True
        mgr._stale_write_seq[0] = 1
        mgr._stale_seq_counter = 1
        mgr._chain_ring.stale_write_seq[0] = 1
        mgr._chain_ring.stale_seq_counter = 1
        mgr._chain_mean_survival_ema = np.array(
            [0.88, 0.45, 0.22, 0.11, 0.05, 0.02, 0.01], dtype=np.float32
        )
        mgr._mean_survival_ema = tree_row.copy()

        # Both TREE (round 10) and freshly probed CHAIN (round 11) are fresh.
        mgr._draft_step_seq = 12
        mgr._last_tree_draft_round = 12
        mgr._last_chain_draft_round = 11
        mgr._mode_policy_state.incumbent = ProposalMode.TREE

        expected_y_tree = 8.0 + float(mgr._stale_confidences[0].np[:8].sum())
        expected_y_chain_fresh = 8.0 + float(
            mgr._chain_ring.stale_confidences[0].np[:8, :7].sum()
        )
        fc_fresh = mgr.prepare_mode_forecast(
            num_reqs=8,
            slots=slots,
            num_non_draft_tokens=np.ones(8, dtype=np.int32),
            ctx_lens_np=np.full(8, 64, dtype=np.int32),
            prefill_lens_np=np.full(8, 16, dtype=np.int32),
            scheduler_skip_drafts=False,
            num_spec_tokens_to_schedule=15,
        )
        # Freshly probed CHAIN & TREE yields match exact probed matrices.
        assert fc_fresh.y_for(ProposalMode.TREE) == pytest.approx(
            expected_y_tree, rel=1e-4
        )
        assert fc_fresh.y_for(ProposalMode.CHAIN) == pytest.approx(
            expected_y_chain_fresh, rel=1e-4
        )
        assert (
            fc_fresh.y_for(ProposalMode.CHAIN)
            < fc_fresh.y_for(ProposalMode.TREE) - 20.0
        )

        # Advance active TREE rounds past _MAX_MODE_OBS_AGE so CHAIN probe ages out:
        # stale CHAIN falls back to _chain_mean_survival_ema + mean-preserving
        # dispersion transfer and STILL never inflates toward multi-branch Y_tree!
        mgr._draft_step_seq = 30
        mgr._last_tree_draft_round = 30
        expected_y_chain_ema = 8.0 + 8.0 * float(mgr._chain_mean_survival_ema.sum())
        fc_stale = mgr.prepare_mode_forecast(
            num_reqs=8,
            slots=slots,
            num_non_draft_tokens=np.ones(8, dtype=np.int32),
            ctx_lens_np=np.full(8, 64, dtype=np.int32),
            prefill_lens_np=np.full(8, 16, dtype=np.int32),
            scheduler_skip_drafts=False,
            num_spec_tokens_to_schedule=15,
        )
        assert fc_stale.y_for(ProposalMode.CHAIN) == pytest.approx(
            expected_y_chain_ema, rel=1e-4
        )
        assert (
            fc_stale.y_for(ProposalMode.CHAIN)
            < fc_stale.y_for(ProposalMode.TREE) - 20.0
        )

        # 4. Consecutive SKIP steps do not advance _draft_step_seq or strip SKIP.
        mgr._mode_policy_state.incumbent = ProposalMode.SKIP
        mgr._mode_policy_state.serving_round = 100
        fc_skip = mgr.prepare_mode_forecast(
            num_reqs=8,
            slots=slots,
            num_non_draft_tokens=np.ones(8, dtype=np.int32),
            ctx_lens_np=np.full(8, 64, dtype=np.int32),
            prefill_lens_np=np.full(8, 16, dtype=np.int32),
            scheduler_skip_drafts=False,
            num_spec_tokens_to_schedule=15,
        )
        assert fc_skip.legal_mode_mask & MODE_BIT_SKIP

        mgr.on_dp_reconfigured(2)
        assert mgr._draft_step_seq == 0
        assert mgr._last_tree_draft_round == 0
        assert mgr._last_chain_draft_round == 0


def test_illegal_incumbent_adopts_best_rate_mode():
    """When incumbent becomes illegal (e.g. SKIP stripped on cold prompts),
    resolve_dp_mode_consensus adopts the highest-rate legal mode instead of
    blindly jumping to legal_modes[0] (TREE)."""
    st = ModePolicyState(incumbent=ProposalMode.SKIP)
    f_chain_best = DPModeForecast(
        is_active_demand=1,
        legal_mode_mask=MODE_BIT_TREE | MODE_BIT_CHAIN,
        y_skip_bits=DPModeForecast.encode_y(1.0),
        y_chain_bits=DPModeForecast.encode_y(3.0),
        y_tree_bits=DPModeForecast.encode_y(3.1),
        w_skip_bits=DPModeForecast.encode_w(1.0),
        w_chain_bits=DPModeForecast.encode_w(1.0),
        w_tree_bits=DPModeForecast.encode_w(1.2),
    )
    agreed, probe = resolve_dp_mode_consensus([f_chain_best], st)
    assert agreed == ProposalMode.CHAIN and probe is None
    assert st.incumbent == ProposalMode.CHAIN

    # Exact tie still prefers TREE > CHAIN.
    st_tie = ModePolicyState(incumbent=ProposalMode.SKIP)
    f_tie = DPModeForecast(
        is_active_demand=1,
        legal_mode_mask=MODE_BIT_TREE | MODE_BIT_CHAIN,
        y_skip_bits=DPModeForecast.encode_y(1.0),
        y_chain_bits=DPModeForecast.encode_y(3.0),
        y_tree_bits=DPModeForecast.encode_y(3.0),
        w_skip_bits=DPModeForecast.encode_w(1.0),
        w_chain_bits=DPModeForecast.encode_w(1.0),
        w_tree_bits=DPModeForecast.encode_w(1.0),
    )
    agreed_tie, _ = resolve_dp_mode_consensus([f_tie], st_tie)
    assert agreed_tie == ProposalMode.TREE


def test_untimed_skip_rejects_inflated_kvc_and_allows_competitive_skip_timing():
    """Verify:
    1. Active TREE/CHAIN unvisited eager/full kappas inherit sibling drift and
       seed first-timed transitions cleanly.
    2. Untimed SKIP (`not _zero_full_timed`) NEVER inherits inflated `kvc > 1.0`
       or `kd > 1.0` (preventing `rs` depression at `c256_fixed`).
    3. Competitive untimed SKIP emits a 1-step timing probe (`probe_hold_steps == 0`)
       once past `_LIVE_EMA_WARMUP_STEPS` so `kvz` calibration is never starved.
    """
    from vllm.v1.worker.gpu.spec_decode.cost_surface import ChainVerifySurface

    class _FakeEvent:
        def __init__(self, ms: float):
            self._ms = ms

        def query(self) -> bool:
            return True

        def elapsed_time(self, _end) -> float:
            return self._ms

    with _make_cpu_av_manager(
        max_num_reqs=4, num_speculative_steps=6, chain_num_drafts=4
    ) as mgr:
        mgr._tree_full_timed = True
        mgr._kappa_verify = 1.30
        mgr._kappa_ctx = 1.20
        mgr._chain_full_timed = True
        mgr._kappa_verify_chain = 1.35
        mgr._tree_draft_timed = True
        mgr._kappa_draft = 1.15
        mgr._chain_draft_timed = True
        mgr._kappa_draft_chain = 1.25

        # Active TREE unvisited eager inherits timed FULL drift.
        _, _, kve, kce, _, _, _ = mgr._resolve_kappas(
            VerifyLayout.TREE, ProposalMode.TREE, True
        )
        assert kve == pytest.approx(1.30)
        assert kce == pytest.approx(1.20)

        # Untimed SKIP (ORDINARY_ZERO) MUST stay capped at 1.0 (not 1.35 / 1.25)!
        kvz_untimed, _, _, _, _, _, kds_untimed = mgr._resolve_kappas(
            VerifyLayout.ORDINARY_ZERO, ProposalMode.SKIP, True
        )
        assert kvz_untimed == pytest.approx(1.0)
        assert kds_untimed == pytest.approx(1.0)

        # Sub-unit drift (< 1.0) still passes through min(1.0, chain_v_full).
        mgr._kappa_verify_chain = 0.90
        kvz_fast, _, _, _, _, _, _ = mgr._resolve_kappas(
            VerifyLayout.ORDINARY_ZERO, ProposalMode.SKIP, True
        )
        assert kvz_fast == pytest.approx(0.90)
        mgr._kappa_verify_chain = 1.35

        # First-timed active ORDINARY_CHAIN with actual/pred = 1.45 seeds from
        # sibling 1.30 when untimed and moves UP (> 1.30).
        mgr._chain_full_timed = False
        mgr._kappa_verify_chain = 1.0
        mgr._live_step_count = 100
        slot_chain = SimpleNamespace(
            armed=True,
            commit_recorded=False,
            verify_recorded=True,
            verify_start=_FakeEvent(14.5),
            verify_end=_FakeEvent(0.0),
            commit_start=_FakeEvent(0.0),
            commit_end=_FakeEvent(0.0),
            draft_start=_FakeEvent(1.2),
            draft_end=_FakeEvent(0.0),
            verify_layout=VerifyLayout.ORDINARY_CHAIN,
            proposal_mode=ProposalMode.CHAIN,
            is_full_cudagraph=True,
            skipped_drafts=False,
            shortened_draft=False,
            pred_verify_ms=10.0,
            pred_verify_base_ms=10.0,
            pred_verify_ctx_ms=0.0,
            pred_draft_ms=1.0,
            pred_draft_base_ms=1.0,
            pred_draft_ctx_ms=0.0,
            commit_num_reqs=0,
            actual_commit_tokens_cpu=torch.zeros(1, dtype=torch.int32),
        )
        mgr._poll_live_timing_slot(slot_chain)  # type: ignore[arg-type]
        assert mgr._chain_full_timed is True
        assert mgr._kappa_verify_chain > 1.30

        # Competitive untimed SKIP requests a 1-step timing probe (`hold_steps == 0`).
        req_grid = np.array([1.0, 4.0], dtype=np.float64)
        tok_grid = np.array([1.0, 4.0, 16.0, 32.0], dtype=np.float64)
        v_grid = np.full((2, 4), 10.0, dtype=np.float64)
        mgr._cost_surface = CostSurface2D(
            req_grid=req_grid,
            token_grid=tok_grid,
            base_grid_ms=v_grid,
            chain_verify=ChainVerifySurface(
                base_grid=(req_grid, tok_grid, v_grid, 0.0),
                eager_grid=(req_grid, tok_grid, v_grid, 0.0),
                ref_context_len=64.0,
                ctx_slope_per_req_tok_ms=0.0,
            ),
            ref_context_len=64.0,
            ctx_slope_per_req_tok_ms=0.0,
            draft_active_ms=np.full(5, 3.0, dtype=np.float64),
            draft_chain_ms=np.full(5, 2.5, dtype=np.float64),
            draft_skip_ms=np.full(5, 0.2, dtype=np.float64),
            cudagraph_limit=32,
        )
        mgr.cost_tables = (
            mgr._cost_surface.draft_active_ms,
            np.full(65, 10.0, dtype=np.float64),
        )
        assert mgr._chain_ring is not None
        mgr._tree_graded = True
        mgr._chain_graded = True
        mgr._zero_full_timed = False
        mgr._mode_policy_state.incumbent = ProposalMode.CHAIN
        # Low acceptance so CHAIN rate (~4.8 / 16.0 = 0.30) and untimed SKIP rate
        # (4.0 / 10.2 = 0.39 -> or moderate acceptance where SKIP is within 15%)
        # is competitive without immediately clearing hysteresis.
        for s in range(4):
            mgr._stale_confidences[0].np[s] = np.array(
                [0.20, 0.10, 0.05, 0.02, 0.01, 0.01], dtype=np.float32
            )
            mgr._stale_observed[0][s] = True
            mgr._chain_ring.stale_confidences[0].np[s] = np.array(
                [0.45, 0.15, 0.05, 0.02], dtype=np.float32
            )
            mgr._chain_ring.stale_observed[0][s] = True
        mgr._stale_write_seq[0] = 1
        mgr._stale_seq_counter = 1
        mgr._chain_ring.stale_write_seq[0] = 1
        mgr._chain_ring.stale_seq_counter = 1

        fc_comp = mgr.prepare_mode_forecast(
            num_reqs=4,
            slots=np.arange(4, dtype=np.intp),
            num_non_draft_tokens=np.ones(4, dtype=np.int32),
            ctx_lens_np=np.full(4, 64, dtype=np.int32),
            prefill_lens_np=np.full(4, 16, dtype=np.int32),
            scheduler_skip_drafts=False,
            num_spec_tokens_to_schedule=6,
        )
        assert fc_comp.probe_request == int(ProposalMode.SKIP)
        agreed_p, probe_p = resolve_dp_mode_consensus([fc_comp], mgr._mode_policy_state)
        assert agreed_p == ProposalMode.SKIP and probe_p == ProposalMode.SKIP
        # 1-step timing probe: probe_hold_steps MUST be 0 (not 1).
        assert mgr._mode_policy_state.probe_hold_steps == 0


def test_tree_eager_l1_probes():
    """batches_to_profile emits matched eager TREE L0/L1 pairs with b_hi < T."""
    with _make_cpu_av_manager(
        max_num_reqs=128,
        max_num_batched_tokens=2048,
        num_speculative_steps=15,
        chain_num_drafts=7,
    ) as mgr:
        probes = list(
            mgr.batches_to_profile(
                [1, 8, 32, 64, 128, 256, 512], enable_skip_probes=True
            )
        )
    tree_eager_l0 = [
        (int(p["num_reqs"]), int(p["num_tokens"]))
        for p in probes
        if p.get("probe_proposal_mode") == ProposalMode.TREE
        and p["num_tokens"] > 512
        and p["context_len"] <= 64
    ]
    tree_eager_l1 = [
        (int(p["num_reqs"]), int(p["num_tokens"]))
        for p in probes
        if p.get("probe_proposal_mode") == ProposalMode.TREE
        and p["num_tokens"] == 513
        and p["context_len"] > 64
    ]
    assert all(b < t for b, t in tree_eager_l0)
    assert any(b == 64 and t == 513 for b, t in tree_eager_l0)
    assert len(tree_eager_l1) >= 1


def test_measured_prefill_tree_excess_routes_heavy_mixed_prefill_to_ordinary():
    """Matched eager B=1 prefill probes measure Triton-vs-native excess cost
    without distorting decode grids, routing heavy mixed prefill to ORDINARY."""
    from vllm.v1.worker.gpu.async_utils import StepTimingSample
    from vllm.v1.worker.gpu.spec_decode.cost_surface import build_cost_surface_2d

    with _make_cpu_av_manager(
        max_num_reqs=16,
        max_num_batched_tokens=2048,
        num_speculative_steps=15,
        chain_num_drafts=7,
    ) as mgr:
        probes = list(
            mgr.batches_to_profile(
                [1, 8, 64, 256, 512],
                enable_skip_probes=True,
                committed_kv_blocks=2048,
                kv_block_size=16,
                max_model_len=8192,
            )
        )
        pref_tree = [
            p
            for p in probes
            if p["num_reqs"] == 1
            and p["num_tokens"] > 512
            and p.get("probe_tree_verify") is True
        ]
        pref_ord = [
            p
            for p in probes
            if p["num_reqs"] == 1
            and p["num_tokens"] > 512
            and p.get("probe_tree_verify") is False
        ]
        assert pref_tree and pref_ord
        assert pref_tree[0]["num_tokens"] == pref_ord[0]["num_tokens"]

    # Build surface with matched eager B=1 prefill pair (T=2048: TREE=48ms, ORD=8ms).
    samples = [
        StepTimingSample(
            forward_ms=6.5,
            drafter_ms=1.8,
            num_target_tokens=16,
            num_reqs=1,
            full_cudagraph=True,
            context_len=64,
            tree_verify=True,
            proposal_mode=ProposalMode.TREE,
        ),
        StepTimingSample(
            forward_ms=7.5,
            drafter_ms=2.0,
            num_target_tokens=128,
            num_reqs=8,
            full_cudagraph=True,
            context_len=64,
            tree_verify=True,
            proposal_mode=ProposalMode.TREE,
        ),
        StepTimingSample(
            forward_ms=6.8,
            drafter_ms=1.8,
            num_target_tokens=64,
            num_reqs=8,
            full_cudagraph=True,
            context_len=64,
            tree_verify=False,
            proposal_mode=ProposalMode.CHAIN,
        ),
        StepTimingSample(
            forward_ms=6.4,
            drafter_ms=0.2,
            num_target_tokens=1,
            num_reqs=1,
            full_cudagraph=True,
            context_len=64,
            skip_drafts=True,
            tree_verify=False,
            proposal_mode=ProposalMode.SKIP,
        ),
        StepTimingSample(
            forward_ms=22.0,
            drafter_ms=4.0,
            num_target_tokens=1024,
            num_reqs=64,
            full_cudagraph=False,
            context_len=64,
            tree_verify=True,
            proposal_mode=ProposalMode.TREE,
        ),
        StepTimingSample(
            forward_ms=14.0,
            drafter_ms=3.4,
            num_target_tokens=512,
            num_reqs=64,
            full_cudagraph=False,
            context_len=64,
            tree_verify=False,
            proposal_mode=ProposalMode.CHAIN,
        ),
        # Matched eager B=1 prefill pair (must NOT pollute eager decode grid).
        StepTimingSample(
            forward_ms=48.0,
            drafter_ms=2.0,
            num_target_tokens=2048,
            num_reqs=1,
            full_cudagraph=False,
            context_len=64,
            tree_verify=True,
            proposal_mode=ProposalMode.TREE,
        ),
        StepTimingSample(
            forward_ms=8.0,
            drafter_ms=2.0,
            num_target_tokens=2048,
            num_reqs=1,
            full_cudagraph=False,
            context_len=64,
            tree_verify=False,
            proposal_mode=ProposalMode.TREE,
        ),
    ]
    surf = build_cost_surface_2d(
        samples,
        max_num_reqs=64,
        draft_active_table=np.full(65, 2.0, dtype=np.float64),
        cudagraph_limit=512,
        capture_sizes=[1, 8, 64, 128, 512],
    )
    assert surf is not None
    expected_rate = (48.0 - 8.0) / (2048.0 * (64.0 + 1024.0))
    assert surf.prefill_tree_excess_per_pair_ms == pytest.approx(
        expected_rate, rel=1e-5
    )
    # Pure decode (q == 1) pays zero prefill excess; heavy 8K chunk pays full excess.
    assert surf.estimate_prefill_tree_excess_ms(
        np.array([1, 1]), np.array([8192, 8192])
    ) == pytest.approx(0.0)
    heavy_excess = surf.estimate_prefill_tree_excess_ms(
        np.array([1, 2048]), np.array([8192, 4096])
    )
    assert heavy_excess > 100.0
    # Matched B=1 prefill probe must NOT appear in eager_base_grid's req_grid.
    assert surf.eager_base_grid is not None
    assert 1 not in set(surf.eager_base_grid[0].tolist())

    # CHAIN eager B=1 samples at T > cg_limit must NOT collide with matched
    # prefill probes, and SWA windows must bound prefill excess to the window.
    chain_collision_samples = [
        *samples,
        StepTimingSample(
            forward_ms=9.0,
            drafter_ms=2.0,
            num_target_tokens=600,
            num_reqs=1,
            full_cudagraph=False,
            context_len=64,
            tree_verify=False,
            proposal_mode=ProposalMode.CHAIN,
        ),
        StepTimingSample(
            forward_ms=12.0,
            drafter_ms=2.0,
            num_target_tokens=600,
            num_reqs=1,
            full_cudagraph=False,
            context_len=64,
            tree_verify=True,
            proposal_mode=ProposalMode.TREE,
        ),
    ]
    surf_swa = build_cost_surface_2d(
        chain_collision_samples,
        max_num_reqs=64,
        draft_active_table=np.full(65, 2.0, dtype=np.float64),
        cudagraph_limit=512,
        capture_sizes=[1, 8, 64, 128, 512],
        ctx_windows=((0.5, None), (0.5, 1024)),
    )
    assert surf_swa is not None
    assert surf_swa.chain_verify is not None
    assert surf_swa.chain_verify.eager_grid is not None
    assert 1 in set(surf_swa.chain_verify.eager_grid[0].tolist())
    # Pure SWA window W=1024 at ctx=4096 caps each token's attention pairs at W.
    surf_pure_swa = CostSurface2D(
        req_grid=surf.req_grid,
        token_grid=surf.token_grid,
        base_grid_ms=surf.base_grid_ms,
        ref_context_len=64.0,
        ctx_slope_per_req_tok_ms=0.0,
        draft_active_ms=surf.draft_active_ms,
        draft_skip_ms=surf.draft_skip_ms,
        cudagraph_limit=512,
        ctx_windows=((1.0, 1024),),
        prefill_tree_excess_per_pair_ms=1e-6,
    )
    assert surf_pure_swa.estimate_prefill_tree_excess_ms(
        np.array([2048]), np.array([4096])
    ) == pytest.approx(1e-6 * 2048.0 * 1024.0)


def test_completed_probe_snapshot_folds_ema_and_unstarves_fresh_batch():
    """Completed 1-step probe D2H updates mode EMA during forecast, and a fresh
    multi-request batch with zero alternative observations is not starved by a
    backed-off probe interval."""
    from vllm.v1.worker.gpu.spec_decode.adaptive_mode_policy import (
        AsyncChainConfidenceRing,
    )
    from vllm.v1.worker.gpu.spec_decode.adaptive_verification import (
        AdaptiveVerificationManager,
    )

    mgr = AdaptiveVerificationManager.__new__(AdaptiveVerificationManager)
    mgr._init_runtime_state(is_tp_rank_0=True, supports_skip_drafts=True)
    mgr.num_speculative_steps = 8
    mgr.chain_num_drafts = 4
    mgr.supports_chain_mode = True
    mgr._chain_cold_prior = np.array([0.8, 0.64, 0.512, 0.4096], dtype=np.float32)
    mgr._chain_ring = AsyncChainConfidenceRing(
        max_num_reqs=4,
        width=4,
        num_slots=1,
        device=torch.device("cpu"),
        cold_prior=mgr._chain_cold_prior,
    )
    # Seed stale low CHAIN EMA, then simulate a completed probe D2H snapshot
    # landing with seq=2 while TREE is incumbent.
    mgr._chain_mean_survival_ema = np.full(4, 0.1, dtype=np.float32)
    mgr._chain_mean_survival_ema_count = np.full(4, 4.0, dtype=np.float64)
    mgr._chain_mean_survival_ema_seq = 1
    mgr._chain_ring.last_completed_seq = 2
    mgr._chain_ring.last_completed_conf = np.full((4, 4), 0.85, dtype=np.float32)
    mgr._chain_ring.last_completed_obs = np.ones(4, dtype=np.bool_)

    slots = np.arange(4, dtype=np.intp)
    surv, n_obs = mgr._get_mode_survival_matrix(slots, ProposalMode.CHAIN, 4)
    assert n_obs == 4
    assert mgr._chain_mean_survival_ema_seq == 2
    assert float(mgr._chain_mean_survival_ema[0]) > 0.45
    assert float(surv[0, 0]) == pytest.approx(0.85, abs=1e-5)

    # Backed-off probe_interval=256 still triggers at DEFAULT_PROBE_INTERVAL_MIN
    # once a fresh batch requests calibration via probe_request.
    state = ModePolicyState(
        incumbent=ProposalMode.TREE,
        probe_interval=256,
        steps_in_incumbent=DEFAULT_PROBE_INTERVAL_MIN - 1,
        cold_probed_mask=MODE_BIT_CHAIN | MODE_BIT_TREE | MODE_BIT_SKIP,
    )
    f_fresh = DPModeForecast(
        is_active_demand=1,
        legal_mode_mask=ALL_MODES_MASK,
        y_skip_bits=DPModeForecast.encode_y(8.0),
        y_chain_bits=DPModeForecast.encode_y(24.0),
        y_tree_bits=DPModeForecast.encode_y(32.0),
        w_skip_bits=DPModeForecast.encode_w(10.0),
        w_chain_bits=DPModeForecast.encode_w(15.0),
        w_tree_bits=DPModeForecast.encode_w(16.0),
        probe_request=int(ProposalMode.CHAIN),
    )
    mode, probe = resolve_dp_mode_consensus([f_fresh], state)
    assert mode == ProposalMode.CHAIN and probe == ProposalMode.CHAIN


def test_run_chain_head_with_confidence_head_no_double_cumprod():
    """use_confidence_head=True writes exact single torch.cumprod(cond) into
    draft_token_confidence_probs[:B, :K_chain] without a second cumprod pass."""
    from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator
    from vllm.v1.worker.gpu.spec_decode.tree_core import TreeSpecConfig

    num_reqs, k_chain, n_tree, hidden, vocab = 2, 7, 15, 8, 16
    cond_expected = torch.tensor(
        [
            [0.8, 0.5, 0.5, 0.9, 0.7, 0.6, 0.5],
            [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3],
        ],
        dtype=torch.float32,
    )

    class _FakeEst:
        def predict_from_probs(
            self, probs, idx_mapping, out_cond, temperature, *, cumprod_out=None
        ):
            out_cond.copy_(cond_expected)
            if cumprod_out is not None:
                cumprod_out.copy_(torch.cumprod(cond_expected, dim=1))

    spec = DSparkSpeculator.__new__(DSparkSpeculator)
    spec.model = SimpleNamespace(
        compute_draft_logits=lambda h: torch.zeros((h.shape[0], vocab))
    )
    spec.tree_spec_config = TreeSpecConfig(
        tree_num_drafts=n_tree, beam_widths=(2, 2, 2, 2)
    )
    spec._num_draft_positions = k_chain
    spec.chain_num_drafts = k_chain
    spec.enable_adaptive_verification = True
    spec.use_confidence_head = True
    spec.chain_acceptance_estimator = _FakeEst()
    spec._chain_cond_probs = torch.zeros((num_reqs, k_chain), dtype=torch.float32)
    spec._shared_sample_hidden = torch.zeros((num_reqs * k_chain, hidden))
    spec.sample_idx_mapping = (
        torch.arange(num_reqs, dtype=torch.int64)
        .unsqueeze(1)
        .expand(num_reqs, k_chain)
        .reshape(-1)
    )
    spec.sample_pos = torch.arange(num_reqs * k_chain, dtype=torch.int64)
    spec._anchor_idx = torch.arange(num_reqs, dtype=torch.int64) * k_chain
    spec.input_buffers = SimpleNamespace(
        input_ids=torch.zeros((num_reqs * k_chain,), dtype=torch.int64)
    )
    spec.temperature = torch.zeros(num_reqs, dtype=torch.float32)
    spec.draft_tokens = torch.zeros((num_reqs, n_tree), dtype=torch.int64)
    spec.draft_token_confidence_probs = torch.full(
        (num_reqs, n_tree), -1.0, dtype=torch.float32
    )
    spec._sample_markov_chain = lambda *args, **kwargs: cond_expected.clone()

    spec._run_chain_head_from_staged(num_reqs)

    expected_cumprod = torch.cumprod(cond_expected, dim=1)
    assert torch.allclose(
        spec.draft_token_confidence_probs[:, :k_chain], expected_cumprod, atol=1e-6
    )
    assert torch.all(spec.draft_token_confidence_probs[:, k_chain:n_tree] == 0.0)


def test_policy_cold_target_ring_drop_ema_and_linear_cap():
    """Verify policy invariants: cold probe does not preempt active
    challenger, dropped ring copy preserves gpu_observed=False, narrow steps
    fold full snapshot into EMA, linear cap applies only to ORDINARY_CHAIN,
    and homogeneous bank count uses ceil(budget / max_k)."""
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu.spec_decode.adaptive_mode_policy import (
        AsyncChainConfidenceRing,
    )

    # 1) Cold target probe must not preempt an active SKIP challenger streak.
    state = ModePolicyState(
        incumbent=ProposalMode.TREE,
        challenger=ProposalMode.SKIP,
        challenger_streak=1,
        cold_probed_mask=MODE_BIT_TREE | MODE_BIT_SKIP,
    )
    f_skip_wins = DPModeForecast(
        is_active_demand=1,
        legal_mode_mask=ALL_MODES_MASK,
        y_skip_bits=DPModeForecast.encode_y(20.0),
        y_chain_bits=DPModeForecast.encode_y(18.0),
        y_tree_bits=DPModeForecast.encode_y(16.0),
        w_skip_bits=DPModeForecast.encode_w(10.0),
        w_chain_bits=DPModeForecast.encode_w(10.0),
        w_tree_bits=DPModeForecast.encode_w(10.0),
        probe_request=int(ProposalMode.CHAIN),
    )
    mode, probe = resolve_dp_mode_consensus(
        [f_skip_wins], state, hysteresis_bps=200, enter_streak=2
    )
    assert mode == ProposalMode.SKIP and probe is None

    # 2) Dropped ring copy (all slots in flight) must not mark gpu_observed.
    ring = AsyncChainConfidenceRing(
        max_num_reqs=4,
        width=4,
        num_slots=1,
        device=torch.device("cpu"),
        cold_prior=np.full(4, 0.5, dtype=np.float32),
    )
    ring.stale_synced[0] = False
    ring.copy_events[0] = SimpleNamespace(query=lambda: False)
    ring.record(
        torch.ones((4, 4), dtype=torch.float32),
        np.array([0, 1], dtype=np.intp),
        None,
        torch.device("cpu"),
    )
    assert not bool(ring.gpu_observed.any())

    # 3) Linear remaining-output cap applies to ORDINARY_CHAIN, never TREE.
    with _make_cpu_av_manager(
        max_num_reqs=4,
        num_speculative_steps=11,
        is_tree_mode=True,
        supports_chain_mode=True,
        chain_num_drafts=5,
    ) as mgr:
        mgr.req_states.prompt_len = SimpleNamespace(np=np.full(4, 10, dtype=np.int32))
        mgr.req_states.max_seq_len = np.full(4, 13, dtype=np.int32)
        mgr.req_states.min_num_output_tokens = np.zeros(4, dtype=np.int32)
        slots = np.array([0, 1], dtype=np.intp)
        is_decode = np.array([True, True], dtype=np.bool_)

        mgr._slot_ledger.publish(
            slots, 1, ProposalMode.CHAIN, np.full(len(slots), 5, dtype=np.int32)
        )
        chain_elig, chain_layout = mgr._resolve_eligible_drafts_and_layout(
            slots, np.array([5, 5], dtype=np.int32), is_decode
        )
        assert chain_layout == VerifyLayout.ORDINARY_CHAIN
        # max_tokens=3, min_output=0, bonus=1 -> max_useful_drafts=2.
        assert chain_elig.tolist() == [2, 2]

        mgr._slot_ledger.publish(
            slots, 2, ProposalMode.TREE, np.full(len(slots), 11, dtype=np.int32)
        )
        tree_elig, tree_layout = mgr._resolve_eligible_drafts_and_layout(
            slots, np.array([11, 11], dtype=np.int32), is_decode
        )
        assert tree_layout == VerifyLayout.TREE
        assert tree_elig.tolist() == [11, 11]

        # 4) Decoupled EMA fold: narrow scheduled_drafts=2 folds full K_chain=5.
        assert mgr._chain_ring is not None
        mgr._chain_ring.last_completed_seq = 5
        mgr._chain_ring.last_completed_conf = np.full((4, 5), 0.7, dtype=np.float32)
        mgr._chain_ring.last_completed_obs = np.ones(4, dtype=np.bool_)
        _, valid_mask, _ = mgr._load_and_update_survival_matrix(
            slots, np.array([2, 2], dtype=np.int32), is_chain_step=True
        )
        assert valid_mask.sum() == 4
        assert mgr._chain_mean_survival_ema is not None
        assert mgr._chain_mean_survival_ema_count is not None
        assert float(mgr._chain_mean_survival_ema_count[4]) == pytest.approx(2.0)
        assert float(mgr._chain_mean_survival_ema[4]) == pytest.approx(0.7, abs=1e-5)

        # 5) End-to-end SKIP timing probe: fires cold once, does NOT starve
        # cooldown steps if aborted, retries cleanly after probe_interval, and
        # stops permanently once both _zero_full_timed & _skip_draft_timed land.
        samples = _make_dual_mode_samples(max_b=16)
        mgr.set_initial_cost_curves(samples)
        assert mgr._cost_surface is not None
        assert mgr._cost_surface.has_skip_draft_probes
        mgr._live_step_count = 100
        mgr._tree_graded = True
        mgr._chain_graded = True
        mgr._zero_full_timed = True
        mgr._skip_draft_timed = False
        mgr._mode_policy_state.incumbent = ProposalMode.CHAIN
        mgr._mode_policy_state.cold_probed_mask = MODE_BIT_CHAIN | MODE_BIT_TREE
        for s in range(4):
            mgr._stale_confidences[0].np[s] = np.full(11, 0.05, dtype=np.float32)
            mgr._stale_observed[0][s] = True
            mgr._chain_ring.stale_confidences[0].np[s] = np.full(
                5, 0.05, dtype=np.float32
            )
            mgr._chain_ring.stale_observed[0][s] = True
        mgr._stale_write_seq[0] = 6
        mgr._stale_seq_counter = 6
        mgr._chain_ring.stale_write_seq[0] = 6
        mgr._chain_ring.stale_seq_counter = 6
        fc_kw = dict(
            num_reqs=4,
            slots=np.arange(4, dtype=np.intp),
            num_non_draft_tokens=np.ones(4, dtype=np.int32),
            ctx_lens_np=np.full(4, 64, dtype=np.int32),
            prefill_lens_np=np.full(4, 16, dtype=np.int32),
            scheduler_skip_drafts=False,
            num_spec_tokens_to_schedule=5,
        )
        fc1 = mgr.prepare_mode_forecast(**fc_kw)
        assert fc1.probe_request == int(ProposalMode.SKIP)
        agreed1, probe1 = resolve_dp_mode_consensus([fc1], mgr._mode_policy_state)
        assert agreed1 == ProposalMode.SKIP and probe1 == ProposalMode.SKIP

        # Simulate aborted SKIP timing: during cooldown, forecast must NOT
        # keep emitting SKIP (which would starve fresh_batch / DOMINATED).
        mgr._mode_policy_state.probe_warmup_steps = 0
        mgr._mode_policy_state.steps_in_incumbent = 0
        fc_mid = mgr.prepare_mode_forecast(**fc_kw)
        assert fc_mid.probe_request != int(ProposalMode.SKIP)

        # Once cooldown elapses with timing still missing, bounded retry fires.
        mgr._mode_policy_state.steps_in_incumbent = (
            mgr._mode_policy_state.probe_interval - 1
        )
        fc_retry = mgr.prepare_mode_forecast(**fc_kw)
        assert fc_retry.probe_request == int(ProposalMode.SKIP)
        # Keep incumbent competitive so consensus exercises retry rather than switch.
        f_retry_comp = DPModeForecast(
            is_active_demand=1,
            legal_mode_mask=ALL_MODES_MASK,
            y_skip_bits=DPModeForecast.encode_y(99.0),
            y_chain_bits=DPModeForecast.encode_y(100.0),
            y_tree_bits=DPModeForecast.encode_y(90.0),
            w_skip_bits=DPModeForecast.encode_w(100.0),
            w_chain_bits=DPModeForecast.encode_w(100.0),
            w_tree_bits=DPModeForecast.encode_w(100.0),
            probe_request=fc_retry.probe_request,
        )
        agreed2, probe2 = resolve_dp_mode_consensus(
            [f_retry_comp], mgr._mode_policy_state
        )
        assert agreed2 == ProposalMode.SKIP and probe2 == ProposalMode.SKIP

        # Once both sides are timed, SKIP probe stops permanently.
        mgr._skip_draft_timed = True
        mgr._mode_policy_state.steps_in_incumbent = (
            mgr._mode_policy_state.probe_interval
        )
        fc_done_skip = mgr.prepare_mode_forecast(**fc_kw)
        assert fc_done_skip.probe_request != int(ProposalMode.SKIP)

        # DP=1 req_sched_width=0 routes cleanly to ProposalMode.SKIP (no wasted draft).
        plan_k0 = mgr.build_step_verification_plan(
            agreed_mode=ProposalMode.TREE,
            probe_mode=None,
            serving_round=10,
            local_skip_drafts=False,
            num_spec_tokens_to_schedule=0,
        )
        assert plan_k0.proposal_mode == ProposalMode.SKIP
        assert plan_k0.proposal_width == 0 and plan_k0.publish_width == 0

    # 6) Homogeneous temperature bank count uses ceil(budget / max_k).
    runner = GPUModelRunner.__new__(GPUModelRunner)
    runner.adaptive_verification = None
    runner.sampler = SimpleNamespace(
        sampling_states=SimpleNamespace(
            temperature=SimpleNamespace(np=np.zeros(8, dtype=np.float32))
        )
    )
    batch = SimpleNamespace(
        is_prefilling_np=np.zeros(8, dtype=np.bool_),
        idx_mapping_np=np.arange(8, dtype=np.intp),
        num_draft_tokens_per_req=np.full(8, 7, dtype=np.int32),
        num_draft_tokens=4,
    )
    assert runner._count_decode_temperature_banks(batch, 4) == (1, 0)


def test_paired_counterfactual_anti_pingpong_and_temp_bank_isolation():
    """Verify paired counterfactual survival transfer prevents both:
    1. B=1 hard-prompt TREE -> CHAIN ping-pong against a 3-step-old frozen CHAIN probe.
    2. C=64 T=0.8 CHAIN -> TREE bounce against a stale T=0 TREE snapshot.
    3. Greedy (T=0) vs stochastic (T>0) bank EMA and paired calibration isolation.
    """
    from vllm.v1.worker.gpu.spec_decode.adaptive_mode_policy import (
        estimate_counterfactual_survival,
    )
    from vllm.v1.worker.gpu.spec_decode.cost_surface import ChainVerifySurface

    # 1. Exact round-trip & strict monotonicity of estimate_counterfactual_survival.
    chain_in = np.array([[0.80, 0.55, 0.35, 0.20, 0.10, 0.05, 0.02]], dtype=np.float32)
    beta = np.array([0.0, 0.30, 0.25, 0.20, 0.15, 0.10, 0.08, 0.12], dtype=np.float64)
    tree_cf = estimate_counterfactual_survival(
        chain_in, 8, to_tree=True, d0=0.0, beta=beta, overlap_width=7
    )
    assert tree_cf.shape == (1, 8)
    assert np.all(np.diff(tree_cf[0]) <= 1e-6)
    assert float(tree_cf[0].sum()) > float(chain_in[0].sum())
    chain_rt = estimate_counterfactual_survival(
        tree_cf, 7, to_tree=False, d0=0.0, beta=beta, overlap_width=7
    )
    assert np.allclose(chain_rt, chain_in, atol=1e-4)

    req_grid = np.array([1.0, 64.0], dtype=np.float64)
    tok_grid = np.array([1.0, 8.0, 16.0, 512.0, 1024.0], dtype=np.float64)
    v_tree = np.array(
        [[6.5, 6.6, 6.8, 25.0, 42.0], [7.2, 7.5, 8.0, 26.5, 44.0]], dtype=np.float64
    )
    v_chain = np.array(
        [[6.5, 6.6, 6.6, 13.5, 25.0], [7.2, 7.4, 7.5, 13.8, 26.0]], dtype=np.float64
    )
    surf = CostSurface2D(
        req_grid=req_grid,
        token_grid=tok_grid,
        base_grid_ms=v_tree,
        chain_verify=ChainVerifySurface(
            base_grid=(req_grid, tok_grid, v_chain, 0.0),
            eager_grid=(req_grid, tok_grid, v_chain, 0.0),
            ref_context_len=64.0,
            ctx_slope_per_req_tok_ms=0.0,
        ),
        ref_context_len=64.0,
        ctx_slope_per_req_tok_ms=0.0,
        draft_active_ms=np.full(65, 1.85, dtype=np.float64),
        draft_chain_ms=np.full(65, 1.71, dtype=np.float64),
        draft_skip_ms=np.full(65, 0.50, dtype=np.float64),
        cudagraph_limit=512,
    )
    temp_np = np.zeros(8, dtype=np.float32)
    temp_np[4:] = 0.8
    with _make_cpu_av_manager(
        max_num_reqs=8,
        max_num_batched_tokens=512,
        num_speculative_steps=15,
        chain_num_drafts=7,
    ) as mgr:
        assert mgr._chain_ring is not None
        mgr._temperature_np = temp_np
        mgr._cost_surface = surf
        mgr.cost_tables = (surf.draft_active_ms, np.full(513, 6.8, dtype=np.float64))

        # Populate disjoint adjacent (TREE rnd=10, CHAIN rnd=11) pair on slot 0 (T=0).
        easy_tree = np.array(
            [
                0.85,
                0.70,
                0.55,
                0.42,
                0.32,
                0.24,
                0.18,
                0.14,
                0.10,
                0.08,
                0.06,
                0.04,
                0.03,
                0.02,
                0.01,
            ],
            dtype=np.float32,
        )
        easy_chain = np.array(
            [0.85, 0.62, 0.42, 0.28, 0.18, 0.10, 0.05], dtype=np.float32
        )
        mgr._stale_confidences[0].np[0] = easy_tree
        mgr._stale_observed[0][0] = True
        mgr._stale_obs_round[0][0] = 10
        mgr._stale_write_seq[0] = 1
        mgr._stale_seq_counter = 1
        mgr._chain_ring.stale_confidences[0].np[0] = easy_chain
        mgr._chain_ring.stale_observed[0][0] = True
        mgr._chain_ring.stale_obs_round[0][0] = 11
        mgr._chain_ring.stale_write_seq[0] = 1
        mgr._chain_ring.stale_seq_counter = 1
        mgr._draft_step_seq = 11
        mgr._last_tree_draft_round = 10
        mgr._last_chain_draft_round = 11
        mgr._mode_policy_state.incumbent = ProposalMode.TREE
        mgr._chain_graded = True
        mgr._tree_graded = True

        # Trigger pairing at round 11 -> populates greedy bank-0 counterfactual stats.
        mgr.prepare_mode_forecast(
            num_reqs=1,
            slots=np.array([0], dtype=np.intp),
            num_non_draft_tokens=np.array([1], dtype=np.int32),
            ctx_lens_np=np.array([64], dtype=np.int32),
            prefill_lens_np=np.array([16], dtype=np.int32),
            scheduler_skip_drafts=False,
            num_spec_tokens_to_schedule=15,
        )
        assert mgr._paired_d0_cnt[0] > 0.0
        assert mgr._paired_d0_cnt[1] == 0.0

        # 2. Three steps later (round 14, age=3 <= _MAX_MODE_OBS_AGE!), slot 0 hits
        #    a HARD prompt in TREE while CHAIN ring still holds easy round-11 snapshot.
        #    Counterfactual projection from live TREE must keep TREE ahead of CHAIN
        #    (eliminating the 3-step out-of-phase B=1 ping-pong).
        hard_tree = easy_tree * 0.45
        mgr._stale_confidences[0].np[0] = hard_tree
        mgr._stale_obs_round[0][0] = 14
        mgr._stale_write_seq[0] = 2
        mgr._stale_seq_counter = 2
        mgr._draft_step_seq = 14
        mgr._last_tree_draft_round = 14
        fc_hard = mgr.prepare_mode_forecast(
            num_reqs=1,
            slots=np.array([0], dtype=np.intp),
            num_non_draft_tokens=np.array([1], dtype=np.int32),
            ctx_lens_np=np.array([64], dtype=np.int32),
            prefill_lens_np=np.array([16], dtype=np.int32),
            scheduler_skip_drafts=False,
            num_spec_tokens_to_schedule=15,
        )
        r_tree = fc_hard.y_for(ProposalMode.TREE) / fc_hard.w_for(ProposalMode.TREE)
        r_chain = fc_hard.y_for(ProposalMode.CHAIN) / fc_hard.w_for(ProposalMode.CHAIN)
        assert r_tree > r_chain

        # 3. Stochastic bank (slots 4..7, T=0.8) folds into *_stoch EMAs without
        #    corrupting greedy bank-0 EMAs, and strict bank isolation ensures
        #    greedy calibration never leaks into an uncalibrated stochastic bank.
        greedy_ema_before = (
            mgr._chain_mean_survival_ema.copy()
            if mgr._chain_mean_survival_ema is not None
            else None
        )
        stoch_chain = easy_chain * 0.5
        for s in range(4, 8):
            mgr._chain_ring.stale_confidences[0].np[s] = stoch_chain
            mgr._chain_ring.stale_observed[0][s] = True
            mgr._chain_ring.stale_obs_round[0][s] = 15
        mgr._chain_ring.stale_write_seq[0] = 3
        mgr._chain_ring.stale_seq_counter = 3
        mgr._draft_step_seq = 15
        mgr._last_chain_draft_round = 15
        mgr._mode_policy_state.incumbent = ProposalMode.CHAIN
        fc_stoch_before = mgr.prepare_mode_forecast(
            num_reqs=4,
            slots=np.arange(4, 8, dtype=np.intp),
            num_non_draft_tokens=np.ones(4, dtype=np.int32),
            ctx_lens_np=np.full(4, 64, dtype=np.int32),
            prefill_lens_np=np.full(4, 16, dtype=np.int32),
            scheduler_skip_drafts=False,
            num_spec_tokens_to_schedule=15,
        )
        assert mgr._chain_mean_survival_ema_stoch is not None
        assert float(mgr._chain_mean_survival_ema_stoch[0]) == pytest.approx(
            float(stoch_chain[0]), abs=1e-4
        )
        if greedy_ema_before is not None:
            assert mgr._chain_mean_survival_ema is not None
            assert np.allclose(mgr._chain_mean_survival_ema, greedy_ema_before)
        # Mutating greedy bank-0 calibration must NOT alter uncalibrated bank-1.
        saved_b0_num = (
            mgr._paired_beta_num[0].copy()
            if mgr._paired_beta_num[0] is not None
            else None
        )
        mgr._paired_beta_num[0] = np.full(15, 50.0, dtype=np.float64)
        fc_stoch_after = mgr.prepare_mode_forecast(
            num_reqs=4,
            slots=np.arange(4, 8, dtype=np.intp),
            num_non_draft_tokens=np.ones(4, dtype=np.int32),
            ctx_lens_np=np.full(4, 64, dtype=np.int32),
            prefill_lens_np=np.full(4, 16, dtype=np.int32),
            scheduler_skip_drafts=False,
            num_spec_tokens_to_schedule=15,
        )
        assert fc_stoch_after.y_for(ProposalMode.TREE) == pytest.approx(
            fc_stoch_before.y_for(ProposalMode.TREE), rel=1e-6
        )
        mgr._paired_beta_num[0] = saved_b0_num

        # 3b. Real 64-req stochastic C=64 T=0.8 batch with bank-1 paired stats
        #     keeps CHAIN strictly ahead of stale T=0 TREE (`r_chain > r_tree`).
        with _make_cpu_av_manager(
            max_num_reqs=64,
            max_num_batched_tokens=2048,
            num_speculative_steps=15,
            chain_num_drafts=7,
        ) as mgr64:
            assert mgr64._chain_ring is not None
            mgr64._temperature_np = np.full(64, 0.8, dtype=np.float32)
            mgr64._cost_surface = surf
            mgr64.cost_tables = (
                surf.draft_active_ms,
                np.full(2049, 26.5, dtype=np.float64),
            )
            mgr64._paired_d0_sum[1] = 0.0
            mgr64._paired_d0_cnt[1] = 64.0
            mgr64._paired_beta_num[1] = np.full(15, 1.0, dtype=np.float64)
            mgr64._paired_beta_den[1] = np.full(15, 4.0, dtype=np.float64)
            mgr64._paired_beta_cnt[1] = np.full(15, 64.0, dtype=np.float64)
            mgr64._mean_survival_ema = np.full(15, 0.95, dtype=np.float32)
            mgr64._chain_ring.stale_confidences[0].np[:64] = stoch_chain
            mgr64._chain_ring.stale_observed[0][:64] = True
            mgr64._chain_ring.stale_obs_round[0][:64] = 20
            mgr64._chain_ring.stale_write_seq[0] = 1
            mgr64._chain_ring.stale_seq_counter = 1
            mgr64._draft_step_seq = 20
            mgr64._last_chain_draft_round = 20
            mgr64._mode_policy_state.incumbent = ProposalMode.CHAIN
            mgr64._chain_graded = True
            mgr64._tree_graded = True
            fc_c64 = mgr64.prepare_mode_forecast(
                num_reqs=64,
                slots=np.arange(64, dtype=np.intp),
                num_non_draft_tokens=np.ones(64, dtype=np.int32),
                ctx_lens_np=np.full(64, 64, dtype=np.int32),
                prefill_lens_np=np.full(64, 16, dtype=np.int32),
                scheduler_skip_drafts=False,
                num_spec_tokens_to_schedule=15,
            )
            r_chain_64 = fc_c64.y_for(ProposalMode.CHAIN) / fc_c64.w_for(
                ProposalMode.CHAIN
            )
            r_tree_64 = fc_c64.y_for(ProposalMode.TREE) / fc_c64.w_for(
                ProposalMode.TREE
            )
            assert r_chain_64 > r_tree_64

        # 4. Mixed-bank isolation:
        #    (a) In _load_and_update_survival_matrix, 1 greedy + 3 stochastic
        #        rows use batch-wide num_draft_reqs=4 (no B=1 EMA shrinkage on
        #        the single greedy row) and stale obs_round rows are excluded.
        mgr._chain_mean_survival_ema = np.full(7, 0.20, dtype=np.float32)
        mgr._chain_mean_survival_ema_count = np.full(7, 64.0, dtype=np.float64)
        mgr._chain_mean_survival_ema_seq = 3
        mgr._chain_ring.stale_confidences[0].np[0] = np.full(7, 0.90, dtype=np.float32)
        mgr._chain_ring.stale_observed[0][0] = True
        mgr._chain_ring.stale_obs_round[0][0] = 15
        mgr._chain_ring.stale_confidences[0].np[1] = np.full(7, 0.10, dtype=np.float32)
        mgr._chain_ring.stale_observed[0][1] = True
        mgr._chain_ring.stale_obs_round[0][1] = 1  # stale (age=14 > 4)
        mgr._chain_ring.stale_write_seq[0] = 4
        mgr._chain_ring.stale_seq_counter = 4
        mixed_slots = np.array([0, 4, 5, 6], dtype=np.intp)
        surv_mix, _, _ = mgr._load_and_update_survival_matrix(
            mixed_slots, np.full(4, 7, dtype=np.int32), is_chain_step=True
        )
        assert float(surv_mix[0, 0]) == pytest.approx(0.90, abs=1e-4)
        # Verify stale slot 1 (0.10, round=1) is ignored when loading slot 0 + slot 1.
        mgr._chain_mean_survival_ema = None
        mgr._chain_mean_survival_ema_count = None
        mgr._chain_mean_survival_ema_seq = 0
        mgr._chain_ring.stale_write_seq[0] = 5
        mgr._chain_ring.stale_seq_counter = 5
        mgr._load_and_update_survival_matrix(
            np.array([0, 1], dtype=np.intp),
            np.full(2, 7, dtype=np.int32),
            is_chain_step=True,
        )
        assert mgr._chain_mean_survival_ema is not None
        assert float(mgr._chain_mean_survival_ema[0]) == pytest.approx(0.90, abs=1e-4)

        #    (b) Mixed-bank forecast must not overwrite a live fresh stochastic
        #        CHAIN row (0.085) with greedy TREE EMA (0.95) when slot 4 is
        #        unobserved in TREE.
        mgr._mean_survival_ema = np.full(15, 0.95, dtype=np.float32)
        mgr._mean_survival_ema_stoch = None
        for s in (0, 1):
            mgr._stale_confidences[0].np[s] = np.full(15, 0.95, dtype=np.float32)
            mgr._stale_observed[0][s] = True
            mgr._stale_obs_round[0][s] = 15
        mgr._stale_observed[0][4] = False
        mgr._stale_obs_round[0][4] = -1
        mgr._chain_ring.stale_confidences[0].np[4] = np.full(7, 0.085, dtype=np.float32)
        mgr._chain_ring.stale_observed[0][4] = True
        mgr._chain_ring.stale_obs_round[0][4] = 15
        mgr._mode_policy_state.incumbent = ProposalMode.TREE
        fc_mixed = mgr.prepare_mode_forecast(
            num_reqs=3,
            slots=np.array([0, 1, 4], dtype=np.intp),
            num_non_draft_tokens=np.ones(3, dtype=np.int32),
            ctx_lens_np=np.full(3, 64, dtype=np.int32),
            prefill_lens_np=np.full(3, 16, dtype=np.int32),
            scheduler_skip_drafts=False,
            num_spec_tokens_to_schedule=15,
        )
        # Slot 4 kept its low 0.085*7 chain expectation instead of greedy ~0.95*7.
        assert fc_mixed.y_for(ProposalMode.CHAIN) < 3.0 + 2.0 * 7.0 + 1.5

        # 5. Active SKIP stays legal after freshness window expires (`ever_obs`),
        #    and a SKIP step barriers pre-SKIP TREE from pairing with post-SKIP CHAIN.
        mgr._draft_step_seq = 30
        mgr._mode_policy_state.incumbent = ProposalMode.SKIP
        fc_skip_stale = mgr.prepare_mode_forecast(
            num_reqs=1,
            slots=np.array([0], dtype=np.intp),
            num_non_draft_tokens=np.array([1], dtype=np.int32),
            ctx_lens_np=np.array([64], dtype=np.int32),
            prefill_lens_np=np.array([16], dtype=np.int32),
            scheduler_skip_drafts=False,
            num_spec_tokens_to_schedule=15,
        )
        assert fc_skip_stale.legal_mode_mask & MODE_BIT_SKIP

        # Simulate TREE at draft_step_seq=30, then real SKIP / idle DP fences,
        # then CHAIN at draft_step_seq=31 (must NOT collapse into adjacent pair).
        d0_cnt_before = mgr._paired_d0_cnt[0]
        mgr.on_dp_idle_round_completed(ProposalMode.SKIP, serving_round=40)
        mgr.build_step_verification_plan(
            agreed_mode=ProposalMode.SKIP,
            probe_mode=None,
            serving_round=41,
            local_skip_drafts=False,
            num_spec_tokens_to_schedule=15,
        )
        mgr._stale_obs_round[0][0] = 30
        mgr._stale_write_seq[0] = 10
        mgr._stale_seq_counter = 10
        mgr._draft_step_seq = 31
        mgr._last_chain_draft_round = 31
        mgr._chain_ring.stale_obs_round[0][0] = 31
        mgr._chain_ring.stale_write_seq[0] = 10
        mgr._chain_ring.stale_seq_counter = 10
        mgr._update_paired_counterfactual_stats(
            np.array([0], dtype=np.intp),
            mgr._stale_confidences[0].np[:1],
            np.array([True]),
            np.array([30], dtype=np.int64),
            10,
            mgr._chain_ring.stale_confidences[0].np[:1],
            np.array([True]),
            np.array([31], dtype=np.int64),
            10,
        )
        assert mgr._paired_d0_cnt[0] == d0_cnt_before
        # Verify _merge_cf also rejects adjacency across the SKIP fence (round
        # 30 -> SKIP -> round 31) so pre-gap CHAIN 0.85 is projected instead of
        # kept verbatim when TREE drops to hard_tree after the SKIP gap.
        mgr._stale_confidences[0].np[0] = hard_tree
        mgr._stale_obs_round[0][0] = 31
        mgr._stale_write_seq[0] = 11
        mgr._stale_seq_counter = 11
        mgr._chain_ring.stale_confidences[0].np[0] = easy_chain
        mgr._chain_ring.stale_obs_round[0][0] = 30
        mgr._chain_ring.stale_write_seq[0] = 11
        mgr._chain_ring.stale_seq_counter = 11
        mgr._last_tree_draft_round = 31
        mgr._last_chain_draft_round = 30
        mgr._mode_policy_state.incumbent = ProposalMode.TREE
        fc_post_skip = mgr.prepare_mode_forecast(
            num_reqs=1,
            slots=np.array([0], dtype=np.intp),
            num_non_draft_tokens=np.array([1], dtype=np.int32),
            ctx_lens_np=np.array([64], dtype=np.int32),
            prefill_lens_np=np.array([16], dtype=np.int32),
            scheduler_skip_drafts=False,
            num_spec_tokens_to_schedule=15,
        )
        assert fc_post_skip.y_for(ProposalMode.TREE) / fc_post_skip.w_for(
            ProposalMode.TREE
        ) > fc_post_skip.y_for(ProposalMode.CHAIN) / fc_post_skip.w_for(
            ProposalMode.CHAIN
        )
        # Verify per-bank masked dispersion preserves exact mass on replaceable
        # rows without shifting mass when a live stochastic row is protected.
        src_d = np.array([[0.9, 0.8], [0.5, 0.4], [0.9, 0.8]], dtype=np.float32)
        cur_d = np.array([[0.7, 0.5], [0.7, 0.5], [0.085, 0.085]], dtype=np.float32)
        rep_d = np.array([True, True, False], dtype=np.bool_)
        disp_d = mgr._transfer_dispersion_per_bank(
            src_d, cur_d, rep_d, np.array([0, 1, 4], dtype=np.intp)
        )
        assert float(disp_d[:2].sum()) == pytest.approx(
            float(cur_d[:2].sum()), rel=1e-5
        )
        assert np.allclose(disp_d[2], cur_d[2])

        # 6. Single-mode should_skip_next_drafts B=1 uses stochastic EMA bank.
        mgr._mean_survival_ema = np.full(15, 0.98, dtype=np.float32)
        mgr._mean_survival_ema_stoch = np.full(15, 0.01, dtype=np.float32)
        mgr._stale_confidences[0].np[4] = np.full(15, 0.02, dtype=np.float32)
        mgr._stale_observed[0][4] = True
        mgr._stale_obs_round[0][4] = -1
        skip_b1, _, act_b1, _, _, _ = mgr._decide_skip_next_drafts_rank0(
            num_reqs=1,
            slots=np.array([4], dtype=np.intp),
            num_sampling_requests=1,
            eff_steps=15,
            skipping=True,
            context_lens=np.array([64], dtype=np.int32),
        )
        assert act_b1 == 0 and skip_b1 is True


def test_counterfactual_monotonicity_periodic_b1_guard_bank_cold_and_dp_reset():
    """Verify:
    1. Counterfactual projection calibrated at high p0=0.92 stays strictly
       monotone in p0 across [0.92, 0.80, 0.65, 0.40] in both directions.
    2. Periodic probe on B=1 does not bypass enter_streak via decisive_post_probe,
       and B=1 adjacent probes still project counterfactually.
    3. Pre-refit probe step 1 is tagged in _unrefitted_probe_rounds and skipped
       during pairing, while post-refit step 2 pairs cleanly.
    4. Switching to an uncalibrated temperature bank (T=0 -> T>0) triggers an
       immediate bank-cold probe even after bank 0 already set cold_probed_mask.
    5. Mixed calibrated bank-0 + uncalibrated bank-1 batch applies dispersion
       transfer to the uncalibrated bank-1 rows instead of skipping them.
    6. on_dp_reconfigured clears *_observed masks so pre-resize slots are not
       treated as fresh when *_obs_round resets to -1.
    """
    from vllm.v1.worker.gpu.spec_decode.adaptive_mode_policy import (
        estimate_counterfactual_survival,
    )
    from vllm.v1.worker.gpu.spec_decode.cost_surface import ChainVerifySurface
    from vllm.v1.worker.gpu.spec_decode.verification_plan import (
        PROBE_REQUEST_COLD_OFFSET,
    )

    # 1. Monotonicity across p0 drops after p0=0.92 calibration.
    def _curves(p: float) -> tuple[np.ndarray, np.ndarray]:
        q2 = min(p * 0.85, (1.0 - p) * 0.55)
        c = np.array([[p ** (j + 1) for j in range(7)]], dtype=np.float32)
        nodes = [
            p,
            q2,
            p * p,
            p * q2,
            q2 * p,
            q2 * q2,
            p**3,
            (p**2) * q2,
            p * q2 * p,
            p**4,
            (p**3) * q2,
            p**5,
            (p**4) * q2,
            p**6,
            p**7,
        ]
        t = np.array([sorted(nodes, reverse=True)[:15]], dtype=np.float32)
        return t, c

    with _make_cpu_av_manager(
        max_num_reqs=8,
        max_num_batched_tokens=256,
        num_speculative_steps=15,
        chain_num_drafts=7,
    ) as mgr:
        assert mgr._chain_ring is not None
        t92, c92 = _curves(0.92)
        mgr._update_paired_counterfactual_stats(
            np.array([0], dtype=np.intp),
            t92,
            np.array([True]),
            np.array([10], dtype=np.int64),
            1,
            c92,
            np.array([True]),
            np.array([11], dtype=np.int64),
            1,
        )
        t_sums, c_sums = [], []
        for p in (0.92, 0.80, 0.65, 0.40):
            tp, cp = _curves(p)
            res_t = mgr._estimate_paired_counterfactual(
                np.array([0], dtype=np.intp), cp, 15, to_tree=True
            )
            res_c = mgr._estimate_paired_counterfactual(
                np.array([0], dtype=np.intp), tp, 7, to_tree=False
            )
            assert res_t is not None and res_c is not None
            t_sums.append(float(res_t[0].sum()))
            c_sums.append(float(res_c[0].sum()))
        assert all(a > b for a, b in zip(t_sums, t_sums[1:]))
        assert all(a > b for a, b in zip(c_sums, c_sums[1:]))
        # No collapse to zero on TREE -> CHAIN at p0=0.65.
        assert c_sums[2] > 1.2

        # 2. Periodic probe at B=1 (y_skip=1.0 < 4) must NOT bypass enter_streak.
        st_b1 = ModePolicyState(
            incumbent=ProposalMode.TREE,
            just_probed_mode=ProposalMode.CHAIN,
            just_probed_is_periodic=True,
        )
        f_b1 = DPModeForecast(
            is_active_demand=1,
            legal_mode_mask=ALL_MODES_MASK,
            y_skip_bits=DPModeForecast.encode_y(1.0),
            y_chain_bits=DPModeForecast.encode_y(3.0),
            y_tree_bits=DPModeForecast.encode_y(2.0),
            w_skip_bits=DPModeForecast.encode_w(1.0),
            w_chain_bits=DPModeForecast.encode_w(1.0),
            w_tree_bits=DPModeForecast.encode_w(1.0),
        )
        m_b1, _ = resolve_dp_mode_consensus([f_b1], st_b1, enter_streak=3)
        assert m_b1 == ProposalMode.TREE and st_b1.challenger_streak == 1

        # Same periodic probe at B=8 (y_skip=8.0 >= 4) still switches decisively.
        st_b8 = ModePolicyState(
            incumbent=ProposalMode.TREE,
            just_probed_mode=ProposalMode.CHAIN,
            just_probed_is_periodic=True,
        )
        f_b8 = DPModeForecast(
            is_active_demand=1,
            legal_mode_mask=ALL_MODES_MASK,
            y_skip_bits=DPModeForecast.encode_y(8.0),
            y_chain_bits=DPModeForecast.encode_y(24.0),
            y_tree_bits=DPModeForecast.encode_y(16.0),
            w_skip_bits=DPModeForecast.encode_w(1.0),
            w_chain_bits=DPModeForecast.encode_w(1.0),
            w_tree_bits=DPModeForecast.encode_w(1.0),
        )
        m_b8, _ = resolve_dp_mode_consensus([f_b8], st_b8, enter_streak=3)
        assert m_b8 == ProposalMode.CHAIN

        # 3. Pre-refit probe round is skipped by pairing.
        d0_before = mgr._paired_d0_cnt[0]
        mgr._unrefitted_probe_rounds_by_bank[0].add(21)
        mgr._update_paired_counterfactual_stats(
            np.array([0], dtype=np.intp),
            t92,
            np.array([True]),
            np.array([20], dtype=np.int64),
            2,
            c92,
            np.array([True]),
            np.array([21], dtype=np.int64),
            2,
        )
        assert mgr._paired_d0_cnt[0] == d0_before
        # Post-refit round 22 pairs cleanly with round 23.
        mgr._update_paired_counterfactual_stats(
            np.array([0], dtype=np.intp),
            t92,
            np.array([True]),
            np.array([23], dtype=np.int64),
            3,
            c92,
            np.array([True]),
            np.array([22], dtype=np.int64),
            3,
        )
        assert mgr._paired_d0_cnt[0] > d0_before

        # 4. New temperature bank (T>0) gets immediate bank-cold probe after bank 0.
        req_grid = np.array([1.0, 8.0], dtype=np.float64)
        tok_grid = np.array([1.0, 8.0, 64.0, 128.0], dtype=np.float64)
        v_grid = np.full((2, 4), 5.0, dtype=np.float64)
        surf = CostSurface2D(
            req_grid=req_grid,
            token_grid=tok_grid,
            base_grid_ms=v_grid,
            chain_verify=ChainVerifySurface(
                base_grid=(req_grid, tok_grid, v_grid, 0.0),
                eager_grid=(req_grid, tok_grid, v_grid, 0.0),
                ref_context_len=64.0,
                ctx_slope_per_req_tok_ms=0.0,
            ),
            ref_context_len=64.0,
            ctx_slope_per_req_tok_ms=0.0,
            draft_active_ms=np.full(9, 1.8, dtype=np.float64),
            draft_chain_ms=np.full(9, 1.5, dtype=np.float64),
            draft_skip_ms=np.full(9, 0.3, dtype=np.float64),
            cudagraph_limit=128,
        )
        mgr._cost_surface = surf
        mgr.cost_tables = (surf.draft_active_ms, np.full(257, 5.0, dtype=np.float64))
        mgr._temperature_np = np.array([0.0, 0.0, 0.0, 0.0, 0.8, 0.8, 0.8, 0.8])
        mgr._mode_policy_state.incumbent = ProposalMode.TREE
        mgr._mode_policy_state.cold_probed_mask = MODE_BIT_CHAIN | MODE_BIT_TREE
        mgr._mode_policy_state.probe_interval = 256
        mgr._mode_policy_state.steps_in_incumbent = 0
        mgr._tree_graded_banks = [True, True]
        mgr._chain_graded_banks = [True, False]
        mgr._bank_cold_probed_mask = [MODE_BIT_CHAIN | MODE_BIT_TREE, 0]
        mgr._stale_confidences[0].np[4] = np.full(15, 0.35, dtype=np.float32)
        mgr._stale_observed[0][4] = True
        mgr._stale_obs_round[0][4] = 25
        mgr._stale_write_seq[0] = 4
        mgr._stale_seq_counter = 4
        mgr._draft_step_seq = 25
        mgr._last_tree_draft_round = 25
        fc_b1_cold = mgr.prepare_mode_forecast(
            num_reqs=1,
            slots=np.array([4], dtype=np.intp),
            num_non_draft_tokens=np.array([1], dtype=np.int32),
            ctx_lens_np=np.array([64], dtype=np.int32),
            prefill_lens_np=np.array([16], dtype=np.int32),
            scheduler_skip_drafts=False,
            num_spec_tokens_to_schedule=15,
        )
        assert fc_b1_cold.probe_request == PROBE_REQUEST_COLD_OFFSET + int(
            ProposalMode.CHAIN
        )
        m_cold, p_cold = resolve_dp_mode_consensus([fc_b1_cold], mgr._mode_policy_state)
        assert m_cold == ProposalMode.CHAIN and p_cold == ProposalMode.CHAIN

        # 5. Mixed bank-0 (calibrated) + bank-1 (uncalibrated) batch applies
        #    dispersion transfer to bank-1 rows instead of skipping them.
        mgr._stale_confidences[0].np[0] = t92[0]
        mgr._stale_confidences[0].np[1] = t92[0] * 0.6
        mgr._stale_confidences[0].np[4] = np.full(15, 0.85, dtype=np.float32)
        mgr._stale_confidences[0].np[5] = np.full(15, 0.25, dtype=np.float32)
        mgr._stale_observed[0][[0, 1, 4, 5]] = True
        mgr._stale_obs_round[0][[0, 1, 4, 5]] = 26
        mgr._stale_write_seq[0] = 5
        mgr._stale_seq_counter = 5
        mgr._draft_step_seq = 26
        mgr._last_tree_draft_round = 26
        mgr._chain_mean_survival_ema_stoch = np.full(7, 0.5, dtype=np.float32)
        seen_disp: list[np.ndarray] = []
        orig_disp = mgr._transfer_dispersion_per_bank

        def _spy_disp(src, cur, rep, sl):
            seen_disp.append(rep.copy())
            return orig_disp(src, cur, rep, sl)

        mgr._transfer_dispersion_per_bank = _spy_disp  # type: ignore[method-assign]
        mgr.prepare_mode_forecast(
            num_reqs=4,
            slots=np.array([0, 1, 4, 5], dtype=np.intp),
            num_non_draft_tokens=np.ones(4, dtype=np.int32),
            ctx_lens_np=np.full(4, 64, dtype=np.int32),
            prefill_lens_np=np.full(4, 16, dtype=np.int32),
            scheduler_skip_drafts=False,
            num_spec_tokens_to_schedule=15,
        )
        assert len(seen_disp) == 1
        assert seen_disp[0].tolist() == [False, False, True, True]

        # 6. Coordinate-wise elementwise monotonicity, distinct 3-col projection,
        #    per-bank refit gating on ambiguous G=1 probes, idle DP SKIP reset,
        #    and on_dp_reconfigured clearing both observed masks and 4 EMA seqs.
        # 6a. Exact elementwise monotonicity: increasing every TREE entry must
        #     strictly increase projected CHAIN yield (no root-ratio inversion).
        t_pair = np.array([[0.9, 0.8, 0.4]], dtype=np.float32)
        c_pair = np.array([[0.9, 0.4, 0.2]], dtype=np.float32)
        with _make_cpu_av_manager(
            max_num_reqs=4,
            max_num_batched_tokens=64,
            num_speculative_steps=3,
            chain_num_drafts=3,
        ) as m_mono:
            m_mono._update_paired_counterfactual_stats(
                np.array([0], dtype=np.intp),
                t_pair,
                np.array([True]),
                np.array([10], dtype=np.int64),
                1,
                c_pair,
                np.array([True]),
                np.array([11], dtype=np.int64),
                1,
            )
            r1 = m_mono._estimate_paired_counterfactual(
                np.array([0], dtype=np.intp),
                np.array([[0.4, 0.35, 0.1]], dtype=np.float32),
                3,
                to_tree=False,
            )
            r2 = m_mono._estimate_paired_counterfactual(
                np.array([0], dtype=np.intp),
                np.array([[0.45, 0.36, 0.11]], dtype=np.float32),
                3,
                to_tree=False,
            )
            assert r1 is not None and r2 is not None
            assert float(r2[0].sum()) > float(r1[0].sum())
            assert np.all(r2[0] >= r1[0] - 1e-6)
            # Distinct 3-column projections do not collapse to identical rows.
            p15 = m_mono._estimate_paired_counterfactual(
                np.array([0], dtype=np.intp),
                np.array([[0.4, 0.2, 0.15]], dtype=np.float32),
                3,
                to_tree=True,
            )
            p10 = m_mono._estimate_paired_counterfactual(
                np.array([0], dtype=np.intp),
                np.array([[0.4, 0.2, 0.10]], dtype=np.float32),
                3,
                to_tree=True,
            )
            assert p15 is not None and p10 is not None
            assert float(p15[0][0, 2]) > float(p10[0][0, 2]) + 1e-3

        low_in = np.array([[0.4, 0.2], [0.4, 0.15]], dtype=np.float32)
        b_hi = np.array([0.0, 0.3, 0.3], dtype=np.float64)
        low_t = estimate_counterfactual_survival(
            low_in, 3, to_tree=True, d0=0.0, beta=b_hi, overlap_width=2
        )
        low_rt = estimate_counterfactual_survival(
            low_t, 2, to_tree=False, d0=0.0, beta=b_hi, overlap_width=2
        )
        assert np.allclose(low_rt, low_in, atol=1e-5)

        # 6b. Ambiguous mixed admission (bank_obs_counts=None) credits neither
        #     bank AND retains per-bank awaiting-refit flags.
        mgr._tree_graded_banks = [False, False]
        mgr._probe_awaiting_refit_banks = [ProposalMode.CHAIN, ProposalMode.CHAIN]
        mgr.record_mode_graded(
            VerifyLayout.ORDINARY_CHAIN, bank_obs_counts=None, is_probe_verify=True
        )
        assert mgr._tree_graded_banks == [False, False]
        assert mgr._probe_awaiting_refit_banks == [
            ProposalMode.CHAIN,
            ProposalMode.CHAIN,
        ]

        # 6c. Probe fired with only bank 0 active still arms BOTH banks for
        #     refit protection so a bank 1 joining on the hold step stays
        #     tagged unrefitted when only bank 0 is graded on step 1.
        mgr._last_forecast_active_banks = (0,)
        mgr._probe_awaiting_refit_banks = [None, None]
        mgr.build_step_verification_plan(
            agreed_mode=ProposalMode.CHAIN,
            probe_mode=ProposalMode.CHAIN,
            serving_round=100,
            local_skip_drafts=False,
            num_spec_tokens_to_schedule=7,
        )
        assert mgr._probe_awaiting_refit_banks == [
            ProposalMode.CHAIN,
            ProposalMode.CHAIN,
        ]
        mgr._unrefitted_probe_rounds_by_bank = [set(), set()]
        mgr._draft_step_seq = 50
        dummy_batch = SimpleNamespace(idx_mapping_np=np.array([0], dtype=np.intp))
        mgr.record_confidences = lambda *a, **kw: None  # type: ignore[method-assign]
        mgr.on_drafts_proposed(
            confidence_probs=torch.zeros((1, 7)),
            input_batch=dummy_batch,
            num_spec_tokens=7,
            proposal_mode=ProposalMode.CHAIN,
            producer_round=100,
        )
        assert 51 in mgr._unrefitted_probe_rounds_by_bank[0]
        assert 51 in mgr._unrefitted_probe_rounds_by_bank[1]
        mgr.on_drafts_proposed(
            confidence_probs=torch.zeros((1, 7)),
            input_batch=dummy_batch,
            num_spec_tokens=7,
            proposal_mode=ProposalMode.CHAIN,
            producer_round=101,
        )
        assert 52 in mgr._unrefitted_probe_rounds_by_bank[0]
        assert 52 in mgr._unrefitted_probe_rounds_by_bank[1]
        # Grading bank 0 only clears bank 0, keeping bank 1 protected.
        mgr.record_mode_graded(
            VerifyLayout.ORDINARY_CHAIN, bank_obs_counts=(1, 0), is_probe_verify=True
        )
        assert mgr._probe_awaiting_refit_banks == [None, ProposalMode.CHAIN]
        mgr.on_drafts_proposed(
            confidence_probs=torch.zeros((1, 7)),
            input_batch=dummy_batch,
            num_spec_tokens=7,
            proposal_mode=ProposalMode.CHAIN,
            producer_round=102,
        )
        assert 53 not in mgr._unrefitted_probe_rounds_by_bank[0]
        assert 53 in mgr._unrefitted_probe_rounds_by_bank[1]
        # Idle DP SKIP clears any lingering awaiting-refit flags.
        mgr.on_dp_idle_round_completed(ProposalMode.SKIP, 103)
        assert mgr._probe_awaiting_refit_banks == [None, None]

        mgr._gpu_confidence_observed[0] = True
        mgr._stale_observed[0][0] = True
        mgr._chain_ring.gpu_observed[0] = True
        mgr._chain_ring.stale_observed[0][0] = True
        mgr._mean_survival_ema_seq = 50
        mgr._mean_survival_ema_stoch_seq = 50
        mgr._chain_mean_survival_ema_seq = 50
        mgr._chain_mean_survival_ema_stoch_seq = 50
        mgr.on_dp_reconfigured(2)
        assert not bool(mgr._gpu_confidence_observed.any())
        assert not bool(mgr._stale_observed[0].any())
        assert not bool(mgr._chain_ring.gpu_observed.any())
        assert not bool(mgr._chain_ring.stale_observed[0].any())
        assert mgr._mean_survival_ema_seq == 0
        assert mgr._mean_survival_ema_stoch_seq == 0
        assert mgr._chain_mean_survival_ema_seq == 0
        assert mgr._chain_mean_survival_ema_stoch_seq == 0
        assert estimate_counterfactual_survival(
            c92, 15, to_tree=True, d0=0.0, beta=np.zeros(15)
        ).shape == (1, 15)
