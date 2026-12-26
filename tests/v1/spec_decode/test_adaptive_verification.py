# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from contextlib import nullcontext
from datetime import timedelta
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from vllm.config.compilation import CUDAGraphMode
from vllm.distributed import parallel_state
from vllm.v1.attention.backend import AttentionCGSupport, AttentionMetadataBuilder
from vllm.v1.worker.gpu.async_utils import StepTimingSample
from vllm.v1.worker.gpu.spec_decode import adaptive_verification as adaptive_module
from vllm.v1.worker.gpu.spec_decode import draft_early_exit as early_exit_module
from vllm.v1.worker.gpu.spec_decode.adaptive_verification import (
    AdaptiveVerificationManager,
    UndraftedConfidence,
    assign_draft_token_budget,
    fill_undrafted,
    maybe_create_adaptive_verification_manager,
    resolve_adaptive_cudagraph_mode,
)


def make_manager(
    confidences: np.ndarray, verify_cost_ms: np.ndarray
) -> AdaptiveVerificationManager:
    num_reqs, num_steps = confidences.shape
    manager = AdaptiveVerificationManager.__new__(AdaptiveVerificationManager)
    manager.num_speculative_steps = num_steps
    manager._stale_confidences = [SimpleNamespace(np=confidences)]  # type: ignore[list-item]  # CPU-only confidence buffer.
    manager._stale_idx = 0
    manager.req_states = SimpleNamespace(
        num_computed_tokens_np=np.ones(num_reqs, dtype=np.int32),
        prefill_len=SimpleNamespace(np=np.ones(num_reqs, dtype=np.int32)),
        prompt_len=SimpleNamespace(np=np.ones(num_reqs, dtype=np.int32)),
        max_seq_len=np.full(num_reqs, 1_000_000, dtype=np.int32),
        min_num_output_tokens=np.zeros(num_reqs, dtype=np.int32),
    )
    manager.cost_tables = (np.zeros(num_reqs + 1), verify_cost_ms)
    manager.kv_cost_ms_per_token = 0.0
    manager._max_total_logits = 1 << 30
    manager.num_bonus_tokens = 1
    manager._undrafted = None
    manager._early_exit = None
    return manager


@pytest.fixture(autouse=True)
def single_rank_tp_group(monkeypatch):
    """In-process tests have no TP group: its broadcasts return their input."""
    group = SimpleNamespace(
        broadcast_object=lambda obj, src=0: obj, broadcast=lambda t, src=0: t
    )
    monkeypatch.setattr(adaptive_module, "get_tp_group", lambda: group)


def tp_consensus_worker(rank: int, world_size: int, store: str) -> None:
    dist.init_process_group(
        "gloo",
        init_method=f"file://{store}",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=60),
    )
    # A real TP group, minus the device communicator so it runs on CPU.
    parallel_state._TP = parallel_state.GroupCoordinator(
        group_ranks=[list(range(world_size))],
        local_rank=0,
        torch_distributed_backend="gloo",
        use_device_communicator=False,
        use_message_queue_broadcaster=True,
        group_name="tp",
    )

    # CPU stand-ins for the Triton budget kernel and the pinned H2D copy.
    def assign_budget(probs, idx_mapping, capacities, budget, survival):
        capacities.copy_(global_topk_budget(probs, idx_mapping, capacities, budget))

    def tensor_h2d(array, *, out):
        return out.copy_(torch.from_numpy(array))

    adaptive_module.assign_draft_token_budget = assign_budget
    adaptive_module.async_tensor_h2d = tensor_h2d

    def layout(stale, current, verify_cost_ms):
        """Each rank's batch layout for one step with one draft per request."""
        manager = make_manager(stale, np.array(verify_cost_ms))
        manager._confidence_probs = torch.from_numpy(current)
        manager._batch_draft_capacity = torch.empty(2, dtype=torch.int32)
        manager._num_non_draft_tokens = torch.empty(2, dtype=torch.int32)
        manager._cu_num_logits = torch.empty(3, dtype=torch.int32)
        manager.query_start_loc = torch.empty(3, dtype=torch.int32)
        manager._draft_survival = None
        manager._copy_admitted_drafts_to_host = False
        # Batch rows use slots [1, 0] and have different non-draft counts.
        slots = np.array([1, 0], dtype=np.int32)
        num_tokens = manager.get_num_tokens(
            np.array([3, 2], dtype=np.int32), np.ones(2, dtype=np.int32), slots
        )
        cu_num_logits, query_start_loc, *_ = manager.reallocate_drafts(
            torch.from_numpy(slots)
        )
        layouts: list = [None] * world_size
        dist.all_gather_object(
            layouts, (num_tokens, cu_num_logits.tolist(), query_start_loc.tolist())
        )
        return layouts

    # Confidences differ across ranks by one fp32 ULP around a tie.
    up = np.nextafter(np.float32(0.5), np.float32(1))
    down = np.nextafter(np.float32(0.5), np.float32(0))
    # Budget: accepted/cost of 0 and 1 drafts tie at exactly 0.5.
    stale = np.array([[up if rank == 0 else down], [0.1]], dtype=np.float32)
    budget_layouts = layout(stale, stale, [1, 1, 1, 1, 1.25, 100])
    # Boundaries: same budget (1 of 2 drafts), but the requests' current
    # confidences swap order, so each rank would admit a different draft.
    stale = np.full((2, 1), 0.5, dtype=np.float32)
    current = np.array([[up], [down]] if rank == 0 else [[down], [up]])
    boundary_layouts = layout(stale, current, [1, 1, 1, 1, 1, 100])

    parallel_state._TP.destroy()
    dist.destroy_process_group()
    for layouts in (budget_layouts, boundary_layouts):
        assert layouts == [(4, [0, 1, 3], [0, 2, 4])] * world_size


@pytest.mark.parametrize("world_size", [2, 4])
def test_tp_ranks_agree_on_batch_layout(world_size, tmp_path):
    """TP ranks must agree on the draft budget and request boundaries even when
    their draft confidences differ slightly."""
    mp.spawn(
        tp_consensus_worker,
        args=(world_size, str(tmp_path / "store")),
        nprocs=world_size,
    )


@pytest.mark.parametrize(
    ("mode", "piecewise_capture_available", "expected"),
    [
        ("FULL_DECODE_ONLY", True, "FULL_DECODE_ONLY"),
        ("FULL_DECODE_ONLY", False, "FULL_DECODE_ONLY"),
        ("FULL", True, "FULL_AND_PIECEWISE"),
        ("FULL", False, "FULL_DECODE_ONLY"),
        ("FULL_AND_PIECEWISE", True, "FULL_AND_PIECEWISE"),
        ("FULL_AND_PIECEWISE", False, "FULL_DECODE_ONLY"),
    ],
)
def test_resolve_adaptive_cudagraph_mode(mode, piecewise_capture_available, expected):
    assert (
        resolve_adaptive_cudagraph_mode(
            CUDAGraphMode[mode], piecewise_capture_available=piecewise_capture_available
        )
        == CUDAGraphMode[expected]
    )


@pytest.mark.parametrize(
    "target_support,target_bound,device_offsets,additional,error",
    [
        pytest.param(AttentionCGSupport.ALWAYS, None, True, None, None, id="always"),
        pytest.param(
            AttentionCGSupport.UNIFORM_BATCH, 8, True, None, None, id="bounded"
        ),
        pytest.param(
            AttentionCGSupport.UNIFORM_BATCH,
            None,
            True,
            None,
            "TargetBackend allows none",
            id="unsupported",
        ),
        pytest.param(
            AttentionCGSupport.UNIFORM_BATCH,
            7,
            True,
            None,
            "up to 8, but TargetBackend allows at most 7",
            id="too-narrow",
        ),
        pytest.param(
            AttentionCGSupport.UNIFORM_BATCH,
            8,
            False,
            None,
            "trims verification requests",
            id="host-query-lens",
        ),
        pytest.param(
            AttentionCGSupport.ALWAYS,
            None,
            True,
            (AttentionCGSupport.UNIFORM_BATCH, "EncoderBackend"),
            "EncoderBackend allows none",
            id="additional-group",
        ),
    ],
)
def test_manager_checks_target_varlen_cudagraph_bound(
    monkeypatch, target_support, target_bound, device_offsets, additional, error
):
    """Target builders must replay varlen decode graphs of the verification
    width; draft-only groups are not checked."""

    def group(backend_name, layer_name, support, bound=None, mismatch=True):
        class Builder(AttentionMetadataBuilder):
            _cudagraph_support = support

            def __init__(self):
                pass

            def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
                raise NotImplementedError

            if bound is not None:

                @classmethod
                def get_varlen_cudagraph_max_query_len(cls, *_args):
                    return bound

        backend = type(
            backend_name,
            (),
            {"supports_device_cpu_query_lens_mismatch": staticmethod(lambda: mismatch)},
        )
        builder = Builder()
        return SimpleNamespace(
            layer_names=[layer_name],
            backend=backend,
            kv_cache_spec=None,
            metadata_builders=[builder],
            get_metadata_builder=lambda _index: builder,
        )

    groups = [
        [
            group(
                "TargetBackend", "target", target_support, target_bound, device_offsets
            ),
            group("DraftBackend", "draft", AttentionCGSupport.UNIFORM_BATCH),
        ]
    ]
    created = object()
    monkeypatch.setattr(
        adaptive_module,
        "AdaptiveVerificationManager",
        lambda *_args, **_kwargs: created,
    )

    with pytest.raises(ValueError, match=error) if error else nullcontext():
        manager = maybe_create_adaptive_verification_manager(
            enable_adaptive_verification=True,
            attn_groups=groups,
            req_states=SimpleNamespace(num_speculative_steps=7),
            query_start_loc=object(),
            num_bonus_tokens=1,
            max_total_logits=1,
            vllm_config=SimpleNamespace(max_concurrent_batches=2),
            target_layer_names={"target"},
            additional_attn_cg_support=additional,
        )
        assert manager is created


@pytest.mark.skipif(
    not torch.accelerator.is_available(), reason="needs an accelerator device"
)
def test_manager_uses_accelerator_generic_events_and_stream() -> None:
    """The manager must not call CUDA-only APIs; NPU/XPU builds use torch.Event
    and torch.accelerator streams."""
    accelerator = torch.accelerator.current_accelerator()
    assert accelerator is not None
    device = torch.device(accelerator.type, torch.accelerator.current_device_index())
    req_states = SimpleNamespace(
        device=device,
        num_speculative_steps=2,
        max_num_reqs=2,
    )
    manager = AdaptiveVerificationManager(
        req_states,
        torch.zeros(3, dtype=torch.int32, device=device),
        num_bonus_tokens=1,
        max_total_logits=16,
        copy_admitted_drafts_to_host=True,
    )

    manager._copy_events[0].record()
    manager._copy_events[0].synchronize()
    assert manager._admitted_drafts_event is not None
    manager._admitted_drafts_event.record()
    manager._admitted_drafts_event.synchronize()


@pytest.mark.skipif(
    not torch.accelerator.is_available(), reason="needs an accelerator device"
)
def test_budgets_read_confidences_of_oldest_in_flight_step() -> None:
    """With 3 batches in flight, budgets read the confidences recorded 2 steps
    earlier, and a request added since then reads as fully confident."""
    accelerator = torch.accelerator.current_accelerator()
    assert accelerator is not None
    device = torch.device(accelerator.type, torch.accelerator.current_device_index())
    req_states = SimpleNamespace(device=device, num_speculative_steps=1, max_num_reqs=2)
    manager = AdaptiveVerificationManager(
        req_states,
        torch.zeros(3, dtype=torch.int32, device=device),
        num_bonus_tokens=1,
        max_total_logits=16,
        max_concurrent_batches=3,
    )
    batch = SimpleNamespace(num_reqs=2, idx_mapping=torch.arange(2, device=device))

    def record_and_read(step: int) -> list[float]:
        probs = torch.full((2, 1), step / 10, dtype=torch.float32, device=device)
        manager.record_confidences(probs, batch)
        return manager._stale_confidences[manager._stale_idx].np[:, 0].tolist()

    assert record_and_read(1) == [1.0, 1.0]
    assert record_and_read(2) == [1.0, 1.0]
    assert record_and_read(3) == pytest.approx([0.1, 0.1])
    assert record_and_read(4) == pytest.approx([0.2, 0.2])
    # Slots copied before the add hold the previous request's row.
    manager.add_request(1)
    assert record_and_read(5) == pytest.approx([0.3, 1.0])
    assert record_and_read(6) == pytest.approx([0.4, 1.0])
    # Copied after the add: the new request's own confidences.
    assert record_and_read(7) == pytest.approx([0.5, 0.5])


def test_budget_stops_where_marginal_drafts_stop_paying_for_themselves():
    # Only the high-confidence request has drafts. Its confidence lives in
    # slot 1 even though it is first in batch order.
    manager = make_manager(
        np.array([[0.1, 0.1], [0.9, 0.9]], dtype=np.float32),
        np.array([1.0, 1.0, 1.0, 1.25, 100.0]),
    )

    num_tokens = manager.get_num_tokens(
        np.array([3, 1]), np.array([2, 0]), np.array([1, 0])
    )
    assert num_tokens == 3  # Two non-draft tokens and one admitted draft.


def test_draft_stop_params_price_one_draft_position(monkeypatch):
    """With draft early exit, each step hands the drafter the tokens one more draft
    position must add (the drafter's cost over k, at the step's best tokens per ms)
    and the draft budget."""
    verify_cost_ms = np.array([1.0, 1.0, 1.0, 1.0, 100.0, 100.0, 100.0])
    manager = make_manager(
        np.array([[0.1, 0.1], [0.9, 0.9]], dtype=np.float32), verify_cost_ms
    )
    manager.cost_tables = (np.array([0.0, 0.3, 0.6]), verify_cost_ms)
    manager._confidence_probs = torch.tensor([[0.1, 0.1], [0.9, 0.9]])
    manager._batch_draft_capacity = torch.empty(2, dtype=torch.int32)
    manager._num_non_draft_tokens = torch.empty(2, dtype=torch.int32)
    manager._cu_num_logits = torch.empty(3, dtype=torch.int32)
    manager.query_start_loc = torch.empty(3, dtype=torch.int32)
    manager._draft_survival = None
    manager._copy_admitted_drafts_to_host = False
    early_exit = early_exit_module.DraftEarlyExit(
        max_num_reqs=2, num_speculative_steps=2, device=torch.device("cpu")
    )
    manager._early_exit = early_exit
    for module in (adaptive_module, early_exit_module):
        monkeypatch.setattr(
            module,
            "async_tensor_h2d",
            lambda array, *, out: out.copy_(torch.from_numpy(array)),
        )
    monkeypatch.setattr(
        adaptive_module,
        "assign_draft_token_budget",
        lambda probs, idx_mapping, capacities, budget, survival: capacities.copy_(
            global_topk_budget(probs, idx_mapping, capacities, budget)
        ),
    )

    manager.get_num_tokens(np.array([3, 3]), np.array([2, 2]), np.arange(2))
    manager.reallocate_drafts(torch.arange(2))

    # One draft (survival 0.9) is verified: 2.9 tokens in 0.6 + 1.0 ms.
    tokens_per_ms = 2.9 / 1.6
    assert early_exit.stop_params.tolist() == pytest.approx(
        [0.6 / 2 * tokens_per_ms, 1.0]
    )


def test_budget_estimates_positions_a_stopped_drafter_skipped():
    """Positions a drafter that stopped early did not draft hold confidence 0, which
    would never be verified; with draft early exit, budgets read estimates there."""
    manager = make_manager(
        np.array([[0.9, 0.0], [0.9, 0.0]], dtype=np.float32), np.ones(8)
    )
    scheduled, drafts, slots = np.array([3, 3]), np.array([2, 2]), np.arange(2)
    manager.get_num_tokens(scheduled, drafts, slots)
    assert manager._batch_budget is not None
    assert manager._batch_budget[2] == 2

    manager._undrafted = UndraftedConfidence(max_num_reqs=2, num_steps=2)
    num_drafted = SimpleNamespace(np=np.array([1, 1], dtype=np.int32))
    manager._stale_num_drafted = [num_drafted]  # type: ignore[list-item]
    manager.get_num_tokens(scheduled, drafts, slots)
    assert manager._batch_budget is not None
    assert manager._batch_budget[2] == 4


def test_undrafted_confidence_averages_drafted_positions():
    """Per slot and position, the mean confidence over the proposals that drafted the
    position, shrunk towards the mean over all slots; a reset forgets the slot."""
    estimates = UndraftedConfidence(max_num_reqs=2, num_steps=3)
    confidences = np.array([[0.8, 0.6, 0.4], [0.2, 0.9, 0.7]])
    estimates.update(confidences, np.array([2, 3], dtype=np.int32), np.arange(2))

    # Each position's population mean starts from one pseudo-observation of 0.5.
    population = np.array([1.5 / 3, 2.0 / 3, 1.2 / 2])
    prior = estimates.PRIOR_COUNT * population
    expected = (np.array([0.8, 0.6, 0.0]) + prior) / (np.array([1, 1, 0]) + 20.0)
    assert estimates.mean(np.array([0]))[0] == pytest.approx(expected)
    estimates.reset(0)
    assert estimates.mean(np.array([0]))[0] == pytest.approx(population)


def test_fill_undrafted_replaces_positions_past_each_draft_count():
    confidences = np.array([[0.9, 0.8, 0.7], [0.6, 0.5, 0.4]])
    filled = fill_undrafted(confidences, np.array([1, 3]), np.full((2, 3), 0.1))
    assert filled.tolist() == [[0.9, 0.1, 0.1], [0.6, 0.5, 0.4]]


@pytest.mark.skipif(
    not torch.accelerator.is_available(), reason="needs an accelerator device"
)
def test_undrafted_estimates_fold_the_oldest_step_drafted_positions() -> None:
    """With 3 batches in flight, a step's confidences enter the estimates when
    budgets start reading them, at the positions each slot drafted."""
    accelerator = torch.accelerator.current_accelerator()
    assert accelerator is not None
    device = torch.device(accelerator.type, torch.accelerator.current_device_index())
    req_states = SimpleNamespace(device=device, num_speculative_steps=2, max_num_reqs=2)
    manager = AdaptiveVerificationManager(
        req_states,
        torch.zeros(3, dtype=torch.int32, device=device),
        num_bonus_tokens=1,
        max_total_logits=16,
        max_concurrent_batches=3,
    )
    early_exit = early_exit_module.DraftEarlyExit(
        max_num_reqs=2, num_speculative_steps=2, device=device
    )
    early_exit.num_drafted_per_req.copy_(torch.tensor([1, 2], dtype=torch.int32))
    manager.enable_draft_early_exit(early_exit)
    batch = SimpleNamespace(
        num_reqs=2,
        idx_mapping=torch.arange(2, device=device),
        idx_mapping_np=np.arange(2),
    )
    probs = torch.tensor([[0.8, 0.0], [0.6, 0.4]], device=device)
    for _ in range(3):
        manager.record_confidences(probs, batch)  # type: ignore[arg-type]

    assert manager._undrafted is not None
    assert manager._undrafted.counts.tolist() == [[1, 0], [1, 1]]
    assert manager._stale_num_drafted[manager._stale_idx].np.tolist() == [1, 2]


def test_profiled_batches_separate_kv_reads_from_token_cost(monkeypatch):
    """Profiling must not price extra drafts like extra requests: a request
    brings its whole KV, a draft only one more query row. The fit recovers the
    token-count curve and the per-KV-token cost the timings were built from."""
    manager = AdaptiveVerificationManager.__new__(AdaptiveVerificationManager)
    manager.req_states = SimpleNamespace(max_num_batched_tokens=4096, max_num_reqs=64)
    manager.num_speculative_steps = 7
    manager.num_bonus_tokens = 1
    curves: dict[str, Any] = {}
    monkeypatch.setattr(
        manager,
        "set_cost_curves",
        lambda draft, verify, kv: curves.update(draft=draft, verify=verify, kv=kv),
    )

    def dense_ms(num_tokens: int) -> float:
        return 1.0 + 0.01 * num_tokens

    kv_ms = 2e-5
    batches = list(manager.batches_to_profile([8, 1024]))
    timings = []
    for batch in batches:
        num_kv_tokens = batch["num_reqs"] * batch["context_len"] + batch["num_tokens"]
        timings.append(
            StepTimingSample(
                forward_ms=dense_ms(batch["num_tokens"]) + kv_ms * num_kv_tokens,
                drafter_ms=1.0,
                num_target_tokens=batch["num_tokens"],
                num_reqs=batch["num_reqs"],
                # Only the captured sizes replay a graph; the tail sizes run eager.
                full_cudagraph=batch["num_tokens"] <= 1024,
                num_kv_tokens=num_kv_tokens,
            )
        )
    manager.set_initial_cost_curves(timings)

    # Each size runs on the fewest requests that carry it, at two contexts.
    assert {(b["num_tokens"], b["num_reqs"]) for b in batches} == {
        (8, 1),
        (1024, 64),
        (1536, 64),
        (2048, 64),
        (4096, 64),
    }
    assert len({b["context_len"] for b in batches}) == 2
    # Tail beyond the last capture size: 1.5x then doubling to the max.
    sizes = [8, 1024, 1536, 2048, 4096]
    assert [size for size, _ in curves["verify"]] == sizes
    assert [ms for _, ms in curves["verify"]] == pytest.approx(
        [dense_ms(size) for size in sizes]
    )
    assert curves["kv"] == pytest.approx(kv_ms)
    # Eager batches must not contribute to the draft curve: keyed by request
    # count they would land inside the captured range and, once made monotonic,
    # smear that eager cost across every larger request count.
    assert curves["draft"] == [(1, 1.0), (64, 1.0)]


def test_kv_reads_are_a_fixed_cost_that_drafts_amortize():
    # The KV term is the same for every budget: on long contexts it dominates
    # the step, so drafts that would not pay for a short step pay for this one.
    manager = make_manager(
        np.array([[0.5, 0.5], [0.5, 0.5]], dtype=np.float32),
        np.array([1.0, 1.0, 1.0, 1.5, 2.0, 2.5, 3.0]),
    )
    scheduled, drafts, slots = np.array([3, 3]), np.array([2, 2]), np.arange(2)

    manager.get_num_tokens(scheduled, drafts, slots)
    assert manager._batch_budget is not None
    assert manager._batch_budget[2] == 0

    manager.kv_cost_ms_per_token = 2.5
    manager.get_num_tokens(scheduled, drafts, slots)
    assert manager._batch_budget[2] == 4


def test_compact_batch_preserves_totals_and_bounds():
    # The CPU placeholder layout must keep the batch total equal to the GPU
    # total and every verification row within decode_query_len, or downstream
    # CPU metadata desyncs from the reallocated GPU boundaries.
    manager = make_manager(
        np.array([[0.9, 0.9], [0.9, 0.9], [1.0, 1.0]], dtype=np.float32),
        np.array([1.0] * 44 + [100.0] * 3),
    )
    manager.req_states.num_computed_tokens_np = np.zeros(3, dtype=np.int32)
    manager.req_states.prefill_len.np = np.array([0, 0, 60], dtype=np.int32)
    scheduled = np.array([3, 3, 40], dtype=np.int32)
    drafts = np.array([2, 2, 0], dtype=np.int32)
    num_tokens = manager.get_num_tokens(scheduled, drafts, np.arange(3))
    cu_num_logits_np = np.array([0, 3, 6, 7], dtype=np.int32)
    compacted, _ = manager.compact_batch(drafts, scheduled, cu_num_logits_np)

    assert int(compacted.sum()) == num_tokens
    num_steps = manager.num_speculative_steps
    assert (compacted[:2] <= 1 + num_steps).all()
    assert compacted[2] == 40


def test_budget_caps_at_one_rejection_sampler_chunk():
    # The chunked verification path cannot address the compacted logits
    # layout, so the budget must keep total logits within a single chunk.
    manager = make_manager(
        np.array([[0.9, 0.9], [0.9, 0.9]], dtype=np.float32),
        np.ones(7),
    )
    manager._max_total_logits = 3  # 2 bonus logits + at most 1 draft
    manager.get_num_tokens(np.array([3, 3]), np.array([2, 2]), np.arange(2))
    assert manager._batch_budget is not None
    assert manager._batch_budget.draft_budget <= 1


@pytest.mark.parametrize(
    ("graph_tokens", "max_total_logits", "expected_budget"),
    [(5, 16, 3), (8, 16, 4), (8, 3, 1)],
    ids=["graph", "scheduled-drafts", "logits"],
)
def test_refill_draft_budget_limits(graph_tokens, max_total_logits, expected_budget):
    """Refilling a DP-synced graph stops at the tightest of its three limits."""
    # Any draft is too expensive, so the initial budget is zero.
    manager = make_manager(
        np.full((2, 2), 0.9, dtype=np.float32), np.array([1.0] * 3 + [100.0] * 4)
    )
    manager._max_total_logits = max_total_logits
    num_tokens = manager.get_num_tokens(
        np.array([3, 3]), np.array([2, 2]), np.arange(2)
    )
    assert num_tokens == 2

    batch_desc = SimpleNamespace(
        cg_mode=CUDAGraphMode.FULL, max_query_len=3, num_tokens=graph_tokens
    )
    num_tokens = manager.refill_draft_budget(
        batch_desc, SimpleNamespace(), num_tokens, decode_graph_eligible=True
    )
    assert num_tokens == 2 + expected_budget
    assert manager._batch_budget is not None
    assert manager._batch_budget[2] == expected_budget


def test_zero_budget_rebuilds_cpu_cu_num_logits():
    # When one bonus row per request already overflows a verification chunk, the
    # budget clamps to zero but the batch still needs chunking. Every capacity is
    # zeroed on device, so the CPU can name that layout exactly -- and must, since
    # _iter_request_chunks slices the compacted logits with these offsets.
    #
    # The third request is a chunked prefill (no drafts, still mid-prompt). The
    # runner gives *every* request num_bonus_tokens logits rows regardless
    # (num_logits = num_draft_tokens_per_req + num_bonus_tokens), so the rebuilt
    # offsets stay uniform rather than skipping non-verification rows.
    manager = make_manager(
        np.array([[0.9, 0.9], [0.9, 0.9], [1.0, 1.0]], dtype=np.float32),
        np.ones(64),
    )
    manager.req_states.num_computed_tokens_np = np.zeros(3, dtype=np.int32)
    manager.req_states.prefill_len.np = np.array([0, 0, 60], dtype=np.int32)
    manager._max_total_logits = 2  # < 3 requests * 1 bonus token

    scheduled = np.array([3, 3, 40], dtype=np.int32)
    drafts = np.array([2, 2, 0], dtype=np.int32)
    manager.get_num_tokens(scheduled, drafts, np.arange(3))
    assert manager._batch_budget is not None
    assert manager._batch_budget.draft_budget == 0

    scheduled_cu_num_logits = np.array([0, 3, 6, 7], dtype=np.int32)
    compacted, cu_num_logits_np = manager.compact_batch(
        drafts, scheduled, scheduled_cu_num_logits
    )

    # One bonus row per request, matching cumsum(capacities + num_bonus_tokens)
    # with every capacity zeroed -- the prefill row included.
    expected = np.arange(4, dtype=np.int32) * manager.num_bonus_tokens
    assert np.array_equal(cu_num_logits_np, expected)
    assert cu_num_logits_np.dtype == scheduled_cu_num_logits.dtype
    # The prefill keeps its scheduled tokens; only drafts are dropped.
    assert np.array_equal(compacted, np.array([1, 1, 40], dtype=np.int32))


def global_topk_budget(
    confidence_probs: torch.Tensor,
    idx_mapping: torch.Tensor,
    capacities: torch.Tensor,
    draft_budget: int,
) -> torch.Tensor:
    survival = confidence_probs[idx_mapping].cumprod(dim=1)
    steps = torch.arange(survival.shape[1], device=survival.device)
    survival = survival.masked_fill(steps >= capacities[:, None], -float("inf"))
    admitted = torch.zeros(survival.numel(), dtype=torch.bool, device=survival.device)
    admitted[survival.flatten().topk(draft_budget).indices] = True
    return admitted.view_as(survival).sum(dim=1, dtype=torch.int32)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("num_steps", [3, 8])
@pytest.mark.parametrize("num_reqs", [1, 2, 300])
def test_draft_budget_kernel_matches_global_topk(num_steps, num_reqs):
    """With distinct survivals the per-request admits equal a global top-k."""
    max_num_reqs = 512
    gen = torch.Generator(device="cuda").manual_seed(num_reqs * num_steps)
    confidence_probs = torch.rand(max_num_reqs, num_steps, device="cuda", generator=gen)
    idx_mapping = torch.randperm(max_num_reqs, device="cuda", generator=gen)
    idx_mapping = idx_mapping[:num_reqs]
    scheduled = torch.randint(
        1, num_steps + 1, (num_reqs,), dtype=torch.int32, device="cuda", generator=gen
    )
    scheduled[0] = num_steps
    survival = torch.empty(max_num_reqs * num_steps, dtype=torch.int32, device="cuda")
    num_scheduled = int(scheduled.sum())
    # The caller only invokes the kernel when the budget binds.
    budgets = {1, num_scheduled // 2, num_scheduled - 1}
    for draft_budget in sorted(b for b in budgets if 0 < b < num_scheduled):
        capacities = scheduled.clone()
        assign_draft_token_budget(
            confidence_probs, idx_mapping, capacities, draft_budget, survival
        )
        expected = global_topk_budget(
            confidence_probs, idx_mapping, scheduled, draft_budget
        )
        assert torch.equal(capacities, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_draft_budget_kernel_admits_exact_budget_on_ties():
    """Tied survivals are handed out in request order, across request blocks."""
    num_reqs, num_steps = 300, 3
    confidence_probs = torch.ones(num_reqs, num_steps, device="cuda")
    idx_mapping = torch.arange(num_reqs, device="cuda")
    capacities = torch.full((num_reqs,), num_steps, dtype=torch.int32, device="cuda")
    survival = torch.empty(num_reqs * num_steps, dtype=torch.int32, device="cuda")
    assign_draft_token_budget(confidence_probs, idx_mapping, capacities, 800, survival)
    assert capacities.tolist() == [3] * 266 + [2] + [0] * 33


def test_remaining_output_cap_prevents_tail_budget_stealing(monkeypatch):
    """Finishing requests must not steal limited draft budget from active ones."""
    # Req "finishing" has high confidence (0.99) but only 1 output token left
    # (cap = 0 useful drafts because the bonus token completes max_tokens).
    # Req "active" has lower confidence (0.80) and 64 output tokens left.
    confidences = np.array(
        [[0.99, 0.99, 0.99, 0.99], [0.80, 0.80, 0.80, 0.80]], dtype=np.float32
    )
    # Verify costs allow 4 drafts cleanly (total 6 tokens) then cliff sharply.
    verify_cost_ms = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 100.0, 100.0, 100.0])
    manager = make_manager(confidences, verify_cost_ms)
    manager.req_states.req_id_to_index = {"finishing": 0, "active": 1}
    manager.req_states.prompt_len = SimpleNamespace(
        np=np.array([10, 10], dtype=np.int32)
    )
    manager.req_states.max_seq_len = np.array([20, 84], dtype=np.int32)
    manager.req_states.min_num_output_tokens = np.array([9, 10], dtype=np.int32)

    num_tokens = manager.get_num_tokens(
        np.array([5, 5], dtype=np.int32),
        np.array([4, 4], dtype=np.int32),
        np.array([0, 1], dtype=np.int32),
    )
    assert manager._batch_budget is not None
    assert manager._batch_budget.eligible_drafts.tolist() == [0, 4]
    assert manager._batch_budget.num_non_draft_tokens.tolist() == [1, 1]
    assert manager._batch_budget.draft_budget == 4
    assert num_tokens == 6

    # Reallocation keeps finishing at 0 and grants all 4 slots to active, while
    # returning CPU-known admitted counts for batch-sharded sampling with ZERO
    # D2H copy or event synchronization when all eligible drafts are admitted.
    manager._confidence_probs = torch.from_numpy(confidences)
    manager._batch_draft_capacity = torch.empty(2, dtype=torch.int32)
    manager._num_non_draft_tokens = torch.empty(2, dtype=torch.int32)
    manager._cu_num_logits = torch.empty(3, dtype=torch.int32)
    manager.query_start_loc = torch.empty(3, dtype=torch.int32)
    manager._draft_survival = None
    manager._copy_admitted_drafts_to_host = True
    manager._admitted_drafts_cpu = torch.empty(2, dtype=torch.int32)

    def _forbid_sync():
        raise AssertionError("Unexpected GPU sync when CPU-known eligible drafts fit")

    manager._admitted_drafts_event = SimpleNamespace(
        record=_forbid_sync, synchronize=_forbid_sync
    )
    manager._copy_stream = SimpleNamespace(wait_stream=lambda s: _forbid_sync())
    manager.req_states.device = torch.device("cpu")
    monkeypatch.setattr(
        adaptive_module,
        "async_tensor_h2d",
        lambda array, *, out: out.copy_(torch.from_numpy(array)),
    )

    cu_num_logits, query_start_loc, total_drafts, admitted = manager.reallocate_drafts(
        torch.arange(2)
    )
    assert total_drafts == 4
    assert cu_num_logits.tolist() == [0, 1, 6]
    assert query_start_loc.tolist() == [0, 1, 6]
    assert admitted is not None
    assert admitted.wait().tolist() == [0, 4]


@pytest.mark.parametrize(
    ("remaining_output", "expected_cap"),
    [(1, 0), (2, 1), (3, 2), (5, 4), (10, 4)],
)
def test_remaining_output_cap_exact_boundaries(remaining_output, expected_cap):
    """Per-request draft eligibility matches clamp(remaining - bonus, 0, K)."""
    confidences = np.array([[0.95, 0.95, 0.95, 0.95]], dtype=np.float32)
    verify_cost_ms = np.ones(10)
    manager = make_manager(confidences, verify_cost_ms)
    manager.req_states.req_id_to_index = {"req": 0}
    manager.req_states.prompt_len = SimpleNamespace(np=np.array([16], dtype=np.int32))
    manager.req_states.max_seq_len = np.array(
        [16 + 10], dtype=np.int32
    )  # max_tokens = 10
    manager.req_states.min_num_output_tokens = np.array(
        [10 - remaining_output], dtype=np.int32
    )

    num_tokens = manager.get_num_tokens(
        np.array([5], dtype=np.int32),
        np.array([4], dtype=np.int32),
        np.array([0], dtype=np.int32),
    )
    assert manager._batch_budget is not None
    assert manager._batch_budget.eligible_drafts.tolist() == [expected_cap]
    assert manager._batch_budget.num_non_draft_tokens.tolist() == [1]
    assert manager._batch_budget.draft_budget == expected_cap
    assert num_tokens == 1 + expected_cap


def test_scheduler_min_num_output_tokens_conservative_under_async():
    """Async placeholders count only guaranteed bonus tokens, not optimistic drafts."""
    from vllm.v1.core.sched.scheduler import Scheduler

    sched = Scheduler.__new__(Scheduler)
    sched.num_sampled_tokens_per_step = 1

    # Synchronous: no placeholders -> exact confirmed output count.
    sync_req = SimpleNamespace(
        num_output_tokens=4,
        num_output_placeholders=0,
        num_output_placeholder_steps=0,
        max_tokens=10,
    )
    assert sched._min_num_output_tokens(sync_req) == 4

    # Async with 1 in-flight step of K=5 (6 optimistic placeholders): even if
    # all 5 drafts are rejected, at least 1 bonus token is guaranteed -> 4+1=5
    # (NOT optimistic 4+6=10 which would falsely zero out the next step's cap).
    async_req = SimpleNamespace(
        num_output_tokens=4,
        num_output_placeholders=6,
        num_output_placeholder_steps=1,
        max_tokens=10,
    )
    assert sched._min_num_output_tokens(async_req) == 5
    # Remaining conservative output is 10 - 5 = 5 -> max useful drafts = 4.
    assert not sched._drafts_unused(
        SimpleNamespace(
            num_tokens=20,
            num_output_tokens=4,
            num_output_placeholders=6,
            num_output_placeholder_steps=1,
            max_tokens=10,
        ),
        num_computed_tokens=20,
        num_new_tokens=6,
    )


def test_remaining_output_cap_prefix_cache_resume_and_stop_tokens():
    """Prefix caching, preemption resume, and stop tokens preserve exact caps."""
    from vllm.v1.worker.gpu.states import RequestState

    req_states = RequestState(
        max_num_reqs=4,
        max_model_len=64,
        max_num_batched_tokens=64,
        num_speculative_steps=4,
        vocab_size=128,
        device=torch.device("cpu"),
    )
    # Fresh prefix-cached request: 8/10 prompt tokens cached, 0 outputs so far,
    # max_tokens=3 -> remaining=3 -> max useful drafts=2.
    req_states.add_request(
        req_id="prefix_hit",
        prompt_len=10,
        all_token_ids=list(range(10)),
        num_computed_tokens=8,
        max_tokens=3,
    )
    # Preempted/resumed request: 10 prompt + 6 already-emitted outputs,
    # max_tokens=8 -> remaining=2 -> max useful drafts=1.
    req_states.add_request(
        req_id="resumed",
        prompt_len=10,
        all_token_ids=list(range(16)),
        num_computed_tokens=0,
        max_tokens=8,
    )
    assert (
        req_states.min_num_output_tokens[req_states.req_id_to_index["prefix_hit"]] == 0
    )
    assert req_states.min_num_output_tokens[req_states.req_id_to_index["resumed"]] == 6

    confidences = np.full((4, 4), 0.95, dtype=np.float32)
    verify_cost_ms = np.ones(32)
    manager = make_manager(confidences, verify_cost_ms)
    manager.req_states = req_states
    req_states.num_computed_tokens_np[req_states.req_id_to_index["prefix_hit"]] = 10
    req_states.num_computed_tokens_np[req_states.req_id_to_index["resumed"]] = 16

    # Unverified draft token IDs (e.g., EOS/stop tokens like 2) must never
    # pre-truncate the verification budget; only deterministic max_tokens caps it.
    slots = np.array(
        [
            req_states.req_id_to_index["prefix_hit"],
            req_states.req_id_to_index["resumed"],
        ],
        dtype=np.int32,
    )
    num_tokens = manager.get_num_tokens(
        np.array([5, 5], dtype=np.int32),
        np.array([4, 4], dtype=np.int32),
        slots,
    )
    assert manager._batch_budget is not None
    assert manager._batch_budget.eligible_drafts.tolist() == [2, 1]
    assert manager._batch_budget.num_non_draft_tokens.tolist() == [1, 1]
    assert manager._batch_budget.draft_budget == 3
    assert num_tokens == 5


def test_max_seq_len_clamps_max_model_len_and_int32_overflow():
    """Large max_tokens clamps to max_model_len without int32 overflow."""
    from vllm.sampling_params import SamplingParams
    from vllm.v1.worker.gpu.states import RequestState

    sp = SamplingParams(max_tokens=(1 << 31) - 1, ignore_eos=True, stop_token_ids=[2])
    req_states = RequestState(
        max_num_reqs=2,
        max_model_len=64,
        max_num_batched_tokens=64,
        num_speculative_steps=4,
        vocab_size=128,
        device=torch.device("cpu"),
    )
    req_states.add_request(
        req_id="long_req",
        prompt_len=32,
        all_token_ids=list(range(32)),
        num_computed_tokens=32,
        max_tokens=sp.max_tokens,
    )
    idx = req_states.req_id_to_index["long_req"]
    assert int(req_states.max_seq_len[idx]) == 64

    confidences = np.full((2, 4), 0.95, dtype=np.float32)
    manager = make_manager(confidences, np.ones(16))
    manager.req_states = req_states

    # Well before max_model_len: stop_token_ids=[2] in drafts must not truncate.
    req_states.min_num_output_tokens[idx] = 10
    manager.get_num_tokens(
        np.array([5], dtype=np.int32),
        np.array([4], dtype=np.int32),
        np.array([idx], dtype=np.int32),
    )
    assert manager._batch_budget is not None
    assert manager._batch_budget.eligible_drafts.tolist() == [4]

    # 2 tokens remaining before max_model_len=64 -> max useful drafts = 1.
    req_states.min_num_output_tokens[idx] = 30
    manager.get_num_tokens(
        np.array([5], dtype=np.int32),
        np.array([4], dtype=np.int32),
        np.array([idx], dtype=np.int32),
    )
    assert manager._batch_budget is not None
    assert manager._batch_budget.eligible_drafts.tolist() == [1]


def test_e2e_cached_request_data_to_runner_update_and_av_cap(monkeypatch):
    """CachedRequestData.min_num_output_tokens propagates from Scheduler to AV."""
    from vllm.v1.core.sched.output import CachedRequestData
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu.states import RequestState

    sched = Scheduler.__new__(Scheduler)
    sched.num_sampled_tokens_per_step = 1
    req_states = RequestState(
        max_num_reqs=4,
        max_model_len=64,
        max_num_batched_tokens=64,
        num_speculative_steps=4,
        vocab_size=128,
        device=torch.device("cpu"),
    )
    req_states.add_request(
        req_id="r0",
        prompt_len=10,
        all_token_ids=list(range(10)),
        num_computed_tokens=10,
        max_tokens=10,
    )

    # Async step with 7 confirmed outputs + 1 in-flight step (5 optimistic
    # placeholders): conservative min_num_output_tokens = 8 (remaining=2 -> cap=1).
    async_req = SimpleNamespace(
        num_output_tokens=7,
        num_output_placeholders=5,
        num_output_placeholder_steps=1,
        max_tokens=10,
    )
    min_out = sched._min_num_output_tokens(async_req)
    assert min_out == 8

    cached = CachedRequestData(
        req_ids=["r0"],
        new_token_ids=[[]],
        new_block_ids=[None],
        num_computed_tokens=[18],
        num_output_tokens=[7],
        min_num_output_tokens=[min_out],
    )
    assert "min_num_output_tokens=[8]" in cached.anon_repr()

    runner = GPUModelRunner.__new__(GPUModelRunner)
    runner.req_states = req_states
    runner.block_tables = SimpleNamespace(append_block_ids=lambda *a, **kw: None)
    runner.kv_block_zeroer = None
    sched_out = SimpleNamespace(
        scheduled_cached_reqs=cached,
        new_block_ids_to_zero=[],
        kv_cache_block_copies=None,
    )
    runner.update_requests(sched_out)
    assert int(req_states.min_num_output_tokens[req_states.req_id_to_index["r0"]]) == 8

    manager = make_manager(np.full((4, 4), 0.95, dtype=np.float32), np.ones(16))
    manager.req_states = req_states
    r0_slot = np.array([req_states.req_id_to_index["r0"]], dtype=np.int32)
    num_tokens = manager.get_num_tokens(
        np.array([5], dtype=np.int32), np.array([4], dtype=np.int32), r0_slot
    )
    assert manager._batch_budget is not None
    assert manager._batch_budget.eligible_drafts.tolist() == [1]
    assert num_tokens == 2

    # Next step after all 4 drafts rejected: confirmed=8, 0 in-flight -> min_out=8,
    # still conservative and accurate.
    cached_next = CachedRequestData(
        req_ids=["r0"],
        new_token_ids=[[]],
        new_block_ids=[None],
        num_computed_tokens=[18],
        num_output_tokens=[8],
        min_num_output_tokens=[8],
    )
    runner.update_requests(
        SimpleNamespace(
            scheduled_cached_reqs=cached_next,
            new_block_ids_to_zero=[],
            kv_cache_block_copies=None,
        )
    )
    assert (
        manager.get_num_tokens(
            np.array([5], dtype=np.int32), np.array([4], dtype=np.int32), r0_slot
        )
        == 2
    )


def test_compact_batch_respects_eligible_draft_caps_and_preserves_logits_bound():
    """compact_batch must never assign proxy draft tokens to finishing requests
    capped to 0 remaining drafts, nor exceed any request's eligible cap, while
    preserving raw cu_num_logits_np whenever draft_budget > 0 for BatchSharder."""
    from vllm.v1.worker.gpu.states import RequestState

    req_states = RequestState(
        max_num_reqs=4,
        max_model_len=64,
        max_num_batched_tokens=64,
        num_speculative_steps=4,
        vocab_size=128,
        device=torch.device("cpu"),
    )
    # r0: remaining = 1 -> eligible cap = 0 (finishing);
    # r1: remaining = 2 -> eligible cap = 1;
    # r2: remaining = 10 -> eligible cap = 4.
    for req_id, max_toks, min_out in (("r0", 5, 4), ("r1", 6, 4), ("r2", 14, 4)):
        req_states.add_request(
            req_id=req_id,
            prompt_len=4,
            all_token_ids=[1, 2, 3, 4],
            num_computed_tokens=4,
            max_tokens=max_toks,
        )
        idx = req_states.req_id_to_index[req_id]
        req_states.min_num_output_tokens[idx] = min_out

    # Steep verify cost after budget 3 forces draft_budget = 3 < eligible_total (5).
    verify_costs = np.array(
        [
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            100.0,
            100.0,
            100.0,
            100.0,
            100.0,
            100.0,
            100.0,
            100.0,
            100.0,
        ],
        dtype=np.float64,
    )
    manager = make_manager(np.full((4, 4), 0.95, dtype=np.float32), verify_costs)
    manager.req_states = req_states
    slots = np.array(
        [req_states.req_id_to_index[r] for r in ("r0", "r1", "r2")], dtype=np.int32
    )
    num_scheduled = np.array([5, 5, 5], dtype=np.int32)
    num_drafts = np.array([4, 4, 4], dtype=np.int32)
    raw_cu_logits = np.array([0, 5, 10, 15], dtype=np.int32)

    num_tokens = manager.get_num_tokens(num_scheduled, num_drafts, slots)
    assert num_tokens == 6  # 3 non-draft + 3 budget
    assert manager._batch_budget is not None
    assert manager._batch_budget.eligible_drafts.tolist() == [0, 1, 4]
    assert manager._batch_budget.draft_budget == 3

    compacted, cu_logits = manager.compact_batch(
        num_drafts, num_scheduled, raw_cu_logits
    )
    # r0 gets 0 drafts (1 total), r1 capped at 1 (2 total), r2 gets 2 (3 total).
    assert compacted.tolist() == [1, 2, 3]
    assert np.array_equal(cu_logits, raw_cu_logits)


def test_prefill_placeholder_drafts_excluded_from_eligible_budget():
    """Fresh 1-token prompts padded with placeholder drafts for FULL graphs
    must have 0 eligible drafts so CPU proxy query_start_loc matches GPU
    admission and never aliases rows across adjacent requests."""
    from vllm.v1.worker.gpu.states import RequestState

    req_states = RequestState(
        max_num_reqs=4,
        max_model_len=64,
        max_num_batched_tokens=64,
        num_speculative_steps=2,
        vocab_size=128,
        device=torch.device("cpu"),
    )
    # A (slot 0): finishing decode (remaining=1 -> cap=0).
    # B (slot 1), C (slot 2): fresh 1-token prompts (computed=0 < prefill=1)
    # with scheduler-padded placeholder drafts scheduled_drafts=[2, 2, 2].
    req_states.add_request(
        "A",
        prompt_len=4,
        all_token_ids=[1, 2, 3, 4],
        num_computed_tokens=4,
        max_tokens=5,
    )
    req_states.min_num_output_tokens[req_states.req_id_to_index["A"]] = 4
    req_states.add_request(
        "B", prompt_len=1, all_token_ids=[5], num_computed_tokens=0, max_tokens=16
    )
    req_states.add_request(
        "C", prompt_len=1, all_token_ids=[6], num_computed_tokens=0, max_tokens=16
    )

    verify_costs = np.ones(16, dtype=np.float64)
    manager = make_manager(np.full((4, 2), 0.95, dtype=np.float32), verify_costs)
    manager.req_states = req_states
    slots = np.array(
        [req_states.req_id_to_index[r] for r in ("A", "B", "C")], dtype=np.int32
    )
    num_scheduled = np.array([3, 3, 3], dtype=np.int32)
    num_drafts = np.array([2, 2, 2], dtype=np.int32)
    raw_cu_logits = np.array([0, 3, 6, 9], dtype=np.int32)

    num_tokens = manager.get_num_tokens(num_scheduled, num_drafts, slots)
    assert num_tokens == 3
    assert manager._batch_budget is not None
    assert manager._batch_budget.eligible_drafts.tolist() == [0, 0, 0]
    assert manager._batch_budget.draft_budget == 0
    compacted, cu_logits = manager.compact_batch(
        num_drafts, num_scheduled, raw_cu_logits
    )
    assert compacted.tolist() == [1, 1, 1]
    assert cu_logits.tolist() == [0, 1, 2, 3]
