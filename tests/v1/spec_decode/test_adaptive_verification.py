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
    build_cost_tables_from_curves,
    fill_undrafted,
    fit_verify_cost_model,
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
    _, _, draft_budget = manager._batch_budget
    assert draft_budget <= 1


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
    _, _, draft_budget = manager._batch_budget
    assert draft_budget == 0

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


def test_fit_verify_cost_model_uses_per_size_kv_slope_and_clamps_noise():
    """Subtracting each size's own KV secant slope preserves `dense_curve` and
    tail extrapolation when KV slopes vary 30x across batch sizes, while noisy
    negative slopes clamp to 0 without inflating `dense_ms`."""
    specs = [
        (4, 1, 4.0, 4.4e-4),
        (48, 12, 5.5, 8.0e-5),
        (128, 32, 9.0, 2.5e-5),
        (256, 64, 14.0, 1.4e-5),
    ]
    samples = [
        StepTimingSample(
            forward_ms=dense + slope * (reqs * ctx + size),
            drafter_ms=1.0,
            num_target_tokens=size,
            num_reqs=reqs,
            full_cudagraph=True,
            num_kv_tokens=reqs * ctx + size,
        )
        for size, reqs, dense, slope in specs
        for ctx in (512, 4096)
    ]
    # Add a noisy size where `hi` happened to time slightly faster than `lo`.
    samples.extend(
        [
            StepTimingSample(4.8, 1.0, 16, 4, True, 4 * 512 + 16),
            StepTimingSample(4.6, 1.0, 16, 4, True, 4 * 4096 + 16),
        ]
    )

    dense_curve, kv_ms = fit_verify_cost_model(samples)
    curve_by_size = dict(dense_curve)

    for size, _, expected_dense, _ in specs:
        assert curve_by_size[size] == pytest.approx(expected_dense)
    assert curve_by_size[16] == pytest.approx(4.7)
    assert kv_ms == pytest.approx(
        float(np.median([4.4e-4, 8.0e-5, 2.5e-5, 1.4e-5, -1.396648e-5]))
    )

    _, verify_table = build_cost_tables_from_curves(
        [(1, 1.0), (64, 1.0)],
        dense_curve,
        max_num_reqs=64,
        max_batch_tokens=512,
        cudagraph_limit=256,
    )
    expected_tail_slope = (14.0 - 9.0) / (256 - 128)
    assert verify_table[512] == pytest.approx(14.0 + expected_tail_slope * 256)


def test_batches_to_profile_caps_reqs_and_clamps_context_to_max_model_len():
    """`batches_to_profile` respects `max_probe_reqs` and clamps probe contexts
    so no batch exceeds `max_model_len` while decode sizes keep two KV points."""
    manager = AdaptiveVerificationManager.__new__(AdaptiveVerificationManager)
    manager.req_states = SimpleNamespace(max_num_batched_tokens=512, max_num_reqs=64)
    manager.num_speculative_steps = 3

    batches = list(
        manager.batches_to_profile([4, 32, 128], max_probe_reqs=6, max_model_len=512)
    )
    assert max(b["num_reqs"] for b in batches) == 6
    assert {b["num_reqs"] for b in batches if b["num_tokens"] >= 32} == {6}
    for b in batches:
        per_req_query = -(-b["num_tokens"] // b["num_reqs"])
        assert b["context_len"] + per_req_query <= 512
    assert {b["context_len"] for b in batches if b["num_tokens"] == 4} == {63, 508}

    single_req_batches = [
        b
        for b in manager.batches_to_profile(
            [4, 512], max_probe_reqs=1, max_model_len=512
        )
        if b["num_tokens"] == 512
    ]
    assert len(single_req_batches) == 5
    assert {b["context_len"] for b in single_req_batches} == {0}


def test_probe_kv_utils_isolates_mamba_circular_buffer_and_attention():
    """Pool-0 probe staging gives `MambaSpec`, `CircularBufferManager` C2 ring
    blocks, and `AttentionSpec` groups pairwise-disjoint non-zero block IDs and
    collects every dirtied pool-0 block for post-probe zeroing."""
    from vllm.v1.core.single_type_kv_cache_manager import (
        CircularBufferManager,
        FullAttentionManager,
        MambaManager,
        SlidingWindowManager,
    )
    from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheGroup, MambaSpec
    from vllm.v1.worker.gpu.block_table import BlockTables
    from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
    from vllm.v1.worker.gpu.spec_decode.probe_kv_utils import (
        build_dummy_state_slot_plan,
        collect_touched_pool0_blocks,
        populate_dummy_state_slots,
        set_dummy_probe_context,
    )

    device = torch.device("cpu")
    attn_spec = AttentionSpec(
        block_size=16, num_kv_heads=2, head_size=64, dtype=torch.bfloat16
    )
    ring_spec = AttentionSpec(
        block_size=8, num_kv_heads=1, head_size=64, head_size_v=0, dtype=torch.float32
    )
    mamba_spec = MambaSpec(
        shapes=((4, 8), (2, 8, 8)),
        dtypes=(torch.bfloat16, torch.float32),
        block_size=256,
    )
    g_full = KVCacheGroup.from_layers(
        {"attn.0": FullAttentionManager.layer_config(attn_spec)}
    )
    g_swa = KVCacheGroup.from_layers(
        {"swa.0": SlidingWindowManager.layer_config(attn_spec, sliding_window=64)}
    )
    g_ring = KVCacheGroup.from_layers(
        {"ring.0": CircularBufferManager.layer_config(ring_spec)}
    )
    g_mamba = KVCacheGroup.from_layers(
        {
            "gdn.0": MambaManager.layer_config(
                mamba_spec, enable_prefix_caching=True, num_speculative_blocks=3
            )
        }
    )

    # 1. CircularBufferManager + FullAttention (C2 ring isolation without Mamba).
    ring_groups = [g_full, g_ring]
    ring_plan = build_dummy_state_slot_plan(
        ring_groups, committed_blocks=32, max_num_reqs=3
    )
    assert ring_plan is not None
    assert ring_plan.max_num_reqs == 3
    assert ring_plan.reserved_pool0_blocks == 4

    buf_ring = InputBuffers(4, 16, device)
    batch_ring = InputBatch.make_dummy(3, 12, buf_ring, uniform_token_count=4)
    bt_ring = BlockTables([16, 8], 4, 16, [64, 1], device)
    tables_ring = bt_ring.get_dummy_block_tables(batch_ring.num_reqs_after_padding)
    touched_ring: dict[int, int] = {}
    eff_ctx = set_dummy_probe_context(
        batch_ring,
        tables_ring,
        context_len=64,
        num_kv_blocks_per_group=[32, 32],
        max_model_len=1024,
        kv_cache_groups=ring_groups,
        reserved_pool0_blocks=ring_plan.reserved_pool0_blocks,
        touched_pool0_ranges=touched_ring,
    )
    populate_dummy_state_slots(batch_ring, tables_ring, ring_plan)
    assert eff_ctx == 64
    assert tables_ring[1][:3, 0].tolist() == [1, 2, 3]
    assert int(tables_ring[0][:3, :5].min().item()) >= 4
    cleaned_ring = collect_touched_pool0_blocks(touched_ring, ring_plan, 32)
    assert {0, 1, 2, 3}.issubset(cleaned_ring)
    assert set(tables_ring[0][:3, :5].flatten().tolist()).issubset(cleaned_ring)

    # 2. Combined Mamba + CircularBuffer + FullAttention + SlidingWindow in pool 0.
    combo_groups = [g_full, g_swa, g_mamba, g_ring]
    combo_plan = build_dummy_state_slot_plan(
        combo_groups, committed_blocks=128, max_num_reqs=2
    )
    assert combo_plan is not None
    assert combo_plan.max_num_reqs == 2
    assert combo_plan.reserved_pool0_blocks == 11  # 1 + 2*4 (Mamba) + 2*1 (Ring)

    buf_combo = InputBuffers(4, 512, device)
    batch_combo = InputBatch.make_dummy(2, 8, buf_combo, uniform_token_count=4)
    bt_combo = BlockTables([16, 16, 256, 8], 4, 512, [64, 64, 16, 1], device)
    tables_combo = bt_combo.get_dummy_block_tables(batch_combo.num_reqs_after_padding)
    touched_combo: dict[int, int] = {}
    set_dummy_probe_context(
        batch_combo,
        tables_combo,
        context_len=512,
        num_kv_blocks_per_group=[128, 128, 128, 128],
        max_model_len=2048,
        kv_cache_groups=combo_groups,
        reserved_pool0_blocks=combo_plan.reserved_pool0_blocks,
        touched_pool0_ranges=touched_combo,
    )
    populate_dummy_state_slots(batch_combo, tables_combo, combo_plan)

    # seq_len = 516 -> Mamba first_col = 515 // 256 = 2 -> cols 2..5 get [1..8].
    mamba_ids = set(tables_combo[2][:2, 2:6].flatten().tolist())
    ring_ids = set(tables_combo[3][:2, 0].tolist())
    full_ids = set(tables_combo[0][:2, :33].flatten().tolist())
    swa_ids = set(tables_combo[1][:2, :33].flatten().tolist())
    assert mamba_ids == set(range(1, 9))
    assert ring_ids == {9, 10}
    assert min(full_ids) >= 11 and min(swa_ids) >= 11
    assert full_ids.isdisjoint(swa_ids)
    assert len(full_ids) > len(swa_ids)

    # Zero-context eager tail still populates disjoint Mamba & ring slots.
    batch_l0 = InputBatch.make_dummy(1, 512, buf_combo)
    tables_l0 = bt_combo.get_dummy_block_tables(batch_l0.num_reqs_after_padding)
    populate_dummy_state_slots(batch_l0, tables_l0, combo_plan)
    assert tables_l0[2][0, 1:5].tolist() == [1, 2, 3, 4]
    assert tables_l0[3][0, 0].item() == 9
    assert tables_l0[0].eq(0).all() and tables_l0[1].eq(0).all()

    cleaned_combo = collect_touched_pool0_blocks(touched_combo, combo_plan, 128)
    assert (mamba_ids | ring_ids | full_ids | swa_ids | {0}).issubset(cleaned_combo)
    assert (
        build_dummy_state_slot_plan(combo_groups, committed_blocks=5, max_num_reqs=2)
        is None
    )


def test_dp_probe_syncs_max_model_len_for_identical_replays():
    """Heterogeneous rank max_model_len values must reduce to one probe plan."""
    import contextlib
    from unittest.mock import patch

    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu.spec_decode.adaptive_verification import (
        AdaptiveVerificationManager,
    )

    # Without reducing max_model_len, differing rank limits emit different counts.
    def _plan(limit: int) -> list[tuple[int, int, int]]:
        mgr = AdaptiveVerificationManager.__new__(AdaptiveVerificationManager)
        mgr.num_speculative_steps = 3
        mgr.num_bonus_tokens = 1
        mgr.req_states = type(
            "RS", (), {"max_num_reqs": 1, "max_num_batched_tokens": 32}
        )()
        return [
            (b["num_reqs"], b["num_tokens"], b["context_len"])
            for b in mgr.batches_to_profile(
                [1, 2, 3, 4], max_probe_reqs=1, max_model_len=limit
            )
        ]

    assert len(_plan(32)) != len(_plan(64))
    assert _plan(min(32, 64)) == _plan(32)

    # Verify profile_adaptive_verification reduces both committed blocks and
    # max_model_len via DP all-reduce while keeping local blocks for cleanup.
    reduced_args: list[int] = []
    seen_limits: list[int] = []
    cleanup_limits: list[int] = []

    class _FakeDP:
        cpu_group = object()

        def broadcast_object(self, obj, src=0):
            return obj

    class _FakeAV:
        cost_tables = None
        kv_cost_ms_per_token = 0.0

        def batches_to_profile(
            self, capture_sizes, max_probe_reqs=None, max_model_len=None
        ):
            seen_limits.append(max_model_len)
            return []

        def set_initial_cost_curves(self, timings):
            pass

    runner = GPUModelRunner.__new__(GPUModelRunner)
    runner.parallel_config = type("PC", (), {"data_parallel_size": 2})()
    runner.max_model_len = 64
    runner.adaptive_verification = _FakeAV()
    runner.cudagraph_manager = type(
        "CG", (), {"captured_token_counts": lambda self: [1, 2, 3, 4]}
    )()
    runner.kv_cache_config = type("KV", (), {"kv_cache_groups": []})()
    runner.compilation_config = type("CC", (), {"static_forward_context": {}})()
    runner.step_timing = type(
        "ST", (), {"collect": lambda self: contextlib.nullcontext([])}
    )()
    runner._num_committed_kv_blocks = lambda: 128
    runner._max_spec_dummy_reqs = lambda: 4
    runner._finish_av_probe_cleanup = lambda sp, hm, mt, touched, local_blocks: (
        cleanup_limits.append(local_blocks)
    )

    def _fake_all_reduce(group, val):
        reduced_args.append(val)
        return 32 if val == 64 else 96

    with (
        patch(
            "vllm.v1.worker.gpu.model_runner.should_skip_dp_coordination",
            return_value=False,
        ),
        patch("vllm.v1.worker.gpu.model_runner.get_dp_group", return_value=_FakeDP()),
        patch(
            "vllm.v1.worker.gpu.model_runner.all_reduce_int",
            side_effect=_fake_all_reduce,
        ),
        patch(
            "vllm.v1.worker.gpu.model_runner.build_dummy_state_slot_plan",
            return_value=None,
        ),
        patch(
            "vllm.v1.worker.gpu.model_runner.prepare_mamba_probe_state",
            return_value=(False, []),
        ),
    ):
        runner.profile_adaptive_verification()

    assert reduced_args == [128, 64]
    assert seen_limits == [32]
    assert cleanup_limits == [128]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    "bad_val",
    [float("nan"), -float("nan"), float("inf"), -float("inf"), -0.0, -0.5],
)
def test_assign_draft_token_budget_sanitizes_invalid_confidences(bad_val: float):
    """Non-finite, negative, and -0.0 confidences never violate exact draft_budget."""
    from vllm.v1.worker.gpu.spec_decode.adaptive_verification import (
        assign_draft_token_budget,
    )

    device = torch.device("cuda")
    probs = torch.full((2, 1), bad_val, dtype=torch.float32, device=device)
    idx_mapping = torch.tensor([0, 1], dtype=torch.int32, device=device)
    capacities = torch.tensor([1, 1], dtype=torch.int32, device=device)
    survival = torch.empty(2, dtype=torch.int32, device=device)

    assign_draft_token_budget(probs, idx_mapping, capacities, 1, survival)
    assert int(capacities.sum().item()) == 1
    assert capacities.tolist() == [1, 0]

    # Non-finite values (including +inf) must map to 0.0 and lose to finite 0.5.
    mixed = torch.tensor([[bad_val], [0.5]], dtype=torch.float32, device=device)
    capacities_mixed = torch.tensor([1, 1], dtype=torch.int32, device=device)
    assign_draft_token_budget(mixed, idx_mapping, capacities_mixed, 1, survival)
    assert capacities_mixed.tolist() == [0, 1]


def test_validate_adaptive_verification_rejects_empty_decode_pcp_and_ubatch():
    """Config validation rejects empty decode captures, PCP/Q_PROJ, ubatch, enc-dec."""
    from types import SimpleNamespace

    from vllm.config.compilation import CompilationConfig, CUDAGraphMode
    from vllm.config.parallel import ParallelGroup
    from vllm.config.vllm import VllmConfig

    def _make_cfg(**overrides):
        return SimpleNamespace(
            speculative_config=SimpleNamespace(enable_adaptive_verification=True),
            compilation_config=CompilationConfig(
                cudagraph_mode=overrides.get("cudagraph_mode", CUDAGraphMode.FULL),
                decode_cudagraph_capture_request_sizes=overrides.get("decode_sizes"),
            ),
            parallel_config=SimpleNamespace(
                pipeline_parallel_size=overrides.get("pp", 1),
                prefill_context_parallel_size=overrides.get("pcp", 1),
                prefill_context_parallel_group_sizes=overrides.get("pcp_groups", {}),
                use_ubatching=overrides.get("use_ubatching", False),
                num_ubatches=overrides.get("num_ubatches", 1),
            ),
            model_config=SimpleNamespace(
                is_encoder_decoder=overrides.get("is_encoder_decoder", False)
            ),
        )

    # Raw FULL with explicit empty decode_sizes must be rejected before normalization.
    with pytest.raises(ValueError, match="decode_cudagraph_capture_request_sizes"):
        VllmConfig._validate_adaptive_verification(
            _make_cfg(cudagraph_mode=CUDAGraphMode.FULL, decode_sizes=[])
        )

    with pytest.raises(ValueError, match="prefill context parallelism"):
        VllmConfig._validate_adaptive_verification(_make_cfg(pcp=2))

    with pytest.raises(ValueError, match="prefill context parallelism"):
        VllmConfig._validate_adaptive_verification(
            _make_cfg(pcp_groups={ParallelGroup.Q_PROJ: 2})
        )

    with pytest.raises(ValueError, match="microbatching"):
        VllmConfig._validate_adaptive_verification(
            _make_cfg(use_ubatching=True, num_ubatches=2)
        )

    with pytest.raises(ValueError, match="encoder-decoder"):
        VllmConfig._validate_adaptive_verification(_make_cfg(is_encoder_decoder=True))


def test_batches_to_profile_keeps_cudagraph_limit_within_probe_req_cap():
    """Capture sizes exceeding `req_cap * query_len` move past `_cudagraph_limit`
    so every size at or below `_cudagraph_limit` stays FULL-graph eligible."""
    manager = AdaptiveVerificationManager.__new__(AdaptiveVerificationManager)
    manager.req_states = SimpleNamespace(max_num_batched_tokens=512, max_num_reqs=64)
    manager.num_speculative_steps = 3  # query_len = 4

    # req_cap=6 -> max_cg_tokens=24; 32 and 128 cannot hit FULL decode graphs.
    batches = list(
        manager.batches_to_profile([4, 32, 128], max_probe_reqs=6, max_model_len=512)
    )
    assert manager._cudagraph_limit == 24
    cg_batches = [b for b in batches if b["num_tokens"] <= manager._cudagraph_limit]
    assert {b["num_tokens"] for b in cg_batches} == {4, 24}
    for b in cg_batches:
        assert -(-b["num_tokens"] // b["num_reqs"]) <= 4

    # Even when `req_cap * query_len < capture_sizes[0]`, a FULL-graph-eligible
    # batch at `req_cap * query_len` is still emitted so `draft_curve` is non-empty.
    tight_batches = list(
        manager.batches_to_profile([16, 32, 64], max_probe_reqs=2, max_model_len=512)
    )
    assert manager._cudagraph_limit == 8
    tight_cg = [b for b in tight_batches if b["num_tokens"] <= manager._cudagraph_limit]
    assert {b["num_tokens"] for b in tight_cg} == {8}
    assert all(b["num_reqs"] == 2 for b in tight_cg)


def test_make_dummy_clamps_reqs_when_only_active_tokens_shrunk():
    """Shrinking `num_active_tokens` without `num_active_reqs` preserves
    `0 < num_reqs <= num_tokens` (e.g. DP-padded profile runs)."""
    from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers

    buf = InputBuffers(16, 32, torch.device("cpu"))
    batch = InputBatch.make_dummy(
        num_reqs=8,
        num_tokens=16,
        input_buffers=buf,
        max_query_len=4,
        is_padding=False,
        num_reqs_after_padding=8,
        num_active_reqs=None,
        num_active_tokens=3,
    )
    assert batch.num_tokens == 3
    assert batch.num_reqs == 3
    assert batch.num_reqs_after_padding == 8
    assert batch.num_tokens_after_padding == 16
    assert int(batch.num_scheduled_tokens.sum()) == 3
