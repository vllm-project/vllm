# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from contextlib import nullcontext
from datetime import timedelta
from types import SimpleNamespace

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
    manager._init_runtime_state()
    manager.num_speculative_steps = num_steps
    manager._stale_confidences = [SimpleNamespace(np=confidences)]  # type: ignore[list-item]  # CPU-only confidence buffer.
    manager._stale_synced = [True]
    manager._available_draft_slots = np.full(num_reqs, num_steps, dtype=np.int32)
    manager._gpu_confidence_observed = np.ones(num_reqs, dtype=np.bool_)
    manager._stale_observed = [np.ones(num_reqs, dtype=np.bool_)]
    manager._gpu_valid_steps = np.full(num_reqs, num_steps, dtype=np.int32)
    manager._stale_valid_steps = [np.full(num_reqs, num_steps, dtype=np.int32)]
    manager._stale_idx = 0
    manager.req_states = SimpleNamespace(
        num_computed_tokens_np=np.ones(num_reqs, dtype=np.int32),
        prefill_len=SimpleNamespace(np=np.ones(num_reqs, dtype=np.int32)),
        max_num_batched_tokens=max(len(verify_cost_ms), num_reqs * (num_steps + 1)),
        max_num_reqs=num_reqs,
        max_model_len=32768,
    )
    manager.cost_tables = (np.zeros(num_reqs + 1), verify_cost_ms)
    manager._max_total_logits = 1 << 30
    manager.num_bonus_tokens = 1
    manager._undrafted = None
    manager._early_exit = None
    return manager


@pytest.fixture(autouse=True)
def single_rank_tp_group(monkeypatch):
    """In-process tests have no TP group: its broadcasts return their input."""
    group = SimpleNamespace(
        rank_in_group=0,
        broadcast_object=lambda obj, src=0: obj,
        broadcast=lambda t, src=0: t,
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
    def assign_budget(probs, idx_mapping, capacities, budget, survival, **kwargs):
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

    from vllm.v1.worker.gpu.spec_decode.speculator_config import SpeculatorConfig

    with pytest.raises(ValueError, match=error) if error else nullcontext():
        manager = maybe_create_adaptive_verification_manager(
            enable_adaptive_verification=True,
            attn_groups=groups,
            req_states=SimpleNamespace(num_speculative_steps=7),
            query_start_loc=object(),
            num_bonus_tokens=1,
            max_total_logits=1,
            vllm_config=SimpleNamespace(
                max_concurrent_batches=2,
                speculative_config=SimpleNamespace(
                    speculator_config=SpeculatorConfig.__new__(SpeculatorConfig)
                ),
            ),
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
    """With 2 concurrent batches (+1 landed ring slot = 3 slots), budgets read
    the confidences recorded 3 steps earlier without blocking on in-flight
    drafter copies, and a request added since then reads as fully confident."""
    accelerator = torch.accelerator.current_accelerator()
    assert accelerator is not None
    device = torch.device(accelerator.type, torch.accelerator.current_device_index())
    req_states = SimpleNamespace(device=device, num_speculative_steps=1, max_num_reqs=2)
    manager = AdaptiveVerificationManager(
        req_states,
        torch.zeros(3, dtype=torch.int32, device=device),
        num_bonus_tokens=1,
        max_total_logits=16,
        max_concurrent_batches=2,
    )
    batch = SimpleNamespace(
        num_reqs=2,
        idx_mapping=torch.arange(2, device=device),
        idx_mapping_np=np.arange(2, dtype=np.intp),
        num_computed_tokens_np=np.ones(2, dtype=np.int32),
        num_scheduled_tokens=np.ones(2, dtype=np.int32),
        prefill_len_np=np.ones(2, dtype=np.int32),
    )

    def record_and_read(step: int) -> list[float]:
        probs = torch.full((2, 1), step / 10, dtype=torch.float32, device=device)
        manager.record_confidences(probs, batch)
        manager._ensure_stale_synced(manager._stale_idx)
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
        lambda probs, idx_mapping, capacities, budget, survival, **kwargs: (
            capacities.copy_(global_topk_budget(probs, idx_mapping, capacities, budget))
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
    """With 2 concurrent batches (+1 landed ring slot = 3 slots), a step's
    confidences enter the estimates when budgets start reading them, at the
    positions each slot drafted."""
    accelerator = torch.accelerator.current_accelerator()
    assert accelerator is not None
    device = torch.device(accelerator.type, torch.accelerator.current_device_index())
    req_states = SimpleNamespace(device=device, num_speculative_steps=2, max_num_reqs=2)
    manager = AdaptiveVerificationManager(
        req_states,
        torch.zeros(3, dtype=torch.int32, device=device),
        num_bonus_tokens=1,
        max_total_logits=16,
        max_concurrent_batches=2,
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
        num_computed_tokens_np=np.ones(2, dtype=np.int32),
        num_scheduled_tokens=np.ones(2, dtype=np.int32),
        prefill_len_np=np.ones(2, dtype=np.int32),
    )
    probs = torch.tensor([[0.8, 0.0], [0.6, 0.4]], device=device)
    for _ in range(3):
        manager.record_confidences(probs, batch)  # type: ignore[arg-type]
    manager._ensure_stale_synced(manager._stale_idx)

    assert manager._undrafted is not None
    assert manager._undrafted.counts.tolist() == [[1, 0], [1, 1]]
    assert manager._stale_num_drafted[manager._stale_idx].np.tolist() == [1, 2]


def test_profiled_batches_seed_cost_curves_via_consumer(monkeypatch):
    manager = AdaptiveVerificationManager.__new__(AdaptiveVerificationManager)
    manager._init_runtime_state()
    manager.req_states = SimpleNamespace(
        max_num_batched_tokens=4096, max_num_reqs=64, max_model_len=32768
    )
    manager.num_speculative_steps = 7
    manager.num_bonus_tokens = 1
    curves: dict[str, list[tuple[int, float]]] = {}
    monkeypatch.setattr(
        manager,
        "set_cost_curves",
        lambda draft, verify: curves.update(draft=draft, verify=verify),
    )

    timings = []
    for batch in manager.batches_to_profile([8, 128]):
        num_tokens = int(batch["num_tokens"])
        num_reqs = int(batch["num_reqs"])
        full = num_tokens <= 128 and num_tokens <= num_reqs * 8
        timings.append(
            StepTimingSample(
                forward_ms=float(num_tokens),
                drafter_ms=1.0 if full else 99.0,
                num_target_tokens=num_tokens,
                num_reqs=num_reqs,
                full_cudagraph=full,
                context_len=int(batch["context_len"]),
                skip_drafts=bool(batch.get("allow_skip_drafts", False)),
            )
        )
    manager.set_initial_cost_curves(timings)

    # Captured endpoints plus geometric tail up to max_num_batched_tokens (4096).
    verify_map = dict(curves["verify"])
    for expected_tok in (8, 128, 129, 192, 256, 512, 1024, 2048, 4096):
        assert verify_map[expected_tok] == float(expected_tok)
    # Eager batches (both >128 tail and inside-CG over-width) must not contribute
    # to the draft curve or smear their drafter_ms=99.0 across FULL req counts.
    assert curves["draft"]
    assert all(ms == 1.0 for _, ms in curves["draft"])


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
        batch_desc,
        SimpleNamespace(max_unpadded_tokens=0),
        num_tokens,
        decode_graph_eligible=True,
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


def test_pava_isotonic_projection_does_not_propagate_outlier_shelf():
    """Weighted PAVA pools local inversions instead of smearing an upward spike."""
    from vllm.v1.worker.gpu.spec_decode.cost_surface import isotonic_nondecreasing

    # Bucket 1 has a transient spike (5.0) while buckets 2..4 rise cleanly (2..4).
    ys = np.array([1.0, 5.0, 2.0, 3.0, 4.0], dtype=np.float64)
    pava = isotonic_nondecreasing(ys)
    assert np.all(np.diff(pava) >= -1e-12)
    # Cumulative max would freeze buckets 2..4 at 5.0; PAVA preserves the slope at 4.0.
    assert pava[-1] == pytest.approx(4.0)
    assert pava[1] < 4.0


def test_cost_surface_2d_decouples_requests_tokens_and_context_slope():
    """2D surface distinguishes (B=64, G=0) from (B=8, G=56) and fits L slope."""
    from vllm.v1.worker.gpu.spec_decode.adaptive_verification import (
        build_cost_surface_2d,
    )

    # Synthetic physical latency: 0.05*B + 0.01*T + 2e-5*B*L
    def sim_ms(b: int, t: int, ctx: int) -> float:
        return 1.0 + 0.05 * b + 0.01 * t + 2e-5 * b * ctx

    samples = []
    for t in (8, 64, 128):
        for b in (8, 32, 64):
            if b <= t:
                samples.append(
                    StepTimingSample(
                        forward_ms=sim_ms(b, t, 1024),
                        drafter_ms=0.8 + 0.01 * b,
                        num_target_tokens=t,
                        num_reqs=b,
                        full_cudagraph=True,
                        context_len=1024,
                        skip_drafts=False,
                    )
                )
    # Long context anchor L1 = 8192
    for b, t in ((8, 64), (64, 64), (64, 128)):
        samples.append(
            StepTimingSample(
                forward_ms=sim_ms(b, t, 8192),
                drafter_ms=0.8 + 0.01 * b,
                num_target_tokens=t,
                num_reqs=b,
                full_cudagraph=True,
                context_len=8192,
                skip_drafts=False,
            )
        )
    # Stateful skip-drafts probe (context_kv_only = 0.2 ms)
    for b in (8, 64):
        samples.append(
            StepTimingSample(
                forward_ms=sim_ms(b, b, 1024),
                drafter_ms=0.2,
                num_target_tokens=b,
                num_reqs=b,
                full_cudagraph=True,
                context_len=1024,
                skip_drafts=True,
            )
        )

    draft_active = np.array([0.8 + 0.01 * b for b in range(65)], dtype=np.float64)
    surface = build_cost_surface_2d(
        samples, draft_active, max_num_reqs=64, cudagraph_limit=128
    )
    assert surface is not None
    assert surface.ctx_slope_per_req_tok_ms == pytest.approx(2e-5, rel=1e-3)
    assert surface.draft_skip_ms[64] == pytest.approx(0.2, rel=1e-3)

    # At identical total tokens T = 64: (B=64, G=0) must cost significantly more
    # than (B=8, G=56) due to KV bandwidth scaling with B.
    v_high_b = surface.estimate_verify_ms(64, 64, 0, mean_context_len=1024)[0]
    v_low_b = surface.estimate_verify_ms(8, 8, 56, mean_context_len=1024)[56]
    assert v_high_b > v_low_b + 2.0

    # Increasing mean context length from 1024 to 8192 scales latency linearly in B.
    v_long = surface.estimate_verify_ms(64, 64, 0, mean_context_len=8192)[0]
    assert v_long - v_high_b == pytest.approx(2e-5 * 64 * (8192 - 1024), rel=1e-3)


def test_two_branch_skip_drafts_hysteresis_and_stateful_cost():
    """R0 vs R1* bypasses drafts under saturation and resumes when load drops."""
    from vllm.v1.worker.gpu.spec_decode.adaptive_verification import CostSurface2D

    # Moderate confidence (0.35 -> expected gain ~0.54 tok/req)
    conf = np.full((64, 4), 0.35, dtype=np.float32)
    manager = make_manager(conf, np.ones(512))
    manager.req_states.num_computed_tokens_np = np.full(64, 1024, dtype=np.int32)
    manager._kappa_verify = 1.0
    manager._kappa_draft = 1.0
    manager._skipping_drafts = False
    manager._consecutive_skipped_steps = 0

    # Low B (B=2): drafting is fast (0.5ms) vs verify (4ms) -> active wins.
    # High B (B=64): verify scales sharply with drafts and drafting costs 6ms vs
    # stateful skip cost 0.5ms -> bypass wins.
    req_grid = np.array([2.0, 64.0])
    tok_grid = np.array([2.0, 10.0, 64.0, 320.0])
    base_grid = np.array(
        [
            [4.0, 4.2, 5.0, 8.0],
            [10.0, 10.0, 10.0, 30.0],
        ]
    )
    draft_active = np.linspace(0.5, 6.0, 65)
    draft_skip = np.full(65, 0.5)
    manager._cost_surface = CostSurface2D(
        req_grid=req_grid,
        token_grid=tok_grid,
        base_grid_ms=base_grid,
        ref_context_len=1024.0,
        ctx_slope_per_req_tok_ms=0.0,
        draft_active_ms=draft_active,
        draft_skip_ms=draft_skip,
        cudagraph_limit=320,
    )

    low_slots = np.arange(2, dtype=np.int32)
    high_slots = np.arange(64, dtype=np.int32)
    assert not manager.should_skip_next_drafts(2, low_slots, 2)
    # Persistence debounce: requires 3 consecutive bypass votes before entering.
    assert not manager.should_skip_next_drafts(64, high_slots, 64)
    assert not manager.should_skip_next_drafts(64, high_slots, 64)
    assert manager.should_skip_next_drafts(64, high_slots, 64)
    # Dropping back to low concurrency immediately exits skip_drafts.
    assert not manager.should_skip_next_drafts(2, low_slots, 2)


def test_live_ema_nonblocking_query_and_outlier_filtering():
    """Unready event slots drop without blocking; valid ratios update kappa smoothly."""
    manager = make_manager(np.full((2, 2), 0.8, dtype=np.float32), np.ones(16))
    manager._kappa_verify = 1.0
    manager._kappa_draft = 1.0
    manager._live_step_count = 0

    class FakeEvent:
        def __init__(self, ready: bool, elapsed_ms: float):
            self._ready = ready
            self._elapsed_ms = elapsed_ms

        def query(self) -> bool:
            return self._ready

        def elapsed_time(self, other: "FakeEvent") -> float:
            return other._elapsed_ms

    slot = SimpleNamespace(
        verify_start=FakeEvent(True, 0.0),
        verify_end=FakeEvent(False, 20.0),
        draft_start=FakeEvent(True, 0.0),
        draft_end=FakeEvent(False, 2.0),
        pred_verify_ms=10.0,
        pred_verify_base_ms=10.0,
        pred_verify_ctx_ms=0.0,
        pred_draft_ms=2.0,
        pred_draft_base_ms=2.0,
        pred_draft_ctx_ms=0.0,
        skipped_drafts=False,
        verify_recorded=True,
        armed=True,
    )
    # 1. Unready slot drops cleanly without incrementing step count or blocking.
    manager._poll_live_timing_slot(slot)
    assert manager._live_step_count == 0
    assert manager._kappa_verify == 1.0
    assert not slot.armed

    # 2. Past warmup, a single 10x JIT spike has strictly bounded Winsorized
    # influence rather than exploding linear EMA or freezing sustained shifts.
    manager._live_step_count = 10
    slot.draft_end = FakeEvent(True, 2.0)
    slot.verify_end = FakeEvent(True, 100.0)
    slot.armed = True
    manager._poll_live_timing_slot(slot)
    assert 1.0 < manager._kappa_verify <= 1.15

    # 3. Sustained 5.0x runtime shift (previously hard-dropped >4x!) converges
    # smoothly above 4.0 without any dead-zone freeze.
    manager._kappa_verify = 1.0
    slot.verify_end = FakeEvent(True, 50.0)
    for _ in range(40):
        slot.armed = True
        manager._poll_live_timing_slot(slot)
    assert manager._kappa_verify > 4.0


def test_skipped_drafts_clamp_async_placeholder_budget(monkeypatch):
    """Skipping drafts (K=0) must clamp async-scheduled placeholder drafts to 0."""
    # Cheap verification cost so AV would normally admit all drafts.
    verify_costs = np.ones(64, dtype=np.float64)
    manager = make_manager(
        np.full((2, 4), 0.99, dtype=np.float32),
        verify_costs,
    )
    manager.req_states.max_num_reqs = 2
    manager._confidence_probs = torch.full((2, 4), 0.99, dtype=torch.float32)
    manager._batch_draft_capacity = torch.empty(2, dtype=torch.int32)
    manager._num_non_draft_tokens = torch.empty(2, dtype=torch.int32)
    manager._cu_num_logits = torch.empty(3, dtype=torch.int32)
    manager.query_start_loc = torch.empty(3, dtype=torch.int32)
    manager._draft_survival = None
    manager._copy_admitted_drafts_to_host = False
    monkeypatch.setattr(
        adaptive_module,
        "async_tensor_h2d",
        lambda array, *, out: out.copy_(torch.from_numpy(array)),
    )
    # Step t skipped drafting for slot 0 ("low") while slot 1 ("high") has valid drafts.
    manager.set_draft_availability(np.array([0], dtype=np.int32), 0)
    manager.set_draft_availability(np.array([1], dtype=np.int32), 4)

    # AsyncScheduler pre-scheduled 4 placeholders for both requests.
    scheduled = np.array([5, 5], dtype=np.int32)
    drafts = np.array([4, 4], dtype=np.int32)
    slots = np.array([0, 1], dtype=np.int32)
    total_tokens = manager.get_num_tokens(scheduled, drafts, slots)
    assert total_tokens == 6  # 2 base tokens + 4 valid drafts for "high" only

    idx_mapping = torch.tensor([0, 1], dtype=torch.int64)
    cu_logits, qsl, budget, _ = manager.reallocate_drafts(idx_mapping)
    assert budget == 4
    assert cu_logits.tolist() == [0, 1, 6]
    assert qsl[:3].tolist() == [0, 1, 6]

    # When both requests skipped drafts, total budget must drop to 0.
    manager.set_draft_availability(np.array([0, 1], dtype=np.int32), 0)
    assert manager.get_num_tokens(scheduled, drafts, slots) == 2
    cu_logits, qsl, budget, _ = manager.reallocate_drafts(idx_mapping)
    assert budget == 0
    assert cu_logits.tolist() == [0, 1, 2]
    assert qsl[:3].tolist() == [0, 1, 2]


def test_skip_drafts_probe_wake_flushes_confidence_ring(monkeypatch):
    """Waking from bypass must flush real probe scores across independent ring slots."""
    import contextlib

    class _Slot:
        def __init__(self, arr: np.ndarray):
            self.np = arr
            self.cpu = torch.from_numpy(arr)
            self.gpu = torch.zeros_like(self.cpu)

        def copy_to_cpu(self):
            self.cpu.copy_(self.gpu)

    class _ReadyEvent:
        def record(self):
            pass

        def query(self) -> bool:
            return True

        def synchronize(self):
            pass

    class _NoopStream:
        def wait_stream(self, _other):
            pass

    monkeypatch.setattr(
        adaptive_module, "stream", lambda *_args: contextlib.nullcontext()
    )
    monkeypatch.setattr(torch.accelerator, "current_stream", lambda _dev: None)

    manager = make_manager(
        np.full((4, 2), 0.01, dtype=np.float32),
        np.ones(64, dtype=np.float64),
    )
    manager.req_states.device = torch.device("cpu")
    manager._stale_confidences = [
        _Slot(np.full((4, 2), 0.01, dtype=np.float32)),  # type: ignore[list-item]
        _Slot(np.full((4, 2), 0.01, dtype=np.float32)),  # type: ignore[list-item]
    ]
    manager._copy_events = [_ReadyEvent(), _ReadyEvent()]  # type: ignore[list-item]
    manager._pending_resets = [set(), set()]
    manager._stale_synced = [True, True]
    manager._stale_observed = [
        np.ones(4, dtype=np.bool_),
        np.ones(4, dtype=np.bool_),
    ]
    manager._stale_valid_steps = [
        np.full(4, 2, dtype=np.int32),
        np.full(4, 2, dtype=np.int32),
    ]
    manager._confidence_probs = torch.full((4, 2), 0.01, dtype=torch.float32)
    manager._copy_stream = _NoopStream()  # type: ignore[assignment]
    manager._cost_surface = adaptive_module.CostSurface2D(
        req_grid=np.array([1.0, 4.0]),
        token_grid=np.array([1.0, 4.0, 12.0]),
        base_grid_ms=np.array([[2.0, 2.0, 2.0], [2.0, 2.0, 2.0]]),
        ref_context_len=1024.0,
        ctx_slope_per_req_tok_ms=0.0,
        draft_active_ms=np.array([0.0, 3.0, 3.0, 3.0, 3.0]),
        draft_skip_ms=np.zeros(5),
        cudagraph_limit=12,
    )
    slots = np.arange(4, dtype=np.int32)
    batch = SimpleNamespace(
        num_reqs=4,
        idx_mapping=torch.arange(4, dtype=torch.int64),
        idx_mapping_np=slots,
        num_computed_tokens_np=np.full(4, 32, dtype=np.int32),
        num_scheduled_tokens=np.ones(4, dtype=np.int32),
        prefill_len_np=np.full(4, 16, dtype=np.int32),
    )
    assert not manager.should_skip_next_drafts(4, slots, 4)
    assert not manager.should_skip_next_drafts(4, slots, 4)
    assert manager.should_skip_next_drafts(4, slots, 4)
    # Reach probe interval while scores are stale -> wake and record high probs.
    manager._consecutive_skipped_steps = 32
    assert not manager.should_skip_next_drafts(4, slots, 4)
    high = torch.full((4, 2), 0.95, dtype=torch.float32)
    manager.record_confidences(high, batch)  # type: ignore[arg-type]
    # Warmup steps flush both ring slots with high probe scores.
    assert not manager.should_skip_next_drafts(4, slots, 4)
    manager.record_confidences(high, batch)  # type: ignore[arg-type]
    assert not manager.should_skip_next_drafts(4, slots, 4)
    manager.record_confidences(high, batch)  # type: ignore[arg-type]
    # Re-evaluation now reads landed 0.95 probe data -> stays out of bypass!
    assert np.allclose(manager._stale_confidences[manager._stale_idx].np, 0.95)
    assert not manager.should_skip_next_drafts(4, slots, 4)
    assert manager._skip_enter_streak == 0


def _tp_live_ema_worker(rank: int, world_size: int, store: str) -> None:
    dist.init_process_group(
        "gloo",
        init_method=f"file://{store}",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=30),
    )
    parallel_state._TP = parallel_state.GroupCoordinator(
        group_ranks=[list(range(world_size))],
        local_rank=0,
        torch_distributed_backend="gloo",
        use_device_communicator=False,
        use_message_queue_broadcaster=True,
        group_name="tp",
    )

    class FakeEvent:
        def __init__(self, ready: bool, elapsed_ms: float):
            self._ready = ready
            self._elapsed_ms = elapsed_ms

        def record(self) -> None:
            pass

        def query(self) -> bool:
            return self._ready

        def elapsed_time(self, other: "FakeEvent") -> float:
            return other._elapsed_ms

    manager = make_manager(np.full((2, 2), 0.8, dtype=np.float32), np.ones(16))
    manager._is_tp_rank_0 = rank == 0
    manager._kappa_verify = 1.0
    manager._kappa_draft = 1.0
    manager._live_step_count = 0
    manager._live_sync_step = 0
    manager._live_slot_idx = 0
    manager._active_live_slot = None
    manager._live_slots = (
        [
            SimpleNamespace(
                verify_start=FakeEvent(True, 0.0),
                verify_end=FakeEvent(True, 2.0),
                draft_start=FakeEvent(True, 0.0),
                draft_end=FakeEvent(True, 1.0),
                pred_verify_ms=1.0,
                pred_verify_base_ms=1.0,
                pred_verify_ctx_ms=0.0,
                pred_draft_ms=1.0,
                pred_draft_base_ms=1.0,
                pred_draft_ctx_ms=0.0,
                skipped_drafts=False,
                verify_recorded=True,
                armed=True,
            )
        ]
        if rank == 0
        else []
    )

    # Run exactly through _LIVE_TP_SYNC_INTERVAL (64) steps so the sync tick
    # lands on the final step (and a second interval to 128 stays deadlock-free).
    # Even though only rank 0 polls GPU events (and drops unready slots on odd
    # steps), every rank agrees on the broadcast cadence and matches rank 0's
    # calibrated kappa on every sync boundary.
    for step in range(64):
        if rank == 0:
            slot = manager._live_slots[0]
            slot.armed = True
            slot.verify_recorded = True
            slot.pred_verify_ms = 1.0
            slot.pred_draft_ms = 1.0
            slot.draft_end = FakeEvent(step % 2 == 0, 1.0)
        manager.record_live_verify_start(2, 4, 128.0, skipped_drafts=False)

    kappas: list = [None] * world_size
    dist.all_gather_object(kappas, (manager._kappa_verify, manager._kappa_draft))
    parallel_state._TP.destroy()
    dist.destroy_process_group()
    assert all(k == kappas[0] for k in kappas), kappas
    assert kappas[0][0] > 1.05


def test_tp_live_ema_sync_deadlock_free_under_asymmetric_readiness(tmp_path):
    """TP>=2 live EMA syncs on deterministic host ticks without event-query deadlock."""
    mp.spawn(
        _tp_live_ema_worker,
        args=(2, str(tmp_path / "live_ema_store")),
        nprocs=2,
    )


def test_cost_surface_2d_sparse_tail_slope_and_short_context_floor():
    """Sparse 2D surface keeps nonzero tail slope when max_num_reqs > tail_reqs
    and floors negative ctx_delta without flattening marginal draft slopes."""
    from vllm.v1.worker.gpu.spec_decode.adaptive_verification import (
        build_cost_surface_2d,
    )

    samples = [
        # High-B row (B=128) only probes T=128; lower B rows probe tail T=512, 1024.
        StepTimingSample(2.0, 0.5, 64, 8, True, context_len=2048),
        StepTimingSample(4.0, 0.5, 128, 8, True, context_len=2048),
        StepTimingSample(6.0, 1.0, 128, 128, True, context_len=2048),
        StepTimingSample(12.0, 0.8, 512, 32, False, context_len=2048),
        StepTimingSample(22.0, 1.0, 1024, 64, False, context_len=2048),
        # Paired long context anchor at L1=4096 with steep context slope.
        StepTimingSample(8.0, 1.0, 128, 128, True, context_len=4096),
    ]
    draft_active = np.ones(129, dtype=np.float64)
    surface = build_cost_surface_2d(
        samples, draft_active, max_num_reqs=128, cudagraph_limit=128
    )
    assert surface is not None
    # Tail slope must NOT collapse to 0.0 even though B=128 had no T=1024 probe.
    assert surface.tail_slope_ms_per_tok > 0.01

    # Short context L=0 << ref_context_len=2048 must floor scalar ctx_delta
    # without collapsing costs to 1e-6 or destroying marginal slopes across G.
    est = surface.estimate_verify_ms(128, 128, 8, mean_context_len=0.0)
    assert est[0] > 1.0
    assert est[-1] > est[0]


def test_make_dummy_is_padding_tail_and_set_dummy_context_hisparse_mamba():
    """Active dummy tokens get is_padding=False while graph tail stays True;
    set_dummy_context skips Mamba and excludes HiSparse host pools from pool0."""
    from vllm.v1.core.single_type_kv_cache_manager import (
        FullAttentionManager,
        MambaManager,
    )
    from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheGroup, MambaSpec
    from vllm.v1.worker.gpu.input_batch import (
        InputBatch,
        InputBuffers,
        set_dummy_context,
    )
    from vllm.v1.worker.gpu.spec_decode.probe_kv_utils import (
        set_dummy_probe_context,
    )

    buffers = InputBuffers(
        max_num_reqs=4, max_num_tokens=16, device=torch.device("cpu")
    )
    batch = InputBatch.make_dummy(
        num_reqs=4,
        num_tokens=16,
        input_buffers=buffers,
        is_padding=False,
        num_active_reqs=2,
        num_active_tokens=6,
    )
    assert batch.is_padding[:6].tolist() == [False] * 6
    assert batch.is_padding[6:16].tolist() == [True] * 10

    bt_attn_pool0 = torch.zeros((4, 8), dtype=torch.int32)
    bt_hisparse_host = torch.zeros((4, 8), dtype=torch.int32)
    bt_mamba = torch.zeros((4, 8), dtype=torch.int32)
    block_tables = SimpleNamespace(
        input_block_tables=[bt_attn_pool0, bt_hisparse_host, bt_mamba],
        block_sizes=[16, 16, 16],
        slot_mapping_enabled=torch.tensor([True, True, False]),
        _slot_mapping_enabled=[True, True, False],
    )
    attn_spec = AttentionSpec(
        block_size=16, num_kv_heads=2, head_size=64, dtype=torch.bfloat16
    )
    mamba_spec = MambaSpec(shapes=((2, 4),), dtypes=(torch.bfloat16,), block_size=16)
    kv_groups = [
        KVCacheGroup({"attn0": attn_spec}, FullAttentionManager.config(), 16),
        KVCacheGroup(
            {"host0": attn_spec},
            FullAttentionManager.config(),
            16,
            host_resident=True,
        ),
        KVCacheGroup({"mamba0": mamba_spec}, MambaManager.config(), 16),
    ]

    touched_pool0: dict[int, int] = {}
    eff_ctx = set_dummy_probe_context(
        batch,
        block_tables.input_block_tables,
        context_len=100,
        num_kv_blocks_per_group=[32, 100000, 32],
        max_model_len=64,
        kv_cache_groups=kv_groups,
        touched_pool0_ranges=touched_pool0,
    )
    # Clamped by max_model_len (64) - query_len (3) = 61.
    assert eff_ctx == 61
    # Pool-0 touched uses pool-0 attn group only, never 100,000 from host pool.
    assert touched_pool0 and max(touched_pool0.values()) <= 32
    # Mamba block table stayed untouched at null block 0.
    assert torch.count_nonzero(bt_mamba).item() == 0
    # Pool-0 and host-resident attention tables populated realistic blocks
    # without touching null block 0 reserved for Mamba/state groups.
    assert torch.count_nonzero(bt_attn_pool0).item() > 0
    assert int(bt_attn_pool0[:2, :4].min().item()) >= 1
    assert torch.count_nonzero(bt_hisparse_host).item() > 0

    # Multi-group hybrid pool-0 isolation (Full-Attn + SWA + Draft + Mamba):
    # distinct pool-0 groups must receive static, probe-invariant disjoint
    # physical block slices across varying batch sizes and never touch block 0.
    bt_full = torch.zeros((4, 8), dtype=torch.int32)
    bt_swa = torch.zeros((4, 8), dtype=torch.int32)
    bt_draft = torch.zeros((4, 8), dtype=torch.int32)
    bt_state = torch.zeros((4, 8), dtype=torch.int32)
    hybrid_tables = SimpleNamespace(
        input_block_tables=[bt_full, bt_swa, bt_draft, bt_state],
        block_sizes=[16, 16, 16, 16],
        _slot_mapping_enabled=[True, True, True, False],
    )
    hybrid_groups = [
        KVCacheGroup({"full0": attn_spec}, FullAttentionManager.config(), 16),
        KVCacheGroup({"swa0": attn_spec}, FullAttentionManager.config(), 16),
        KVCacheGroup({"draft0": attn_spec}, FullAttentionManager.config(), 16),
        KVCacheGroup({"mamba0": mamba_spec}, MambaManager.config(), 16),
    ]
    seen_by_group: list[set[int]] = [set(), set(), set()]
    touched_ranges: dict[int, int] = {}
    for n_reqs, n_toks in [(4, 16), (1, 4)]:
        for bt in (bt_full, bt_swa, bt_draft, bt_state):
            bt.zero_()
        probe_batch = InputBatch.make_dummy(
            num_reqs=n_reqs,
            num_tokens=n_toks,
            input_buffers=buffers,
            is_padding=False,
        )
        eff_h = set_dummy_probe_context(
            probe_batch,
            hybrid_tables.input_block_tables,
            context_len=48,
            num_kv_blocks_per_group=[100, 100, 100, 100],
            max_model_len=128,
            kv_cache_groups=hybrid_groups,
            touched_pool0_ranges=touched_ranges,
        )
        assert eff_h == 48
        assert torch.count_nonzero(bt_state).item() == 0
        for g_idx, bt in enumerate((bt_full, bt_swa, bt_draft)):
            used = set(int(x) for x in bt[:n_reqs, :4].flatten().tolist())
            assert 0 not in used
            seen_by_group[g_idx].update(used)
    # Cross-probe & intra-probe strict pairwise disjointness across all 3 pool-0 groups.
    assert seen_by_group[0].isdisjoint(seen_by_group[1])
    assert seen_by_group[0].isdisjoint(seen_by_group[2])
    assert seen_by_group[1].isdisjoint(seen_by_group[2])
    assert all(lo >= 1 and hi > lo for lo, hi in touched_ranges.items())

    # Single-group default (e.g. PCP capture with kv_cache_groups=None) keeps
    # block 0 available to match upstream single-group block-table layout.
    bt_single = torch.full((4, 4), -1, dtype=torch.int32)
    single_tables = SimpleNamespace(
        input_block_tables=[bt_single],
        block_sizes=[2],
        _slot_mapping_enabled=[True],
    )
    single_batch = InputBatch.make_dummy(
        num_reqs=2, num_tokens=2, input_buffers=buffers, max_query_len=1
    )
    set_dummy_context(
        single_batch,
        single_tables,
        context_len=3,
        num_kv_blocks_per_group=[16],
        max_model_len=16,
    )
    assert bt_single[:2, :2].tolist() == [[0, 1], [2, 3]]


def test_mamba_hybrid_dummy_full_probe_stages_spec_row_mask(monkeypatch):
    """Nonzero-context FULL dummy probes pass distinct spec-row masks and
    neutral accepted counts to GDN metadata building across active req counts."""
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
    from vllm.v1.worker.gpu.model_states import mamba_hybrid as mh_mod

    state = mh_mod.MambaHybridModelState.__new__(mh_mod.MambaHybridModelState)
    state.num_speculative_tokens = 3
    state.prefix_caching = False
    state._use_replayssm_trackers = False
    state.recoverssm = None
    state.num_accepted_tokens_gpu = torch.full((8,), 3, dtype=torch.int32)
    state._mamba_num_accepted_tokens_batch = torch.full((8,), 3, dtype=torch.int32)

    captured: list[tuple[list[int], list[int]]] = []

    def fake_build(**kwargs):
        meta = kwargs["model_specific_attn_metadata"]
        captured.append(
            (
                meta.num_accepted_tokens.tolist(),
                meta.num_decode_draft_tokens_cpu.tolist(),
            )
        )
        return {}

    monkeypatch.setattr(mh_mod, "build_attn_metadata", fake_build)
    buffers = InputBuffers(
        max_num_reqs=8, max_num_tokens=16, device=torch.device("cpu")
    )
    for active_reqs in (2, 4):
        batch = InputBatch.make_dummy(
            num_reqs=8,
            num_tokens=8,
            input_buffers=buffers,
            max_query_len=4,
            is_padding=False,
            num_active_reqs=active_reqs,
            num_active_tokens=8,
        )
        state.prepare_attn(
            batch,
            CUDAGraphMode.FULL,
            block_tables=(),
            slot_mappings=torch.empty(0, dtype=torch.int64),
            attn_groups=[],
            kv_cache_config=SimpleNamespace(),
            for_capture=False,
        )

    assert captured == [
        ([1] * 8, [0, 0, -1, -1, -1, -1, -1, -1]),
        ([1] * 8, [0, 0, 0, 0, -1, -1, -1, -1]),
    ]


def test_cost_surface_2d_short_anchor_and_token_weighted_ctx_slope():
    """Short anchor uses L0<=64 (0 on tiny max_model_len), never extrapolates
    negatively below ref_context_len, excludes skip_drafts from verify grid,
    and weights ctx_slope by total context tokens B * d_ctx."""
    from vllm.v1.worker.gpu.spec_decode.adaptive_verification import (
        build_cost_surface_2d,
    )

    manager = make_manager(np.ones((4, 4), dtype=np.float32), np.ones(64))
    manager.req_states.max_num_reqs = 4
    manager.req_states.max_num_batched_tokens = 64
    manager.req_states.max_model_len = 8192
    l0_ctxs = {
        b["context_len"]
        for b in manager.batches_to_profile([4, 16])
        if not b.get("allow_skip_drafts")
    }
    assert min(l0_ctxs) == 64

    manager.req_states.max_model_len = 4  # <= decode_width (5) + 1
    tiny_ctxs = {b["context_len"] for b in manager.batches_to_profile([4])}
    assert tiny_ctxs == {0}

    # Noisy B=1 split-K step (+0.8ms over d_ctx=4032 => 2e-4 ms/(req*tok)) vs
    # SM-saturated B=64 true KV slope (+2.58ms over 64*4032 => 1e-5 ms/(req*tok)).
    # Also include a corrupted skip_drafts forward_ms that must be ignored.
    samples = [
        StepTimingSample(2.0, 0.5, 64, 1, True, context_len=64, skip_drafts=False),
        StepTimingSample(2.8, 0.5, 64, 1, True, context_len=4096, skip_drafts=False),
        StepTimingSample(4.0, 0.8, 64, 64, True, context_len=64, skip_drafts=False),
        StepTimingSample(
            6.58048, 0.8, 64, 64, True, context_len=4096, skip_drafts=False
        ),
        StepTimingSample(99.0, 0.2, 64, 64, True, context_len=64, skip_drafts=True),
    ]
    surface = build_cost_surface_2d(
        samples, np.ones(65, dtype=np.float64), max_num_reqs=64, cudagraph_limit=64
    )
    assert surface is not None
    # Two-regime separation cleanly isolates SM-saturated bandwidth slope (1e-5)
    # from the B=1 serial split-K slope (~2e-4) instead of contaminating both.
    assert surface.ctx_slope_per_req_tok_ms == pytest.approx(1e-5, rel=1e-4)
    assert surface.ctx_serial_slopes is not None
    assert surface.ctx_serial_slopes[0] == pytest.approx(0.8 / 4032.0, rel=1e-4)
    # Skip-drafts forward_ms=99.0 must not pollute verify grid.
    v_at_ref = surface.estimate_verify_ms(64, 64, 0, mean_context_len=64.0)[0]
    assert v_at_ref == pytest.approx(4.0, rel=1e-3)
    # Below ref_context_len=64, never subtract negative ctx_delta.
    v_below = surface.estimate_verify_ms(64, 64, 0, mean_context_len=0.0)[0]
    assert v_below == pytest.approx(v_at_ref, rel=1e-6)


def test_reallocate_drafts_full_budget_fast_path_and_non_skip_invariants(monkeypatch):
    """Full-budget shortcut reuses staged cu_num_logits with zero H2D copies,
    while partial-eligible and draft_budget=0 batches still rebuild offsets."""
    manager = make_manager(
        np.full((2, 4), 0.99, dtype=np.float32),
        np.ones(64, dtype=np.float64),
    )
    manager.req_states.max_num_reqs = 2
    manager._confidence_probs = torch.full((2, 4), 0.99, dtype=torch.float32)
    manager._batch_draft_capacity = torch.empty(2, dtype=torch.int32)
    manager._num_non_draft_tokens = torch.empty(2, dtype=torch.int32)
    manager._cu_num_logits = torch.full((3,), -99, dtype=torch.int32)
    manager.query_start_loc = torch.tensor([0, 5, 10], dtype=torch.int32)
    manager._draft_survival = None
    manager._copy_admitted_drafts_to_host = False

    h2d_calls = 0

    def fake_h2d(array, *, out):
        nonlocal h2d_calls
        h2d_calls += 1
        return out.copy_(torch.from_numpy(array))

    monkeypatch.setattr(adaptive_module, "async_tensor_h2d", fake_h2d)

    scheduled = np.array([5, 5], dtype=np.int32)
    drafts = np.array([4, 4], dtype=np.int32)
    slots = np.array([0, 1], dtype=np.int32)
    assert manager.get_num_tokens(scheduled, drafts, slots) == 10

    staged_cu = torch.tensor([0, 5, 10], dtype=torch.int32)
    idx_mapping = torch.tensor([0, 1], dtype=torch.int64)
    cu_logits, qsl, budget, admitted = manager.reallocate_drafts(
        idx_mapping, cu_num_logits=staged_cu
    )
    assert cu_logits is staged_cu
    assert qsl is manager.query_start_loc
    assert budget == 8
    assert admitted is None
    assert h2d_calls == 0  # Zero H2D copies and zero kernel launches.

    # Partial eligible drafts (raw=8, eligible=4, budget=4) MUST rebuild offsets.
    manager.set_draft_availability(np.array([0], dtype=np.int32), 0)
    assert manager.get_num_tokens(scheduled, drafts, slots) == 6
    cu_logits2, qsl2, budget2, _ = manager.reallocate_drafts(
        idx_mapping, cu_num_logits=staged_cu
    )
    assert budget2 == 4
    assert cu_logits2 is not staged_cu
    assert cu_logits2.tolist() == [0, 1, 6]
    assert qsl2.tolist() == [0, 1, 6]
    assert h2d_calls == 2


def test_cost_surface_2d_low_b_not_polluted_by_high_b_slope():
    """Unreachable (low-B, high-T) cells must not extrapolate steep high-B
    token slopes onto low-B rows and pull mid-B rows upward during PAVA."""
    from vllm.v1.worker.gpu.spec_decode.adaptive_verification import (
        build_cost_surface_2d,
    )

    # Low-B (B=1..16) is weight-bound (~9.0..10.2ms); high-B (B=64) is
    # KV/compute-bound with a steep T slope (10.0..18.0ms).
    samples = [
        StepTimingSample(9.0, 0.5, 16, 1, True, context_len=64),
        StepTimingSample(9.1, 0.5, 16, 16, True, context_len=64),
        StepTimingSample(9.6, 0.5, 128, 8, True, context_len=64),
        StepTimingSample(12.0, 0.8, 128, 64, True, context_len=64),
        StepTimingSample(9.8, 0.5, 192, 12, True, context_len=64),
        StepTimingSample(14.5, 0.8, 192, 64, True, context_len=64),
        StepTimingSample(10.0, 0.5, 256, 16, True, context_len=64),
        StepTimingSample(18.0, 0.8, 256, 64, True, context_len=64),
    ]
    surface = build_cost_surface_2d(
        samples, np.ones(65, dtype=np.float64), max_num_reqs=64, cudagraph_limit=256
    )
    assert surface is not None
    # B=16 at T=256 must keep its real ~10.0ms measurement, NOT get pulled up
    # toward 13-15ms by B=1 extrapolating high-B tok_base deltas.
    v_b16_t256 = surface.estimate_verify_ms(16, 256, 0, mean_context_len=64.0)[0]
    assert v_b16_t256 == pytest.approx(10.0, abs=0.15)
    # B=8 at T=128 must keep its real ~9.6ms measurement.
    v_b8_t128 = surface.estimate_verify_ms(8, 128, 0, mean_context_len=64.0)[0]
    assert v_b8_t128 == pytest.approx(9.6, abs=0.15)


def test_batches_to_profile_high_b_tail_and_l1_kv_cap():
    """Near-boundary tail sizes probe high-B, skip probes honor capability flag,
    and L1 probes respect committed KV capacity to avoid L2 wraparound."""
    manager = make_manager(np.ones((128, 15), dtype=np.float32), np.ones(2048))
    manager.req_states.max_num_reqs = 128
    manager.req_states.max_num_batched_tokens = 2048
    manager.req_states.max_model_len = 16384
    capture_sizes = [1, 4, 8, 16, 32, 64, 128, 256, 512]

    # When skip probes disabled (e.g. DP>1 or unsupported drafter), emit none.
    batches_no_skip = list(
        manager.batches_to_profile(
            capture_sizes,
            max_probe_reqs=128,
            enable_skip_probes=False,
            committed_kv_blocks=1024,
            kv_block_size=16,
        )
    )
    assert not any(b.get("allow_skip_drafts", False) for b in batches_no_skip)
    # Tail size 768 (<= 2 * 512) must probe both b_lo=48 and B=128.
    tail_768_reqs = {b["num_reqs"] for b in batches_no_skip if b["num_tokens"] == 768}
    assert 48 in tail_768_reqs and 128 in tail_768_reqs
    # With 1024 blocks of 16 tokens (~16K KV tokens) and L1=8192 (~513 blocks/req),
    # max_l1_reqs = 1024 // 513 = 1, so L1 probes must never exceed B=1.
    l1_batches = [b for b in batches_no_skip if b["context_len"] > 64]
    assert l1_batches
    assert all(b["num_reqs"] <= 1 for b in l1_batches)

    # When skip probes enabled, log2 powers up to max_num_reqs=128 are covered.
    batches_skip = list(
        manager.batches_to_profile(capture_sizes, enable_skip_probes=True)
    )
    skip_reqs = {b["num_reqs"] for b in batches_skip if b.get("allow_skip_drafts")}
    assert {1, 4, 8, 16, 32, 64, 128}.issubset(skip_reqs)

    # Verify L1 respects most restrictive KV group and skips when unrepresentable.
    batches_hybrid = list(
        manager.batches_to_profile(
            [16, 64, 512],
            max_probe_reqs=128,
            kv_group_capacities=[(128, 16), (128, 256)],
            max_model_len=1010,
        )
    )
    l1_hybrid = [b for b in batches_hybrid if b["context_len"] > 64]
    # 128 blocks * 16 tok/blk = 2048 tokens -> at L1=993 + 16 (64 blks/req), <= 2 reqs.
    assert l1_hybrid and max(b["num_reqs"] for b in l1_hybrid) <= 2
    batches_tiny = list(
        manager.batches_to_profile(
            [16, 64, 512],
            max_probe_reqs=128,
            kv_group_capacities=[(10, 16)],
            max_model_len=1010,
        )
    )
    assert not [b for b in batches_tiny if b["context_len"] > 64]


def test_lazy_stale_confidence_sync_and_add_request_race_safety(monkeypatch):
    """record_confidences defers syncing the read slot; synced resets apply eagerly."""
    import contextlib

    sync_calls: list[int] = []

    class _FakeEvent:
        def __init__(self, idx: int, *, ready: bool = False):
            self.idx = idx
            self.ready = ready

        def record(self):
            pass

        def query(self) -> bool:
            return self.ready

        def synchronize(self):
            sync_calls.append(self.idx)

    class _FakeSlot:
        def __init__(self, arr: np.ndarray):
            self.np = arr
            self.cpu = torch.from_numpy(arr)
            self.gpu = torch.zeros_like(self.cpu)

        def copy_to_cpu(self):
            self.cpu.copy_(self.gpu)

    class _FakeStream:
        def wait_stream(self, _other):
            pass

    monkeypatch.setattr(
        adaptive_module, "stream", lambda *_args: contextlib.nullcontext()
    )
    monkeypatch.setattr(torch.accelerator, "current_stream", lambda _dev: None)
    manager = make_manager(np.ones((4, 4), dtype=np.float32), np.ones(64))
    manager.req_states.device = torch.device("cpu")
    manager._stale_confidences = [
        _FakeSlot(np.ones((4, 4), dtype=np.float32)),  # type: ignore[list-item]
        _FakeSlot(np.ones((4, 4), dtype=np.float32)),  # type: ignore[list-item]
    ]
    manager._copy_events = [_FakeEvent(0), _FakeEvent(1)]  # type: ignore[list-item]
    manager._pending_resets = [set(), set()]
    manager._stale_synced = [True, True]
    manager._stale_observed = [np.ones(4, dtype=np.bool_), np.ones(4, dtype=np.bool_)]
    manager._stale_valid_steps = [
        np.full(4, 4, dtype=np.int32),
        np.full(4, 4, dtype=np.int32),
    ]
    manager._stale_idx = 0
    manager._confidence_probs = torch.ones((4, 4), dtype=torch.float32)
    manager._copy_stream = _FakeStream()  # type: ignore[assignment]

    # Case 1 (H2): Both slots synced -> add_request resets both immediately and
    # queues nothing, so a later fresh sample in slot 1 is never overwritten.
    manager._stale_confidences[1].np[2].fill(0.2)
    manager.add_request(2)
    assert manager._pending_resets == [set(), set()]
    assert np.all(manager._stale_confidences[1].np[2] == 1.0)

    # Case 2: Slot 1 has an in-flight copy -> add_request queues reset for slot 1.
    manager._stale_synced = [True, False]
    manager.add_request(3)
    assert manager._pending_resets == [set(), {3}]

    # record_confidences reuses synced slot 0 (0 syncs) and advances to slot 1
    # without eagerly synchronizing slot 1.
    class _FakeBatch:
        num_reqs = 1
        idx_mapping = torch.tensor([0], dtype=torch.int64)
        idx_mapping_np = np.array([0], dtype=np.intp)
        num_computed_tokens_np = np.array([1], dtype=np.int32)
        num_scheduled_tokens = np.array([1], dtype=np.int32)
        prefill_len_np = np.array([1], dtype=np.int32)

    probs = torch.full((1, 4), 0.5)
    manager.record_confidences(probs, _FakeBatch())  # type: ignore[arg-type]
    assert sync_calls == []
    assert manager._stale_idx == 1
    assert manager._stale_synced == [False, False]

    # Lazy sync triggers exactly once on demand and applies queued reset for req 3.
    manager._stale_confidences[1].np[3].fill(0.1)
    manager._ensure_stale_synced(1)
    assert sync_calls == [1]
    assert np.all(manager._stale_confidences[1].np[3] == 1.0)
    # Second call on the same synced slot is a no-op.
    manager._ensure_stale_synced(1)
    assert sync_calls == [1]

    # When event.query() is already True (landed slot), _ensure_stale_synced
    # skips blocking synchronize() while still applying queued resets.
    manager._copy_events[0].ready = True  # type: ignore[attr-defined]
    manager._stale_synced[0] = False
    manager._pending_resets[0].add(2)
    manager._stale_confidences[0].np[2].fill(0.25)
    manager._ensure_stale_synced(0)
    assert sync_calls == [1]
    assert manager._stale_synced[0] is True
    assert np.all(manager._stale_confidences[0].np[2] == 1.0)


def test_speculator_config_av_and_skip_drafts_capabilities():
    from vllm.v1.worker.gpu.spec_decode.dflash.config import DFlashSpeculatorConfig
    from vllm.v1.worker.gpu.spec_decode.dflash2.config import DFlash2SpeculatorConfig
    from vllm.v1.worker.gpu.spec_decode.dspark.config import DSparkSpeculatorConfig
    from vllm.v1.worker.gpu.spec_decode.extract_hidden_states_config import (
        ExtractHiddenStatesSpeculatorConfig,
    )
    from vllm.v1.worker.gpu.spec_decode.multi_module_mtp.config import (
        MultiModuleMTPSpeculatorConfig,
    )
    from vllm.v1.worker.gpu.spec_decode.ngram.config import NgramSpeculatorConfig
    from vllm.v1.worker.gpu.spec_decode.speculator_config import SpeculatorConfig
    from vllm.v1.worker.gpu.spec_decode.suffix.config import SuffixSpeculatorConfig

    assert SpeculatorConfig.supports_adaptive_verification is False
    assert ExtractHiddenStatesSpeculatorConfig.supports_adaptive_verification is False
    assert NgramSpeculatorConfig.supports_adaptive_verification is False
    assert SuffixSpeculatorConfig.supports_adaptive_verification is True
    assert DFlashSpeculatorConfig.supports_adaptive_verification is True
    assert DFlashSpeculatorConfig.supports_skip_drafts is True
    assert DSparkSpeculatorConfig.supports_skip_drafts is True
    assert DFlash2SpeculatorConfig.supports_skip_drafts is True
    assert SuffixSpeculatorConfig.supports_skip_drafts is False
    assert MultiModuleMTPSpeculatorConfig.supports_skip_drafts is False


def test_swa_and_hybrid_ctx_windows_prevent_long_context_extrapolation_blowup():
    """SWA/hybrid layers saturate KV context growth at sliding_window_reach."""
    from vllm.v1.worker.gpu.async_utils import StepTimingSample
    from vllm.v1.worker.gpu.spec_decode.adaptive_verification import (
        build_cost_surface_2d,
    )

    # Pure SWA model with window=4096: latency grows with L up to 4096 then flattens.
    samples = []
    for ctx in (64, 8192):
        eff_ctx = min(ctx, 4096)
        for b in (1, 16):
            samples.append(
                StepTimingSample(
                    num_target_tokens=b,
                    forward_ms=2.0 + 1e-4 * b * eff_ctx,
                    drafter_ms=0.5,
                    num_reqs=b,
                    full_cudagraph=True,
                    context_len=ctx,
                )
            )
    draft_active = np.full(32, 0.5, dtype=np.float64)
    swa_windows = ((1.0, 4096),)
    surface = build_cost_surface_2d(
        samples,
        draft_active,
        max_num_reqs=31,
        cudagraph_limit=32,
        ctx_windows=swa_windows,
    )
    assert surface is not None
    v_4k = surface.estimate_verify_ms(16, 16, 0, mean_context_len=4096)[0]
    v_128k = surface.estimate_verify_ms(16, 16, 0, mean_context_len=128000)[0]
    assert v_128k == pytest.approx(v_4k, rel=1e-5)

    # Hybrid 75% SWA (4096) + 25% Full: at 128K only the 25% full share grows.
    hybrid_windows = ((0.75, 4096), (0.25, None))
    hybrid_samples = []
    for ctx in (64, 8192):
        eff_ctx = 0.75 * min(ctx, 4096) + 0.25 * ctx
        for b in (1, 16):
            hybrid_samples.append(
                StepTimingSample(
                    num_target_tokens=b,
                    forward_ms=2.0 + 1e-4 * b * eff_ctx,
                    drafter_ms=0.5,
                    num_reqs=b,
                    full_cudagraph=True,
                    context_len=ctx,
                )
            )
    surf_h = build_cost_surface_2d(
        hybrid_samples,
        draft_active,
        max_num_reqs=31,
        cudagraph_limit=32,
        ctx_windows=hybrid_windows,
    )
    assert surf_h is not None
    assert surf_h.ctx_slope_per_req_tok_ms == pytest.approx(1e-4, rel=1e-3)
    v_h_128k = surf_h.estimate_verify_ms(16, 16, 0, mean_context_len=128000)[0]
    expected_128k = 2.0 + 1e-4 * 16 * (0.75 * 4096 + 0.25 * 128000)
    assert v_h_128k == pytest.approx(expected_128k, rel=1e-2)


def test_continuous_arrivals_do_not_break_high_b_skip_drafts():
    """Adding one new request to 63 hard requests must not reset bypass globally."""
    from vllm.v1.worker.gpu.spec_decode.adaptive_verification import CostSurface2D

    conf = np.full((64, 4), 0.15, dtype=np.float32)
    manager = make_manager(conf, np.ones(512))
    manager._confidence_probs = torch.full((64, 4), 0.15, dtype=torch.float32)
    manager.req_states.num_computed_tokens_np = np.full(64, 1024, dtype=np.int32)
    manager._stale_synced = [True] * len(manager._stale_confidences)
    manager._cost_surface = CostSurface2D(
        req_grid=np.array([1.0, 64.0]),
        token_grid=np.array([1.0, 5.0, 64.0, 320.0]),
        base_grid_ms=np.array([[4.0, 4.1, 5.0, 8.0], [10.0, 10.0, 10.0, 30.0]]),
        ref_context_len=1024.0,
        ctx_slope_per_req_tok_ms=0.0,
        draft_active_ms=np.linspace(0.5, 6.0, 65),
        draft_skip_ms=np.full(65, 0.5),
        cudagraph_limit=320,
    )
    high_slots = np.arange(64, dtype=np.int32)
    for _ in range(3):
        manager.should_skip_next_drafts(64, high_slots, 64)
    assert manager._skipping_drafts is True

    # Continuous arrival: slot 63 replaced by a new request -> bypass stays ON.
    manager.add_request(63)
    assert manager._skipping_drafts is True
    assert manager.should_skip_next_drafts(64, high_slots, 64) is True

    # Server drains to a single new request -> bypass immediately exits!
    assert (
        manager.should_skip_next_drafts(1, np.array([63], dtype=np.int32), 1) is False
    )


def test_mixed_prefill_opportunity_cost_prevents_low_prob_free_rider():
    """Sunk prefill latency must not dilute the decode marginal hurdle rate."""
    from vllm.v1.worker.gpu.spec_decode.adaptive_verification import CostSurface2D

    # Low-probability drafts (0.12 each): unprofitable at real decode throughput
    # (16 / 4 ms = 4 tok/ms vs 0.12 / 0.1 ms = 1.2 tok/ms), even though a sunk
    # 50 ms prefill would otherwise dilute the hurdle to 16 / 54 = 0.30 tok/ms!
    conf = np.full((17, 4), 0.12, dtype=np.float32)
    manager = make_manager(conf, np.ones(4500))
    manager.req_states.req_id_to_index = {f"d{i}": i for i in range(16)}
    manager.req_states.req_id_to_index["pre"] = 16
    manager.req_states.num_computed_tokens_np = np.full(17, 1024, dtype=np.int32)
    manager.req_states.prefill_len.np = np.array([64] * 16 + [8192], dtype=np.int32)
    manager._cost_surface = CostSurface2D(
        req_grid=np.array([1.0, 17.0]),
        token_grid=np.array([17.0, 4096.0, 4200.0]),
        base_grid_ms=np.array([[3.0, 45.0, 55.4], [3.5, 50.0, 60.4]]),
        ref_context_len=1024.0,
        ctx_slope_per_req_tok_ms=0.0,
        draft_active_ms=np.full(20, 0.5),
        draft_skip_ms=np.zeros(20),
        cudagraph_limit=17,
        tail_slope_ms_per_tok=0.1,
    )
    scheduled = np.array([5] * 16 + [4096], dtype=np.int32)
    drafts = np.array([4] * 16 + [0], dtype=np.int32)
    manager.get_num_tokens(scheduled, drafts, np.arange(17, dtype=np.int32))
    assert manager._batch_budget is not None
    assert manager._batch_budget.draft_budget == 0


def test_masked_shrinkage_and_eager_boundary_tail_probes():
    """EMA masks unscheduled suffixes, B=1 floors w_b>=0.5, and cg_limit+1 is probed."""
    manager = make_manager(
        np.array([[0.9, 0.9, 0.9, 0.9]], dtype=np.float32), np.ones(64)
    )
    manager.req_states.req_id_to_index = {"r0": 0}
    manager.req_states.num_computed_tokens_np = np.array([64], dtype=np.int32)
    manager.req_states.prefill_len.np = np.array([16], dtype=np.int32)
    manager._mean_survival_ema = np.array([0.9, 0.81, 0.729, 0.6561], dtype=np.float32)
    # Regime shift at B=1: current stale row drops to 0.1 -> with w_b=0.5,
    # immediate response is 0.5*0.1 + 0.5*0.7 = 0.4 (NOT frozen at old EMA!).
    manager._stale_confidences[0].np[0] = 0.1
    manager.get_num_tokens(
        np.array([5], dtype=np.int32),
        np.array([4], dtype=np.int32),
        np.array([0], dtype=np.int32),
    )
    assert manager._mean_survival_ema[0] < 0.75

    # Eager boundary cg_limit + 1 and high-B up to decode-reachable 128 * 5 = 640.
    manager.req_states.max_num_reqs = 128
    manager.req_states.max_num_batched_tokens = 2048
    manager.req_states.max_model_len = 16384
    batches = list(manager.batches_to_profile([16, 64, 256, 512], max_probe_reqs=128))
    tail_513 = {b["num_reqs"] for b in batches if b["num_tokens"] == 513}
    tail_640 = {b["num_reqs"] for b in batches if b["num_tokens"] == 640}
    assert 128 in tail_513
    assert 128 in tail_640


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_draft_budget_kernel_fair_tie_rotation():
    """Rotating tie_offset distributes tied slots across requests with exact total."""
    num_reqs, num_steps = 8, 2
    confidence_probs = torch.full((num_reqs, num_steps), 0.5, device="cuda")
    idx_mapping = torch.arange(num_reqs, dtype=torch.int32, device="cuda")
    survival = torch.empty(num_reqs * num_steps, dtype=torch.int32, device="cuda")

    c0 = torch.full((num_reqs,), num_steps, dtype=torch.int32, device="cuda")
    c4 = torch.full((num_reqs,), num_steps, dtype=torch.int32, device="cuda")
    assign_draft_token_budget(
        confidence_probs, idx_mapping, c0, 4, survival, tie_offset=0
    )
    assign_draft_token_budget(
        confidence_probs, idx_mapping, c4, 4, survival, tie_offset=4
    )
    assert int(c0.sum().item()) == 4 and int(c4.sum().item()) == 4
    assert c0[:4].sum().item() == 4 and c0[4:].sum().item() == 0
    assert c4[:4].sum().item() == 0 and c4[4:].sum().item() == 4


def test_extract_ctx_windows_unpadded_and_target_draft_split():
    """Unpadded per-token bytes, target/draft split, and unified SWA fallback."""
    from vllm.v1.worker.gpu.spec_decode.cost_surface import extract_ctx_windows

    # Group 1: SWA target layer (block_size=16, unpadded=160, padded=640)
    # Group 2: Full target layer (block_size=64, unpadded=640 -> same 10 B/tok)
    # Group 3: Full draft layer (must not pollute target_ctx_windows)
    g_swa = SimpleNamespace(
        uses_slot_mapping=True,
        host_resident=False,
        block_size=16,
        sliding_window_reach=0,  # Simulates unify_hybrid_kv_cache_specs promotion
        kv_cache_specs={
            "target.swa0": SimpleNamespace(
                uses_slot_mapping=True,
                block_size=16,
                unpadded_page_size_bytes=160,
                page_size_bytes=640,
            )
        },
    )
    g_full = SimpleNamespace(
        uses_slot_mapping=True,
        host_resident=False,
        block_size=64,
        sliding_window_reach=0,
        kv_cache_specs={
            "target.full0": SimpleNamespace(
                uses_slot_mapping=True,
                block_size=64,
                unpadded_page_size_bytes=640,
                page_size_bytes=640,
            ),
            "draft.full0": SimpleNamespace(
                uses_slot_mapping=True,
                block_size=64,
                unpadded_page_size_bytes=6400,
                page_size_bytes=6400,
            ),
        },
    )
    static_ctx = {
        "target.swa0": SimpleNamespace(impl=SimpleNamespace(sliding_window=(4096, 0))),
        "target.full0": SimpleNamespace(impl=SimpleNamespace(sliding_window=(-1, -1))),
        "draft.full0": SimpleNamespace(impl=SimpleNamespace(sliding_window=(-1, -1))),
    }
    target_w, draft_w = extract_ctx_windows(
        [g_swa, g_full], static_ctx, draft_layer_names={"draft.full0"}
    )
    assert len(target_w) == 2
    assert target_w[0][1] == 4096 and target_w[1][1] is None
    assert abs(target_w[0][0] - 0.5) < 1e-6 and abs(target_w[1][0] - 0.5) < 1e-6
    assert draft_w == ()


def test_unobserved_cohort_imputation_and_b_ge_2_dispersion():
    """Unobserved arrivals keep clean 1.0 priors without poisoning bypass."""
    from vllm.v1.worker.gpu.spec_decode.adaptive_verification import CostSurface2D

    confs = np.array(
        [[0.95, 0.95, 0.95], [0.1, 0.1, 0.1], [1.0, 1.0, 1.0]], dtype=np.float32
    )
    # Cost jumps sharply after 3 drafts (5 -> 6 tokens), making trimming optimal.
    verify_ms = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 3.0, 3.0, 3.0, 3.0])
    manager = make_manager(confs, verify_ms)
    manager.req_states.req_id_to_index = {"easy": 0, "hard": 1, "new": 2}
    manager.req_states.num_computed_tokens_np = np.array([64, 64, 64], dtype=np.int32)
    manager.req_states.prefill_len.np = np.array([16, 16, 16], dtype=np.int32)
    manager._confidence_probs = torch.ones((3, 3), dtype=torch.float32)
    manager._mean_survival_ema = np.array([0.3, 0.09, 0.027], dtype=np.float32)

    # New arrival keeps clean 1.0 cold prior (immune to prior-batch straggler EMA)
    # and is marked unobserved so bypass logic imputes from the active cohort.
    manager.add_request(2)
    assert np.all(manager._stale_confidences[0].np[2] == 1.0)
    assert manager._stale_observed is not None
    assert bool(manager._stale_observed[0][2]) is False

    # At B=2 (easy vs hard), B>=2 must NOT shrink hard row's tail upward.
    manager.get_num_tokens(
        np.array([4, 4], dtype=np.int32),
        np.array([3, 3], dtype=np.int32),
        np.array([0, 1], dtype=np.int32),
    )
    assert manager._batch_budget is not None
    assert manager._batch_budget.draft_budget == 3

    # Even when many requests arrive simultaneously during bypass, unobserved
    # rows are imputed from observed cohort members and never break bypass;
    # once the entire cohort is brand new (0 observed), bypass wakes cleanly.
    conf64 = np.full((64, 4), 0.12, dtype=np.float32)
    mgr64 = make_manager(conf64, np.ones(512))
    mgr64._confidence_probs = torch.full((64, 4), 0.12, dtype=torch.float32)
    mgr64.req_states.num_computed_tokens_np = np.full(64, 1024, dtype=np.int32)
    mgr64._cost_surface = CostSurface2D(
        req_grid=np.array([1.0, 64.0]),
        token_grid=np.array([1.0, 5.0, 64.0, 320.0]),
        base_grid_ms=np.array([[4.0, 4.1, 5.0, 8.0], [10.0, 10.0, 10.0, 30.0]]),
        ref_context_len=1024.0,
        ctx_slope_per_req_tok_ms=0.0,
        draft_active_ms=np.linspace(0.5, 6.0, 65),
        draft_skip_ms=np.full(65, 0.5),
        cudagraph_limit=320,
    )
    all_slots = np.arange(64, dtype=np.int32)
    for _ in range(3):
        mgr64.should_skip_next_drafts(64, all_slots, 64)
    assert mgr64._skipping_drafts is True
    for i in range(20):
        mgr64.add_request(i)
    assert mgr64.should_skip_next_drafts(64, all_slots, 64) is True
    for i in range(20, 64):
        mgr64.add_request(i)
    mgr64._skip_probe_interval = 128
    assert mgr64.should_skip_next_drafts(64, all_slots, 64) is False
    assert mgr64._skipping_drafts is False
    assert mgr64._skip_probe_interval == 32


def test_supports_skip_drafts_and_step_timing_guard():
    """Skip-draft inheritance matches every SpeculatorConfig subclass and
    StepTimingCollector uses pure GPU events without host wall-clock clamping."""
    from dataclasses import fields

    from vllm.models.inkling2.speculator_config import Inkling2DSparkSpeculatorConfig
    from vllm.v1.worker.gpu.async_utils import StepTimingCollector, StepTimingEvents
    from vllm.v1.worker.gpu.spec_decode.dflash.config import DFlashSpeculatorConfig
    from vllm.v1.worker.gpu.spec_decode.dflash2.config import DFlash2SpeculatorConfig
    from vllm.v1.worker.gpu.spec_decode.dfly.config import DFlySpeculatorConfig
    from vllm.v1.worker.gpu.spec_decode.dspark.cohere_config import (
        CohereDSparkSpeculatorConfig,
    )
    from vllm.v1.worker.gpu.spec_decode.dspark.config import DSparkSpeculatorConfig
    from vllm.v1.worker.gpu.spec_decode.dspine.config import DSpineSpeculatorConfig
    from vllm.v1.worker.gpu.spec_decode.eagle.config import (
        Eagle3SpeculatorConfig,
        EagleSpeculatorConfig,
    )
    from vllm.v1.worker.gpu.spec_decode.extract_hidden_states_config import (
        ExtractHiddenStatesSpeculatorConfig,
    )
    from vllm.v1.worker.gpu.spec_decode.gemma4.config import (
        Gemma4MTPSpeculatorConfig,
    )
    from vllm.v1.worker.gpu.spec_decode.lilicorr.config import (
        LiLiCorrSpeculatorConfig,
    )
    from vllm.v1.worker.gpu.spec_decode.mtp.config import MTPSpeculatorConfig
    from vllm.v1.worker.gpu.spec_decode.multi_module_mtp.config import (
        MultiModuleMTPSpeculatorConfig,
    )
    from vllm.v1.worker.gpu.spec_decode.ngram.config import (
        NgramGPUSpeculatorConfig,
        NgramSpeculatorConfig,
    )
    from vllm.v1.worker.gpu.spec_decode.single_forward.config import (
        DoubleForwardSpeculatorConfig,
        SingleForwardSpeculatorConfig,
    )
    from vllm.v1.worker.gpu.spec_decode.speculator_config import (
        DraftModelSpeculatorConfig,
        SpeculatorConfig,
    )
    from vllm.v1.worker.gpu.spec_decode.standalone_ar.config import (
        StandaloneARSpeculatorConfig,
    )
    from vllm.v1.worker.gpu.spec_decode.suffix.config import SuffixSpeculatorConfig
    from vllm.v1.worker.gpu.spec_decode.xpress.config import XPressSpeculatorConfig

    assert not hasattr(SpeculatorConfig, "allow_skip_drafts")
    assert "supports_skip_drafts" not in DSparkSpeculatorConfig.__dict__
    assert "supports_skip_drafts" not in SuffixSpeculatorConfig.__dict__

    skip_capable = (
        DFlashSpeculatorConfig,
        DFlash2SpeculatorConfig,
        DSpineSpeculatorConfig,
        XPressSpeculatorConfig,
        LiLiCorrSpeculatorConfig,
        DSparkSpeculatorConfig,
        CohereDSparkSpeculatorConfig,
    )
    for cls in skip_capable:
        assert cls.supports_adaptive_verification is True
        assert cls.supports_skip_drafts is True

    no_skip_av = (
        EagleSpeculatorConfig,
        Eagle3SpeculatorConfig,
        MTPSpeculatorConfig,
        Gemma4MTPSpeculatorConfig,
        StandaloneARSpeculatorConfig,
        SuffixSpeculatorConfig,
    )
    for cls in no_skip_av:
        assert cls.supports_adaptive_verification is True
        assert cls.supports_skip_drafts is False

    no_av = (
        SpeculatorConfig,
        DraftModelSpeculatorConfig,
        Inkling2DSparkSpeculatorConfig,
        MultiModuleMTPSpeculatorConfig,
        DFlySpeculatorConfig,
        ExtractHiddenStatesSpeculatorConfig,
        NgramSpeculatorConfig,
        NgramGPUSpeculatorConfig,
        SingleForwardSpeculatorConfig,
        DoubleForwardSpeculatorConfig,
    )
    for cls in no_av:
        assert cls.supports_adaptive_verification is False
        assert cls.supports_skip_drafts is False

    event_field_names = {f.name for f in fields(StepTimingEvents)}
    assert event_field_names == {
        "forward_start",
        "forward_end",
        "drafter_start",
        "drafter_end",
        "forward_wall_ms",
        "drafter_wall_ms",
    }
    collector = StepTimingCollector()
    assert collector._wall_start == 0.0
    assert collector.is_collecting is False
    dummy_batch = SimpleNamespace(num_tokens=16, num_reqs=4)
    collector.record_batch(dummy_batch, full_cudagraph=True)
    assert (
        collector._batch[0] is False
        and collector._batch[1] == 0
        and collector._batch[2] == 0
    )


def test_clamped_eager_tail_probe_does_not_empty_draft_curve():
    """Eager tail probes clamped to context_len=0 must not hijack FULL ref_ctx."""
    manager = make_manager(np.ones((4, 7), dtype=np.float32), np.ones(513))
    manager.req_states = SimpleNamespace(
        max_num_reqs=4,
        max_num_batched_tokens=512,
    )
    manager._cudagraph_limit = 32
    samples = [
        # Active FULL probes at ref_ctx=64 and L1=119
        StepTimingSample(
            num_target_tokens=8,
            forward_ms=4.0,
            drafter_ms=1.0,
            num_reqs=1,
            full_cudagraph=True,
            context_len=64,
        ),
        StepTimingSample(
            num_target_tokens=32,
            forward_ms=5.0,
            drafter_ms=1.5,
            num_reqs=4,
            full_cudagraph=True,
            context_len=64,
        ),
        StepTimingSample(
            num_target_tokens=32,
            forward_ms=5.5,
            drafter_ms=1.6,
            num_reqs=4,
            full_cudagraph=True,
            context_len=119,
        ),
        # Eager tail probe (B=4, T=512 -> query_len=128) clamped to context_len=0
        StepTimingSample(
            num_target_tokens=512,
            forward_ms=25.0,
            drafter_ms=3.0,
            num_reqs=4,
            full_cudagraph=False,
            context_len=0,
        ),
    ]
    manager.set_initial_cost_curves(samples)
    assert manager.cost_tables is not None
    assert manager._cost_surface is not None
    assert manager._cost_surface.ref_context_len == 64.0
    # Tail eager latency is preserved in both 1D table and 2D surface.
    assert manager._cost_surface.estimate_verify_ms(4, 512, 0, 64.0)[
        0
    ] == pytest.approx(25.0, rel=1e-2)


def test_bypass_cohort_turnover_dynamic_k_and_swa_per_req_clamping(monkeypatch):
    """Verify cohort turnover wake, dynamic K, SWA clamping, and observed mask."""
    import contextlib

    from vllm.v1.worker.gpu.spec_decode.cost_surface import CostSurface2D

    # 1. Per-request SWA clamping avoids Jensen's-inequality overestimation:
    # 31 requests at ctx=64 + 1 request at ctx=128000 with W=4096.
    surf = CostSurface2D(
        req_grid=np.array([32.0]),
        token_grid=np.array([32.0]),
        base_grid_ms=np.array([[2.0]]),
        ref_context_len=64.0,
        ctx_slope_per_req_tok_ms=1e-4,
        draft_active_ms=np.zeros(33),
        draft_skip_ms=np.zeros(33),
        cudagraph_limit=32,
        ctx_windows=((1.0, 4096),),
    )
    het_ctx = np.array([64] * 31 + [128000], dtype=np.int32)
    v_exact = surf.estimate_verify_ms(
        32, 32, 0, float(het_ctx.mean()), context_lens=het_ctx
    )[0]
    assert v_exact == pytest.approx(2.0 + 1e-4 * (4096 - 64), rel=1e-4)

    # 2. Cohort turnover (>50% unobserved arrivals) during bypass triggers wake
    # even when 1 lingering old hard request remains.
    conf64 = np.full((64, 4), 0.12, dtype=np.float32)
    mgr = make_manager(conf64, np.ones(512))
    mgr._confidence_probs = torch.full((64, 4), 0.12, dtype=torch.float32)
    mgr.req_states.num_computed_tokens_np = np.full(64, 1024, dtype=np.int32)
    mgr._cost_surface = CostSurface2D(
        req_grid=np.array([1.0, 64.0]),
        token_grid=np.array([1.0, 5.0, 64.0, 320.0]),
        base_grid_ms=np.array([[4.0, 4.1, 5.0, 8.0], [10.0, 10.0, 10.0, 30.0]]),
        ref_context_len=1024.0,
        ctx_slope_per_req_tok_ms=0.0,
        draft_active_ms=np.linspace(0.5, 6.0, 65),
        draft_skip_ms=np.full(65, 0.5),
        cudagraph_limit=320,
    )
    all_slots = np.arange(64, dtype=np.int32)
    for _ in range(3):
        mgr.should_skip_next_drafts(64, all_slots, 64)
    assert mgr._skipping_drafts is True
    # Replace 63 of 64 requests -> 1 lingering straggler must NOT lock out 63 new ones.
    for i in range(63):
        mgr.add_request(i)
    mgr._skip_probe_interval = 256
    assert mgr.should_skip_next_drafts(64, all_slots, 64) is False
    assert mgr._skipping_drafts is False
    assert mgr._skip_probe_interval == 32
    assert mgr._skip_probe_warmup_steps >= 1

    # 3. Dynamic K=1 slices stale columns to [:1] instead of scoring all 4 columns.
    conf_dyn = np.array([[0.15, 0.99, 0.99, 0.99]] * 64, dtype=np.float32)
    mgr_dyn = make_manager(conf_dyn, np.ones(512))
    mgr_dyn._cost_surface = mgr._cost_surface
    mgr_dyn.req_states.num_computed_tokens_np = np.full(64, 1024, dtype=np.int32)
    for _ in range(3):
        skipped = mgr_dyn.should_skip_next_drafts(
            64, all_slots, 64, max_steps_per_req=1
        )
    assert skipped is True

    # 4. record_confidences sets observed bits strictly for decode + final prefill,
    # leaving mid-chunked-prefill rows unobserved.
    class _Slot:
        def __init__(self, arr: np.ndarray):
            self.np = arr
            self.cpu = torch.from_numpy(arr)
            self.gpu = torch.zeros_like(self.cpu)

        def copy_to_cpu(self):
            self.cpu.copy_(self.gpu)

    class _Ev:
        def record(self):
            pass

        def query(self):
            return True

        def synchronize(self):
            pass

    class _St:
        def wait_stream(self, _):
            pass

    monkeypatch.setattr(adaptive_module, "stream", lambda *_: contextlib.nullcontext())
    monkeypatch.setattr(torch.accelerator, "current_stream", lambda _: None)
    obs_mgr = make_manager(np.ones((3, 4), dtype=np.float32), np.ones(64))
    obs_mgr.req_states.device = torch.device("cpu")
    obs_mgr._stale_confidences = [  # type: ignore[list-item]
        _Slot(np.ones((3, 4), dtype=np.float32))
    ]
    obs_mgr._copy_events = [_Ev()]  # type: ignore[list-item]
    obs_mgr._pending_resets = [set()]
    obs_mgr._stale_synced = [True]
    obs_mgr._gpu_confidence_observed = np.zeros(3, dtype=np.bool_)
    obs_mgr._stale_observed = [np.zeros(3, dtype=np.bool_)]
    obs_mgr._stale_valid_steps = [np.full(3, 4, dtype=np.int32)]
    obs_mgr._confidence_probs = torch.ones((3, 4), dtype=torch.float32)
    obs_mgr._copy_stream = _St()  # type: ignore[assignment]
    # row 0: decode (64+1>=16), row 1: final prefill (8+8>=16), row 2: chunk (0+8<16)
    real_like_batch = SimpleNamespace(
        num_reqs=3,
        idx_mapping=torch.tensor([0, 1, 2], dtype=torch.int64),
        idx_mapping_np=np.array([0, 1, 2], dtype=np.int32),
        num_computed_tokens_np=np.array([64, 8, 0], dtype=np.int32),
        num_scheduled_tokens=np.array([1, 8, 8], dtype=np.int32),
        prefill_len_np=np.array([16, 16, 16], dtype=np.int32),
    )
    obs_mgr.record_confidences(
        torch.full((3, 4), 0.7, dtype=torch.float32),
        real_like_batch,  # type: ignore[arg-type]
        num_written_steps=2,
    )
    assert obs_mgr._stale_observed[0].tolist() == [True, True, False]
    assert obs_mgr._stale_valid_steps[0].tolist() == [2, 2, 2]


def test_dynamic_k_stale_tail_zero_verify_wake_and_unreachable_tail_cap():
    """Verify F4a (dynamic-K tail mask), F5 (zero-verify wake), F6a (tail cap),
    and F3 (CPU NaN confidence sanitization)."""
    # F4a: stale tail columns >= _stale_valid_steps must not alter budget.
    verify_1d = np.array([0.0, 1.0, 1.0, 1.0, 1.0, 1.2, 1.4, 1.6, 1.8])
    c_zero = np.array([[0.8, 0.0, 0.0], [0.8, 0.0, 0.0]], dtype=np.float32)
    c_one = np.array([[0.8, 1.0, 1.0], [0.8, 1.0, 1.0]], dtype=np.float32)
    m_zero = make_manager(c_zero, verify_1d)
    m_one = make_manager(c_one, verify_1d)
    m_zero._stale_valid_steps = [np.full(2, 1, dtype=np.int32)]
    m_one._stale_valid_steps = [np.full(2, 1, dtype=np.int32)]
    sched_toks = np.array([4, 4], dtype=np.int32)
    sched_drafts = np.array([3, 3], dtype=np.int32)
    slots = np.array([0, 1], dtype=np.int32)
    assert m_zero.get_num_tokens(sched_toks, sched_drafts, slots) == 4
    assert m_one.get_num_tokens(sched_toks, sched_drafts, slots) == 4

    # F3: non-finite / negative CPU confidences are sanitized to 0.0 without
    # poisoning _mean_survival_ema or sorting NaN ahead of finite survivals.
    c_nan = np.array(
        [[float("nan"), 0.9, 0.9], [0.8, -0.5, float("-inf")]], dtype=np.float32
    )
    m_nan = make_manager(c_nan, verify_1d)
    assert m_nan.get_num_tokens(sched_toks, sched_drafts, slots) == 3
    assert m_nan._mean_survival_ema is not None
    assert np.all(np.isfinite(m_nan._mean_survival_ema))

    # F5: continuous G=0 with skip=False breaks deadzone after probe interval.
    m_dead = make_manager(
        np.array([[0.01]], dtype=np.float32),
        np.array([0.0, 1.0, 1.05]),
    )
    m_dead.cost_tables = (np.array([0.0, 0.10]), np.array([0.0, 1.0, 1.05]))
    m_dead._skip_probe_interval = 4
    for _ in range(3):
        assert (
            m_dead.get_num_tokens(
                np.array([2], dtype=np.int32),
                np.array([1], dtype=np.int32),
                np.array([0], dtype=np.int32),
            )
            == 1
        )
        assert m_dead._batch_budget is not None
        assert not m_dead._batch_budget.uniform_probe_one
    # 4th consecutive G=0 step fires sparse 1-draft wake probe and doubles interval.
    assert (
        m_dead.get_num_tokens(
            np.array([2], dtype=np.int32),
            np.array([1], dtype=np.int32),
            np.array([0], dtype=np.int32),
        )
        == 2
    )
    assert m_dead._batch_budget is not None
    assert m_dead._batch_budget.uniform_probe_one is True
    assert m_dead._skip_probe_interval == 8

    # Eager tail probes must extend to max_num_batched_tokens (mixed prefill+decode)
    # while staying within max_num_reqs * max_model_len.
    m_cap = make_manager(np.ones((64, 15), dtype=np.float32), np.ones(8192))
    m_cap.req_states.max_num_reqs = 64
    m_cap.req_states.max_num_batched_tokens = 8192
    m_cap.req_states.max_model_len = 4096
    probed = list(m_cap.batches_to_profile([1, 8, 64, 256, 512, 1024]))
    assert max(b["num_tokens"] for b in probed) == 8192
    assert {2048, 4096, 8192}.issubset({b["num_tokens"] for b in probed})


def test_partial_dp_refill_clears_uniform_probe_and_per_slot_valid_steps():
    """Verify P0 partial DP refill clears uniform_probe_one, F4a per-slot valid
    steps across absent batches, and F5 linear skip wake verifies at least 1."""
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
    from vllm.v1.worker.gpu.dp_utils import DPSyncState

    # 1. Partial DP refill after uniform_probe_one=True clears flag so
    # reallocate_drafts does not under-admit [1, 1] when G=6 < raw 8.
    verify_v = np.array(
        [0.0, 1.0, 1.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0]
    )
    m = make_manager(np.full((2, 4), 0.01, dtype=np.float32), verify_v)
    m._skip_probe_interval = 1
    sched = np.array([5, 5], dtype=np.int32)
    drafts = np.array([4, 4], dtype=np.int32)
    slots = np.array([0, 1], dtype=np.int32)
    assert m.get_num_tokens(sched, drafts, slots) == 4  # 2 roots + 2 probe drafts
    assert m._batch_budget is not None
    assert m._batch_budget.uniform_probe_one is True
    desc = BatchExecutionDescriptor(
        cg_mode=CUDAGraphMode.FULL, num_tokens=8, num_reqs=2, max_query_len=5
    )
    dp_state = DPSyncState(
        num_tokens_across_dp=np.array([8, 8], dtype=np.int32),
        uniform_token_count=None,
        max_query_len=5,
        eager=False,
        num_reqs=2,
    )
    assert m.refill_draft_budget(desc, dp_state, 4, decode_graph_eligible=True) == 8
    assert m._batch_budget is not None
    assert m._batch_budget.draft_budget == 6
    assert m._batch_budget.uniform_probe_one is False

    # 2. F4a per-slot valid_steps: absent reqs A/B (valid=1) vs active C (valid=3).
    verify_1d = np.array([0.0, 1.0, 1.0, 1.0, 1.0, 1.2, 1.4, 1.6, 1.8])
    c_clean = np.array(
        [[0.8, 0.0, 0.0], [0.8, 0.0, 0.0], [0.8, 0.8, 0.8]], dtype=np.float32
    )
    c_dirty = np.array(
        [[0.8, 1.0, 1.0], [0.8, 1.0, 1.0], [0.8, 0.8, 0.8]], dtype=np.float32
    )
    m_c = make_manager(c_clean, verify_1d)
    m_d = make_manager(c_dirty, verify_1d)
    for mm in (m_c, m_d):
        mm._stale_valid_steps = [np.array([1, 1, 3], dtype=np.int32)]
    assert (
        m_c.get_num_tokens(
            np.array([4, 4], dtype=np.int32), np.array([3, 3], dtype=np.int32), slots
        )
        == 4
    )
    assert (
        m_d.get_num_tokens(
            np.array([4, 4], dtype=np.int32), np.array([3, 3], dtype=np.int32), slots
        )
        == 4
    )

    # 3. F5 linear skip wake sets _verify_probe_pending and forces G>=1 on wake.
    m_lin = make_manager(
        np.array([[0.01]], dtype=np.float32), np.array([0.0, 1.0, 1.05])
    )
    m_lin._verify_probe_pending = True
    assert (
        m_lin.get_num_tokens(
            np.array([2], dtype=np.int32),
            np.array([1], dtype=np.int32),
            np.array([0], dtype=np.int32),
        )
        == 2
    )
    assert m_lin._verify_probe_pending is False


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_assign_draft_token_budget_kernel_sanitizes_nan_and_neg_zero():
    """F3 (GPU): NaN / -NaN / -0.0 confidences preserve sum(admitted) == G."""
    device = torch.device("cuda")
    conf = torch.tensor(
        [[float("nan"), 0.5], [float("-nan"), -0.0]],
        dtype=torch.float32,
        device=device,
    )
    idx_mapping = torch.tensor([0, 1], dtype=torch.int32, device=device)
    caps = torch.tensor([2, 2], dtype=torch.int32, device=device)
    survival = torch.empty(4, dtype=torch.int32, device=device)
    assign_draft_token_budget(
        conf, idx_mapping, caps, draft_budget=1, survival=survival
    )
    assert int(caps.sum().item()) == 1
    assert (caps >= 0).all() and (caps <= 2).all()


def test_should_skip_next_drafts_blends_ema_for_single_request():
    """B=1 skip hysteresis blends the running EMA so a single low-confidence
    spike does not immediately bypass drafting, while low EMA triggers bypass."""
    from vllm.v1.worker.gpu.spec_decode.cost_surface import CostSurface2D

    manager = make_manager(
        np.array([[0.05, 0.05, 0.05]], dtype=np.float32),
        np.full(8, 2.0, dtype=np.float64),
    )
    manager._cost_surface = CostSurface2D(
        req_grid=np.array([1.0], dtype=np.float64),
        token_grid=np.array([1.0, 4.0], dtype=np.float64),
        base_grid_ms=np.array([[2.0, 2.2]], dtype=np.float64),
        ref_context_len=0.0,
        ctx_slope_per_req_tok_ms=0.0,
        draft_active_ms=np.array([0.0, 1.0], dtype=np.float64),
        draft_skip_ms=np.array([0.0, 0.2], dtype=np.float64),
        cudagraph_limit=4,
    )
    manager._mean_survival_ema = np.array([0.85, 0.72, 0.60], dtype=np.float32)

    slots = np.array([0], dtype=np.intp)
    for _ in range(4):
        assert manager.should_skip_next_drafts(1, slots, 1) is False

    manager._mean_survival_ema = np.array([0.05, 0.01, 0.0], dtype=np.float32)
    decisions = [manager.should_skip_next_drafts(1, slots, 1) for _ in range(4)]
    assert any(decisions)


def test_cost_surface_2d_col_row_col_preserves_plateaus_and_sparse_brackets():
    """Col->Row->Col interp honors same-graph B columns and row-created brackets."""
    from vllm.v1.worker.gpu.spec_decode.cost_surface import build_cost_surface_2d

    # 1. Sparse bracket case: (B=1, T=8) comes from row interp (9.0), which then
    # brackets (B=2, T=8) between (1,8)=9 and (3,8)=11 to yield [9, 10, 11].
    sparse_pts = [(1, 4, 5.0), (1, 12, 13.0), (2, 4, 6.0), (3, 8, 11.0)]
    sparse_samples = [
        StepTimingSample(
            forward_ms=ms,
            drafter_ms=0.5,
            num_target_tokens=t,
            num_reqs=b,
            full_cudagraph=True,
            context_len=64,
            skip_drafts=False,
        )
        for b, t, ms in sparse_pts
    ]
    s_sparse = build_cost_surface_2d(
        sparse_samples,
        np.full(4, 0.5, dtype=np.float64),
        max_num_reqs=3,
        cudagraph_limit=16,
    )
    assert s_sparse is not None
    t8_col = s_sparse.base_grid_ms[:, list(s_sparse.token_grid).index(8.0)]
    assert np.allclose(t8_col, [9.0, 10.0, 11.0], atol=1e-6)

    # 2. Same-CUDA-graph plateau case: T=112 has dense B probes (7, 21) at ~10.78ms
    # while B=8 is only probed at T=16 (10.0ms) and T=128 (10.80ms). Col-first interp
    # must anchor (B=8, T=112) to the measured T=112 column (~10.78ms), not draw a
    # linear ramp (~10.69ms) from T=16 to T=128.
    plateau_pts = [
        (8, 16, 10.00),
        (7, 112, 10.78),
        (21, 112, 10.85),
        (8, 128, 10.80),
        (22, 128, 10.88),
    ]
    plateau_samples = [
        StepTimingSample(
            forward_ms=ms,
            drafter_ms=3.0,
            num_target_tokens=t,
            num_reqs=b,
            full_cudagraph=True,
            context_len=64,
            skip_drafts=False,
        )
        for b, t, ms in plateau_pts
    ]
    s_plat = build_cost_surface_2d(
        plateau_samples,
        np.full(23, 3.0, dtype=np.float64),
        max_num_reqs=22,
        cudagraph_limit=128,
    )
    assert s_plat is not None
    v_112 = float(s_plat.estimate_verify_ms(8, 8, 104, 64.0)[-1])
    v_128 = float(s_plat.estimate_verify_ms(8, 8, 120, 64.0)[-1])
    assert v_112 == pytest.approx(10.785, abs=0.01)
    assert abs(v_128 - v_112) < 0.025


def test_two_regime_serial_split_kv_cliff_and_swa_mid_anchor():
    """Per-CG serial slope gamma(T_cg) captures CUDA-graph Split-KV cliffs at
    ultra-long context (64K-120K), while L_mid decouples bounded SWA layers
    from full-attention layers across heterogeneous head dimensions."""
    from vllm.v1.worker.gpu.async_utils import StepTimingSample
    from vllm.v1.worker.gpu.spec_decode.cost_surface import (
        _update_kappa_pair_ema,
        build_cost_surface_2d,
    )

    # Synthetic 50-SWA(1024) + 10-Full model with a 5.5x FA4 Split-KV cliff at T_cg>=8
    # (mirrors measured Gemma-4-31B-FP8 H800 physics).
    ctx_windows = ((0.909, 1024), (0.091, None))
    alpha_bw = 4.0e-5
    alpha_swa = 4.5e-4
    gamma_true = {1: 4.0e-5, 2: 4.5e-5, 4: 8.0e-5, 8: 2.2e-4, 16: 2.2e-4}
    samples: list[StepTimingSample] = []
    for ctx in (64, 1024, 8192):
        d_full = max(0, ctx - 64)
        d_swa = max(0, min(ctx, 1024) - 64)
        for t in (1, 2, 4, 8, 16):
            ms = (
                21.6
                + alpha_swa * d_swa
                + max(alpha_bw * d_full, gamma_true[t] * d_full)
            )
            samples.append(StepTimingSample(ms, 3.6, t, 1, True, context_len=ctx))
        # Saturated B=4 q=1 (T=4) and q=4 (T=16)
        ms_b4_q1 = (
            21.8
            + 4 * alpha_swa * d_swa
            + max(4 * alpha_bw * d_full, gamma_true[4] * d_full)
        )
        samples.append(StepTimingSample(ms_b4_q1, 3.8, 4, 4, True, context_len=ctx))
        ms_b4_q4 = (
            22.2
            + 4 * alpha_swa * d_swa
            + max(4 * alpha_bw * d_full, gamma_true[16] * d_full)
        )
        samples.append(StepTimingSample(ms_b4_q4, 3.8, 16, 4, True, context_len=ctx))

    surf = build_cost_surface_2d(
        samples,
        np.full(17, 3.7, dtype=np.float64),
        max_num_reqs=16,
        cudagraph_limit=64,
        ctx_windows=ctx_windows,
    )
    assert surf is not None
    assert surf.ctx_slope_per_req_tok_ms == pytest.approx(alpha_bw, rel=1e-2)
    assert surf.swa_ctx_slope_ms == pytest.approx(alpha_swa, rel=2e-2)

    # At L=120K, B=1: crossing T=4 -> T=6 (CG 8) must reflect the +17ms Split-KV cliff!
    v_120k = surf.estimate_verify_ms(1, 1, 15, 120_000.0)
    assert v_120k[3] == pytest.approx(
        21.6 + 4.5e-4 * 960 + 8.0e-5 * (120_000 - 64), rel=2e-2
    )
    assert v_120k[5] == pytest.approx(
        21.6 + 4.5e-4 * 960 + 2.2e-4 * (120_000 - 64), rel=2e-2
    )
    assert v_120k[5] - v_120k[3] > 15.0

    # At L=64K, B=2, T=8 (q=4): serial max(L) dominates bandwidth 2*alpha_bw*64K.
    v_64k_b2 = surf.estimate_verify_ms(2, 2, 14, 65_536.0)
    assert v_64k_b2[6] > v_64k_b2[2] + 7.0

    # 2-factor EMA decouples token compute vs long-context KV cleanly.
    kb, kc = _update_kappa_pair_ema(
        1.0, 1.0, actual_ms=10.0, pred_base_ms=20.0, pred_ctx_ms=0.0
    )
    assert kb < 1.0 and kc == pytest.approx(1.0)
    kb2, kc2 = _update_kappa_pair_ema(
        1.0, 1.0, actual_ms=120.0, pred_base_ms=10.0, pred_ctx_ms=50.0
    )
    assert kc2 > kb2 > 1.0
    assert (kc2 - 1.0) > 4.0 * (kb2 - 1.0)


def test_universal_pad_cost_ratio_and_pava_serial_slopes():
    """OLS lambda_pad auto-distinguishes linear skip-padding MoE vs stepped Dense
    CUDA graphs without model checks; PAVA projects noisy gamma(T_cg) monotone."""
    from vllm.v1.worker.gpu.async_utils import StepTimingSample
    from vllm.v1.worker.gpu.spec_decode.cost_surface import build_cost_surface_2d

    cgs = [1, 2, 4, 8, 16]
    # 1. Skip-padding MoE (linear inside CG buckets) + noisy non-monotone B=1 L1_serial.
    moe_base = {1: 4.0, 2: 4.5, 4: 5.4, 8: 7.0, 16: 8.6}
    moe_samples: list[StepTimingSample] = []
    for t, ms in moe_base.items():
        moe_samples.append(
            StepTimingSample(ms, 0.5, t, min(t, 4), True, context_len=64)
        )
    # Interior midpoints lie directly on the linear chord -> lambda_pad ~ 0.0.
    moe_samples.append(StepTimingSample(6.2, 0.5, 6, 2, True, context_len=64))
    moe_samples.append(StepTimingSample(7.8, 0.5, 12, 4, True, context_len=64))
    # B=1 L0 and L1_serial=32768 with micro-jitter inversion at T=2 > T=4; T=5 -> CG 8.
    moe_samples.extend(
        [
            StepTimingSample(4.0, 0.5, 1, 1, True, context_len=64),
            StepTimingSample(4.5, 0.5, 2, 1, True, context_len=64),
            StepTimingSample(5.4, 0.5, 4, 1, True, context_len=64),
            StepTimingSample(5.8, 0.5, 5, 1, True, context_len=64),
            StepTimingSample(4.36, 0.5, 1, 1, True, context_len=32768),
            StepTimingSample(5.05, 0.5, 2, 1, True, context_len=32768),
            StepTimingSample(5.76, 0.5, 4, 1, True, context_len=32768),
            StepTimingSample(6.20, 0.5, 5, 1, True, context_len=32768),
            StepTimingSample(5.4, 0.5, 4, 4, True, context_len=64),
            StepTimingSample(5.76, 0.5, 4, 4, True, context_len=8192),
        ]
    )
    surf_moe = build_cost_surface_2d(
        moe_samples,
        np.full(17, 0.5, dtype=np.float64),
        max_num_reqs=16,
        cudagraph_limit=16,
        capture_sizes=cgs,
    )
    assert surf_moe is not None
    assert surf_moe.pad_cost_ratio < 0.05
    # B=1, T=5 in (4, 8) must interpolate linearly (~5.8ms), NOT jump to 7.0ms!
    v_b1_t5 = float(surf_moe.estimate_verify_ms(1, 1, 4, 64.0)[4])
    assert v_b1_t5 == pytest.approx(5.8, abs=0.05)
    # PAVA must enforce non-decreasing gamma(T_cg), and T=5 snapped to T_cg=8.
    assert surf_moe.ctx_serial_tokens is not None
    assert surf_moe.ctx_serial_slopes is not None
    assert list(surf_moe.ctx_serial_tokens) == [1.0, 2.0, 4.0, 8.0]
    assert np.all(np.diff(surf_moe.ctx_serial_slopes) >= -1e-12)

    # 2. Stepped Dense GEMMs (flat up to padded T_cg) -> lambda_pad ~ 1.0.
    dense_samples: list[StepTimingSample] = [
        StepTimingSample(21.7, 3.6, 4, 2, True, context_len=64),
        StepTimingSample(22.1, 3.6, 8, 2, True, context_len=64),
        StepTimingSample(27.5, 3.6, 16, 4, True, context_len=64),
        StepTimingSample(22.1, 3.6, 8, 4, True, context_len=64),
        # Interior T=12 inside (8, 16) runs at full 27.4ms step cost.
        StepTimingSample(27.4, 3.6, 12, 4, True, context_len=64),
    ]
    surf_dense = build_cost_surface_2d(
        dense_samples,
        np.full(17, 3.6, dtype=np.float64),
        max_num_reqs=16,
        cudagraph_limit=16,
        capture_sizes=cgs,
    )
    assert surf_dense is not None
    assert surf_dense.pad_cost_ratio > 0.95
    v_b4_t10 = float(surf_dense.estimate_verify_ms(4, 4, 8, 64.0)[6])
    assert v_b4_t10 == pytest.approx(27.5, abs=0.2)


def test_on_step_start_live_timing_uses_unpadded_active_tokens(monkeypatch):
    """Live EMA timing passes actual unpadded T (not padded T_cg) on DP=1,
    and bottleneck max_unpadded_tokens on DP>1, matching pad_cost_ratio."""
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
    from vllm.v1.worker.gpu.dp_utils import DPSyncState

    manager = make_manager(np.ones((2, 4), dtype=np.float32), np.ones(16))
    recorded: list[tuple[int, int]] = []
    monkeypatch.setattr(
        manager,
        "record_live_verify_start",
        lambda num_reqs, num_tokens, **kw: recorded.append((num_reqs, num_tokens)),
    )
    batch = SimpleNamespace(
        has_prefill=False,
        num_reqs=1,
        num_tokens=5,
        num_computed_tokens_np=np.array([64], dtype=np.int32),
        num_scheduled_tokens=np.array([5], dtype=np.int32),
        prefill_len_np=np.array([16], dtype=np.int32),
        idx_mapping_np=np.array([0], dtype=np.int32),
    )
    # T=5 running inside padded T_cg=8 FULL graph on DP=1 -> must record T=5!
    desc = BatchExecutionDescriptor(
        cg_mode=CUDAGraphMode.FULL, num_tokens=8, num_reqs=2, max_query_len=5
    )
    manager.on_step_start(
        batch,
        desc,
        None,
        scheduler_skip_drafts=False,
        num_spec_tokens_to_schedule=4,
    )
    assert recorded[-1] == (1, 5)

    # DP>1 balanced (all ranks have 5 unpadded tokens in T_cg=8) -> records T=5.
    dp_bal = DPSyncState(
        num_tokens_across_dp=np.array([8, 8], dtype=np.int32),
        uniform_token_count=None,
        max_query_len=5,
        eager=False,
        num_reqs=1,
        max_unpadded_tokens=5,
    )
    manager.on_step_start(
        batch,
        desc,
        dp_bal,
        scheduler_skip_drafts=False,
        num_spec_tokens_to_schedule=4,
    )
    assert recorded[-1] == (1, 5)

    # DP>1 mildly skewed (local=5, peer=7 in T_cg=8) -> records bottleneck T=7.
    dp_skew = DPSyncState(
        num_tokens_across_dp=np.array([8, 8], dtype=np.int32),
        uniform_token_count=None,
        max_query_len=5,
        eager=False,
        num_reqs=2,
        max_unpadded_tokens=7,
    )
    manager.on_step_start(
        batch,
        desc,
        dp_skew,
        scheduler_skip_drafts=False,
        num_spec_tokens_to_schedule=4,
    )
    assert recorded[-1] == (2, 7)


def test_profile_adaptive_verification_mamba_slots_and_cleanup():
    """profile_adaptive_verification passes valid_dummy_state_slots=True
    for Mamba hybrids when committed blocks allow, zeroes touched MambaBase
    state tensors + resets dummy block tables in finally, and leaves non-Mamba
    models and tiny pools safe."""
    from contextlib import nullcontext
    from unittest.mock import MagicMock

    from vllm.model_executor.layers.mamba.abstract import MambaBase
    from vllm.v1.core.single_type_kv_cache_manager import (
        FullAttentionManager,
        MambaManager,
    )
    from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheGroup, MambaSpec
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    class _FakeMambaLayer(MambaBase):
        def __init__(self, n_slots: int) -> None:
            self.kv_cache = (
                torch.zeros((n_slots, 4), dtype=torch.float32),
                torch.zeros((n_slots, 4, 4), dtype=torch.float32),
            )

        def get_state_shape(self):
            return ((4,), (4, 4))

        @property
        def mamba_type(self):
            raise NotImplementedError

        def get_state_dtype(self):
            return (torch.float32, torch.float32)

    attn_spec = AttentionSpec(
        block_size=16, num_kv_heads=2, head_size=64, dtype=torch.bfloat16
    )
    mamba_spec = MambaSpec(
        shapes=((4,), (4, 4)),
        dtypes=(torch.float32, torch.float32),
        block_size=512,
    )
    g_attn = KVCacheGroup.from_layers(
        {"attn.0": FullAttentionManager.layer_config(attn_spec)}
    )
    g_mamba = KVCacheGroup.from_layers(
        {
            "gdn.0": MambaManager.layer_config(
                mamba_spec, enable_prefix_caching=True, num_speculative_blocks=3
            )
        }
    )

    def _run_profile(*, groups, committed: int):
        mamba_layer = _FakeMambaLayer(max(32, committed))
        dummy_calls: list[dict] = []
        reset_calls: list[int] = []
        seen_max_probe_reqs: list[int] = []

        def _fake_dummy_run(**kw):
            dummy_calls.append(kw)
            if kw.get("valid_dummy_state_slots"):
                hi = min(1 + kw["num_reqs"] * 4, mamba_layer.kv_cache[0].shape[0])
                mamba_layer.kv_cache[0][1:hi].fill_(7.0)
                mamba_layer.kv_cache[1][1:hi].fill_(9.0)

        def _fake_batches(*_a, **kw):
            cap_reqs = kw["max_probe_reqs"]
            seen_max_probe_reqs.append(cap_reqs)
            return [
                {"num_tokens": 4, "num_reqs": min(2, cap_reqs), "context_len": 64},
                {"num_tokens": 8, "num_reqs": min(4, cap_reqs), "context_len": 64},
            ]

        runner = SimpleNamespace(
            dp_size=1,
            max_model_len=4096,
            speculator=None,
            kv_cache_config=SimpleNamespace(kv_cache_groups=groups),
            compilation_config=SimpleNamespace(
                static_forward_context={
                    "attn.0": SimpleNamespace(
                        impl=SimpleNamespace(sliding_window=(-1, -1))
                    ),
                    "gdn.0": mamba_layer,
                }
            ),
            block_tables=SimpleNamespace(
                block_sizes=[16, 512],
                get_dummy_block_tables=lambda n: reset_calls.append(n),
            ),
            pcp_manager=None,
            cudagraph_manager=SimpleNamespace(captured_token_counts=lambda: [4, 8]),
            step_timing=SimpleNamespace(collect=lambda: nullcontext([])),
            adaptive_verification=SimpleNamespace(
                num_speculative_steps=3,
                num_bonus_tokens=1,
                supports_skip_drafts=False,
                batches_to_profile=_fake_batches,
                set_initial_cost_curves=MagicMock(),
            ),
            kv_block_zeroer=MagicMock(),
            _num_committed_kv_blocks=lambda: committed,
            _max_spec_dummy_reqs=lambda: 8,
            _dummy_run=_fake_dummy_run,
            _probe_kv_touched_ranges=None,
            _probe_state_plan=None,
        )
        GPUModelRunner.profile_adaptive_verification(runner)
        return dummy_calls, reset_calls, mamba_layer, seen_max_probe_reqs

    # 1. Mamba hybrid with ample pool -> static plan reserves disjoint slots.
    calls, resets, layer, max_reqs = _run_profile(
        groups=[g_attn, g_mamba], committed=128
    )
    assert [c["valid_dummy_state_slots"] for c in calls] == [True, True]
    assert max_reqs == [8]
    assert resets == [8]
    assert layer.kv_cache[0].eq(0).all()
    assert layer.kv_cache[1].eq(0).all()

    # 2. Pure attention (non-Mamba) -> valid_dummy_state_slots=False, zero overhead.
    calls_attn, resets_attn, _, max_reqs_attn = _run_profile(
        groups=[g_attn], committed=128
    )
    assert [c["valid_dummy_state_slots"] for c in calls_attn] == [False, False]
    assert max_reqs_attn == [8]
    assert resets_attn == []

    # 3. Constrained pool (committed=24, 1 Mamba K=3 + 1 Attn block_size=16):
    # at L0=64, q=4, each req needs 4 Mamba + 5 Attn = 9 blocks -> (24-1)//9 = 2
    # reqs with zero Mamba or Attention aliasing; caps max_probe_reqs to 2.
    calls_cap, resets_cap, layer_cap, max_reqs_cap = _run_profile(
        groups=[g_attn, g_mamba], committed=24
    )
    assert [c["valid_dummy_state_slots"] for c in calls_cap] == [True, True]
    assert max_reqs_cap == [2]
    assert resets_cap == [2]
    assert layer_cap.kv_cache[0].eq(0).all()
    assert layer_cap.kv_cache[1].eq(0).all()

    # 4. Too-small Mamba pool (committed=4 < 1 + 4 + 1) -> plan is None ->
    # skips invalid zero-slot probes completely so fitting fails closed.
    calls_tiny, resets_tiny, layer_tiny, max_reqs_tiny = _run_profile(
        groups=[g_attn, g_mamba], committed=4
    )
    assert calls_tiny == []
    assert max_reqs_tiny == []
    assert resets_tiny == []
    assert layer_tiny.kv_cache[0].eq(0).all()
    assert layer_tiny.kv_cache[1].eq(0).all()


def test_swa_split_unit_consistency_zero_swa_and_unsaturated_mid():
    """(1) swa_split_fitted keeps raw full-token units even when
    swa_ctx_slope_ms fits to 0.0 (no 1/w_full collapse); (2) an anchor below
    max_fin_win must not trigger split_swa; (3) batches_to_profile emits l_mid
    at exact max_swa_window (never clamped below saturation)."""
    from vllm.v1.worker.gpu.async_utils import StepTimingSample
    from vllm.v1.worker.gpu.spec_decode.cost_surface import build_cost_surface_2d

    # Case 1: 50-SWA(1024) + 10-Full (w_full=0.091) with alpha_swa == 0.0.
    ctx_windows = ((0.909, 1024), (0.091, None))
    alpha_bw = 4.0e-5
    gamma_true = {1: 4.0e-5, 2: 5.0e-5, 4: 8.0e-5, 8: 2.2e-4}
    samples_zero_swa: list[StepTimingSample] = []
    for ctx in (64, 1024, 8192):
        d_full = max(0, ctx - 64)
        for t in (1, 2, 4, 8):
            ms = 20.0 + max(alpha_bw * d_full, gamma_true[t] * d_full)
            samples_zero_swa.append(
                StepTimingSample(ms, 3.0, t, 1, True, context_len=ctx)
            )
        ms_b4 = 20.5 + max(4 * alpha_bw * d_full, gamma_true[4] * d_full)
        samples_zero_swa.append(
            StepTimingSample(ms_b4, 3.2, 4, 4, True, context_len=ctx)
        )
    surf_zero = build_cost_surface_2d(
        samples_zero_swa,
        np.full(9, 3.0, dtype=np.float64),
        max_num_reqs=8,
        cudagraph_limit=16,
        ctx_windows=ctx_windows,
        capture_sizes=[1, 2, 4, 8],
    )
    assert surf_zero is not None
    assert surf_zero.swa_ctx_slope_ms == pytest.approx(0.0, abs=1e-12)
    assert surf_zero.swa_split_fitted is True
    # Must NOT multiply ctx_slope by w_full=0.091 (which would cause 11x drop)!
    pred_120k_b1 = surf_zero.estimate_verify_ms(1, 1, 7, 120_000.0)
    expected_t8 = 20.0 + 2.2e-4 * (120_000.0 - 64.0)
    assert pred_120k_b1[7] == pytest.approx(expected_t8, rel=1e-2)
    pred_120k_b4 = surf_zero.estimate_verify_ms(4, 4, 0, 120_000.0)
    expected_b4 = 20.5 + 4 * 4.0e-5 * (120_000.0 - 64.0)
    assert pred_120k_b4[0] == pytest.approx(expected_b4, rel=1e-2)

    # Case 2: unsaturated intermediate anchor (l_mid=2048 < max_fin_win=4096)
    # must NOT set swa_split_fitted; falls back cleanly to weighted ctx_windows.
    ctx_w4096 = ((0.8, 4096), (0.2, None))
    alpha_weighted = 2.0e-4
    samples_unsat: list[StepTimingSample] = []
    for ctx in (64, 2048, 8192):
        eff = 0.8 * (min(ctx, 4096) - 64) + 0.2 * (ctx - 64)
        for t in (1, 2, 4):
            samples_unsat.append(
                StepTimingSample(
                    10.0 + alpha_weighted * eff, 2.0, t, 1, True, context_len=ctx
                )
            )
        samples_unsat.append(
            StepTimingSample(
                10.2 + 4 * alpha_weighted * eff, 2.2, 4, 4, True, context_len=ctx
            )
        )
    surf_unsat = build_cost_surface_2d(
        samples_unsat,
        np.full(9, 2.0, dtype=np.float64),
        max_num_reqs=8,
        cudagraph_limit=16,
        ctx_windows=ctx_w4096,
        capture_sizes=[1, 2, 4],
    )
    assert surf_unsat is not None
    assert surf_unsat.swa_split_fitted is False
    # At L=65536, B=4: exact recovery of weighted model (no SWA double-count).
    eff_64k = 0.8 * (4096.0 - 64.0) + 0.2 * (65536.0 - 64.0)
    pred_64k = surf_unsat.estimate_verify_ms(4, 4, 0, 65536.0)[0]
    assert pred_64k == pytest.approx(10.2 + 4 * alpha_weighted * eff_64k, rel=1e-2)

    # Case 3: batches_to_profile emits exact max_swa_window (4096), never l1//4 (2048).
    mgr = make_manager(np.ones((4, 3), dtype=np.float32), np.ones(16))
    batches = list(
        mgr.batches_to_profile(
            [1, 2, 4, 8],
            max_probe_reqs=4,
            enable_skip_probes=False,
            committed_kv_blocks=4096,
            kv_block_size=16,
            max_model_len=65536,
            max_swa_window=4096,
            has_full_attn=True,
        )
    )
    ctxs = {b["context_len"] for b in batches}
    assert 4096 in ctxs
    assert 2048 not in ctxs

    # And when max_swa_window >= l1 (no saturated mid < l1), emits no bogus mid.
    batches_small_l1 = list(
        mgr.batches_to_profile(
            [1, 2, 4, 8],
            max_probe_reqs=4,
            enable_skip_probes=False,
            committed_kv_blocks=300,  # ~4800 tok capacity -> stepped_l1 < 8192
            kv_block_size=16,
            max_model_len=65536,
            max_swa_window=8192,
            has_full_attn=True,
        )
    )
    ctxs_small = {b["context_len"] for b in batches_small_l1}
    assert 8192 not in ctxs_small


def test_dp_refill_respects_pad_cost_ratio_and_mixed_dinkelbach_hurdle():
    """Secondary-1: DP refill caps at peer max_unpadded_tokens when
    pad_cost_ratio < 1.0 (skip-padding MoE) while refilling full graph on Dense.
    Secondary-2: Mixed prefill+decode uses sampling-cohort optimal decode rate
    R* and ignores non-sampling prefill KV in the opportunity-cost hurdle."""
    from vllm.v1.worker.gpu.dp_utils import DPSyncState
    from vllm.v1.worker.gpu.spec_decode.adaptive_verification import CostSurface2D

    # Secondary-1: Skip-padding MoE (pad_cost_ratio=0.1) in T_cg=16.
    # Rank has 4 decode reqs (8 tokens chosen by AV), peer bottleneck has 10.
    mgr_moe = make_manager(np.full((4, 3), 0.1, dtype=np.float32), np.ones(32))
    mgr_moe._cost_surface = CostSurface2D(
        req_grid=np.array([1.0, 4.0]),
        token_grid=np.array([4.0, 8.0, 16.0]),
        base_grid_ms=np.array([[1.0, 5.0, 15.0], [2.0, 10.0, 30.0]]),
        ref_context_len=64.0,
        ctx_slope_per_req_tok_ms=0.0,
        draft_active_ms=np.full(8, 0.5),
        draft_skip_ms=np.zeros(8),
        cudagraph_limit=16,
        pad_cost_ratio=0.1,
    )
    t_chosen = mgr_moe.get_num_tokens(
        np.full(4, 4, dtype=np.int32),
        np.full(4, 3, dtype=np.int32),
        np.arange(4, dtype=np.int32),
    )
    assert t_chosen == 4  # AV trimmed all drafts (costly linear MoE tokens)
    desc = SimpleNamespace(cg_mode=CUDAGraphMode.FULL, max_query_len=4, num_tokens=16)
    # Balanced DP (max_unpadded=4): must NOT undo AV trim!
    dp_bal = DPSyncState(
        num_tokens_across_dp=np.array([16, 16], dtype=np.int32),
        uniform_token_count=None,
        max_query_len=4,
        eager=False,
        num_reqs=4,
        max_unpadded_tokens=4,
    )
    assert (
        mgr_moe.refill_draft_budget(desc, dp_bal, t_chosen, decode_graph_eligible=True)
        == 4
    )
    # Skewed DP (peer bottleneck=10): refills up to 10, NOT 16!
    dp_skew = DPSyncState(
        num_tokens_across_dp=np.array([16, 16], dtype=np.int32),
        uniform_token_count=None,
        max_query_len=4,
        eager=False,
        num_reqs=4,
        max_unpadded_tokens=10,
    )
    assert (
        mgr_moe.refill_draft_budget(desc, dp_skew, t_chosen, decode_graph_eligible=True)
        == 10
    )
    # Dense (pad_cost_ratio=1.0): refills full graph capacity (16).
    mgr_moe._cost_surface.pad_cost_ratio = 1.0
    assert (
        mgr_moe.refill_draft_budget(desc, dp_skew, 10, decode_graph_eligible=True) == 16
    )

    # Secondary-2: Mixed prefill (1 huge 100K non-sampling prefill + 1 decode req
    # at L=64 with high-acceptance drafts p=[0.95, 0.95, 0.95, 0.25]).
    # Pure decode of the 1 sampling req has T_dec(0)=2ms, T_draft=0.5ms,
    # T_dec(4)=2.1ms -> R* = (1 + 0.95 + 0.9025 + 0.8574) / 2.6 = 1.427 tok/ms
    # (whereas old R_0 diluted by the 100K prefill KV was 1 / 52.5 = 0.019 tok/ms!).
    # Mixed eager slope = 0.25 ms/draft -> R* * 0.25 = 0.357 > 0.214 (4th draft),
    # so the 4th draft MUST be trimmed while the top 3 high-prob drafts are kept!
    conf = np.array([[0.95, 0.95, 0.95, 0.25], [1.0, 1.0, 1.0, 1.0]], dtype=np.float32)
    mgr_mix = make_manager(conf, np.ones(4500))
    mgr_mix.req_states.req_id_to_index = {"dec": 0, "pre": 1}
    mgr_mix.req_states.num_computed_tokens_np = np.array([64, 100_000], dtype=np.int32)
    mgr_mix.req_states.prefill_len.np = np.array([32, 200_000], dtype=np.int32)
    mgr_mix._cost_surface = CostSurface2D(
        req_grid=np.array([1.0, 2.0]),
        token_grid=np.array([1.0, 5.0, 4096.0, 4105.0]),
        base_grid_ms=np.array(
            [[2.0, 2.1, 40.0, 42.25], [2.5, 2.6, 42.0, 44.25]], dtype=np.float64
        ),
        ref_context_len=64.0,
        ctx_slope_per_req_tok_ms=5.0e-4,  # 100K prefill adds +50 ms if leaked!
        draft_active_ms=np.full(8, 0.5),
        draft_skip_ms=np.zeros(8),
        cudagraph_limit=5,
        tail_slope_ms_per_tok=0.25,
    )
    mgr_mix.get_num_tokens(
        np.array([5, 4096], dtype=np.int32),
        np.array([4, 0], dtype=np.int32),
        np.array([0, 1], dtype=np.int32),
    )
    assert mgr_mix._batch_budget is not None
    assert mgr_mix._batch_budget.draft_budget == 3


def test_mixed_placeholder_partition_sharder_and_early_exit_refresh():
    """Mixed-batch placeholder drafts are excluded from eligible_drafts and
    compact_batch while keeping raw cu_num_logits_np valid for TP BatchSharder,
    pricing finishing prefill chunks at post-chunk context, and refreshing
    DraftEarlyExit params on no-draft runner steps."""
    from vllm.v1.worker.gpu.spec_decode.adaptive_verification import CostSurface2D

    # 1. Fresh 1-token prompt with placeholder drafts alongside decode + prefill.
    conf = np.array([[0.8, 0.8], [1.0, 1.0], [1.0, 1.0]], dtype=np.float32)
    mgr = make_manager(conf, np.ones(4500))
    mgr.req_states.num_computed_tokens_np = np.array([64, 0, 0], dtype=np.int32)
    mgr.req_states.prefill_len.np = np.array([32, 1, 8192], dtype=np.int32)
    mgr._cost_surface = CostSurface2D(
        req_grid=np.array([1.0, 3.0]),
        token_grid=np.array([1.0, 8.0, 4096.0, 4104.0]),
        base_grid_ms=np.array(
            [[2.0, 2.0, 42.0, 45.2], [2.0, 2.0, 42.0, 45.2]], dtype=np.float64
        ),
        ref_context_len=64.0,
        ctx_slope_per_req_tok_ms=0.0,
        draft_active_ms=np.full(8, 0.5),
        draft_skip_ms=np.zeros(8),
        cudagraph_limit=8,
        tail_slope_ms_per_tok=0.4,
    )
    sched = np.array([3, 3, 4096], dtype=np.int32)
    raw_drafts = np.array([2, 2, 0], dtype=np.int32)
    tot = mgr.get_num_tokens(sched, raw_drafts, np.array([0, 1, 2], dtype=np.int32))
    assert mgr._batch_budget is not None
    assert mgr._batch_budget.eligible_drafts.tolist() == [2, 0, 0]
    cu_in = np.array([0, 3, 6, 7], dtype=np.int32)
    cpu_sched, cpu_cu = mgr.compact_batch(raw_drafts, sched, cu_in)
    assert cpu_sched[1] == 1 and cpu_sched[2] == 4096
    assert int(cpu_sched.sum()) == tot
    assert cpu_cu.tolist() == cu_in.tolist()
    sharded_logits = np.diff(cpu_cu) - raw_drafts + np.array([2, 0, 0], dtype=np.int32)
    assert sharded_logits.tolist() == [3, 1, 1]

    # 2. Placeholder-only finishing prefill keeps early_exit_budget for next decode.
    mgr_ph = make_manager(np.array([[1.0, 1.0]], dtype=np.float32), np.full(16, 2.0))
    mgr_ph.req_states.num_computed_tokens_np = np.array([128], dtype=np.int32)
    mgr_ph.req_states.prefill_len.np = np.array([129], dtype=np.int32)
    mgr_ph.cost_tables = (np.full(2, 0.5), np.full(16, 2.0))
    mgr_ph.get_num_tokens(
        np.array([3], dtype=np.int32),
        np.array([2], dtype=np.int32),
        np.array([0], dtype=np.int32),
    )
    assert mgr_ph._batch_budget is not None
    assert mgr_ph._batch_budget.draft_budget == 0
    assert mgr_ph._batch_budget.early_exit_budget == 2
    assert mgr_ph._draft_stop_threshold == 0.0

    # 3. Finishing 4096-token chunk prices at post-chunk context (4095).
    mgr_fin = make_manager(
        np.array([[0.5, 0.5], [1.0, 1.0]], dtype=np.float32), np.ones(4500)
    )
    mgr_fin.req_states.num_computed_tokens_np = np.array([64, 0], dtype=np.int32)
    mgr_fin.req_states.prefill_len.np = np.array([32, 4096], dtype=np.int32)
    mgr_fin._cost_surface = CostSurface2D(
        req_grid=np.array([1.0, 2.0]),
        token_grid=np.array([1.0, 8.0, 4096.0, 4104.0]),
        base_grid_ms=np.array(
            [[2.0, 2.0, 40.0, 44.0], [2.0, 2.0, 40.0, 44.0]], dtype=np.float64
        ),
        ref_context_len=64.0,
        ctx_slope_per_req_tok_ms=1.0e-3,
        draft_active_ms=np.full(4, 0.5),
        draft_skip_ms=np.zeros(4),
        cudagraph_limit=8,
        tail_slope_ms_per_tok=0.5,
    )
    mgr_fin.get_num_tokens(
        np.array([3, 4096], dtype=np.int32),
        np.array([2, 0], dtype=np.int32),
        np.array([0, 1], dtype=np.int32),
    )
    assert mgr_fin._batch_budget is not None
    assert mgr_fin._batch_budget.draft_budget == 2
    assert mgr_fin._batch_budget.early_exit_budget == 2

    # 4. No-draft step refreshes DraftEarlyExit instead of keeping stale budget=0.
    recorded_ee: list[tuple[float, int]] = []
    mgr_ee = make_manager(
        np.array([[0.10, 0.10]], dtype=np.float32), np.array([2.0, 3.0, 3.0, 3.0])
    )
    mgr_ee._early_exit = SimpleNamespace(
        set_stop_params=lambda thr, bud: recorded_ee.append((float(thr), int(bud)))
    )
    mgr_ee._early_exit_params_set_this_step = False
    mgr_ee.cost_tables = (
        np.full(2, 0.5),
        np.array([2.0, 2.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0]),
    )
    mgr_ee._batch_draft_capacity = torch.empty(1, dtype=torch.int32)
    mgr_ee._cu_num_logits = torch.empty(2, dtype=torch.int32)
    mgr_ee._num_non_draft_tokens = torch.empty(1, dtype=torch.int32)
    mgr_ee.query_start_loc = torch.empty(2, dtype=torch.int32)
    mgr_ee._copy_admitted_drafts_to_host = False
    mgr_ee._confidence_probs = torch.from_numpy(mgr_ee._stale_confidences[0].np)
    mgr_ee._draft_survival = None
    mgr_ee.get_num_tokens(
        np.array([3], dtype=np.int32),
        np.array([2], dtype=np.int32),
        np.array([0], dtype=np.int32),
    )
    mgr_ee.reallocate_drafts(torch.tensor([0], dtype=torch.int64))
    assert recorded_ee[-1][1] == 0
    desc_ee = SimpleNamespace(
        cg_mode=CUDAGraphMode.NONE, max_query_len=None, num_tokens=129
    )
    for has_pf, toks, comp, pf_len, exp_len, exp_ee in [
        (False, 1, 64, 32, 1, None),
        (True, 129, 0, 129, 2, (0.0, 2)),
        (True, 64, 0, 129, 3, (0.0, 0)),
    ]:
        mgr_ee.on_step_start(
            SimpleNamespace(
                has_prefill=has_pf,
                num_reqs=1,
                num_tokens=toks,
                num_computed_tokens_np=np.array([comp], dtype=np.int32),
                num_scheduled_tokens=np.array([toks], dtype=np.int32),
                prefill_len_np=np.array([pf_len], dtype=np.int32),
                idx_mapping_np=np.array([0], dtype=np.intp),
            ),
            desc_ee,
            None,
            scheduler_skip_drafts=False,
            num_spec_tokens_to_schedule=2,
        )
        assert len(recorded_ee) == exp_len
        if exp_ee is not None:
            assert recorded_ee[-1] == exp_ee


def test_dp_refill_continuity_and_unscaled_ema_stability():
    """DP refill transitions continuously near flat graphs (no hard cliff at 1.0)
    and unscaled-responsibility EMA stays drift-free under 10,000 symmetric pairs."""
    import math

    from vllm.v1.worker.gpu.dp_utils import DPSyncState
    from vllm.v1.worker.gpu.spec_decode.adaptive_verification import CostSurface2D
    from vllm.v1.worker.gpu.spec_decode.cost_surface import _update_kappa_pair_ema

    mgr_dp = make_manager(np.full((2, 3), 0.15, dtype=np.float32), np.ones(16))
    mgr_dp._cost_surface = CostSurface2D(
        req_grid=np.array([1.0, 2.0]),
        token_grid=np.array([1.0, 2.0, 4.0, 8.0]),
        base_grid_ms=np.array(
            [[1.0, 1.0, 1.0, 2.0], [1.0, 1.0, 1.0, 2.0]], dtype=np.float64
        ),
        ref_context_len=64.0,
        ctx_slope_per_req_tok_ms=0.0,
        draft_active_ms=np.full(4, 0.5),
        draft_skip_ms=np.zeros(4),
        cudagraph_limit=8,
        pad_cost_ratio=0.98,
    )
    t0 = mgr_dp.get_num_tokens(
        np.array([4, 4], dtype=np.int32),
        np.array([3, 3], dtype=np.int32),
        np.array([0, 1], dtype=np.int32),
    )
    assert t0 == 4
    desc8 = SimpleNamespace(cg_mode=CUDAGraphMode.FULL, max_query_len=4, num_tokens=8)
    dp5 = DPSyncState(
        num_tokens_across_dp=np.array([8, 8], dtype=np.int32),
        uniform_token_count=None,
        max_query_len=4,
        eager=False,
        num_reqs=2,
        max_unpadded_tokens=5,
    )
    assert mgr_dp.refill_draft_budget(desc8, dp5, t0, decode_graph_eligible=True) == 6
    mgr_dp._cost_surface.pad_cost_ratio = 0.995
    assert mgr_dp.refill_draft_budget(desc8, dp5, 6, decode_graph_eligible=True) == 8

    kb, kc = 1.0, 1.0
    for _ in range(100):
        kb, kc = _update_kappa_pair_ema(kb, kc, 9.0, 8.0, 2.0)
        kb, kc = _update_kappa_pair_ema(kb, kc, 11.0, 8.0, 2.0)
    kb_100, kc_100 = kb, kc
    for _ in range(9900):
        kb, kc = _update_kappa_pair_ema(kb, kc, 9.0, 8.0, 2.0)
        kb, kc = _update_kappa_pair_ema(kb, kc, 11.0, 8.0, 2.0)
    assert abs(math.log(kb) / 0.8 - math.log(kc) / 0.2) < 1e-10
    assert kb == pytest.approx(kb_100, abs=1e-5)
    assert kc == pytest.approx(kc_100, abs=1e-5)


def test_probe_planner_respects_kv_capacities_and_legal_intervals():
    """Every emitted probe fits every KV group's page capacity, keeps legal FULL
    intervals at KV boundaries (retaining B=15 even when B=16 fits), and stretches
    mixed SWA L1 past max_swa_window when capacity allows."""
    from vllm.utils.math_utils import cdiv
    from vllm.v1.core.single_type_kv_cache_manager import (
        FullAttentionManager,
        MambaManager,
    )
    from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheGroup, MambaSpec
    from vllm.v1.worker.gpu.spec_decode.av_profiler import _pool0_attn_capacities
    from vllm.v1.worker.gpu.spec_decode.probe_kv_utils import (
        build_dummy_state_slot_plan,
    )

    mamba_spec = MambaSpec(
        shapes=((4, 8), (2, 8, 8)),
        dtypes=(torch.bfloat16, torch.float32),
        block_size=512,
    )
    g_m = KVCacheGroup.from_layers(
        {
            "gdn.0": MambaManager.layer_config(
                mamba_spec, enable_prefix_caching=True, num_speculative_blocks=3
            )
        }
    )
    for page_sz, max_len, max_toks in [(16, 512, 512), (512, 16384, 8192)]:
        g_a = KVCacheGroup.from_layers(
            {
                "attn.0": FullAttentionManager.layer_config(
                    AttentionSpec(
                        block_size=page_sz,
                        num_kv_heads=2,
                        head_size=64,
                        dtype=torch.bfloat16,
                    )
                )
            }
        )
        groups = [g_a, g_m]
        plan = build_dummy_state_slot_plan(groups, 64, 64)
        assert plan is not None
        caps = _pool0_attn_capacities(
            groups,
            64,
            reserved_blocks=plan.reserved_pool0_blocks,
            min_seq_len=68,
            max_seq_len=max_len,
        )
        mgr = make_manager(np.full((64, 3), 0.8, dtype=np.float32), np.ones(16))
        mgr.req_states.max_num_batched_tokens = max_toks
        emitted = list(
            mgr.batches_to_profile(
                [1, 2, 4, 8, 16, 32, 64, 128, 256],
                max_probe_reqs=plan.max_num_reqs,
                kv_group_capacities=caps,
                max_model_len=max_len,
            )
        )
        assert emitted
        for q in emitted:
            b, t, ctx = int(q["num_reqs"]), int(q["num_tokens"]), int(q["context_len"])
            q_max = cdiv(t, b)
            for grp_blocks, grp_page_sz, grp_win in caps:
                eff_len = min(ctx, grp_win) if grp_win > 0 else ctx
                assert b * max(1, cdiv(eff_len + q_max, grp_page_sz)) <= grp_blocks

    # SWA W=8191 stretches L1 -> 16382, and KV boundary 16399 vs 16400 keeps B=15
    # in C=64 at L1=16382 even when B=16 also becomes feasible.
    mgr_bd = make_manager(np.full((16, 3), 0.8, dtype=np.float32), np.ones(256))
    mgr_bd.req_states.max_num_batched_tokens = 256
    for pool_blocks, expect_b16 in [(16399, False), (16400, True)]:
        batches = list(
            mgr_bd.batches_to_profile(
                [1, 2, 4, 8, 16, 32, 48, 56, 64],
                max_probe_reqs=16,
                enable_skip_probes=False,
                kv_group_capacities=[(pool_blocks, 16, 0)],
                max_model_len=131072,
                max_swa_window=8191,
                has_full_attn=True,
            )
        )
        ctxs = {int(b["context_len"]) for b in batches}
        assert 8191 in ctxs and 16382 in ctxs
        c64_l1_bs = {
            int(b["num_reqs"])
            for b in batches
            if int(b["context_len"]) == 16382 and 56 < int(b["num_tokens"]) <= 64
        }
        assert 15 in c64_l1_bs
        assert (16 in c64_l1_bs) is expect_b16


@pytest.mark.parametrize("k_steps", [1, 2, 3, 4, 15])
@pytest.mark.parametrize("dense_grid", [False, True])
@pytest.mark.parametrize("swa_win", [0, 8191])
def test_work_span_dp_fit_recovers_steplaws_and_swa(
    k_steps: int, dense_grid: bool, swa_win: int
):
    """Exact work-span DP recovers max(B * alpha, gamma[C]) + bounded SWA across
    speculative depths, dense/standard capture grids, and mixed SWA+Full windows."""
    from vllm.config.compilation import (
        varlen_decode_cudagraph_capture_grid,
    )

    d_width = k_steps + 1
    b_max = 8 if k_steps <= 4 else 4
    cgs = varlen_decode_cudagraph_capture_grid(b_max * d_width, dense_grid)
    alpha_true = 4.0e-5
    swa_true = 5.0e-5 if swa_win > 0 else 0.0
    ctx_w = ((0.9, swa_win), (0.1, None)) if swa_win > 0 else ()

    def gamma_true(c: int) -> float:
        if c < 4:
            return 8.0e-5
        if c < cgs[-1]:
            return 3.2e-4
        return 9.6e-4

    mgr = make_manager(np.full((b_max, k_steps), 0.7, dtype=np.float32), np.ones(256))
    mgr.req_states.max_num_batched_tokens = max(256, b_max * d_width * 2)
    mgr.req_states.max_model_len = 131072
    samples = []
    for kw in mgr.batches_to_profile(
        cgs,
        max_probe_reqs=b_max,
        enable_skip_probes=False,
        max_model_len=131072,
        max_swa_window=swa_win,
        has_full_attn=True,
    ):
        b, t, ctx = int(kw["num_reqs"]), int(kw["num_tokens"]), int(kw["context_len"])
        full = t <= cgs[-1] and t <= b * d_width
        c = next((x for x in cgs if x >= t), t) if full else 0
        s_ctx = max(alpha_true * b, gamma_true(c)) if full else alpha_true * b
        d_swa = max(0, min(ctx, swa_win) - 64) if swa_win > 0 else 0
        ms = 10.0 + 0.2 * b + s_ctx * max(0, ctx - 64) + swa_true * b * d_swa
        samples.append(StepTimingSample(ms, 0.5, t, b, full, context_len=ctx))

    mgr.set_initial_cost_curves(samples, ctx_windows=ctx_w)
    surf = mgr._cost_surface
    assert surf is not None
    if swa_win > 0:
        assert surf.swa_ctx_slope_ms == pytest.approx(swa_true, rel=1e-4)
    # Check long-context predictions at L=65536 across every probed capture bucket.
    for b, t in {
        (s.num_reqs, s.num_target_tokens) for s in samples if s.full_cudagraph
    }:
        c = next(x for x in cgs if x >= t)
        d_swa = (swa_win - 64) if swa_win > 0 else 0
        truth = (
            10.0
            + 0.2 * b
            + max(alpha_true * b, gamma_true(c)) * (65536 - 64)
            + swa_true * b * d_swa
        )
        pred = float(surf.estimate_verify_ms(b, t, 0, 65536.0)[0])
        assert pred == pytest.approx(truth, rel=1e-3)


def test_work_span_dp_handles_1tok_swa_lever_and_replay_noise():
    """1-token post-window SWA levers never collapse slopes, and multi-replay
    timing jitter suppresses spurious serial floors via replay-dispersion BIC."""
    from vllm.v1.worker.gpu.spec_decode.cost_surface import build_cost_surface_2d

    # 1. Mixed SWA W=8191 with noisy 1-token lever [8191, 8192] on B=4 alongside
    #    clean B=1 [64, 8191, 32768] stays accurate at 64K (no 1-tok secant blowup).
    ctx_w = ((0.9, 8191), (0.1, None))
    samples = []
    for ctx in (64, 8191, 32768):
        for t in (1, 2, 4, 8):
            ms = 10.0 + 4e-5 * (ctx - 64) + 5e-5 * (min(ctx, 8191) - 64)
            samples.append(StepTimingSample(ms, 2.0, t, 1, True, context_len=ctx))
    for ctx in (64, 8191, 8192):
        ms4 = 10.0 + 4 * 4e-5 * (ctx - 64) + 4 * 5e-5 * (min(ctx, 8191) - 64)
        if ctx == 8192:
            ms4 -= 0.001
        samples.append(StepTimingSample(ms4, 2.0, 4, 4, True, context_len=ctx))
    surf_8191 = build_cost_surface_2d(
        samples, np.full(9, 2.0), 8, 8, ctx_windows=ctx_w, capture_sizes=[1, 2, 4, 8]
    )
    assert surf_8191 is not None
    true_64k = 10.0 + 4 * 4e-5 * (65536 - 64) + 4 * 5e-5 * (8191 - 64)
    assert float(surf_8191.estimate_verify_ms(4, 4, 0, 65536.0)[0]) == pytest.approx(
        true_64k, rel=1e-2
    )

    # 2. Pure bandwidth with noisy multi-replay jitter (+/-0.05 ms across 3 replays):
    #    replay-dispersion BIC shrinks fake serial floors smoothly toward 0.
    noisy_samples = []
    cgs = [1, 2, 4, 8]
    for b, t in [(1, 1), (1, 2), (2, 4), (4, 4), (4, 8), (8, 8)]:
        for ctx in (64, 8192):
            base = 10.0 + 0.1 * b + 4e-5 * b * (ctx - 64)
            bump = 0.03 if (b, t, ctx) == (4, 8, 8192) else 0.0
            for jit in (-0.04, 0.0, 0.04):
                noisy_samples.append(
                    StepTimingSample(
                        base + bump + jit, 0.5, t, b, True, context_len=ctx
                    )
                )
    surf_noisy = build_cost_surface_2d(
        noisy_samples, np.full(9, 0.5), 8, 8, capture_sizes=cgs
    )
    assert surf_noisy is not None
    pred_b1_64k = float(surf_noisy.estimate_verify_ms(1, 8, 0, 65536.0)[0])
    true_b1_64k = 10.1 + 4e-5 * (65536 - 64)
    assert pred_b1_64k == pytest.approx(true_b1_64k, rel=5e-2)


@pytest.mark.parametrize("b_cap", [3, 4])
@pytest.mark.parametrize("fee", [0.0, 2.0])
@pytest.mark.parametrize("mlen", [512, 2048])
def test_mode_separated_full_and_eager_base_pricing(b_cap: int, fee: float, mlen: int):
    """FULL per-graph pricing stays isolated from eager launch surcharges even when
    B_cap < ceil(C / D), mixed prefill+decode queries hit separate eager pricing,
    and co-located skip/eager probes never bias intra-graph slopes."""
    from vllm.v1.worker.gpu.dp_utils import DPSyncState
    from vllm.v1.worker.gpu.spec_decode.cost_surface import build_cost_surface_2d

    cgs = [1, 2, 4, 8]
    d_width = 2
    for lam in (0.5, 1.0):
        mgr = make_manager(np.full((4, 1), 0.8, dtype=np.float32), np.ones(256))
        mgr.req_states.max_num_batched_tokens = 256
        mgr.req_states.max_model_len = mlen
        samples = []
        for kw in mgr.batches_to_profile(
            cgs, max_probe_reqs=b_cap, enable_skip_probes=True, max_model_len=mlen
        ):
            b, t, ctx = (
                int(kw["num_reqs"]),
                int(kw["num_tokens"]),
                int(kw["context_len"]),
            )
            skip = bool(kw.get("allow_skip_drafts", False))
            full = t <= 8 and t <= b * d_width
            c = next((x for x in cgs if x >= t), 0) if full else 0
            y = (
                99.0
                if skip
                else (
                    2.0
                    + 0.8 * b
                    + 0.2 * (lam * c + (1.0 - lam) * t if full else t)
                    + (0.0 if full else fee)
                )
            )
            samples.append(
                StepTimingSample(
                    y,
                    0.2 if skip else 0.5,
                    t,
                    b,
                    full,
                    context_len=ctx,
                    skip_drafts=skip,
                )
            )
        mgr.set_initial_cost_curves(samples)
        surf = mgr._cost_surface
        assert surf is not None
        # FULL decode at B=3, T=3..6 matches exact law (uncontaminated by eager fee).
        expected_full = [
            2.0 + 0.8 * 3 + 0.2 * (lam * (4 if t <= 4 else 8) + (1.0 - lam) * t)
            for t in (3, 4, 5, 6)
        ]
        assert np.allclose(surf.estimate_verify_ms(3, 3, 3, 64.0), expected_full)
        # Mixed prefill+decode (use_cudagraph=False) hits exact Eager surface (+fee).
        assert np.allclose(
            surf.estimate_verify_ms(3, 8, 1, 64.0, use_cudagraph=False),
            [6.0 + fee, 6.2 + fee],
        )
        if lam == 0.5:
            assert surf.has_active_token_cost_in_graph(8) is True
            m_dp = make_manager(np.full((3, 1), 0.1, dtype=np.float32), np.ones(256))
            m_dp._cost_surface = surf
            m_dp._cudagraph_limit = 8
            m_dp._capture_sizes = (1, 2, 4, 8)
            t_init = m_dp.get_num_tokens(
                np.array([2, 2, 2], dtype=np.int32),
                np.array([1, 1, 1], dtype=np.int32),
                np.array([0, 1, 2], dtype=np.int32),
            )
            desc = SimpleNamespace(
                cg_mode=CUDAGraphMode.FULL, num_tokens=8, max_query_len=2
            )
            dp = DPSyncState(
                num_tokens_across_dp=np.array([8, 8], dtype=np.int32),
                uniform_token_count=None,
                max_query_len=2,
                eager=False,
                num_reqs=5,
                max_unpadded_tokens=5,
            )
            assert (
                m_dp.refill_draft_budget(desc, dp, t_init, decode_graph_eligible=True)
                == 6
            )
        else:
            assert surf.has_active_token_cost_in_graph(8) is False

    # Co-located eager & skip samples in C=8 recover exact local slope across lambda.
    for lam in (0.0, 0.35, 1.0):
        co_samples = [
            StepTimingSample(2.0 + 0.8 * b + 0.2 * c, 0.5, c, b, True, context_len=64)
            for b in (2, 4)
            for c in (4, 8)
        ] + [
            StepTimingSample(5.6 + 0.4 * lam, 0.5, 6, 3, True, context_len=64),
            StepTimingSample(14.0, 0.5, 8, 4, False, context_len=64),
            StepTimingSample(99.0, 0.1, 8, 4, True, context_len=64, skip_drafts=True),
        ]
        surf_co = build_cost_surface_2d(
            co_samples, np.full(5, 0.5), 4, 8, capture_sizes=[4, 8]
        )
        assert surf_co is not None
        assert float(surf_co.estimate_verify_ms(3, 6, 0, 64.0)[0]) == pytest.approx(
            5.6 + 0.4 * lam, abs=1e-6
        )
        assert surf_co.pad_cost_ratio == pytest.approx(lam, abs=1e-6)


def test_linear_ema_monotone_and_single_row_prefix_order():
    """Preserve stored tail EMA across short batches, project single-row
    blended EMA locally, score single-row budgets in executable prefix order
    (even at non-zero batch index), and re-mask imputed skip rows."""
    from vllm.v1.worker.gpu.spec_decode.cost_surface import CostSurface2D

    # 1. Short low-score batch does NOT clobber unobserved stored tail EMA.
    verify_1d = np.array([0.0, 1.0, 1.55, 2.6, 5.0, 8.0])
    m = make_manager(
        np.array([[0.05, 0.0], [0.9, 0.9], [0.2, 1.0]], dtype=np.float32),
        verify_1d,
    )
    # Prime EMA with slot 1 (linear cumprod -> [0.9, 0.81]), then run a 1-draft
    # batch on slot 0 (survival [0.05]); tail EMA col 1 must stay 0.81.
    m.get_num_tokens(
        np.array([3], dtype=np.int32),
        np.array([2], dtype=np.int32),
        np.array([1], dtype=np.int32),
    )
    assert m._mean_survival_ema is not None
    assert float(m._mean_survival_ema[1]) == pytest.approx(0.81, abs=1e-5)
    m.get_num_tokens(
        np.array([2], dtype=np.int32),
        np.array([1], dtype=np.int32),
        np.array([0], dtype=np.int32),
    )
    assert float(m._mean_survival_ema[1]) == pytest.approx(0.81, abs=1e-5)

    # 2. Single drafting row at non-zero batch index (row 0 is prefill with 0
    # drafts; row 1 is slot 2 with conditional probs [0.2, 1.0] -> linear
    # survival [0.2, 0.2]). Stored EMA [0.2, 0.9] is locally projected to
    # [0.2, 0.2] so prefix G=1 gain is 0.20 (unprojected + sort would give 0.55).
    m._mean_survival_ema = np.array([0.2, 0.9], dtype=np.float32)
    m.req_states.num_computed_tokens_np = np.array([0, 64, 64], dtype=np.int32)
    m.req_states.prefill_len.np = np.array([16, 16, 16], dtype=np.int32)
    m.get_num_tokens(
        np.array([2, 3], dtype=np.int32),
        np.array([0, 2], dtype=np.int32),
        np.array([0, 2], dtype=np.int32),
    )
    assert m._batch_budget is not None
    assert m._batch_budget.draft_cum_gain is not None
    assert float(m._batch_budget.draft_cum_gain[1]) == pytest.approx(0.2, abs=1e-5)
    assert float(m._batch_budget.draft_cum_gain[2]) == pytest.approx(0.4, abs=1e-5)

    # 3. Same single-row local EMA projection & prefix order inside skip gate.
    # Slot 2 linear survival [0.2, 0.2], stored EMA [0.2, 0.9] -> projected
    # blended [0.2, 0.2]. At V=[1.0, 1.35, 3.0], draft_active=0.05,
    # draft_skip=0.0: bypass=1.0, active G=1 gives 1.2/1.40=0.857 (<1.0, skips!),
    # whereas unprojected col 1 (0.55) would give 1.55/1.40=1.107 (no skip).
    surf = CostSurface2D(
        req_grid=np.array([1.0, 2.0]),
        token_grid=np.array([1.0, 2.0, 3.0]),
        base_grid_ms=np.array([[1.0, 1.35, 3.0], [1.0, 1.35, 3.0]]),
        ref_context_len=64.0,
        ctx_slope_per_req_tok_ms=0.0,
        draft_active_ms=np.full(4, 0.05),
        draft_skip_ms=np.zeros(4),
        cudagraph_limit=3,
    )
    m._cost_surface = surf
    m._mean_survival_ema = np.array([0.2, 0.9], dtype=np.float32)
    m._skip_enter_streak = 10
    assert m.should_skip_next_drafts(1, np.array([2], dtype=np.int32), 1) is True

    # 4. Dynamic-K skip imputation must re-mask unobserved short rows by
    # valid_cols: slot_valid=[3, 1], obs row 0 cond=[0.9, 0.95, 0.95] ->
    # linear survival [0.9, 0.855, 0.81225], row 1 unobs.
    # Legal top-4 sum = 0.9 + 0.9 + 0.855 + 0.81225 = 3.46725 ->
    # (2 + 3.46725)/2.75 = 1.9881 < 2.0 (stays skipped!).
    # Unmasked bug leaks row 1 col 1 (0.855) -> top-4 = 3.51 -> 2.0036 > 2.0!
    m_mask = make_manager(
        np.array([[0.9, 0.95, 0.95], [0.0, 0.0, 0.0]], dtype=np.float32),
        np.ones(16),
    )
    m_mask._stale_valid_steps = [np.array([3, 1], dtype=np.int32)]
    m_mask._stale_observed = [np.array([True, False], dtype=bool)]
    m_mask._cost_surface = CostSurface2D(
        req_grid=np.array([1.0, 2.0]),
        token_grid=np.array([2.0, 3.0, 4.0, 5.0, 6.0]),
        base_grid_ms=np.array(
            [
                [1.0, 2.70, 2.70, 2.70, 2.70],
                [1.0, 2.70, 2.70, 2.70, 2.70],
            ]
        ),
        ref_context_len=64.0,
        ctx_slope_per_req_tok_ms=0.0,
        draft_active_ms=np.full(4, 0.05),
        draft_skip_ms=np.zeros(4),
        cudagraph_limit=6,
    )
    m_mask._skipping_drafts = True
    assert (
        m_mask.should_skip_next_drafts(
            2, np.array([0, 1], dtype=np.int32), 2, max_steps_per_req=3
        )
        is True
    )


def test_mixed_prefill_dp_refill_preserves_dinkelbach_hurdle():
    """DP refill on a mixed prefill+decode graph reuses the
    saved Dinkelbach hurdle R* rather than diluting it with sunk prefill cost."""
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu.dp_utils import DPSyncState
    from vllm.v1.worker.gpu.spec_decode.cost_surface import CostSurface2D

    # Req 0: non-sampling 1-token chunked prefill (ctx=64 < prefill_len=100)
    # Req 1: decode request with 2 drafts, conditional probs [0.3, 1/3] ->
    # linear survival [0.3, 0.1].
    # Pure decode cohort (B=1, T=1..3): verify=[0.5, 1.0, 1.5] -> R*=1/0.5=2.0.
    # Mixed batch (B=2, T=2..4): verify=[5.0, 5.5, 6.0].
    # At G=1: gain=0.3 < R* * dV = 2.0 * 0.5 = 1.0 -> stays G=0.
    # Old whole-batch rate (1.3/5.5=0.236 > 1/5.0=0.200) wrongly promoted G=1!
    surf = CostSurface2D(
        req_grid=np.array([1.0, 2.0]),
        token_grid=np.array([1.0, 2.0, 3.0, 4.0]),
        base_grid_ms=np.array(
            [
                [0.5, 1.0, 1.5, 2.0],
                [4.5, 5.0, 5.5, 6.0],
            ]
        ),
        ref_context_len=64.0,
        ctx_slope_per_req_tok_ms=0.0,
        draft_active_ms=np.zeros(4),
        draft_skip_ms=np.zeros(4),
        cudagraph_limit=4,
        pad_cost_ratio=0.0,
    )
    assert surf.has_active_token_cost_in_graph(4) is True

    m = make_manager(
        np.array([[0.0, 0.0], [0.3, 1.0 / 3.0]], dtype=np.float32),
        np.ones(16),
    )
    m._cost_surface = surf
    m._cudagraph_limit = 4
    m._capture_sizes = (1, 2, 4)
    m.req_states.num_computed_tokens_np = np.array([64, 64], dtype=np.int32)
    m.req_states.prefill_len.np = np.array([100, 16], dtype=np.int32)
    # Initialize EMA to match [0.3, 0.1] so blended single-row score is exact.
    m._mean_survival_ema = np.array([0.3, 0.1], dtype=np.float32)

    t_init = m.get_num_tokens(
        np.array([1, 3], dtype=np.int32),
        np.array([0, 2], dtype=np.int32),
        np.array([0, 1], dtype=np.int32),
    )
    assert t_init == 2
    assert m._batch_budget is not None
    assert m._batch_budget.draft_budget == 0
    assert m._batch_budget.is_mixed_prefill is True
    assert m._batch_budget.mixed_hurdle_rate == pytest.approx(2.0, abs=1e-5)

    desc = SimpleNamespace(cg_mode=CUDAGraphMode.FULL, num_tokens=4, max_query_len=3)
    # peer_active=2 hides 0 extra tokens -> Dinkelbach hurdle keeps G=0 (T=2).
    dp_peer2 = DPSyncState(
        num_tokens_across_dp=np.array([4, 4], dtype=np.int32),
        uniform_token_count=None,
        max_query_len=3,
        eager=False,
        num_reqs=2,
        max_unpadded_tokens=2,
    )
    assert (
        m.refill_draft_budget(desc, dp_peer2, t_init, decode_graph_eligible=True) == 2
    )
    assert m._batch_budget.draft_budget == 0

    # peer_active=3 hides the first draft token (marginal verify=0) -> G=1 (T=3),
    # while second draft still loses to hurdle (0.1 < 2.0*0.5=1.0).
    dp_peer3 = DPSyncState(
        num_tokens_across_dp=np.array([4, 4], dtype=np.int32),
        uniform_token_count=None,
        max_query_len=3,
        eager=False,
        num_reqs=2,
        max_unpadded_tokens=3,
    )
    assert (
        m.refill_draft_budget(desc, dp_peer3, t_init, decode_graph_eligible=True) == 3
    )
    assert m._batch_budget.draft_budget == 1


def test_zero_cost_drafter_never_enters_skip_drafts_under_zero_confidence():
    """Including g=0 in rate_active prevents zero-cost drafters (draft_active ==
    draft_skip) from entering skip_drafts blackout when confidences drop to 0."""
    from vllm.v1.worker.gpu.spec_decode.cost_surface import CostSurface2D

    conf = np.zeros((4, 4), dtype=np.float32)
    manager = make_manager(conf, np.ones(32))
    manager.req_states.num_computed_tokens_np = np.full(4, 128, dtype=np.int32)
    manager._cost_surface = CostSurface2D(
        req_grid=np.array([1.0, 4.0]),
        token_grid=np.array([1.0, 4.0, 20.0]),
        base_grid_ms=np.array([[2.0, 2.5, 4.0], [3.0, 3.5, 8.0]]),
        ref_context_len=128.0,
        ctx_slope_per_req_tok_ms=0.0,
        draft_active_ms=np.full(5, 0.02),
        draft_skip_ms=np.full(5, 0.02),
        cudagraph_limit=32,
    )
    slots = np.arange(4, dtype=np.int32)
    for _ in range(5):
        assert not manager.should_skip_next_drafts(4, slots, 4)


def test_full_graph_lines_shrink_noisy_narrow_bucket_and_stay_monotone():
    """Empirical-Bayes pooling shrinks narrow-bucket MoE OLS outliers, keeps
    intercepts non-negative, and prevents cross-bucket latency drops."""
    from vllm.v1.worker.gpu.spec_decode.cost_surface import _fit_full_graph_lines

    capture_sizes = [8, 12, 48, 56, 128]
    full_obs = {
        (1, 8): [6.5],
        # Noisy narrow cap=12 (delta T=1) that would yield raw d=0.70, a=-0.9!
        (1, 11): [6.8],
        (1, 12): [7.5],
        # Wide caps with true slope ~0.015 ms/tok
        (16, 32): [9.95],
        (16, 48): [10.19],
        # Non-monotone cap=56 dip below cap=48 at T=49
        (16, 49): [9.36],
        (16, 56): [9.50],
        (16, 64): [10.50],
        (16, 128): [11.46],
    }
    lines, _ = _fit_full_graph_lines(full_obs, capture_sizes)
    bs_12, a_12, d_12 = lines[12]
    assert float(a_12.min()) >= 0.0
    assert d_12 < 0.05  # shrunk from 0.70 toward pooled ~0.015

    bs_48, a_48, d_48 = lines[48]
    bs_56, a_56, d_56 = lines[56]
    v_48 = float(np.interp(16.0, bs_48, a_48)) + d_48 * 48.0
    v_49 = float(np.interp(16.0, bs_56, a_56)) + d_56 * 49.0
    assert v_49 >= v_48 - 1e-9


def test_draft_ctx_two_regime_serial_span_and_decoupled_kappa():
    """Draft context scaling preserves B=1 serial-span floor and decouples
    (_kappa_draft, _kappa_draft_ctx) during live EMA."""
    from vllm.v1.worker.gpu.async_utils import StepTimingSample
    from vllm.v1.worker.gpu.spec_decode.cost_surface import build_cost_surface_2d

    # Synthetic DFlash-like drafter: B=1 pays 2e-4 ms/tok serial span; B=16
    # pays 1.5e-5 * B * L bandwidth -> at B=1, span dominates (2e-4 >> 1.5e-5).
    samples = []
    for ctx in (64, 16384):
        dl = ctx - 64
        for b in (1, 4, 16, 32):
            draft_ms = 1.0 + max(1.5e-5 * b * dl, 2.0e-4 * dl)
            samples.append(
                StepTimingSample(
                    num_target_tokens=b * 2,
                    forward_ms=4.0 + 0.05 * b,
                    drafter_ms=draft_ms,
                    num_reqs=b,
                    full_cudagraph=(b <= 16),
                    context_len=ctx,
                )
            )
    surface = build_cost_surface_2d(
        samples,
        np.full(33, 1.0, dtype=np.float64),
        max_num_reqs=32,
        cudagraph_limit=32,
        capture_sizes=[2, 8, 32],
    )
    assert surface is not None
    base_1, ctx_1, _ = surface.estimate_draft_components(
        1, 32768.0, context_lens=np.array([32768.0])
    )
    # At B=1, 32K, serial span predicts ~6.5ms (not 0.49ms work-only).
    assert base_1 == pytest.approx(1.0)
    assert ctx_1 > 5.0
    d_active, _ = surface.estimate_draft_ms(
        1,
        32768.0,
        kappa_draft=1.0,
        kappa_draft_ctx=1.5,
        context_lens=np.array([32768.0]),
    )
    assert d_active == pytest.approx(base_1 + 1.5 * ctx_1)


def test_make_dummy_clamps_active_reqs_to_max_query_len():
    """make_dummy clamps num_active_reqs up to ceil(num_active_tokens/max_query_len)
    so FULL graph probes never trip the max_query_len invariant."""
    from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers

    buffers = InputBuffers(
        max_num_reqs=8, max_num_tokens=32, device=torch.device("cpu")
    )
    batch = InputBatch.make_dummy(
        num_reqs=4,
        num_tokens=32,
        input_buffers=buffers,
        max_query_len=8,
        num_reqs_after_padding=4,
        num_active_reqs=2,
        num_active_tokens=20,
    )
    assert batch.num_reqs == 3
    assert int(batch.num_scheduled_tokens.max()) <= 8


def test_batches_to_profile_l1_geometric_bucket_coverage():
    """L1 context probes cover powers of 2 and 1.5x geometric buckets across
    mid-size capture grids so attention regime transitions are directly measured."""
    manager = make_manager(np.ones((128, 5), dtype=np.float32), np.ones(2048))
    manager.req_states.max_num_reqs = 128
    manager.req_states.max_num_batched_tokens = 2048
    manager.req_states.max_model_len = 16384
    capture_sizes = [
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
    l1_tokens = {
        b["num_tokens"]
        for b in manager.batches_to_profile(capture_sizes, max_probe_reqs=128)
        if b["context_len"] > 64
    }
    for cap in (8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 512):
        assert any(cap - 6 < t <= cap for t in l1_tokens), (cap, sorted(l1_tokens))


def test_full_graph_lines_cross_bucket_monotone_at_interior_knots():
    """Cross-bucket monotonicity must hold at every interior B knot from
    previous buckets, not only at B values directly observed in the new bucket."""
    from vllm.v1.worker.gpu.spec_decode.cost_surface import _fit_full_graph_lines

    full_obs = {
        (4, 15): [2.0],
        (4, 16): [2.0],
        (8, 16): [2.0],
        (16, 16): [3.0],
        (5, 17): [2.0],
        (5, 20): [2.0],
        (10, 20): [2.25],
        (20, 20): [3.0],
    }
    lines, _ = _fit_full_graph_lines(full_obs, [14, 16, 20])
    bs16, a16, d16 = lines[16]
    bs20, a20, d20 = lines[20]
    for b in range(1, 21):
        v16 = float(np.interp(float(b), bs16, a16)) + d16 * 16.0
        v17 = float(np.interp(float(b), bs20, a20)) + d20 * 17.0
        assert v17 >= v16 - 1e-12, f"B={b}: V(B,17)={v17} < V(B,16)={v16}"


def test_fresh_padded_1tok_prompt_tight_seq_lens_ub_and_mamba_prefill_safety(
    monkeypatch,
):
    """Stripped -1 placeholder drafts on a fresh 1-token prompt (num_computed=0)
    must not inflate seq_lens_cpu_upper_bound > query_lens_cpu or eager
    max_query_len, preventing Mamba2 from routing fresh prompts into decode
    kernels over unzeroed recycled SSM state."""
    monkeypatch.setattr(
        adaptive_module,
        "async_tensor_h2d",
        lambda array, *, out: out.copy_(torch.from_numpy(array)),
    )

    def _build_mgr(confs_arr: np.ndarray, costs: list[float]):
        m = make_manager(confs_arr, np.array(costs, dtype=np.float64))
        m.req_states.num_computed_tokens_np = np.array([32, 0], dtype=np.int32)
        m.req_states.prefill_len.np = np.array([16, 1], dtype=np.int32)
        m._batch_draft_capacity = torch.empty(2, dtype=torch.int32)
        m._cu_num_logits = torch.empty(3, dtype=torch.int32)
        m.query_start_loc = torch.zeros(3, dtype=torch.int32)
        m._copy_admitted_drafts_to_host = False
        return m

    mgr = _build_mgr(
        np.array([[0.95, 0.90], [0.99, 0.99]], dtype=np.float32),
        [0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
    )
    sched = np.array([3, 3], dtype=np.int32)
    raw_drafts = np.array([2, 2], dtype=np.int32)
    slots = np.array([0, 1], dtype=np.intp)
    tot = mgr.get_num_tokens(sched, raw_drafts, slots)
    assert tot == 4  # 2 base tokens + 2 eligible drafts on row 0 only

    cu_in = np.array([0, 3, 6], dtype=np.int32)
    cpu_sched, cpu_cu = mgr.compact_batch(raw_drafts, sched, cu_in)
    assert cpu_sched.tolist() == [3, 1]
    assert mgr.get_scheduled_tokens_upper_bound().tolist() == [3, 1]
    _, qsl, admitted_budget, _ = mgr.reallocate_drafts(
        torch.tensor([0, 1], dtype=torch.int64),
        cu_num_logits=torch.from_numpy(cpu_cu),
    )
    assert admitted_budget == 2
    assert mgr.last_per_req_draft_ub is not None
    assert mgr.last_per_req_draft_ub.tolist() == [2, 0]

    tight_ub = sched - raw_drafts + mgr.last_per_req_draft_ub
    assert tight_ub.tolist() == [3, 1]
    seq_lens_ub = np.array([32, 0], dtype=np.int32) + tight_ub
    query_lens_cpu = cpu_sched
    # Row 1 (fresh 1-token prompt): seq_lens_ub == 1 == query_lens_cpu ->
    # has_prior_state is False, keeping it on the fresh prefill path.
    has_prior_state = seq_lens_ub > query_lens_cpu
    assert has_prior_state.tolist() == [True, False]
    assert qsl[:3].tolist() == [0, 3, 4]

    # When G=0 in eager mode, tight_scheduled_ub collapses max_query_len to 1,
    # whereas FULL graph replay preserves batch_desc.max_query_len.
    mgr_zero = _build_mgr(
        np.zeros((2, 2), dtype=np.float32),
        [0.0, 1.0, 1.0, 100.0, 100.0, 100.0, 100.0],
    )
    assert mgr_zero.get_num_tokens(sched, raw_drafts, slots) == 2
    assert mgr_zero.get_scheduled_tokens_upper_bound().tolist() == [1, 1]
    mgr_zero.compact_batch(raw_drafts, sched, cu_in)
    mgr_zero.reallocate_drafts(torch.tensor([0, 1], dtype=torch.int64))
    assert mgr_zero.last_per_req_draft_ub is not None
    assert mgr_zero.last_per_req_draft_ub.tolist() == [0, 0]
    tight_zero = sched - raw_drafts + mgr_zero.last_per_req_draft_ub
    assert int(tight_zero.max()) == 1
    full_desc = SimpleNamespace(cg_mode=CUDAGraphMode.FULL, max_query_len=3)
    eager_desc = SimpleNamespace(cg_mode=CUDAGraphMode.NONE, max_query_len=None)
    assert (
        full_desc.max_query_len
        if full_desc.cg_mode == CUDAGraphMode.FULL
        and full_desc.max_query_len is not None
        else int(tight_zero.max())
    ) == 3
    assert (
        eager_desc.max_query_len
        if eager_desc.cg_mode == CUDAGraphMode.FULL
        and eager_desc.max_query_len is not None
        else int(tight_zero.max())
    ) == 1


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

    def _plan(limit: int) -> list[tuple[int, int, int]]:
        mgr = AdaptiveVerificationManager.__new__(AdaptiveVerificationManager)
        mgr.num_speculative_steps = 3
        mgr.num_bonus_tokens = 1
        mgr.req_states = type(
            "RS",
            (),
            {"max_num_reqs": 1, "max_num_batched_tokens": 32, "max_model_len": limit},
        )()
        return [
            (b["num_reqs"], b["num_tokens"], b["context_len"])
            for b in mgr.batches_to_profile(
                [1, 2, 3, 4], max_probe_reqs=1, max_model_len=limit
            )
        ]

    rank0_plan = _plan(32)
    rank1_unreduced = _plan(64)
    assert rank0_plan != rank1_unreduced
    reduced_limit = min(32, 64)
    assert _plan(reduced_limit) == rank0_plan
    assert _plan(reduced_limit) == _plan(32)

    reduced_args: list[int] = []
    seen_limits: list[int] = []

    class _FakeDP:
        cpu_group = object()

        def broadcast_object(self, obj, src=0):
            return obj

    class _FakeAV:
        num_speculative_steps = 3
        num_bonus_tokens = 1
        supports_skip_drafts = False
        cost_tables = None
        _cost_surface = None

        def batches_to_profile(self, capture_sizes, **kwargs):
            seen_limits.append(kwargs["max_model_len"])
            return []

        def set_initial_cost_curves(self, timings, **kwargs):
            pass

    runner = GPUModelRunner.__new__(GPUModelRunner)
    runner.parallel_config = type("PC", (), {"data_parallel_size": 2})()
    runner.max_model_len = 64
    runner.adaptive_verification = _FakeAV()
    runner.speculator = None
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
    runner.kv_block_zeroer = None

    def _fake_all_reduce(group, val):
        reduced_args.append(val)
        return 32 if val == 64 else 96

    with (
        patch(
            "vllm.v1.worker.gpu.spec_decode.av_profiler.should_skip_dp_coordination",
            return_value=False,
        ),
        patch(
            "vllm.v1.worker.gpu.spec_decode.av_profiler.get_dp_group",
            return_value=_FakeDP(),
        ),
        patch(
            "vllm.v1.worker.gpu.spec_decode.av_profiler.all_reduce_int",
            side_effect=_fake_all_reduce,
        ),
        patch(
            "vllm.v1.worker.gpu.spec_decode.av_profiler.build_dummy_state_slot_plan",
            return_value=None,
        ),
        patch(
            "vllm.v1.worker.gpu.spec_decode.av_profiler.prepare_mamba_probe_state",
            return_value=(False, []),
        ),
    ):
        runner.profile_adaptive_verification()

    assert reduced_args == [128, 64]
    assert seen_limits == [32]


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


def test_sort_batch_req_ids_strip_prefill_drafts_and_non_rank0_tp_sync(monkeypatch):
    """`sort_batch_req_ids` preserves legacy order when `strip_prefill_drafts` is
    False while moving 1-token stateful tails behind decodes when True, and
    non-zero TP ranks skip local survival/cost-surface pricing."""
    from vllm.v1.worker.gpu.model_runner import sort_batch_req_ids

    req_states = SimpleNamespace(
        req_id_to_index={"D_partial": 0, "T_tail": 1, "B_fresh": 2},
        num_computed_prefill_tokens=np.array([16, 128, 0], dtype=np.int32),
        prefill_len=SimpleNamespace(np=np.array([16, 129, 1], dtype=np.int32)),
    )
    num_toks = {"D_partial": 3, "T_tail": 5, "B_fresh": 5}
    drafts = {
        "D_partial": [20, 21],
        "T_tail": [-1, -1, -1, -1],
        "B_fresh": [-1, -1, -1, -1],
    }
    assert sort_batch_req_ids(
        num_toks, drafts, 5, req_states, strip_prefill_drafts=False
    ) == ["T_tail", "D_partial", "B_fresh"]
    assert sort_batch_req_ids(
        num_toks, drafts, 5, req_states, strip_prefill_drafts=True
    ) == ["D_partial", "T_tail", "B_fresh"]

    # Non-zero TP rank must not evaluate _score_draft_survival or _estimate_step_costs.
    rank1 = make_manager(
        np.full((2, 2), 0.9, dtype=np.float32),
        np.array([0.0, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5]),
    )
    rank1._is_tp_rank_0 = False

    def _forbid(*args, **kwargs):
        raise AssertionError("Non-zero TP rank ran local host scoring/pricing")

    monkeypatch.setattr(rank1, "_score_draft_survival", _forbid)
    monkeypatch.setattr(rank1, "_estimate_step_costs", _forbid)
    broadcast_iter = iter([(3, 3, 0.05, False, False, 0.0), 4])
    monkeypatch.setattr(
        adaptive_module,
        "get_tp_group",
        lambda: SimpleNamespace(
            rank_in_group=1,
            broadcast_object=lambda obj, src=0: next(broadcast_iter),
            broadcast=lambda t, src=0: t,
        ),
    )
    assert (
        rank1.get_num_tokens(
            np.array([3, 3], dtype=np.int32),
            np.array([2, 2], dtype=np.int32),
            np.array([0, 1], dtype=np.intp),
        )
        == 5
    )
    assert rank1.get_scheduled_tokens_upper_bound().tolist() == [3, 3]
    rank1._cost_surface = SimpleNamespace(  # type: ignore[assignment]
        has_active_token_cost_in_graph=lambda _: True
    )
    assert (
        rank1.refill_draft_budget(
            SimpleNamespace(cg_mode=CUDAGraphMode.FULL, max_query_len=3, num_tokens=6),  # type: ignore[arg-type]
            SimpleNamespace(max_unpadded_tokens=5),  # type: ignore[arg-type]
            5,
            decode_graph_eligible=True,
        )
        == 6
    )


def test_lut_skip_hint_and_eager_wall_floor(monkeypatch):
    """Verify:
    1. CostSurface2D precomputed _main_lut matches exact full_graph_lines math.
    2. Pure-decode skip hint reuses get_num_tokens pricing with zero second
       _estimate_step_costs call and exact decision parity.
    3. StepTimingCollector applies wall-clock floor to non-FULL forward and drafts
       while keeping FULL forward strictly event-timed.
    """
    from vllm.v1.worker.gpu.async_utils import StepTimingCollector, StepTimingEvents
    from vllm.v1.worker.gpu.spec_decode.cost_surface import CostSurface2D

    # 1. Precomputed _main_lut parity vs fallback path.
    surf = CostSurface2D(
        req_grid=np.array([1.0, 16.0], dtype=np.float64),
        token_grid=np.array([1.0, 64.0, 144.0], dtype=np.float64),
        base_grid_ms=np.array([[2.0, 3.0, 4.0], [2.5, 3.5, 4.5]], dtype=np.float64),
        ref_context_len=64.0,
        ctx_slope_per_req_tok_ms=0.0,
        draft_active_ms=np.full(33, 1.5, dtype=np.float64),
        draft_skip_ms=np.full(33, 0.1, dtype=np.float64),
        cudagraph_limit=256,
        capture_sizes=np.array([16.0, 64.0, 128.0, 256.0], dtype=np.float64),
        full_graph_lines={
            16: (np.array([1.0, 16.0]), np.array([2.0, 2.5]), 0.01),
            64: (np.array([4.0, 32.0]), np.array([2.6, 3.2]), 0.008),
            128: (np.array([8.0, 32.0]), np.array([3.3, 4.1]), 0.006),
            256: (np.array([16.0, 32.0]), np.array([4.2, 5.0]), 0.004),
        },
    )
    assert surf._main_lut is not None
    ts = np.arange(16, 145, dtype=np.float64)
    via_lut = surf._eval_base_ms(16, ts, use_cudagraph=True)
    saved_lut = surf._main_lut
    surf._main_lut = None
    via_loop = surf._eval_base_ms(16, ts, use_cudagraph=True)
    surf._main_lut = saved_lut
    assert np.allclose(via_lut, via_loop, atol=1e-12)

    # 2. Pure-decode skip hint eliminates duplicate _estimate_step_costs call.
    mgr = make_manager(
        np.full((4, 4), 0.8, dtype=np.float32),
        np.full(32, 3.0, dtype=np.float64),
    )
    mgr._cost_surface = surf
    slots = np.arange(4, dtype=np.intp)
    mgr._stale_observed[0][slots] = True
    mgr.get_num_tokens(
        np.full(4, 5, dtype=np.int32),
        np.full(4, 4, dtype=np.int32),
        slots,
    )
    assert mgr._pure_decode_skip_hint is not None
    calls = 0
    orig_est = mgr._estimate_step_costs

    def _counting_est(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_est(*args, **kwargs)

    monkeypatch.setattr(mgr, "_estimate_step_costs", _counting_est)
    skip_fast = mgr.should_skip_next_drafts(4, slots, 4)
    assert calls == 0
    skip_ref = mgr.should_skip_next_drafts(4, slots, 4)
    assert calls == 1
    assert skip_fast == skip_ref

    # 3. StepTimingCollector wall-clock floor.
    class _FakeEvent:
        def __init__(self, dt: float):
            self._dt = dt

        def record(self) -> None:
            return None

        def synchronize(self) -> None:
            return None

        def elapsed_time(self, other: "_FakeEvent") -> float:
            return other._dt - self._dt

    collector = StepTimingCollector()
    ev_full = StepTimingEvents(
        forward_start=_FakeEvent(0.0),  # type: ignore[arg-type]
        forward_end=_FakeEvent(4.0),  # type: ignore[arg-type]
        drafter_start=_FakeEvent(4.0),  # type: ignore[arg-type]
        drafter_end=_FakeEvent(5.0),  # type: ignore[arg-type]
        forward_wall_ms=12.0,
        drafter_wall_ms=3.5,
    )
    ev_eager = StepTimingEvents(
        forward_start=_FakeEvent(0.0),  # type: ignore[arg-type]
        forward_end=_FakeEvent(5.0),  # type: ignore[arg-type]
        drafter_start=_FakeEvent(5.0),  # type: ignore[arg-type]
        drafter_end=_FakeEvent(6.0),  # type: ignore[arg-type]
        forward_wall_ms=14.0,
        drafter_wall_ms=3.5,
    )
    with collector.collect() as samples:
        collector._timed.append((ev_full, (True, 128, 16, 64, False)))
        collector._timed.append((ev_eager, (False, 576, 64, 64, False)))
    assert len(samples) == 2
    assert samples[0].forward_ms == pytest.approx(4.0)
    assert samples[0].drafter_ms == pytest.approx(3.5)
    assert samples[1].forward_ms == pytest.approx(14.0)
    assert samples[1].drafter_ms == pytest.approx(3.5)


def test_hybrid_gdn_full_draft_swa_probe_capacity_by_sequence_length(monkeypatch):
    """Unified per-(ctx, query) capacity resolver restores short FULL and mid L1
    rows on GDN+Full+SWA hybrids while rejecting eager SWA page aliasing."""
    from vllm.v1.core.single_type_kv_cache_manager import (
        FullAttentionManager,
        MambaManager,
        SlidingWindowManager,
    )
    from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheGroup, MambaSpec
    from vllm.v1.worker.gpu.spec_decode.av_profiler import plan_2d_profile_batches
    from vllm.v1.worker.gpu.spec_decode.probe_kv_utils import (
        build_dummy_state_slot_plan,
        resolve_pool0_attn_caps,
        visible_kv_pages,
    )

    mamba_spec = MambaSpec(shapes=((4, 8),), dtypes=(torch.bfloat16,), block_size=64)
    attn_spec = AttentionSpec(
        block_size=576, num_kv_heads=2, head_size=64, dtype=torch.bfloat16
    )
    groups = [
        KVCacheGroup.from_layers(
            {
                f"gdn_{i}": MambaManager.layer_config(
                    mamba_spec,
                    enable_prefix_caching=False,
                    num_speculative_blocks=8,
                )
            }
        )
        for i in range(3)
    ] + [
        KVCacheGroup.from_layers(
            {"full": FullAttentionManager.layer_config(attn_spec)}
        ),
        KVCacheGroup.from_layers(
            {"swa": SlidingWindowManager.layer_config(attn_spec, sliding_window=2048)}
        ),
    ]

    state_plan = build_dummy_state_slot_plan(
        groups, committed_blocks=2600, max_num_reqs=128
    )
    assert state_plan is not None
    assert state_plan.max_num_reqs == 89
    assert state_plan.reserved_pool0_blocks == 2404

    short_caps = resolve_pool0_attn_caps(
        groups, 2600, reserved_blocks=2404, ctx_len=64, query_len=9
    )
    assert (short_caps[0][0], short_caps[1][0]) == (98, 98)

    capture_sizes = [
        1,
        2,
        4,
        8,
        16,
        24,
        32,
        48,
        64,
        96,
        128,
        160,
        192,
        224,
        256,
        320,
        384,
        448,
        504,
    ]
    req_states = SimpleNamespace(
        max_num_reqs=128, max_num_batched_tokens=8192, max_model_len=16384
    )

    def _resolver(ctx: int, q: int):
        return resolve_pool0_attn_caps(
            groups, 2600, reserved_blocks=2404, ctx_len=ctx, query_len=q
        )

    batches = list(
        plan_2d_profile_batches(
            req_states,
            8,
            1,
            capture_sizes,
            max_probe_reqs=89,
            committed_kv_blocks=2600,
            kv_cap_resolver=_resolver,
            max_model_len=16384,
        )
    )
    short_full = {
        (b["num_reqs"], b["num_tokens"])
        for b in batches
        if b["context_len"] == 64
        and not b.get("allow_skip_drafts", False)
        and b["num_tokens"] <= 504
        and b["num_tokens"] <= 9 * b["num_reqs"]
    }
    assert max(b for b, _ in short_full) == 89
    assert max(t for _, t in short_full) == 504
    assert (56, 504) in short_full

    # Non-FULL mixed coverage exists inside (10..504).
    mixed_short = {
        (b["num_reqs"], b["num_tokens"])
        for b in batches
        if b["context_len"] <= 64
        and not b.get("allow_skip_drafts", False)
        and 10 < b["num_tokens"] < 504
        and b["num_tokens"] > 9 * b["num_reqs"]
    }
    assert mixed_short

    # Real intermediate anchor L_mid=2048 alongside L1=8192 restores B=24, T=216.
    batches_mid = list(
        plan_2d_profile_batches(
            req_states,
            8,
            1,
            capture_sizes,
            max_probe_reqs=89,
            committed_kv_blocks=2600,
            kv_cap_resolver=_resolver,
            max_model_len=16384,
            max_swa_window=2048,
            has_full_attn=True,
        )
    )
    assert any(
        b["num_reqs"] == 24 and b["num_tokens"] == 216 and b["context_len"] == 2048
        for b in batches_mid
    )

    # Eager aliasing boundary: Full+SWA(128) page=128, B=3, T=384, L=64 (q=128)
    # needs 2 pages/row in each group (12 attention pages total).
    # 12 attention pages (committed=40, reserved=28) -> 6+6 fits cleanly;
    # 11 attention pages (committed=39, reserved=28) -> 5+6 rejected.
    attn_128 = AttentionSpec(
        block_size=128, num_kv_heads=2, head_size=64, dtype=torch.bfloat16
    )
    small_groups = [
        KVCacheGroup.from_layers({"full": FullAttentionManager.layer_config(attn_128)}),
        KVCacheGroup.from_layers(
            {"swa": SlidingWindowManager.layer_config(attn_128, sliding_window=128)}
        ),
    ]
    fit_batches = list(
        plan_2d_profile_batches(
            SimpleNamespace(
                max_num_reqs=3, max_num_batched_tokens=384, max_model_len=1024
            ),
            8,
            1,
            [1, 2, 4, 8, 16, 32, 64, 128, 256],
            max_probe_reqs=3,
            committed_kv_blocks=40,
            kv_cap_resolver=lambda ctx, q: resolve_pool0_attn_caps(
                small_groups, 40, reserved_blocks=28, ctx_len=ctx, query_len=q
            ),
            max_model_len=1024,
        )
    )
    assert any(
        b["num_reqs"] == 3 and b["num_tokens"] == 384 and b["context_len"] == 64
        for b in fit_batches
    )
    tight_batches = list(
        plan_2d_profile_batches(
            SimpleNamespace(
                max_num_reqs=3, max_num_batched_tokens=384, max_model_len=1024
            ),
            8,
            1,
            [1, 2, 4, 8, 16, 32, 64, 128, 256],
            max_probe_reqs=3,
            committed_kv_blocks=39,
            kv_cap_resolver=lambda ctx, q: resolve_pool0_attn_caps(
                small_groups, 39, reserved_blocks=28, ctx_len=ctx, query_len=q
            ),
            max_model_len=1024,
        )
    )
    assert not any(
        b["num_reqs"] == 3 and b["num_tokens"] == 384 and b["context_len"] == 64
        for b in tight_batches
    )

    # Aligned SWA page demand, additive draft lookahead, and DCP sharding.
    assert visible_kv_pages(8192, 9, 576, 2047) == 5
    assert visible_kv_pages(2048, 9, 16, 0, dcp_size=2) == 65
    # Additive draft lookahead (Qd=8 past target end 64+9=73 -> 81 -> 6 pages).
    draft_spec = AttentionSpec(
        block_size=16, num_kv_heads=2, head_size=64, dtype=torch.bfloat16
    )
    mixed_draft_group = KVCacheGroup.from_layers(
        {
            "target.0": FullAttentionManager.layer_config(draft_spec),
            "draft.0": FullAttentionManager.layer_config(draft_spec),
        }
    )
    caps_with_draft = resolve_pool0_attn_caps(
        [mixed_draft_group],
        32,
        reserved_blocks=1,
        ctx_len=64,
        query_len=9,
        draft_layer_names={"draft.0"},
        draft_extra_query=8,
        max_model_len=1024,
    )
    assert caps_with_draft[0][4] == 8
    assert visible_kv_pages(64, 9 + 8, 16, 0) == 6

    # End-of-model clamp: L0=54, D=9, Qd=8, max_model_len=64 -> effective extra_q=1
    # (4 pages, not 5), so 5 committed blocks (1 reserved, 4 usable) emits probes.
    clamped_caps = resolve_pool0_attn_caps(
        [mixed_draft_group],
        5,
        reserved_blocks=1,
        ctx_len=54,
        query_len=9,
        draft_layer_names={"draft.0"},
        draft_extra_query=8,
        max_model_len=64,
    )
    assert clamped_caps[0] == (4, 16, 0, 1, 1)
    clamped_batches = list(
        plan_2d_profile_batches(
            SimpleNamespace(
                max_num_reqs=1, max_num_batched_tokens=64, max_model_len=64
            ),
            8,
            1,
            [1, 2, 4, 8, 9],
            max_probe_reqs=1,
            enable_skip_probes=True,
            committed_kv_blocks=5,
            kv_cap_resolver=lambda ctx, q: resolve_pool0_attn_caps(
                [mixed_draft_group],
                5,
                reserved_blocks=1,
                ctx_len=ctx,
                query_len=q,
                draft_layer_names={"draft.0"},
                draft_extra_query=8,
                max_model_len=64,
            ),
            kv_skip_cap_resolver=lambda ctx, q: resolve_pool0_attn_caps(
                [mixed_draft_group],
                5,
                reserved_blocks=1,
                ctx_len=ctx,
                query_len=q,
                draft_layer_names={"draft.0"},
                draft_extra_query=0,
                max_model_len=64,
            ),
            max_model_len=64,
        )
    )
    assert clamped_batches
    assert any(b.get("allow_skip_drafts") for b in clamped_batches)

    # Non-monotone SWA fallback: 129 usable pages, p=16, reach=2047, D=9, L1=8184
    # (max_model_len=8194 -> 8194-9-1=8184) needs 130 pages at 8184 but 129 at 8183.
    swa_16 = KVCacheGroup.from_layers(
        {"swa": SlidingWindowManager.layer_config(draft_spec, sliding_window=2048)}
    )
    swa_batches = list(
        plan_2d_profile_batches(
            SimpleNamespace(
                max_num_reqs=4, max_num_batched_tokens=1024, max_model_len=8194
            ),
            8,
            1,
            [1, 2, 4, 8, 9, 16],
            max_probe_reqs=4,
            committed_kv_blocks=130,
            kv_cap_resolver=lambda ctx, q: resolve_pool0_attn_caps(
                [swa_16], 130, reserved_blocks=1, ctx_len=ctx, query_len=q
            ),
            max_model_len=8194,
            max_swa_window=2048,
            has_full_attn=False,
        )
    )
    assert max(int(b["context_len"]) for b in swa_batches) == 8183

    # Multi-SWA joint LCM period: p=32 & p=48, reach=4095, D=33, 216 blocks
    # (215 usable), upper=8184 -> exact max feasible is 8127 (joint period 96).
    swa_32 = KVCacheGroup.from_layers(
        {
            "swa32": SlidingWindowManager.layer_config(
                AttentionSpec(
                    block_size=32, num_kv_heads=2, head_size=64, dtype=torch.bfloat16
                ),
                sliding_window=4096,
            )
        }
    )
    swa_48 = KVCacheGroup.from_layers(
        {
            "swa48": SlidingWindowManager.layer_config(
                AttentionSpec(
                    block_size=48, num_kv_heads=2, head_size=64, dtype=torch.bfloat16
                ),
                sliding_window=4096,
            )
        }
    )
    multi_swa_batches = list(
        plan_2d_profile_batches(
            SimpleNamespace(
                max_num_reqs=4, max_num_batched_tokens=1024, max_model_len=8218
            ),
            32,
            1,
            [1, 2, 4, 8, 16, 33],
            max_probe_reqs=4,
            committed_kv_blocks=216,
            kv_cap_resolver=lambda ctx, q: resolve_pool0_attn_caps(
                [swa_32, swa_48], 216, reserved_blocks=1, ctx_len=ctx, query_len=q
            ),
            max_model_len=8218,
            max_swa_window=4096,
            has_full_attn=False,
        )
    )
    assert max(int(b["context_len"]) for b in multi_swa_batches) == 8127

    # Hybrid state plan uses grouped DCP: 29 blocks, 1 reserved, 4 Mamba cols,
    # Full p=16 with DCP=2 at L=64, q=4 -> 3 attn blocks/req -> 28 // (4+3) == 4.
    dcp_full = KVCacheGroup.from_layers(
        {"full": FullAttentionManager.layer_config(draft_spec)}
    )
    dcp_full.dcp_sharded = True
    mamba_4 = KVCacheGroup.from_layers(
        {
            "gdn": MambaManager.layer_config(
                mamba_spec, enable_prefix_caching=False, num_speculative_blocks=3
            )
        }
    )
    dcp_plan = build_dummy_state_slot_plan(
        [dcp_full, mamba_4],
        committed_blocks=29,
        max_num_reqs=8,
        dcp_size=2,
        ref_context_len=64,
        decode_width=4,
    )
    assert dcp_plan is not None and dcp_plan.max_num_reqs == 4


def test_cost_surface_missing_full_bucket_monotone_and_nonfinite_guards():
    """Missing FULL buckets never drop onto lower eager grid, and NaN/Inf are safe."""
    from vllm.v1.worker.gpu.spec_decode.cost_surface import (
        _update_kappa_pair_ema,
        build_cost_surface_2d,
        isotonic_nondecreasing,
    )

    assert np.all(
        np.isfinite(isotonic_nondecreasing(np.array([1.0, float("nan"), 3.0])))
    )
    kb, kc = _update_kappa_pair_ema(1.0, 1.0, float("nan"), 1.0, 0.0)
    assert (kb, kc) == (1.0, 1.0)
    kb, kc = _update_kappa_pair_ema(1.0, 1.0, float("inf"), 1.0, 0.0)
    assert (kb, kc) == (1.0, 1.0)

    samples = [
        StepTimingSample(
            forward_ms=5.0,
            drafter_ms=1.0,
            num_target_tokens=1,
            num_reqs=1,
            full_cudagraph=True,
            context_len=64,
            skip_drafts=False,
        ),
        StepTimingSample(
            forward_ms=6.0,
            drafter_ms=1.0,
            num_target_tokens=2,
            num_reqs=1,
            full_cudagraph=True,
            context_len=64,
            skip_drafts=False,
        ),
        StepTimingSample(
            forward_ms=8.0,
            drafter_ms=1.0,
            num_target_tokens=4,
            num_reqs=1,
            full_cudagraph=True,
            context_len=64,
            skip_drafts=False,
        ),
        StepTimingSample(
            forward_ms=4.0,
            drafter_ms=1.0,
            num_target_tokens=5,
            num_reqs=1,
            full_cudagraph=False,
            context_len=64,
            skip_drafts=False,
        ),
        StepTimingSample(
            forward_ms=6.5,
            drafter_ms=1.2,
            num_target_tokens=2,
            num_reqs=2,
            full_cudagraph=True,
            context_len=64,
            skip_drafts=False,
        ),
    ]
    surface = build_cost_surface_2d(
        samples,
        np.array([0.0, 1.0, 1.2]),
        max_num_reqs=2,
        cudagraph_limit=8,
        capture_sizes=[1, 2, 4, 8],
    )
    assert surface is not None
    # T=1..5 under use_cudagraph=True must stay in FULL regime (>= 8.0 at T=5).
    vals = surface.estimate_verify_ms(1, 1, 4, 64.0, use_cudagraph=True)
    assert vals[4] >= vals[3] >= 8.0 - 1e-6


def test_b1_cold_row_no_ema_pollution_and_bounded_pending_resets():
    """Cold unobserved 1.0 rows never train EMA, observed B=1 uses direct score,
    and repeated add_request during unsynced K=0 keeps pending resets bounded."""
    confs = np.array([[1.0]], dtype=np.float32)
    verify_ms = np.array([4.0, 4.0, 4.5, 5.0], dtype=np.float64)
    mgr = make_manager(confs, verify_ms)
    mgr.cost_tables = (np.array([0.0, 1.0]), verify_ms)
    mgr._stale_observed = [np.array([False], dtype=np.bool_)]
    mgr._pending_resets = [set()]
    mgr._stale_synced = [True]
    mgr._confidence_probs = torch.ones((1, 1), dtype=torch.float32)
    mgr._gpu_confidence_observed = np.zeros(1, dtype=np.bool_)
    mgr._gpu_valid_steps = np.ones(1, dtype=np.int32)
    mgr._available_draft_slots = np.ones(1, dtype=np.int32)

    # Cold row must not seed _mean_survival_ema with 1.0.
    mgr.get_num_tokens(
        np.array([2], dtype=np.int32),
        np.array([1], dtype=np.int32),
        np.array([0], dtype=np.int32),
    )
    assert mgr._mean_survival_ema is None

    # First real observation 0.02 admits 0 drafts under ~0.10 marginal threshold.
    mgr._stale_confidences[0].np[0, 0] = 0.02
    mgr._stale_observed[0][0] = True
    tot = mgr.get_num_tokens(
        np.array([2], dtype=np.int32),
        np.array([1], dtype=np.int32),
        np.array([0], dtype=np.int32),
    )
    assert tot == 1

    # 1,024 repeated add_request(0) while slot 0 is unsynced stays deduplicated.
    mgr._stale_synced[0] = False
    for _ in range(1024):
        mgr.add_request(0)
    assert len(mgr._pending_resets[0]) == 1


def test_batches_to_profile_clamps_decode_width_when_max_model_len_tight():
    """Tight `max_model_len < 1 + K` still emits FULL-graph decode probes."""
    mgr = make_manager(np.ones((4, 8), dtype=np.float32), np.ones(64))
    mgr.req_states.max_num_reqs = 4
    mgr.req_states.max_num_batched_tokens = 64
    mgr.req_states.max_model_len = 8
    batches = list(
        mgr.batches_to_profile([1, 2, 4, 8, 16, 32], max_probe_reqs=2, max_model_len=8)
    )
    assert batches
    assert {b["num_reqs"] for b in batches}.issuperset({1, 2})
    for b in batches:
        assert (
            int(b["context_len"]) + -(-int(b["num_tokens"]) // int(b["num_reqs"])) <= 8
        )
