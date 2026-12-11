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
from vllm.v1.worker.gpu.spec_decode.adaptive_verification import (
    AdaptiveVerificationManager,
    assign_draft_token_budget,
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
    manager._gpu_confidence_observed = np.ones(num_reqs, dtype=np.bool_)
    manager._stale_observed = [np.ones(num_reqs, dtype=np.bool_)]
    manager._stale_idx = 0
    manager.req_states = SimpleNamespace(
        num_computed_tokens_np=np.ones(num_reqs, dtype=np.int32),
        prefill_len=SimpleNamespace(np=np.ones(num_reqs, dtype=np.int32)),
    )
    manager.cost_tables = (np.zeros(num_reqs + 1), verify_cost_ms)
    manager._max_total_logits = 1 << 30
    manager.num_bonus_tokens = 1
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
    batch = SimpleNamespace(num_reqs=2, idx_mapping=torch.arange(2, device=device))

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


def test_profiled_batches_seed_cost_curves_via_consumer(monkeypatch):
    manager = AdaptiveVerificationManager.__new__(AdaptiveVerificationManager)
    manager._init_runtime_state()
    manager.req_states = SimpleNamespace(max_num_batched_tokens=4096, max_num_reqs=64)
    manager.num_speculative_steps = 7
    manager.num_bonus_tokens = 1
    curves: dict[str, list[tuple[int, float]]] = {}
    monkeypatch.setattr(
        manager,
        "set_cost_curves",
        lambda draft, verify: curves.update(draft=draft, verify=verify),
    )

    timings = [
        StepTimingSample(
            forward_ms=float(batch["num_tokens"]),
            drafter_ms=1.0,
            num_target_tokens=batch["num_tokens"],
            num_reqs=batch["num_tokens"] // 8,
            # Only the captured sizes replay a graph; the tail sizes run eager.
            full_cudagraph=batch["num_tokens"] <= 128,
        )
        for batch in manager.batches_to_profile([8, 128])
    ]
    manager.set_initial_cost_curves(timings)

    # Tail beyond the last capture size up to decode-reachable max_num_reqs*width (512).
    assert curves["verify"] == [
        (8, 8.0),
        (128, 128.0),
        (129, 129.0),
        (192, 192.0),
        (256, 256.0),
        (512, 512.0),
    ]
    # Eager batches must not contribute to the draft curve: keyed by request
    # count they would land inside the captured range and, once made monotonic,
    # smear that eager cost across every larger request count.
    assert curves["draft"] == [(1, 1.0), (16, 1.0)]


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
        pred_draft_ms=2.0,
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
    manager._pending_resets = [[], []]
    manager._stale_synced = [True, True]
    manager._stale_observed = [
        np.ones(4, dtype=np.bool_),
        np.ones(4, dtype=np.bool_),
    ]
    manager._stale_valid_steps = [2, 2]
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
    manager._tp_size = world_size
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
                pred_draft_ms=1.0,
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

    eff_ctx, pool0_touched = set_dummy_context(
        batch,
        block_tables,
        context_len=100,
        num_kv_blocks_per_group=[32, 100000, 32],
        max_model_len=64,
        kv_cache_groups=kv_groups,
    )
    # Clamped by max_model_len (64) - query_len (3) = 61.
    assert eff_ctx == 61
    # Pool-0 touched uses pool-0 attn group only, never 100,000 from host pool.
    assert 0 < pool0_touched <= 32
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
        eff_h, _ = set_dummy_context(
            probe_batch,
            hybrid_tables,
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
    # High-B dominates: (0.8 + 2.58048) / (65 * 4032) ~= 1.29e-5 << unweighted 1.05e-4.
    assert surface.ctx_slope_per_req_tok_ms == pytest.approx(
        (0.8 + 2.58048) / (65.0 * 4032.0), rel=1e-4
    )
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
    manager._pending_resets = [[], []]
    manager._stale_synced = [True, True]
    manager._stale_observed = [np.ones(4, dtype=np.bool_), np.ones(4, dtype=np.bool_)]
    manager._stale_idx = 0
    manager._confidence_probs = torch.ones((4, 4), dtype=torch.float32)
    manager._copy_stream = _FakeStream()  # type: ignore[assignment]

    # Case 1 (H2): Both slots synced -> add_request resets both immediately and
    # queues nothing, so a later fresh sample in slot 1 is never overwritten.
    manager._stale_confidences[1].np[2].fill(0.2)
    manager.add_request(2)
    assert manager._pending_resets == [[], []]
    assert np.all(manager._stale_confidences[1].np[2] == 1.0)

    # Case 2: Slot 1 has an in-flight copy -> add_request queues reset for slot 1.
    manager._stale_synced = [True, False]
    manager.add_request(3)
    assert manager._pending_resets == [[], [3]]

    # record_confidences reuses synced slot 0 (0 syncs) and advances to slot 1
    # without eagerly synchronizing slot 1.
    class _FakeBatch:
        num_reqs = 1
        idx_mapping = torch.tensor([0], dtype=torch.int64)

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
    manager._pending_resets[0].append(2)
    manager._stale_confidences[0].np[2].fill(0.25)
    manager._ensure_stale_synced(0)
    assert sync_calls == [1]
    assert manager._stale_synced[0] is True
    assert np.all(manager._stale_confidences[0].np[2] == 1.0)


def test_speculator_config_av_and_skip_drafts_capabilities():
    from vllm.v1.worker.gpu.spec_decode.dflash.config import DFlashSpeculatorConfig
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
    assert SuffixSpeculatorConfig.supports_skip_drafts is True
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
    """Skip-draft flags match speculator families and record_batch is gated."""
    from vllm.v1.worker.gpu.async_utils import StepTimingCollector
    from vllm.v1.worker.gpu.spec_decode.dflash.config import DFlashSpeculatorConfig
    from vllm.v1.worker.gpu.spec_decode.eagle.config import (
        Eagle3SpeculatorConfig,
        EagleSpeculatorConfig,
    )
    from vllm.v1.worker.gpu.spec_decode.mtp.config import MTPSpeculatorConfig
    from vllm.v1.worker.gpu.spec_decode.multi_module_mtp.config import (
        MultiModuleMTPSpeculatorConfig,
    )
    from vllm.v1.worker.gpu.spec_decode.standalone_ar.config import (
        StandaloneARSpeculatorConfig,
    )
    from vllm.v1.worker.gpu.spec_decode.suffix.config import SuffixSpeculatorConfig

    assert DFlashSpeculatorConfig.supports_skip_drafts is True
    assert SuffixSpeculatorConfig.supports_skip_drafts is True
    assert EagleSpeculatorConfig.supports_adaptive_verification is True
    assert Eagle3SpeculatorConfig.supports_adaptive_verification is True
    assert MTPSpeculatorConfig.supports_adaptive_verification is True
    assert StandaloneARSpeculatorConfig.supports_adaptive_verification is True
    assert EagleSpeculatorConfig.supports_skip_drafts is False
    assert Eagle3SpeculatorConfig.supports_skip_drafts is False
    assert MTPSpeculatorConfig.supports_skip_drafts is False
    assert StandaloneARSpeculatorConfig.supports_skip_drafts is False
    assert MultiModuleMTPSpeculatorConfig.supports_skip_drafts is False
    assert MultiModuleMTPSpeculatorConfig.supports_adaptive_verification is False

    collector = StepTimingCollector()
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
    obs_mgr._stale_confidences = [_Slot(np.ones((3, 4), dtype=np.float32))]  # type: ignore[list-item]
    obs_mgr._copy_events = [_Ev()]  # type: ignore[list-item]
    obs_mgr._pending_resets = [[]]
    obs_mgr._stale_synced = [True]
    obs_mgr._gpu_confidence_observed = np.zeros(3, dtype=np.bool_)
    obs_mgr._stale_observed = [np.zeros(3, dtype=np.bool_)]
    obs_mgr._stale_valid_steps = [4]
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
    assert obs_mgr._stale_valid_steps[0] == 2


def test_dynamic_k_stale_tail_zero_verify_wake_and_unreachable_tail_cap():
    """Verify F4a (dynamic-K tail mask), F5 (zero-verify wake), F6a (tail cap),
    and F3 (CPU NaN confidence sanitization)."""
    # F4a: stale tail columns >= _stale_valid_steps must not alter budget.
    verify_1d = np.array([0.0, 1.0, 1.0, 1.0, 1.0, 1.2, 1.4, 1.6, 1.8])
    c_zero = np.array([[0.8, 0.0, 0.0], [0.8, 0.0, 0.0]], dtype=np.float32)
    c_one = np.array([[0.8, 1.0, 1.0], [0.8, 1.0, 1.0]], dtype=np.float32)
    m_zero = make_manager(c_zero, verify_1d)
    m_one = make_manager(c_one, verify_1d)
    m_zero._stale_valid_steps = [1]
    m_one._stale_valid_steps = [1]
    sched_toks = np.array([4, 4], dtype=np.int32)
    sched_drafts = np.array([3, 3], dtype=np.int32)
    slots = np.array([0, 1], dtype=np.int32)
    assert m_zero.get_num_tokens(sched_toks, sched_drafts, slots) == 4
    assert m_one.get_num_tokens(sched_toks, sched_drafts, slots) == 4

    # F3 (CPU side): NaN confidences sanitize to 0.0 -> G=0 instead of NaN argmax.
    m_nan = make_manager(np.full((2, 2), np.nan, dtype=np.float32), verify_1d)
    assert (
        m_nan.get_num_tokens(
            np.array([3, 3], dtype=np.int32), np.array([2, 2], dtype=np.int32), slots
        )
        == 2
    )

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

    # F6a: tail_sizes must not exceed max_num_reqs * decode_width.
    m_cap = make_manager(np.ones((64, 15), dtype=np.float32), np.ones(8192))
    m_cap.req_states.max_num_reqs = 64
    m_cap.req_states.max_num_batched_tokens = 8192
    m_cap.req_states.max_model_len = 4096
    probed = list(m_cap.batches_to_profile([1, 8, 64, 256, 512, 1024]))
    assert max(b["num_tokens"] for b in probed) <= 64 * 16


def test_prompt_logprobs_1tok_placeholder_mixed_batch_no_cross_req_leak(monkeypatch):
    """F1: 1-token prompt with placeholder drafts never slices preceding decode."""
    from vllm.sampling_params import SamplingParams
    from vllm.v1.worker.gpu.sample import prompt_logprob as pl_mod
    from vllm.v1.worker.gpu.sample.prompt_logprob import PromptLogprobsWorker

    worker = PromptLogprobsWorker(
        max_num_reqs=4, logprobs_mode="raw_logprobs", device=torch.device("cpu")
    )
    worker.add_request("A", 0, SamplingParams())
    worker.add_request("B", 1, SamplingParams(prompt_logprobs=1))
    monkeypatch.setattr(
        pl_mod,
        "get_prompt_logprobs_token_ids",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("unexpected call")),
    )
    batch = SimpleNamespace(
        req_ids=["A", "B"],
        idx_mapping_np=np.array([0, 1], dtype=np.int32),
        idx_mapping=torch.tensor([0, 1], dtype=torch.int32),
        num_tokens=4,
        num_scheduled_tokens=np.array([3, 3], dtype=np.int32),
        num_draft_tokens_per_req=np.array([2, 2], dtype=np.int32),
        num_computed_prefill_tokens_np=np.array([6, 0], dtype=np.int32),
        prefill_len_np=np.array([6, 1], dtype=np.int32),
        query_start_loc_np=np.array([0, 2, 4], dtype=np.int32),
        query_start_loc=torch.tensor([0, 3, 4], dtype=torch.int32),
    )
    res = worker.compute_prompt_logprobs(
        input_batch=batch,
        hidden_states=torch.zeros((4, 4)),
        logits_fn=lambda x: x,
        num_computed_tokens=torch.tensor([8, 0], dtype=torch.int32),
        all_token_ids=torch.zeros((4, 16), dtype=torch.int32),
        prompt_lens=np.array([6, 1], dtype=np.int32),
    )
    assert res == {}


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
