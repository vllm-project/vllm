# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DBO under tensor parallelism on one DP rank (with or without EP), without GPUs."""

import threading
from types import SimpleNamespace

import pytest
import torch

import vllm.distributed.parallel_state as parallel_state
import vllm.v1.worker.ubatching as ubatching
import vllm.v1.worker.workspace as workspace
from vllm.config import CUDAGraphMode, ParallelConfig, VllmConfig
from vllm.sequence import IntermediateTensors
from vllm.v1.worker.gpu.dp_utils import dispatch_cg_and_sync_dp
from vllm.v1.worker.gpu.ubatch_utils import merge_ubatch_outputs


def test_merge_tensors_concatenates_along_tokens():
    a, b = torch.arange(6.0).view(3, 2), torch.arange(6.0, 10.0).view(2, 2)
    assert torch.equal(merge_ubatch_outputs([a, b]), torch.cat([a, b]))


def test_merge_recurses_into_tuples_and_lists():
    # EAGLE3 returns (hidden, aux); DSpark returns (hidden, [aux, ...]).
    h = [torch.full((2, 4), float(i)) for i in range(2)]
    aux = [
        [torch.full((2, 3), 10.0 + i), torch.full((2, 5), 20.0 + i)] for i in range(2)
    ]
    merged = merge_ubatch_outputs([(h[0], aux[0]), (h[1], aux[1])])
    assert isinstance(merged, tuple) and isinstance(merged[1], list)
    assert torch.equal(merged[0], torch.cat(h))
    assert torch.equal(merged[1][0], torch.cat([aux[0][0], aux[1][0]]))
    assert torch.equal(merged[1][1], torch.cat([aux[0][1], aux[1][1]]))


def test_merge_keeps_none_and_intermediate_tensors():
    assert merge_ubatch_outputs([None, None]) is None
    parts = [
        IntermediateTensors({"hidden_states": torch.ones(2, 4) * i}) for i in range(2)
    ]
    merged = merge_ubatch_outputs(parts)
    assert merged["hidden_states"].shape == (4, 4)


def _parallel_config(tp=4, dp=1, ep=False, dbo=True, schedule=None):
    # An explicit backend skips the GPU count check: CI may run this on one GPU.
    return ParallelConfig(
        tensor_parallel_size=tp,
        data_parallel_size=dp,
        enable_expert_parallel=ep,
        enable_dbo=dbo,
        dbo_schedule=schedule,
        distributed_executor_backend="mp",
    )


@pytest.mark.parametrize(
    ("tp", "dp", "ep", "schedule"),
    [
        (4, 1, False, "all-reduce-overlap"),
        (4, 2, False, "dispatch-combine-overlap"),
        (4, 1, True, "all-reduce-overlap"),
        (4, 2, True, "dispatch-combine-overlap"),
        (1, 1, False, "dispatch-combine-overlap"),
    ],
)
def test_default_dbo_schedule(tp, dp, ep, schedule):
    assert _parallel_config(tp, dp, ep).dbo_schedule == schedule


@pytest.mark.parametrize("kwargs", [dict(dp=2), dict(dp=2, ep=True), dict(tp=1)])
def test_all_reduce_overlap_rejected_outside_pure_tp(kwargs):
    with pytest.raises(ValueError, match="all-reduce-overlap"):
        _parallel_config(schedule="all-reduce-overlap", **kwargs)


def test_explicit_dbo_schedule_is_kept():
    config = _parallel_config(schedule="dispatch-combine-overlap")
    assert config.dbo_schedule == "dispatch-combine-overlap"


def _config(tp=4, dp=1, ep=False, spec=False, mm=False, enc_dec=False):
    return SimpleNamespace(
        model_config=SimpleNamespace(
            is_multimodal_model=mm, is_encoder_decoder=enc_dec, is_hybrid=False
        ),
        parallel_config=_parallel_config(tp, dp, ep),
        lora_config=None,
        speculative_config=object() if spec else None,
        compilation_config=SimpleNamespace(cudagraph_mode=CUDAGraphMode.FULL),
        is_mm_encoder_only=False,
    )


@pytest.mark.parametrize(
    ("kwargs", "rejected"),
    [
        # TP on one DP rank: the vision encoder runs outside the split
        (dict(mm=True), None),
        (dict(spec=True, mm=True), None),
        (dict(mm=True, ep=True), None),
        # anything else keeps the old restrictions
        (dict(mm=True, dp=2), "multimodal"),
        (dict(mm=True, dp=2, ep=True), "multimodal"),
        (dict(mm=True, tp=1), "multimodal"),
        # encoder-decoder models stay out under pure TP too
        (dict(enc_dec=True), "multimodal"),
    ],
)
def test_dbo_unsupported_features(kwargs, rejected):
    unsupported = VllmConfig._get_dbo_unsupported_features(_config(**kwargs))
    if rejected is None:
        assert unsupported == []
    else:
        assert any(rejected in u for u in unsupported), unsupported


def _parallel(threshold_prefill=8192, threshold_decode=32768):
    return SimpleNamespace(
        use_ubatching=True,
        dbo_schedule="all-reduce-overlap",
        num_ubatches=2,
        dbo_prefill_token_threshold=threshold_prefill,
        dbo_decode_token_threshold=threshold_decode,
    )


@pytest.mark.parametrize(
    ("num_tokens", "uniform_decode", "allow", "expected_ubatches"),
    [
        (16384, False, True, 2),  # prefill above its threshold: split
        (4096, False, True, 1),  # below: whole
        (16384, True, True, 1),  # a decode step uses the decode threshold
        (16384, False, False, 1),  # the caller did not allow a split
    ],
)
def test_single_dp_rank_splits_on_its_own(
    num_tokens, uniform_decode, allow, expected_ubatches
):
    desc, sync = dispatch_cg_and_sync_dp(
        None,
        num_reqs=2,
        num_tokens=num_tokens,
        uniform_token_count=None,
        dp_size=1,
        dp_rank=0,
        need_eager=True,
        parallel_config=_parallel(),
        allow_ubatching=allow,
        uniform_decode=uniform_decode,
    )
    assert sync is None
    assert desc.num_ubatches == expected_ubatches
    if expected_ubatches > 1:
        # a split step runs eager
        assert desc.cg_mode == CUDAGraphMode.NONE


@pytest.mark.parametrize(("num_ubatches", "expected"), [(1, 0), (2, 1)])
def test_workspace_id_shared_across_microbatches(monkeypatch, num_ubatches, expected):
    # TP-only DBO on the V2 runner keeps one workspace set.
    monkeypatch.setattr(workspace, "dbo_current_ubatch_id", lambda: 1)
    manager = workspace.WorkspaceManager(
        torch.device("cpu"), num_ubatches=num_ubatches, num_lanes=1
    )
    assert manager._get_workspace_id() == expected


def _ubatch_contexts(schedule):
    return ubatching.make_ubatch_contexts(
        num_micro_batches=2,
        compute_stream=object(),
        comm_stream=object(),
        forward_contexts=[object(), object()],  # type: ignore[list-item]  # stand-ins
        ready_barrier=threading.Barrier(3),
        schedule=schedule,
    )


def test_dbo_enabled_for_a_schedule(monkeypatch):
    # Checks that belong to one schedule (the MoE all-to-all hand-off) must
    # not fire under another.
    monkeypatch.setattr(ubatching, "_SCHEDULE", None)
    _ubatch_contexts("all-reduce-overlap")
    assert not ubatching.dbo_enabled("all-reduce-overlap")
    monkeypatch.setattr(ubatching, "_THREAD_ID_TO_CONTEXT", {0: 0})
    assert ubatching.dbo_enabled()
    assert ubatching.dbo_enabled("all-reduce-overlap")
    assert not ubatching.dbo_enabled("dispatch-combine-overlap")


def test_all_reduce_hand_off_is_a_no_op_under_another_schedule(monkeypatch):
    monkeypatch.setattr(ubatching, "_SCHEDULE", None)
    ctx = _ubatch_contexts("dispatch-combine-overlap")[0]
    # The streams are stand-ins: a hand-off that ran would raise.
    ctx.switch_to_comm_sync("all-reduce-overlap")
    ctx.yield_and_switch_from_comm_to_compute("all-reduce-overlap")
    assert ctx.current_stream is ctx.compute_stream


@pytest.mark.parametrize(
    ("split_at", "reverse_finish", "interleaved"),
    [
        (256, False, False),  # even split
        (255, False, False),  # odd split
        (256, True, False),  # second microbatch clears before first finishes
        (255, False, True),  # interleaved image + text rows with odd split
    ],
)
def test_qwen3_vl_deepstack_slices_by_dbo_offset_and_clears_for_later_text(
    monkeypatch, split_at: int, reverse_finish: bool, interleaved: bool
):
    from vllm.model_executor.models import qwen3_vl
    from vllm.model_executor.models.qwen3_vl_moe import (
        Qwen3VLMoeForConditionalGeneration,
    )

    total = 512
    model = Qwen3VLMoeForConditionalGeneration.__new__(
        Qwen3VLMoeForConditionalGeneration
    )
    torch.nn.Module.__init__(model)
    model.deepstack_num_level = 1
    model.use_deepstack = True
    model.deepstack_input_embeds = [torch.zeros(total, 16, dtype=torch.bfloat16)]

    marker = torch.zeros(total, 16, dtype=torch.bfloat16)
    if interleaved:
        marker[10:120] = 3.0
        marker[240:270] = 5.0
        marker[400:500] = 7.0
    else:
        marker[:split_at] = 1.0
        marker[split_at:] = 2.0

    # Stage whole batch, then read disjoint slices across two microbatch offsets
    # before clearing in either order.
    model._set_deepstack_input_embeds(marker[None])
    ranges = [(0, split_at), (split_at, total - split_at)]
    views = []
    for offset, count in ranges:
        monkeypatch.setattr(
            qwen3_vl, "dbo_current_ubatch_token_offset", lambda o=offset: o
        )
        ds = model._get_deepstack_input_embeds(count)
        assert ds is not None
        views.append((offset, count, ds["deepstack_input_embeds_0"]))

    # Clear the first-finishing microbatch while the sibling still holds its view.
    order = [1, 0] if reverse_finish else [0, 1]
    first_idx, second_idx = order
    first_off, first_cnt, first_view = views[first_idx]
    second_off, second_cnt, second_view = views[second_idx]

    first_seen = first_view.clone()
    monkeypatch.setattr(
        qwen3_vl, "dbo_current_ubatch_token_offset", lambda o=first_off: o
    )
    model._clear_deepstack_input_embeds(first_cnt)

    # Sibling's live view must remain intact after the other microbatch clears.
    second_seen = second_view.clone()
    monkeypatch.setattr(
        qwen3_vl, "dbo_current_ubatch_token_offset", lambda o=second_off: o
    )
    model._clear_deepstack_input_embeds(second_cnt)

    reconstructed = torch.empty_like(marker)
    reconstructed[first_off : first_off + first_cnt] = first_seen
    reconstructed[second_off : second_off + second_cnt] = second_seen
    assert torch.equal(reconstructed, marker)

    # Buffer must be completely cleared for a subsequent text-only call.
    assert torch.count_nonzero(model.deepstack_input_embeds[0]).item() == 0
    assert model.deepstack_input_embeds_num_tokens == 0
    monkeypatch.setattr(qwen3_vl, "dbo_current_ubatch_token_offset", lambda: 0)
    later = model._get_deepstack_input_embeds(total)
    assert later is not None
    assert torch.count_nonzero(later["deepstack_input_embeds_0"]).item() == 0


def test_text_staging_retires_deepstack_after_full_replay():
    from vllm.model_executor.models.qwen3_vl_moe import (
        Qwen3VLMoeForConditionalGeneration,
    )

    model = Qwen3VLMoeForConditionalGeneration.__new__(
        Qwen3VLMoeForConditionalGeneration
    )
    torch.nn.Module.__init__(model)
    model.deepstack_num_level = 1
    model.use_deepstack = True
    model.deepstack_input_embeds = [torch.zeros(512, 16)]
    model.language_model = SimpleNamespace(
        embed_input_ids=lambda ids: torch.zeros(len(ids), 16)
    )
    marker = torch.zeros(1, 512, 16)
    marker[:, 128:384] = 3
    model._set_deepstack_input_embeds(marker)

    # Graph replay has no Python forward call to reset the staged length.
    # A short text step must not leave the tail for a later, larger graph.
    model.embed_input_ids(torch.zeros(16, dtype=torch.long), [])
    assert model.deepstack_input_embeds_num_tokens == 0
    assert torch.count_nonzero(model.deepstack_input_embeds[0]).item() == 0


def _make_adaptive_runner(monkeypatch, n, budget):
    import numpy as np

    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu.spec_decode import adaptive_verification as av_mod

    av = av_mod.AdaptiveVerificationManager.__new__(av_mod.AdaptiveVerificationManager)
    av.num_speculative_steps = 4
    av.num_bonus_tokens = 1
    av._max_total_logits = 5 * n
    av._stale_idx = 0
    av._stale_confidences = [SimpleNamespace(np=np.full((n, 4), 0.95))]
    av.req_states = SimpleNamespace(
        num_computed_tokens_np=np.full(n, 20),
        prefill_len=SimpleNamespace(np=np.ones(n)),
    )
    monkeypatch.setattr(
        av_mod,
        "get_tp_group",
        lambda: SimpleNamespace(broadcast_object=lambda x, src: x),
    )
    # Make accepting drafts above the desired budget prohibitively expensive.
    verify_costs = np.ones(5 * n + 1)
    verify_costs[n + budget + 1 :] = 10
    av.cost_tables = (np.ones(n + 1), verify_costs)
    total = av.get_num_tokens(
        np.full(n, 5, np.int32), np.full(n, 4, np.int32), np.arange(n)
    )
    assert total == n + budget

    runner = GPUModelRunner.__new__(GPUModelRunner)
    runner.ubatch_runner = object()
    runner.adaptive_verification = av
    drafts = {f"r{i}": [1] * 4 for i in range(n)}
    return runner, SimpleNamespace(scheduled_spec_decode_tokens=drafts)


def test_adaptive_verification_runner_guards_dynamic_draft_boundaries(monkeypatch):
    runner, sched_with_drafts = _make_adaptive_runner(monkeypatch, 128, 384)
    sched_prefill = SimpleNamespace(scheduled_spec_decode_tokens={})

    # Partial budget (0 < 384 < 512): GPU reallocates drafts dynamically -> no split.
    assert runner.adaptive_verification.has_dynamic_draft_boundaries()
    assert not runner._allow_ubatching(
        sched_with_drafts, dummy_run=False, skip_attn_for_dummy_run=False
    )
    # Pure prefill step without drafts is still allowed to split.
    assert runner._allow_ubatching(
        sched_prefill, dummy_run=False, skip_attn_for_dummy_run=False
    )

    # Full budget (512 == 512) and zero budget (0): CPU/GPU boundaries match.
    for exact_budget in (512, 0):
        runner, sched_with_drafts = _make_adaptive_runner(
            monkeypatch, 128, exact_budget
        )
        assert not runner.adaptive_verification.has_dynamic_draft_boundaries()
        assert runner._allow_ubatching(
            sched_with_drafts, dummy_run=False, skip_attn_for_dummy_run=False
        )


@pytest.mark.parametrize("skew", ["early", "late", "even"])
def test_adaptive_verification_skewed_drafts_keep_complete_query_intervals(
    monkeypatch, skew: str
):
    import numpy as np

    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

    n = 128
    # Simulate 384 drafts distributed unevenly on GPU (early or late skew) while
    # host spreads them evenly (4 tokens/req -> split row 64 at host offset 256).
    if skew == "early":
        gpu_lens = [5] * 64 + [3] * 64
    elif skew == "late":
        gpu_lens = [3] * 64 + [5] * 64
    else:
        gpu_lens = [4] * n
    gpu_offsets = torch.tensor([0, *np.cumsum(gpu_lens)], dtype=torch.int32)
    assert int(gpu_offsets[-1]) == 512

    runner, sched_with_drafts = _make_adaptive_runner(monkeypatch, n, 384)
    allow = runner._allow_ubatching(
        sched_with_drafts,
        dummy_run=False,
        skip_attn_for_dummy_run=False,
    )
    assert not allow

    # Both eager and FULL varlen graph paths keep the compacted adaptive step whole.
    pc = _parallel(threshold_prefill=512, threshold_decode=32)
    eager_desc, sync = dispatch_cg_and_sync_dp(
        None,
        num_reqs=n,
        num_tokens=512,
        uniform_token_count=None,
        dp_size=1,
        dp_rank=0,
        need_eager=True,
        parallel_config=pc,
        allow_ubatching=allow,
        uniform_decode=False,
    )
    assert sync is None
    assert eager_desc.num_ubatches == 1
    assert int(gpu_offsets[0]) == 0 and int(gpu_offsets[-1]) == eager_desc.num_tokens

    full_graph_desc = BatchExecutionDescriptor(
        cg_mode=CUDAGraphMode.FULL, num_tokens=512, num_reqs=n, max_query_len=5
    )
    fake_mgr = SimpleNamespace(dispatch=lambda *a, **kw: full_graph_desc)
    graph_desc, sync = dispatch_cg_and_sync_dp(
        fake_mgr,  # type: ignore[arg-type]
        num_reqs=n,
        num_tokens=512,
        uniform_token_count=None,
        dp_size=1,
        dp_rank=0,
        need_eager=False,
        parallel_config=pc,
        allow_ubatching=allow,
        uniform_decode=False,
    )
    assert sync is None
    assert graph_desc.num_ubatches == 1
    assert graph_desc.cg_mode == CUDAGraphMode.FULL


def test_all_reduce_overlap_skips_unused_two_ubatch_graph_twins():
    from vllm.v1.worker.gpu.cudagraph_utils import (
        BatchExecutionDescriptor,
        CudaGraphManager,
    )

    desc = BatchExecutionDescriptor(
        cg_mode=CUDAGraphMode.FULL,
        num_tokens=32,
        num_reqs=32,
        uniform_token_count=1,
    )

    for schedule, expect_twin in (
        ("all-reduce-overlap", False),
        ("dispatch-combine-overlap", True),
    ):
        mgr = CudaGraphManager.__new__(CudaGraphManager)
        mgr.ubatch_runner = object()
        mgr.vllm_config = SimpleNamespace(
            parallel_config=SimpleNamespace(
                use_ubatching=True,
                dbo_schedule=schedule,
                num_ubatches=2,
                dbo_decode_token_threshold=32,
                dbo_prefill_token_threshold=512,
            )
        )
        twin = mgr._maybe_ubatch_twin(desc)
        if expect_twin:
            assert twin is not None and twin.num_ubatches == 2
        else:
            assert twin is None


@pytest.mark.parametrize(
    ("matched_mode", "num_tokens", "uniform_decode", "expected_mode", "expected_ub"),
    [
        # Matched FULL decode graph at default threshold=32 stays on FULL graph.
        (CUDAGraphMode.FULL, 32, True, CUDAGraphMode.FULL, 1),
        (CUDAGraphMode.FULL, 33, True, CUDAGraphMode.FULL, 1),
        # Eager decode (no captured FULL graph) at threshold>=32 still splits.
        (CUDAGraphMode.NONE, 32, True, CUDAGraphMode.NONE, 2),
        # Prefill >=512 without FULL graph splits eagerly (including over PIECEWISE).
        (CUDAGraphMode.NONE, 512, False, CUDAGraphMode.NONE, 2),
        (CUDAGraphMode.PIECEWISE, 512, False, CUDAGraphMode.NONE, 2),
    ],
)
def test_default_decode_threshold_preserves_full_cudagraph(
    matched_mode, num_tokens, uniform_decode, expected_mode, expected_ub
):
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

    matched = BatchExecutionDescriptor(
        cg_mode=matched_mode,
        num_tokens=num_tokens,
        num_reqs=num_tokens if uniform_decode else 1,
        uniform_token_count=1 if uniform_decode else None,
    )
    fake_mgr = SimpleNamespace(dispatch=lambda *a, **kw: matched)
    pc = _parallel(threshold_prefill=512, threshold_decode=32)

    desc, sync = dispatch_cg_and_sync_dp(
        fake_mgr,  # type: ignore[arg-type]
        num_reqs=matched.num_reqs or 1,
        num_tokens=num_tokens,
        uniform_token_count=matched.uniform_token_count,
        dp_size=1,
        dp_rank=0,
        need_eager=False,
        parallel_config=pc,
        allow_ubatching=True,
        uniform_decode=uniform_decode,
    )
    assert sync is None
    assert desc.cg_mode == expected_mode
    assert desc.num_ubatches == expected_ub


@pytest.mark.parametrize("is_tp_group", [True, False])
def test_all_reduce_uses_device_communicator_outside_a_microbatch(
    monkeypatch, is_tp_group
):
    # A step that is not split takes the normal all-reduce.
    monkeypatch.setattr(ubatching, "_THREAD_ID_TO_CONTEXT", {})
    group = parallel_state.GroupCoordinator.__new__(parallel_state.GroupCoordinator)
    group.device_communicator = SimpleNamespace(all_reduce=lambda x: x + 1)
    monkeypatch.setattr(parallel_state, "_TP", group if is_tp_group else None)
    x = torch.ones(2)
    assert torch.equal(group._all_reduce_out_place(x), x + 1)
