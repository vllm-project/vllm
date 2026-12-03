# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for fused UVA sampling & speculative output writeback in MRV2."""

import dataclasses
import gc

import pytest
import torch

from vllm.platforms import current_platform
from vllm.utils.platform_utils import is_uva_available
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.worker.gpu import async_utils
from vllm.v1.worker.gpu.async_utils import AsyncOutput, UvaOutputBuffers
from vllm.v1.worker.gpu.input_batch import post_update
from vllm.v1.worker.gpu.sample.output import SamplerOutput

pytestmark = pytest.mark.skipif(
    not (current_platform.is_cuda_alike() and is_uva_available()),
    reason="Requires CUDA-alike device with UVA support",
)


def _make_sampler_output(
    sampled: torch.Tensor,
    num_sampled: torch.Tensor,
    num_rejected: torch.Tensor,
    num_nans: torch.Tensor | None = None,
) -> SamplerOutput:
    fields = {f.name for f in dataclasses.fields(SamplerOutput)}
    kw: dict = {name: None for name in fields}
    kw["sampled_token_ids"] = sampled
    if "num_sampled" in fields:
        kw["num_sampled"] = num_sampled
    if "num_rejected" in fields:
        kw["num_rejected"] = num_rejected
    if "num_nans" in fields:
        kw["num_nans"] = num_nans
    return SamplerOutput(**kw)


def _legacy_num_drafted_and_verified(
    draft_tokens_state: torch.Tensor,
    idx_mapping: torch.Tensor,
    cu_num_logits: torch.Tensor,
    num_bonus_tokens: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    draft_tokens = draft_tokens_state[idx_mapping]
    num_drafted = (draft_tokens != -1).sum(dim=-1)
    num_in_forward = cu_num_logits.diff() - num_bonus_tokens
    num_verified = torch.minimum(num_in_forward, num_drafted)
    return num_drafted, num_verified


def test_uva_output_buffers_ring_rotation_and_growth():
    buffers = UvaOutputBuffers(
        max_num_reqs=8, max_sampled_tokens=4, has_speculator=True, num_slots=2
    )
    assert len(buffers._slots) == 2

    s0 = buffers.acquire()
    s1 = buffers.acquire()
    assert s0 is not s1
    assert s0.in_use and s1.in_use

    # All pre-allocated slots are held -> ring grows instead of overwriting.
    s2 = buffers.acquire()
    assert s2 is not s0 and s2 is not s1
    assert len(buffers._slots) == 3

    s0.release()
    s1.release()
    s2.release()

    # Releasing allows reusing existing slots without further growth.
    reused = [buffers.acquire() for _ in range(3)]
    assert len(buffers._slots) == 3
    for s in reused:
        s.release()

    # Dropping an AsyncOutput without get_output() still returns its slot on GC.
    main_stream = torch.accelerator.current_stream()
    copy_stream = torch.Stream()
    slot = buffers.acquire()
    sampled = torch.tensor([[11]], dtype=torch.int64, device="cuda")
    num_sampled = torch.tensor([1], dtype=torch.int32, device="cuda")
    num_rejected = torch.tensor([0], dtype=torch.int32, device="cuda")
    out = AsyncOutput(
        model_runner_output=ModelRunnerOutput(req_ids=["r0"]),
        sampler_output=_make_sampler_output(sampled, num_sampled, num_rejected),
        num_sampled_tokens=num_sampled,
        main_stream=main_stream,
        copy_stream=copy_stream,
        check_ep_fault=False,
        pending_aux_output=None,
        uva_slot=slot,
        num_reqs=1,
        sampled_width=1,
        has_draft_stats=False,
    )
    assert slot.in_use
    del out
    gc.collect()
    assert not slot.in_use


def test_uva_output_buffers_acquire_prefers_retired_slot():
    class FakeEvent:
        def __init__(self, ready: bool):
            self.ready = ready
            self.sync_calls = 0

        def query(self) -> bool:
            return self.ready

        def synchronize(self) -> None:
            self.sync_calls += 1
            self.ready = True

    buffers = UvaOutputBuffers(
        max_num_reqs=4, max_sampled_tokens=2, has_speculator=False, num_slots=2
    )
    ev0 = FakeEvent(ready=False)
    ev1 = FakeEvent(ready=True)
    buffers._slots[0].event = ev0  # type: ignore[assignment]
    buffers._slots[1].event = ev1  # type: ignore[assignment]

    # Pass 1 should select retired slot 1 without synchronizing on slot 0.
    acquired = buffers.acquire()
    assert acquired is buffers._slots[1]
    assert ev0.sync_calls == 0
    assert ev1.sync_calls == 0

    # Pass 2 should fall back to synchronizing on slot 0 when no retired slot
    # remains free.
    acquired2 = buffers.acquire()
    assert acquired2 is buffers._slots[0]
    assert ev0.sync_calls == 1
    acquired.release()
    acquired2.release()


@pytest.mark.parametrize(
    "num_reqs,num_spec_steps,has_draft_stats,num_bonus_tokens",
    [
        (6, 0, False, 1),
        (8, 3, True, 1),
        (5, 3, False, 1),
        (6, 15, True, 1),
        (4, 20, True, 1),
        (4, 3, True, 2),
        (0, 3, True, 1),
    ],
)
def test_post_update_uva_matches_legacy(
    num_reqs: int,
    num_spec_steps: int,
    has_draft_stats: bool,
    num_bonus_tokens: int,
):
    device = torch.device("cuda")
    main_stream = torch.accelerator.current_stream()
    copy_stream = torch.Stream()
    gen = torch.Generator(device=device).manual_seed(
        1000 + num_reqs * 31 + num_spec_steps * 7 + num_bonus_tokens
    )

    max_num_reqs = max(16, num_reqs + 4)
    max_model_len = 64
    vocab_size = 128
    max_sampled = num_spec_steps + num_bonus_tokens

    # Permuted non-contiguous request state indices to exercise idx_mapping.
    idx_mapping = torch.randperm(max_num_reqs, generator=gen, device=device)[
        :num_reqs
    ].to(torch.int32)

    # Mix of chunked prefill (num_sampled=0), normal decode, partial/full accepts.
    sampled_tokens = torch.randint(
        0, vocab_size, (num_reqs, max_sampled), generator=gen, device=device
    ).to(torch.int64)
    if num_reqs > 0:
        num_sampled = torch.randint(
            0, max_sampled + 1, (num_reqs,), generator=gen, device=device
        ).to(torch.int32)
        num_sampled[0] = 0  # Explicitly test chunked prefill (0 sampled).
        if num_reqs > 1:
            num_sampled[1] = max_sampled  # Explicitly test full acceptance.
        num_logits = torch.clamp(
            num_sampled
            + torch.randint(0, 3, (num_reqs,), generator=gen, device=device).to(
                torch.int32
            ),
            min=num_bonus_tokens,
            max=max_sampled,
        )
        num_rejected = torch.where(
            num_sampled == 0,
            torch.zeros_like(num_sampled),
            num_logits - num_sampled,
        )
        query_lens = num_logits + torch.randint(
            0, 4, (num_reqs,), generator=gen, device=device
        ).to(torch.int32)
    else:
        num_sampled = torch.empty(0, dtype=torch.int32, device=device)
        num_logits = torch.empty(0, dtype=torch.int32, device=device)
        num_rejected = torch.empty(0, dtype=torch.int32, device=device)
        query_lens = torch.empty(0, dtype=torch.int32, device=device)

    cu_num_logits = torch.zeros(num_reqs + 1, dtype=torch.int32, device=device)
    query_start_loc = torch.zeros(num_reqs + 1, dtype=torch.int32, device=device)
    if num_reqs > 0:
        cu_num_logits[1:] = torch.cumsum(num_logits, dim=0)
        query_start_loc[1:] = torch.cumsum(query_lens, dim=0)

    draft_tokens_state = torch.randint(
        0,
        vocab_size,
        (max_num_reqs, num_spec_steps),
        generator=gen,
        device=device,
        dtype=torch.int64,
    )
    if num_spec_steps > 0:
        # Inject -1 sentinel entries (unpopulated draft slots).
        drop_mask = (
            torch.rand((max_num_reqs, num_spec_steps), generator=gen, device=device)
            < 0.35
        )
        draft_tokens_state = torch.where(drop_mask, -1, draft_tokens_state)

    def _init_states():
        return (
            torch.full((max_num_reqs,), 5, dtype=torch.int32, device=device),
            torch.full((max_num_reqs, 1), -1, dtype=torch.int64, device=device),
            torch.zeros((max_num_reqs, vocab_size), dtype=torch.int32, device=device),
            torch.zeros(
                (max_num_reqs, max_model_len), dtype=torch.int32, device=device
            ),
            torch.full((max_num_reqs,), 4, dtype=torch.int32, device=device),
        )

    # Legacy reference path.
    (
        ref_num_computed,
        ref_last_sampled,
        ref_bin_counts,
        ref_all_tokens,
        ref_total_len,
    ) = _init_states()
    if has_draft_stats:
        ref_num_drafted, ref_num_verified = _legacy_num_drafted_and_verified(
            draft_tokens_state, idx_mapping, cu_num_logits, num_bonus_tokens
        )
    else:
        ref_num_drafted, ref_num_verified = None, None
    req_ids = [f"req-{i}" for i in range(num_reqs)]
    ref_async = AsyncOutput(
        model_runner_output=ModelRunnerOutput(req_ids=req_ids),
        sampler_output=_make_sampler_output(sampled_tokens, num_sampled, num_rejected),
        num_sampled_tokens=num_sampled,
        main_stream=main_stream,
        copy_stream=copy_stream,
        check_ep_fault=False,
        pending_aux_output=None,
        num_drafted_tokens_per_req=ref_num_drafted,
        num_verified_tokens_per_req=ref_num_verified,
    )
    post_update(
        idx_mapping,
        ref_num_computed,
        ref_last_sampled,
        ref_bin_counts,
        sampled_tokens,
        num_sampled,
        num_rejected,
        query_start_loc,
        ref_all_tokens,
        ref_total_len,
        None,
        draft_tokens_state,
    )
    ref_out = ref_async.get_output()

    # Fused UVA path.
    (
        uva_num_computed,
        uva_last_sampled,
        uva_bin_counts,
        uva_all_tokens,
        uva_total_len,
    ) = _init_states()
    buffers = UvaOutputBuffers(
        max_num_reqs=max_num_reqs,
        max_sampled_tokens=max_sampled,
        has_speculator=num_spec_steps > 0,
        num_slots=2,
    )
    slot = buffers.acquire()
    # Pre-poison UVA buffers to verify no stale tail data leaks into output.
    slot.sampled_token_ids.np.fill(999999)
    slot.num_sampled.np.fill(77)
    if slot.num_drafted is not None:
        slot.num_drafted.np.fill(88)
        assert slot.num_verified is not None
        slot.num_verified.np.fill(99)

    post_update(
        idx_mapping,
        uva_num_computed,
        uva_last_sampled,
        uva_bin_counts,
        sampled_tokens,
        num_sampled,
        num_rejected,
        query_start_loc,
        uva_all_tokens,
        uva_total_len,
        None,
        draft_tokens_state,
        uva_sampled_tokens=slot.sampled_token_ids.uva(),
        uva_num_sampled=slot.num_sampled.uva(),
        cu_num_logits=cu_num_logits if has_draft_stats else None,
        num_bonus_tokens=num_bonus_tokens,
        uva_num_drafted=(
            slot.num_drafted.uva()
            if has_draft_stats and slot.num_drafted is not None
            else None
        ),
        uva_num_verified=(
            slot.num_verified.uva()
            if has_draft_stats and slot.num_verified is not None
            else None
        ),
    )
    uva_async = AsyncOutput(
        model_runner_output=ModelRunnerOutput(req_ids=req_ids),
        sampler_output=_make_sampler_output(sampled_tokens, num_sampled, num_rejected),
        num_sampled_tokens=num_sampled,
        main_stream=main_stream,
        copy_stream=copy_stream,
        check_ep_fault=False,
        pending_aux_output=None,
        uva_slot=slot,
        num_reqs=num_reqs,
        sampled_width=max_sampled,
        has_draft_stats=has_draft_stats,
    )
    uva_out = uva_async.get_output()
    assert not slot.in_use

    assert uva_out.sampled_token_ids == ref_out.sampled_token_ids
    assert uva_out.num_drafted_tokens_per_req == ref_out.num_drafted_tokens_per_req
    assert uva_out.num_verified_tokens_per_req == ref_out.num_verified_tokens_per_req

    torch.accelerator.synchronize()
    assert torch.equal(uva_num_computed, ref_num_computed)
    assert torch.equal(uva_last_sampled, ref_last_sampled)
    assert torch.equal(uva_bin_counts, ref_bin_counts)
    assert torch.equal(uva_all_tokens, ref_all_tokens)
    assert torch.equal(uva_total_len, ref_total_len)


def test_uva_fast_path_skips_copy_stream():
    class ForbiddenCopyStream:
        def wait_stream(self, _other):
            raise AssertionError("UVA fast path must not touch copy_stream")

    main_stream = torch.accelerator.current_stream()
    buffers = UvaOutputBuffers(
        max_num_reqs=4, max_sampled_tokens=2, has_speculator=False, num_slots=2
    )
    slot = buffers.acquire()
    slot.sampled_token_ids.np[:2, :2] = [[42, 43], [99, 100]]
    slot.num_sampled.np[:2] = [2, 1]

    sampled = torch.tensor([[42, 43], [99, 100]], dtype=torch.int64, device="cuda")
    num_sampled = torch.tensor([2, 1], dtype=torch.int32, device="cuda")
    num_rejected = torch.tensor([0, 1], dtype=torch.int32, device="cuda")

    out = AsyncOutput(
        model_runner_output=ModelRunnerOutput(req_ids=["r0", "r1"]),
        sampler_output=_make_sampler_output(sampled, num_sampled, num_rejected),
        num_sampled_tokens=num_sampled,
        main_stream=main_stream,
        copy_stream=ForbiddenCopyStream(),  # type: ignore[arg-type]
        check_ep_fault=False,
        pending_aux_output=None,
        uva_slot=slot,
        num_reqs=2,
        sampled_width=2,
        has_draft_stats=False,
    )
    res = out.get_output()
    assert res.sampled_token_ids == [[42, 43], [99]]
    assert not slot.in_use


def test_uva_mixed_path_optional_outputs_and_exception_release(monkeypatch):
    class FakeFaultManager:
        def __init__(self, fault: bool):
            self.fault = fault

        def query_fault(self):
            return torch.tensor(self.fault, dtype=torch.bool, device="cuda")

        def query_active_mask(self):
            return torch.tensor([1, 0], dtype=torch.int32, device="cuda")

    device = torch.device("cuda")
    main_stream = torch.accelerator.current_stream()
    copy_stream = torch.Stream()
    buffers = UvaOutputBuffers(
        max_num_reqs=4, max_sampled_tokens=2, has_speculator=False, num_slots=2
    )

    # Case 1: Optional num_nans + non-fault EP check via copy_stream alongside UVA core.
    monkeypatch.setattr(
        async_utils, "get_ep_all2all_manager", lambda: FakeFaultManager(fault=False)
    )
    idx_mapping = torch.tensor([0, 1], dtype=torch.int32, device=device)
    sampled = torch.tensor([[10, 20], [30, 40]], dtype=torch.int64, device=device)
    num_sampled = torch.tensor([2, 1], dtype=torch.int32, device=device)
    num_rejected = torch.tensor([0, 1], dtype=torch.int32, device=device)
    num_nans = torch.tensor([0, 3], dtype=torch.int32, device=device)
    slot = buffers.acquire()
    post_update(
        idx_mapping,
        torch.zeros(4, dtype=torch.int32, device=device),
        torch.zeros((4, 1), dtype=torch.int64, device=device),
        None,
        sampled,
        num_sampled,
        num_rejected,
        torch.tensor([0, 2, 4], dtype=torch.int32, device=device),
        torch.zeros((4, 16), dtype=torch.int32, device=device),
        torch.zeros(4, dtype=torch.int32, device=device),
        uva_sampled_tokens=slot.sampled_token_ids.uva(),
        uva_num_sampled=slot.num_sampled.uva(),
    )
    out = AsyncOutput(
        model_runner_output=ModelRunnerOutput(req_ids=["a", "b"]),
        sampler_output=_make_sampler_output(
            sampled, num_sampled, num_rejected, num_nans=num_nans
        ),
        num_sampled_tokens=num_sampled,
        main_stream=main_stream,
        copy_stream=copy_stream,
        check_ep_fault=True,
        pending_aux_output=None,
        uva_slot=slot,
        num_reqs=2,
        sampled_width=2,
        has_draft_stats=False,
    )
    res = out.get_output()
    assert res.sampled_token_ids == [[10, 20], [30]]
    assert res.num_nans_in_logits == {"a": 0, "b": 3}
    assert not slot.in_use

    # Case 2: Exception in get_output() still releases the UVA slot.
    monkeypatch.setattr(
        async_utils, "get_ep_all2all_manager", lambda: FakeFaultManager(fault=True)
    )
    slot2 = buffers.acquire()
    out2 = AsyncOutput(
        model_runner_output=ModelRunnerOutput(req_ids=["a", "b"]),
        sampler_output=_make_sampler_output(sampled, num_sampled, num_rejected),
        num_sampled_tokens=num_sampled,
        main_stream=main_stream,
        copy_stream=copy_stream,
        check_ep_fault=True,
        pending_aux_output=None,
        uva_slot=slot2,
        num_reqs=2,
        sampled_width=2,
        has_draft_stats=False,
    )
    with pytest.raises(RuntimeError, match="Fault detected"):
        out2.get_output()
    assert not slot2.in_use


def test_uva_async_ring_stress_no_torn_reads():
    """Pipeline 2 in-flight steps across 64 iterations over a 3-slot UVA ring
    with heavy GPU work before each post_update to verify event visibility
    and zero torn/stale reads on ring wrap-around."""
    device = torch.device("cuda")
    main_stream = torch.accelerator.current_stream()
    copy_stream = torch.Stream()
    num_reqs = 8
    num_spec = 3
    max_sampled = num_spec + 1

    buffers = UvaOutputBuffers(
        max_num_reqs=num_reqs,
        max_sampled_tokens=max_sampled,
        has_speculator=True,
        num_slots=3,
    )
    idx_mapping = torch.arange(num_reqs, dtype=torch.int32, device=device)
    num_computed = torch.zeros(num_reqs, dtype=torch.int32, device=device)
    last_sampled = torch.zeros((num_reqs, 1), dtype=torch.int64, device=device)
    all_tokens = torch.zeros((num_reqs, 512), dtype=torch.int32, device=device)
    total_len = torch.zeros(num_reqs, dtype=torch.int32, device=device)
    query_start_loc = torch.arange(
        0, (num_reqs + 1) * max_sampled, max_sampled, dtype=torch.int32, device=device
    )
    cu_num_logits = query_start_loc.clone()
    req_ids = [f"r{i}" for i in range(num_reqs)]

    # Busy-work tensors to keep main_stream genuinely behind CPU submission.
    a = torch.randn((512, 512), device=device, dtype=torch.float16)
    b = torch.randn((512, 512), device=device, dtype=torch.float16)

    # Pre-allocate per-step GPU inputs outside the loop so the loop does not
    # issue synchronous host-to-device copies and genuinely overlaps two
    # in-flight UVA writes.
    step_inputs: list[
        tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            list[list[int]],
            list[int],
            list[int],
        ]
    ] = []
    for step in range(64):
        base = step * 100
        sampled_list = [
            [base + r * 10 + c for c in range(max_sampled)] for r in range(num_reqs)
        ]
        num_sampled_list = [(step + r) % max_sampled + 1 for r in range(num_reqs)]
        expected_tokens = [
            row[:k] for row, k in zip(sampled_list, num_sampled_list, strict=True)
        ]
        # Vary how many draft slots are populated (!= -1) per step/request.
        expected_drafted = [(step + r) % (num_spec + 1) for r in range(num_reqs)]
        expected_verified = expected_drafted.copy()
        draft_rows = [
            [1 if c < d else -1 for c in range(num_spec)] for d in expected_drafted
        ]
        sampled_gpu = torch.tensor(sampled_list, dtype=torch.int64, device=device)
        num_sampled_gpu = torch.tensor(
            num_sampled_list, dtype=torch.int32, device=device
        )
        num_rejected_gpu = max_sampled - num_sampled_gpu
        draft_state = torch.tensor(draft_rows, dtype=torch.int64, device=device)
        step_inputs.append(
            (
                sampled_gpu,
                num_sampled_gpu,
                num_rejected_gpu,
                draft_state,
                expected_tokens,
                expected_drafted,
                expected_verified,
            )
        )
    torch.accelerator.synchronize()

    pending: list[tuple[AsyncOutput, list[list[int]], list[int], list[int]]] = []
    for (
        sampled_gpu,
        num_sampled_gpu,
        num_rejected_gpu,
        draft_state,
        expected_tokens,
        expected_drafted,
        expected_verified,
    ) in step_inputs:
        _ = a @ b

        slot = buffers.acquire()
        post_update(
            idx_mapping,
            num_computed,
            last_sampled,
            None,
            sampled_gpu,
            num_sampled_gpu,
            num_rejected_gpu,
            query_start_loc,
            all_tokens,
            total_len,
            None,
            draft_state,
            uva_sampled_tokens=slot.sampled_token_ids.uva(),
            uva_num_sampled=slot.num_sampled.uva(),
            cu_num_logits=cu_num_logits,
            num_bonus_tokens=1,
            uva_num_drafted=slot.num_drafted.uva(),  # type: ignore[union-attr]
            uva_num_verified=slot.num_verified.uva(),  # type: ignore[union-attr]
        )
        async_out = AsyncOutput(
            model_runner_output=ModelRunnerOutput(req_ids=req_ids),
            sampler_output=_make_sampler_output(
                sampled_gpu, num_sampled_gpu, num_rejected_gpu
            ),
            num_sampled_tokens=num_sampled_gpu,
            main_stream=main_stream,
            copy_stream=copy_stream,
            check_ep_fault=False,
            pending_aux_output=None,
            uva_slot=slot,
            num_reqs=num_reqs,
            sampled_width=max_sampled,
            has_draft_stats=True,
        )
        pending.append(
            (async_out, expected_tokens, expected_drafted, expected_verified)
        )

        # Keep up to 2 steps in flight before consuming the oldest.
        if len(pending) >= 2:
            old_out, exp_toks, exp_d, exp_v = pending.pop(0)
            res = old_out.get_output()
            assert res.sampled_token_ids == exp_toks
            assert res.num_drafted_tokens_per_req == exp_d
            assert res.num_verified_tokens_per_req == exp_v

    for old_out, exp_toks, exp_d, exp_v in pending:
        res = old_out.get_output()
        assert res.sampled_token_ids == exp_toks
        assert res.num_drafted_tokens_per_req == exp_d
        assert res.num_verified_tokens_per_req == exp_v

    assert len(buffers._slots) == 3
    assert all(not s.in_use for s in buffers._slots)
