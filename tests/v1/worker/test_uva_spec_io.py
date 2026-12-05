# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for UVA writeback in DraftTokensHandler."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from vllm.platforms import current_platform
from vllm.utils.platform_utils import is_uva_available
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.spec_decode import utils as spec_utils
from vllm.v1.worker.gpu.spec_decode.utils import DraftTokensHandler

pytestmark = pytest.mark.skipif(
    not (current_platform.is_cuda_alike() and is_uva_available()),
    reason="Requires CUDA-alike device with UVA support",
)


def _make_batch(req_ids: list[str], structured: bool) -> InputBatch:
    num_reqs = len(req_ids)
    buffers = InputBuffers(num_reqs, num_reqs, torch.device("cuda"))
    batch = InputBatch.make_dummy(num_reqs, num_reqs, buffers, is_padding=False)
    return replace(batch, req_ids=req_ids, has_structured_output_reqs=structured)


def test_commit_drafts_updates_gpu_state_and_scheduler_tokens():
    device = torch.device("cuda")
    handler = DraftTokensHandler(device, num_uva_slots=2)
    idx_mapping_np = np.array([3, 1], dtype=np.intp)
    idx_mapping = torch.from_numpy(idx_mapping_np).to(device)
    batch = replace(
        _make_batch(["r0", "r1"], structured=True),
        idx_mapping=idx_mapping,
        idx_mapping_np=idx_mapping_np,
        expanded_idx_mapping=idx_mapping,
    )
    draft_state = torch.full((4, 3), 99, dtype=torch.int64, device=device)

    # Wrap onto a slot with a wider host row stride when the draft length shrinks.
    for step, num_spec_tokens in enumerate((3, 3, 1)):
        tokens = [[10 + step, 11 + step, 12 + step], [20 + step, 21 + step, 22 + step]]
        drafts = torch.tensor(
            [row + [99] for row in tokens], dtype=torch.int64, device=device
        )[:, :3]
        assert handler.try_commit_drafts(batch, drafts, draft_state, num_spec_tokens)

        out = handler.get_draft_tokens()
        assert out is not None
        assert out.req_ids == batch.req_ids
        assert out.draft_token_ids == [row[:num_spec_tokens] for row in tokens]

        expected_drafts = drafts.clone()
        expected_drafts[:, num_spec_tokens:] = -1
        expected_state = torch.full_like(draft_state, 99)
        expected_state[batch.idx_mapping] = expected_drafts
        torch.testing.assert_close(draft_state, expected_state, rtol=0, atol=0)


def test_draft_tokens_handler_uva_skips_copy_stream_and_preserves_paused_reqs():
    device = torch.device("cuda")
    handler = DraftTokensHandler(device, num_uva_slots=2)
    assert handler._use_uva
    assert handler.copy_stream is None
    assert len(handler._uva_slots) == 0

    # Step 1: write "paused" + "active", but only fetch "active" so "paused"
    # remains pinned to slot 0 until slot 0 wraps around and materializes it.
    b1 = _make_batch(["paused", "active"], structured=True)
    t1 = torch.tensor([[10, 11, 12], [20, 21, 22]], dtype=torch.int64, device=device)
    handler.set_draft_tokens(b1, t1)
    assert len(handler._uva_slots) == 2
    assert handler.copy_stream is None

    sched_active_only = SchedulerOutput.make_empty()
    sched_active_only.has_structured_output_spec_decode = True
    sched_active_only.scheduled_spec_decode_tokens = {"active": [-1, -1, -1]}
    handler.begin_step(sched_active_only)
    out1 = handler.get_draft_tokens()
    assert out1 is not None
    assert dict(zip(out1.req_ids, out1.draft_token_ids, strict=True)) == {
        "active": [20, 21, 22],
    }

    # Steps 2..8: wrap around the 2-slot ring (with growth + non-contiguous
    # slices + both int64 and int32 inputs); "paused" must survive recycling.
    for step in range(2, 8):
        req_ids = ["active"] + [f"extra-{i}" for i in range(step % 3)]
        b = _make_batch(req_ids, structured=True)
        dtype = torch.int32 if step % 2 == 0 else torch.int64
        full = torch.tensor(
            [[step * 100 + r * 10 + c for c in range(4)] for r in range(len(req_ids))],
            dtype=dtype,
            device=device,
        )
        handler.set_draft_tokens(b, full[:, :3])
        handler.begin_step(SchedulerOutput.make_empty())
        res = handler.get_draft_tokens()
        assert res is not None
        got = dict(zip(res.req_ids, res.draft_token_ids, strict=True))
        assert got["paused"] == [10, 11, 12]
        assert got["active"] == [step * 100, step * 100 + 1, step * 100 + 2]

    assert len(handler._uva_slots) == 2
    assert handler.copy_stream is None


def test_draft_tokens_handler_non_uva_fallback(monkeypatch):
    device = torch.device("cuda")
    monkeypatch.setattr(spec_utils, "is_uva_available", lambda: False)
    handler = DraftTokensHandler(device)
    assert not handler._use_uva
    assert handler.copy_stream is not None

    batch = _make_batch(["r0", "r1"], structured=True)
    tokens = torch.tensor([[7, 8, 9], [11, 12, 13]], dtype=torch.int64, device=device)
    assert not handler.try_commit_drafts(batch, tokens, torch.empty_like(tokens), 3)
    handler.set_draft_tokens(batch, tokens)
    assert len(handler._uva_slots) == 0

    out = handler.get_draft_tokens()
    assert out is not None
    assert dict(zip(out.req_ids, out.draft_token_ids, strict=True)) == {
        "r0": [7, 8, 9],
        "r1": [11, 12, 13],
    }


def test_draft_tokens_handler_uva_async_stress_no_torn_reads():
    """Back-to-back async draft writes with busy GPU work must not tear or
    overwrite unread slots across ring wrap-around."""
    device = torch.device("cuda")
    handler = DraftTokensHandler(device, num_uva_slots=3)
    assert handler._use_uva

    num_reqs = 8
    num_spec = 3
    req_ids = [f"r{i}" for i in range(num_reqs)]
    batch = _make_batch(req_ids, structured=True)
    a = torch.randn((512, 512), device=device, dtype=torch.float16)
    b = torch.randn((512, 512), device=device, dtype=torch.float16)

    # Pre-allocate per-step GPU draft tensors outside the loop so submission is
    # genuinely asynchronous.
    step_tensors: list[tuple[torch.Tensor, list[list[int]]]] = []
    for step in range(32):
        expected = [
            [step * 100 + r * 10 + c for c in range(num_spec)] for r in range(num_reqs)
        ]
        step_tensors.append(
            (torch.tensor(expected, dtype=torch.int64, device=device), expected)
        )
    torch.accelerator.synchronize()

    for tensor, expected in step_tensors:
        _ = a @ b
        handler.set_draft_tokens(batch, tensor)
        res = handler.get_draft_tokens()
        assert res is not None
        got = dict(zip(res.req_ids, res.draft_token_ids, strict=True))
        assert [got[rid] for rid in req_ids] == expected

    assert len(handler._uva_slots) == 3
    assert handler.copy_stream is None


def test_draft_tokens_handler_isolates_returned_lists_from_scheduler_mutation():
    """In-place scheduler mutations on returned draft lists must not corrupt
    retained drafts before or after UVA slot recycling."""
    device = torch.device("cuda")
    handler = DraftTokensHandler(device, num_uva_slots=2)

    b1 = _make_batch(["paused", "active"], structured=True)
    t1 = torch.tensor([[10, 11, 12], [20, 21, 22]], dtype=torch.int64, device=device)
    handler.set_draft_tokens(b1, t1)

    # First read while backed by the UVA slot: mutate returned lists in place.
    out1 = handler.get_draft_tokens()
    assert out1 is not None
    for toks in out1.draft_token_ids:
        del toks[1:]
        toks.append(-1)

    # Wrap around the 2-slot ring so "paused" is detached into a cached list.
    for step in range(2, 5):
        b = _make_batch(["active"], structured=True)
        t = torch.tensor([[step, step + 1, step + 2]], dtype=torch.int64, device=device)
        handler.set_draft_tokens(b, t)

    # Mutate the detached cached list returned for "paused" in place.
    out2 = handler.get_draft_tokens()
    assert out2 is not None
    got2 = dict(zip(out2.req_ids, out2.draft_token_ids, strict=True))
    assert got2["paused"] == [10, 11, 12]
    del got2["paused"][1:]
    got2["paused"].append(-1)

    # Subsequent read must still return the original untouched draft tokens.
    out3 = handler.get_draft_tokens()
    assert out3 is not None
    got3 = dict(zip(out3.req_ids, out3.draft_token_ids, strict=True))
    assert got3["paused"] == [10, 11, 12]

    # Empty-width structured batch must also isolate its returned list.
    b_empty = _make_batch(["empty"], structured=True)
    t_empty = torch.empty((1, 0), dtype=torch.int64, device=device)
    handler.set_draft_tokens(b_empty, t_empty)
    out4 = handler.get_draft_tokens()
    assert out4 is not None
    got4 = dict(zip(out4.req_ids, out4.draft_token_ids, strict=True))
    assert got4["empty"] == []
    got4["empty"].append(999)
    out5 = handler.get_draft_tokens()
    assert out5 is not None
    got5 = dict(zip(out5.req_ids, out5.draft_token_ids, strict=True))
    assert got5["empty"] == []
