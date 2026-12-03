# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for UVA writeback in DraftTokensHandler and AdaptiveVerificationManager."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm.platforms import current_platform
from vllm.utils.platform_utils import is_uva_available
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.spec_decode.adaptive_verification import (
    AdaptiveVerificationManager,
)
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


def test_draft_tokens_handler_uva_skips_copy_stream_and_reclaims_paused_reqs():
    class ForbiddenCopyStream:
        def wait_stream(self, _other):
            raise AssertionError("UVA path must not touch copy_stream")

    device = torch.device("cuda")
    handler = DraftTokensHandler(device)
    assert handler._use_uva
    handler.copy_stream = ForbiddenCopyStream()  # type: ignore[assignment]

    # Step 1: two structured-output requests; "paused" stays retained across steps.
    b1 = _make_batch(["paused", "active"], structured=True)
    t1 = torch.tensor([[10, 11, 12], [20, 21, 22]], dtype=torch.int64, device=device)
    handler.set_draft_tokens(b1, t1)
    assert len(handler._uva_slots) == 1

    out1 = handler.get_draft_tokens()
    assert out1 is not None
    assert dict(zip(out1.req_ids, out1.draft_token_ids, strict=True)) == {
        "paused": [10, 11, 12],
        "active": [20, 21, 22],
    }

    # Steps 2..10: only "active" runs while "paused" stays idle; slot ring must
    # reclaim completed slots by snapshotting "paused" without unbounded growth.
    for step in range(2, 10):
        b = _make_batch(["active"], structured=True)
        # Non-contiguous slice view to test row stride handling.
        full = torch.tensor(
            [[step * 100, step * 100 + 1, step * 100 + 2, 999]],
            dtype=torch.int64,
            device=device,
        )
        handler.set_draft_tokens(b, full[:, :3])
        res = handler.get_draft_tokens()
        assert res is not None
        got = dict(zip(res.req_ids, res.draft_token_ids, strict=True))
        assert got["paused"] == [10, 11, 12]
        assert got["active"] == [step * 100, step * 100 + 1, step * 100 + 2]

    assert len(handler._uva_slots) <= 2


def test_adaptive_verification_uva_skips_copy_stream_and_handles_carryover():
    class ForbiddenCopyStream:
        def wait_stream(self, _other):
            raise AssertionError("UVA path must not touch _copy_stream")

    device = torch.device("cuda")
    req_states = SimpleNamespace(device=device, num_speculative_steps=3, max_num_reqs=4)
    manager = AdaptiveVerificationManager(
        req_states,
        torch.zeros(5, dtype=torch.int32, device=device),
        num_bonus_tokens=1,
        max_total_logits=32,
        max_concurrent_batches=2,
    )
    assert manager._use_uva
    manager._copy_stream = ForbiddenCopyStream()  # type: ignore[assignment]
    for idx in range(4):
        manager.add_request(idx)

    # Step 1: update slots [0, 2]
    b1 = SimpleNamespace(
        num_reqs=2,
        idx_mapping=torch.tensor([0, 2], dtype=torch.int32, device=device),
        idx_mapping_np=np.array([0, 2], dtype=np.int32),
    )
    p1 = torch.tensor(
        [[0.9, 0.8, 0.7], [0.4, 0.3, 0.2]], dtype=torch.float32, device=device
    )
    manager.record_confidences(p1, b1)

    # Step 2: only slot [0] runs; slot [2] sits out (tests carryover sync).
    b2 = SimpleNamespace(
        num_reqs=1,
        idx_mapping=torch.tensor([0], dtype=torch.int32, device=device),
        idx_mapping_np=np.array([0], dtype=np.int32),
    )
    p2 = torch.tensor([[0.5, 0.5, 0.5]], dtype=torch.float32, device=device)
    manager.record_confidences(p2, b2)

    # Now _stale_idx points to Step 1's slot.
    s1 = manager._stale_confidences[manager._stale_idx].np
    assert s1[0].tolist() == pytest.approx([0.9, 0.8, 0.7])
    assert s1[2].tolist() == pytest.approx([0.4, 0.3, 0.2])

    # Step 3: rotates _stale_idx to Step 2's slot -> must have slot 0's new
    # values AND slot 2's carried-over values from Step 1.
    manager.record_confidences(p2, b2)
    s2 = manager._stale_confidences[manager._stale_idx].np
    assert s2[0].tolist() == pytest.approx([0.5, 0.5, 0.5])
    assert s2[2].tolist() == pytest.approx([0.4, 0.3, 0.2])
    assert s2[1].tolist() == pytest.approx([1.0, 1.0, 1.0])
