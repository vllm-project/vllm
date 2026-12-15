# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from dataclasses import replace

import pytest
import torch

from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.spec_decode.utils import (
    DraftTokensHandler,
    get_num_drafted_and_verified,
)


def _input_batch(req_ids: list[str], structured: bool) -> InputBatch:
    num_reqs = len(req_ids)
    buffers = InputBuffers(num_reqs, num_reqs, torch.device("cuda"))
    batch = InputBatch.make_dummy(num_reqs, num_reqs, buffers, is_padding=False)
    return replace(batch, req_ids=req_ids, has_structured_output_reqs=structured)


def _set_draft_toks(
    handler: DraftTokensHandler,
    req_ids: list[str],
    tokens: list[list[int]],
    structured: bool,
) -> None:
    batch = _input_batch(req_ids=req_ids, structured=structured)
    handler.set_draft_tokens(batch, torch.tensor(tokens, device="cuda"))


def _get_draft_toks(handler: DraftTokensHandler) -> dict[str, list[int]]:
    drafts = handler.get_draft_tokens()
    assert drafts is not None
    return dict(zip(drafts.req_ids, drafts.draft_token_ids, strict=True))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_draft_tokens_follow_request_lifecycle() -> None:
    handler = DraftTokensHandler(torch.device("cuda"))

    # The worker samples two structured-output requests
    _set_draft_toks(
        handler,
        req_ids=["a", "b"],
        tokens=[[11, 12], [21, 22]],
        structured=True,
    )

    # "b" finishes before this result is handed back to the scheduler
    handler.discard("b")
    assert _get_draft_toks(handler) == {"a": [11, 12]}

    # "a" continues and "b" is re-added with a new draft row
    _set_draft_toks(
        handler,
        req_ids=["a", "b"],
        tokens=[[13, 14], [23, 24]],
        structured=True,
    )
    assert _get_draft_toks(handler) == {
        "a": [13, 14],
        "b": [23, 24],
    }

    # A batch without structured-output must not erase drafts from live requests
    _set_draft_toks(
        handler,
        req_ids=["plain"],
        tokens=[[31, 32]],
        structured=False,
    )
    assert _get_draft_toks(handler) == {
        "a": [13, 14],
        "b": [23, 24],
        "plain": [-1, -1],
    }

    # Grammar validation only fetches the requests in the latest scheduler
    # output.
    deferred_output = SchedulerOutput.make_empty()
    deferred_output.has_structured_output_spec_decode = True
    deferred_output.scheduled_spec_decode_tokens = {"a": [-1, -1]}
    handler.begin_step(deferred_output)
    assert _get_draft_toks(handler) == {"a": [13, 14]}

    # Without structured-output spec decode, all retained drafts are fetched.
    handler.begin_step(SchedulerOutput.make_empty())

    # Requests finish independently, and the handler is empty once all are gone
    handler.discard("a")
    assert _get_draft_toks(handler) == {
        "b": [23, 24],
        "plain": [-1, -1],
    }
    handler.discard("b")
    handler.discard("plain")
    assert _get_draft_toks(handler) == {}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("num_spec", [1, 3, 6, 7])
@pytest.mark.parametrize("num_reqs", [0, 1, 5, 64])
@pytest.mark.parametrize("capped", [False, True])
def test_num_drafted_and_verified_matches_torch(
    num_spec: int, num_reqs: int, capped: bool
):
    gen = torch.Generator().manual_seed(num_spec * 100 + num_reqs)
    draft_tokens = torch.randint(-1, 1000, (80, num_spec), generator=gen)
    draft_tokens[torch.rand(draft_tokens.shape, generator=gen) < 0.3] = -1
    idx_mapping = torch.randperm(80, generator=gen)[:num_reqs].to(torch.int32)
    if num_reqs > 1:
        idx_mapping[1] = -1  # tensor indexing wraps negative slots
    rows = torch.randint(1, num_spec + 2, (num_reqs,), generator=gen)
    cu_num_logits = torch.zeros(num_reqs + 1, dtype=torch.int32)
    cu_num_logits[1:] = rows.cumsum(0)
    # Verification samples between one token and one per logits row.
    num_sampled = 1 + (torch.rand(num_reqs, generator=gen) * rows).to(torch.int32)
    per_req = torch.randint(0, num_spec + 1, (80,), generator=gen, dtype=torch.int32)
    draft_tokens, idx_mapping, cu_num_logits, num_sampled, per_req = (
        t.cuda()
        for t in (draft_tokens, idx_mapping, cu_num_logits, num_sampled, per_req)
    )

    num_drafted = (draft_tokens[idx_mapping] != -1).sum(dim=-1)
    if capped:
        cap = torch.maximum(per_req[idx_mapping], num_sampled - 1)
        num_drafted = torch.minimum(num_drafted, cap)
    num_verified = torch.minimum(cu_num_logits.diff() - 1, num_drafted)
    got = get_num_drafted_and_verified(
        draft_tokens,
        idx_mapping,
        cu_num_logits,
        num_sampled,
        1,
        per_req if capped else None,
    )
    for want, g in zip((num_drafted, num_verified), got):
        assert g.dtype == want.dtype
        torch.testing.assert_close(g, want, rtol=0, atol=0)
