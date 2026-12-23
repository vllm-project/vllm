# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The DSpark confidences of --monokernel's draft head against the modules."""

from types import SimpleNamespace

import pytest
import torch

HIDDEN, RANK, VOCAB, STEPS = 1024, 256, 97, 5


@pytest.mark.parametrize("rows", [1, 3])
def test_confidences_match_the_confidence_head(rows):
    from vllm.models.deepseek_v41.amd.mono import draft_head

    device = "cuda" if torch.cuda.is_available() else "cpu"
    g = torch.Generator().manual_seed(rows)

    def rand(*shape, dtype=torch.bfloat16):
        return torch.randn(*shape, generator=g).to(device, dtype)

    w1, weight = rand(VOCAB, RANK), rand(1, HIDDEN + RANK, dtype=torch.float32) / 32
    hidden = rand(rows * STEPS, HIDDEN)
    # requests start at different input ids, and `draft_tokens` has spare rows
    anchor_idx = (torch.arange(rows) * 6).to(device)
    input_ids = torch.randint(VOCAB, (rows * 6,), generator=g).to(device, torch.int32)
    drafts = torch.randint(VOCAB, (rows + 1, STEPS), generator=g).to(device)
    out = torch.full((rows + 1, STEPS), -1.0, device=device)
    model = SimpleNamespace(
        markov_head=SimpleNamespace(markov_w1=SimpleNamespace(weight=w1)),
        confidence_head=SimpleNamespace(
            with_markov=True, proj=SimpleNamespace(weight=weight, bias=None)
        ),
    )
    assert draft_head._confidence_ok(model)
    draft_head.confidences(model, hidden, input_ids, anchor_idx, drafts, out, rows)

    prev = torch.cat([input_ids[anchor_idx].long()[:, None], drafts[:rows, :-1]], 1)
    x = torch.cat([hidden, w1[prev.flatten()]], dim=-1).float()
    want = torch.sigmoid(x @ weight[0]).view(rows, STEPS)
    torch.testing.assert_close(out[:rows], want, atol=1e-5, rtol=1e-5)
    assert (out[rows:] == -1.0).all()
