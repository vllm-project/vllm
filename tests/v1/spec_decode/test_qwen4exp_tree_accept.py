# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import os

import pytest
import torch

from vllm.v1.worker.gpu.spec_decode.tree_sampler import _tree_accept_kernel


@pytest.mark.parametrize("width", [8, 16, 32, 64])
def test_truncated_and_full_tree_in_one_batch(width):
    if os.environ.get("TRITON_INTERPRET") == "1":
        device = "cpu"
    elif torch.cuda.is_available():
        device = "cuda"
    else:
        pytest.skip("Requires CUDA or the Triton interpreter")

    # Empty request, ordinary single logit, truncated three-row proposal,
    # and a full tree whose first child matches the root prediction.
    offsets = torch.tensor([0, 0, 1, 4, 4 + width], device=device)
    logits = torch.arange(100, 104 + width, device=device)
    draft = torch.zeros_like(logits)
    draft[5] = logits[4]
    children = torch.full((width, 1), -1, dtype=torch.int32, device=device)
    children[0, 0] = 1
    sampled = torch.full((4, width), -1, device=device)
    num_sampled = torch.zeros(4, dtype=torch.int32, device=device)
    last = torch.zeros_like(num_sampled)
    path = torch.full((4, 2), -1, dtype=torch.int32, device=device)
    _tree_accept_kernel[(4,)](
        draft,
        logits,
        offsets,
        children,
        0,
        sampled,
        sampled.stride(0),
        num_sampled,
        path,
        path.stride(0),
        last,
        V=width,
        D=1,
        C=1,
    )
    assert num_sampled.tolist() == [0, 1, 1, 2]
    assert sampled[:, 0].tolist() == [-1, 100, 101, 104]
    assert sampled[3, :2].tolist() == [104, 105]
    assert last.tolist() == [1, 1, 1, 2]
    assert path[3].tolist() == [0, 1]


@pytest.mark.parametrize("context_only, budget", [(True, None), (False, 0)])
def test_context_only_step_keeps_proposer_output(monkeypatch, context_only, budget):
    from unittest.mock import Mock

    from vllm.v1.worker.gpu.spec_decode.dflash2.speculator import (
        DFlash2Speculator,
        DFlash2TreeSpeculator,
    )

    expected = torch.empty((1, 0), dtype=torch.long)
    monkeypatch.setattr(DFlash2Speculator, "propose", Mock(return_value=expected))
    proposer = object.__new__(DFlash2TreeSpeculator)
    proposer.context_kv_only = context_only
    proposer.tree_topo_req = object()
    assert proposer.propose(object(), num_speculative_tokens=budget) is expected
