# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
from torch import nn

from vllm.distributed.elastic_ep.elastic_execute import _non_expert_tensors


class _Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(4, 4)
        self.experts = nn.Parameter(torch.zeros(2, 4))
        self.register_buffer("expert_map", torch.arange(2))
        self.register_buffer("derived", torch.ones(4), persistent=False)
        self._shared_experts = nn.Linear(4, 4)
        self.rotary_emb = nn.Module()
        self.rotary_emb.register_buffer(
            "cos_sin_cache", torch.ones(8, 4), persistent=False
        )


def test_joining_rank_receives_derived_buffers_once():
    """A new rank must receive weight-derived buffers that `state_dict()`
    misses, each tied tensor once, and nothing EPLB moves or each rank builds
    itself."""
    model = nn.Module()
    model.layer = _Layer()
    model.head = nn.Linear(4, 4)
    model.head.weight = model.layer.proj.weight

    received = _non_expert_tensors(model, [[model.layer.experts]])

    expected = [
        model.layer.proj.weight,
        model.layer.proj.bias,
        model.head.bias,
        model.layer.derived,
    ]
    assert sorted(t.data_ptr() for t in received) == sorted(
        t.data_ptr() for t in expected
    )
