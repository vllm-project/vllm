# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""sp_local_aux.use_local_aux: only eager steps of >= MIN_TOKENS rows hand the
drafter sequence-shard aux states; CUDA-graph steps (any cudagraph_runtime_mode
other than NONE, e.g. a piecewise prefill capture of 4096-6144 tokens) keep the
packed gather. CPU only."""

from types import SimpleNamespace

import pytest

import vllm.forward_context as fc
from vllm.config import CUDAGraphMode
from vllm.models.kimi_k3.nvidia.ops import sp_local_aux

pytestmark = pytest.mark.cpu_test


@pytest.fixture
def mode(monkeypatch):
    state = {"ctx": None}
    monkeypatch.setattr(
        fc, "is_forward_context_available", lambda: state["ctx"] is not None
    )
    monkeypatch.setattr(fc, "get_forward_context", lambda: state["ctx"])
    monkeypatch.setattr(
        sp_local_aux.torch.cuda, "is_current_stream_capturing", lambda: False
    )

    def set_mode(m):
        state["ctx"] = None if m is None else SimpleNamespace(cudagraph_runtime_mode=m)

    return set_mode


@pytest.mark.parametrize("m", [None, CUDAGraphMode.NONE])
def test_eager_steps_from_min_tokens(mode, m):
    mode(m)
    n = sp_local_aux.MIN_TOKENS
    assert not sp_local_aux.use_local_aux(n - 1)
    assert sp_local_aux.use_local_aux(n)
    assert sp_local_aux.use_local_aux(6144)


@pytest.mark.parametrize("m", [CUDAGraphMode.PIECEWISE, CUDAGraphMode.FULL])
@pytest.mark.parametrize("rows", [4096, 5120, 6144])
def test_graph_steps_keep_the_packed_gather(mode, m, rows):
    mode(m)
    assert not sp_local_aux.use_local_aux(rows)


def test_capturing_keeps_the_packed_gather(mode, monkeypatch):
    mode(None)
    monkeypatch.setattr(
        sp_local_aux.torch.cuda, "is_current_stream_capturing", lambda: True
    )
    assert not sp_local_aux.use_local_aux(8192)
