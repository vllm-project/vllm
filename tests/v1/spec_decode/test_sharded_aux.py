# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sequence-shard aux states (`vllm/v1/worker/gpu/spec_decode/sharded_aux.py`):
the span bookkeeping and the combines on a single rank. CPU only."""

import numpy as np
import pytest
import torch

from vllm.v1.worker.gpu.spec_decode import sharded_aux as sa


def test_local_span_and_head_counts():
    # 4 ranks x 8 rows; rows [5, 19) span ranks 0..2.
    assert sa.local_span(5, 19, 8, 0) == (5, 8)
    assert sa.local_span(5, 19, 8, 1) == (0, 8)
    assert sa.local_span(5, 19, 8, 2) == (0, 3)
    assert sa.local_span(5, 19, 8, 3) == (0, 0)
    assert sa.head_counts(19, 8, 4) == [8, 8, 3, 0]
    assert sa.head_counts(0, 8, 4) == [0, 0, 0, 0]


@pytest.fixture
def one_rank(monkeypatch):
    import vllm.distributed as dist

    monkeypatch.setattr(sa, "_tp", lambda: (1, 0))
    monkeypatch.setattr(
        dist, "tensor_model_parallel_all_gather", lambda t, dim=0: t, raising=False
    )


def test_combines_match_the_packed_path(one_rank):
    torch.manual_seed(0)
    aux = [torch.randn(10, 4) for _ in range(3)]
    sharded = sa.SequenceShardedAux(aux, 10)
    assert sharded.shard == 10 and sharded.num_rows == 10
    weight = torch.randn(12, 5)

    def combine(x):
        return x @ weight

    full = torch.cat(aux, dim=-1)
    out = torch.empty(4, 5)
    sa.combine_rows(combine, sharded, 3, 7, out)
    torch.testing.assert_close(out, combine(full[3:7]))
    head = torch.zeros(10, 12)
    sa.head_rows(sharded, 6, head)
    torch.testing.assert_close(head[:6], full[:6])
    rows = np.array([1, 4, 9])
    kept = torch.empty(5, 5)
    sa.combine_kept_rows(combine, sharded, rows, kept)
    torch.testing.assert_close(kept[:3], combine(full[rows]))
