# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`sp_reduce_scatter` pads to a multiple of the TP size; the fill-only pad
(`VLLM_SP_RS_PAD_FILL_ONLY=1`) must equal `F.pad` bit for bit."""

from unittest import mock

import pytest
import torch

from vllm.models.common.ops import sequence_parallel as sp

pytestmark = pytest.mark.cpu_test


@pytest.mark.parametrize("rows", [1, 5, 7, 8, 13])
@pytest.mark.parametrize("fill_only", [False, True])
def test_pad_matches_f_pad(rows: int, fill_only: bool):
    tp = 4
    x = torch.randn(rows, 6)
    seen: list[torch.Tensor] = []

    def fake_collective(name: str, t: torch.Tensor):
        seen.append(t.clone())
        return t

    with (
        mock.patch.object(sp, "get_tensor_model_parallel_world_size", lambda: tp),
        mock.patch.object(sp, "_custom_collective", fake_collective),
        mock.patch.object(sp.envs, "VLLM_SP_RS_PAD_FILL_ONLY", fill_only),
    ):
        sp.sp_reduce_scatter(x)

    pad = (-rows) % tp
    expected = torch.nn.functional.pad(x, (0, 0, 0, pad))
    assert torch.equal(seen[0], expected)
