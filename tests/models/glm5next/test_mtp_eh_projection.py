# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The GLM-5-Next MTP eh_proj takes the generic unquantized GEMM dispatch."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from vllm.models.glm5next.common.mtp import Glm5NextMultiTokenPredictorLayer


@pytest.mark.parametrize("batch_invariant", [False, True])
@pytest.mark.parametrize("has_method", [True, False])
def test_eh_projection_uses_generic_method(
    monkeypatch: pytest.MonkeyPatch, batch_invariant: bool, has_method: bool
) -> None:
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", str(int(batch_invariant)))
    eh_proj = nn.Linear(16, 8, bias=False)
    calls = []

    class Method:
        def apply(self, layer, x, bias=None):
            calls.append(layer)
            return torch.nn.functional.linear(x, layer.weight)

    layer = SimpleNamespace(
        eh_proj=eh_proj, _eh_method=Method() if has_method else None
    )
    x = torch.randn(3, 16)

    output = Glm5NextMultiTokenPredictorLayer.eh_projection(layer, x)

    assert calls == ([eh_proj] if has_method and not batch_invariant else [])
    torch.testing.assert_close(output, eh_proj(x))
