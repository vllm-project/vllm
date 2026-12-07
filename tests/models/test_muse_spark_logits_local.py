# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
from torch import nn

from vllm.models.muse_spark.amd.model import (
    MuseSparkForCausalLM as AmdMuseSparkForCausalLM,
)
from vllm.models.muse_spark.common.layers import (
    MulTanhSoftCap,
    MuseSparkNormPreservingResidualConnection,
)
from vllm.models.muse_spark.nvidia.model import (
    MuseSparkForCausalLM as NvidiaMuseSparkForCausalLM,
)


@pytest.mark.parametrize(
    "model_cls",
    [AmdMuseSparkForCausalLM, NvidiaMuseSparkForCausalLM],
    ids=["amd", "nvidia"],
)
@pytest.mark.parametrize("use_fused_soft_cap", [False, True])
def test_compute_logits_local_applies_output_transform(
    model_cls: type[nn.Module], use_fused_soft_cap: bool
) -> None:
    # On a GPU, the fused softcap runs its custom kernel.
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = object.__new__(model_cls)
    nn.Module.__init__(model)
    model.model = nn.Module()
    model.model.mono = None
    model.lm_head = nn.Linear(4, 8, bias=False, dtype=torch.bfloat16, device=device)
    model.logits_processor = lambda lm_head, h, skip_gather=False: lm_head(h)
    model.metap_output_multiplier = 0.5
    model.output_soft_cap_temp = 20.0
    model.mul_tanh_soft_cap = MulTanhSoftCap(0.5, 20.0) if use_fused_soft_cap else None
    hidden = torch.randn(3, 4, dtype=torch.bfloat16, device=device) * 50

    torch.testing.assert_close(
        model.compute_logits_local(hidden), model.compute_logits(hidden)
    )


def test_residual_coefficients_refilled_in_place() -> None:
    """Every load rebuilds the gated-residual coefficients in place."""
    connection = MuseSparkNormPreservingResidualConnection(4)
    buffers = []
    for gate in (0.1, 0.5):  # cold start, reload
        with torch.no_grad():
            connection.gate.fill_(gate)
        connection.materialize_coefficients()
        buffers.append((connection.alpha, connection.beta))
        alpha, beta = connection.coefficients(connection.gate / connection.temperature)
        assert torch.equal(connection.alpha, alpha)
        assert torch.equal(connection.beta, beta)
    assert buffers[0][0] is buffers[1][0] and buffers[0][1] is buffers[1][1]
