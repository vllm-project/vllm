# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DFlash / DSpark draft fc on ROCm at TP > 1: each rank loads its output columns
of the checkpoint weight, and the gathered output equals the whole fc."""

import pytest
import torch
import torch.nn.functional as F

from vllm.config import VllmConfig, set_current_vllm_config
from vllm.distributed.parallel_state import ensure_model_parallel_initialized
from vllm.platforms import current_platform

from ..utils import multi_gpu_test
from .eplb_utils import distributed_run, set_env_vars_and_device

pytestmark = pytest.mark.skipif(
    not current_platform.is_rocm(), reason="column-parallel draft fc is ROCm only"
)

IN_FEATURES, OUT_FEATURES = 768, 256


def fc_on_columns(env: dict[str, str], world_size: int, num_tokens: int):
    set_env_vars_and_device(env)
    with set_current_vllm_config(VllmConfig()):
        ensure_model_parallel_initialized(world_size, 1)
    from vllm.model_executor.models.qwen3_dflash import dflash_context_fc

    g = torch.Generator(device="cuda").manual_seed(0)
    weight = torch.randn(
        OUT_FEATURES, IN_FEATURES, generator=g, device="cuda", dtype=torch.bfloat16
    )
    aux = torch.randn(
        num_tokens, IN_FEATURES, generator=g, device="cuda", dtype=torch.bfloat16
    )
    with torch.device("cuda"):
        fc = dflash_context_fc(
            IN_FEATURES, OUT_FEATURES, None, "fc", params_dtype=torch.bfloat16
        )
    fc.weight.weight_loader(fc.weight, weight)
    # Each rank holds 1/TP of the weight.
    assert fc.weight.shape == (OUT_FEATURES // world_size, IN_FEATURES)
    ref = F.linear(aux, weight)
    # A different GEMM tiling: within one bf16 rounding of the output's scale.
    tol = ref.abs().max().item() * 2**-7
    torch.testing.assert_close(fc(aux), ref, rtol=0, atol=tol)


@multi_gpu_test(num_gpus=2)
@pytest.mark.parametrize("num_tokens", [5, 2048])
def test_dspark_fc_columns(num_tokens: int) -> None:
    distributed_run(fc_on_columns, 2, num_tokens)
