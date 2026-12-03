# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.platforms import current_platform
from vllm.third_party.flash_linear_attention.ops.kda import fused_recurrent_kda

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="Requires CUDA or ROCm"
)


def glm5next_fused_recurrent_kda():
    """Return the GLM-5-next KDA copy that this platform uses."""
    if current_platform.is_rocm():
        from vllm.models.glm5next.amd.ops.third_party.kda import fused_recurrent_kda
    else:
        from vllm.models.glm5next.nvidia.ops.third_party.kda import (
            fused_recurrent_kda,
        )
    return fused_recurrent_kda


IMPLEMENTATIONS = {
    "fla": lambda: fused_recurrent_kda,
    "glm5next": glm5next_fused_recurrent_kda,
}


@pytest.mark.parametrize(
    "head_k_dim, head_v_dim, num_v_heads, v_dtype",
    [
        (64, 32, 1, torch.float16),
        (64, 64, 1, torch.float16),
        (32, 64, 1, torch.float16),
        (64, 32, 2, torch.float16),
        (64, 64, 1, torch.bfloat16),
    ],
    ids=["k64-v32", "k64-v64", "k32-v64", "k64-v32-hv2", "v-bf16"],
)
@pytest.mark.parametrize("impl", list(IMPLEMENTATIONS))
@pytest.mark.parametrize("supply_out", [False, True], ids=["alloc", "out"])
def test_fused_recurrent_kda_output_has_value_shape(
    head_k_dim, head_v_dim, num_v_heads, v_dtype, impl, supply_out
):
    """The output must have v's shape and k's dtype (#68415).
    The kernel writes HV heads of width V.
    A caller-provided buffer of that shape must be accepted and written.
    Zero queries make every output value zero."""
    if supply_out and impl == "fla":
        pytest.skip("The shared FLA wrapper has no out parameter")
    device = "cuda"
    num_tokens = 4
    q = torch.zeros(1, num_tokens, 1, head_k_dim, dtype=torch.float16, device=device)
    k = torch.ones_like(q)
    v = torch.ones(1, num_tokens, num_v_heads, head_v_dim, dtype=v_dtype, device=device)
    g = -torch.ones(
        1, num_tokens, num_v_heads, head_k_dim, dtype=torch.float32, device=device
    )
    beta = torch.ones(1, num_tokens, num_v_heads, dtype=torch.float16, device=device)
    state = torch.zeros(
        num_tokens + 1,
        num_v_heads,
        head_v_dim,
        head_k_dim,
        dtype=torch.float32,
        device=device,
    )

    kwargs = {}
    if supply_out:
        kwargs["out"] = torch.full(v.shape, 7.0, dtype=k.dtype, device=device)
    out, _ = IMPLEMENTATIONS[impl]()(
        q,
        k,
        v,
        g,
        beta,
        initial_state=state,
        cu_seqlens=torch.arange(num_tokens + 1, dtype=torch.int32, device=device),
        ssm_state_indices=torch.arange(
            1, num_tokens + 1, dtype=torch.int32, device=device
        ),
        **kwargs,
    )

    assert out.shape == v.shape
    assert out.dtype == k.dtype
    assert torch.count_nonzero(out) == 0
    if supply_out:
        assert out.data_ptr() == kwargs["out"].data_ptr()
