# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.models.minicpm5_moe.nvidia.attention import apply_attention_gate
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_random_seed

HEAD_DIM = 128

requires_cuda = pytest.mark.skipif(
    not current_platform.is_cuda(), reason="requires a CUDA device"
)


def _inputs(num_tokens, heads, dtype):
    out = torch.randn(num_tokens, heads * HEAD_DIM, dtype=dtype, device="cuda") * 7
    # The gate is a strided view into the interleaved Q/gate projection.
    q_gate = torch.randn(num_tokens, heads, 2 * HEAD_DIM, dtype=dtype, device="cuda")
    return out, (q_gate * 4).chunk(2, -1)[1]


@requires_cuda
@pytest.mark.parametrize("heads", [16, 32])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@torch.inference_mode()
def test_gate_matches_reference(heads, dtype):
    set_random_seed(0)
    for num_tokens in (1, 2, 7, 256, 4097):
        out, gate = _inputs(num_tokens, heads, dtype)
        expected = out * gate.reshape(out.shape).sigmoid()
        torch.testing.assert_close(
            apply_attention_gate(out, gate), expected, rtol=1e-2, atol=1e-6
        )


@requires_cuda
@torch.inference_mode()
def test_new_token_count_does_not_rebuild_the_kernel(monkeypatch):
    from triton import knobs

    apply_attention_gate(*_inputs(1, 32, torch.bfloat16))
    built = []
    monkeypatch.setattr(
        knobs.runtime,
        "jit_post_compile_hook",
        lambda **kwargs: built.append(kwargs["fn"].name),
    )
    # Triton reports every new in-process variant here, disk cache hit or not.
    for num_tokens in (3, 5, 11, 4093):
        apply_attention_gate(*_inputs(num_tokens, 32, torch.bfloat16))
    assert built == []
