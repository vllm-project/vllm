# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for `DeepseekV4ScalingRotaryEmbedding` HIP/XPU dispatch."""

import math

import pytest
import torch

import vllm.model_executor.layers.rotary_embedding as rotary_embedding
from vllm.config import (
    CompilationConfig,
    DeviceConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.model_executor.layers.rotary_embedding.deepseek_scaling_rope import (
    DeepseekV4ScalingRotaryEmbedding,
)
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_default_torch_dtype

pytestmark = pytest.mark.skip_global_cleanup


@pytest.fixture(autouse=True)
def _cpu_vllm_context():
    with (
        torch.device("cpu"),
        set_default_torch_dtype(torch.float32),
        set_current_vllm_config(VllmConfig(device_config=DeviceConfig("cpu"))),
    ):
        yield


def _vals(
    shape: tuple[int, ...], dtype: torch.dtype, offset: float = 0.0
) -> torch.Tensor:
    return (
        torch.linspace(
            -1.5 + offset, 1.75 + offset, math.prod(shape), dtype=torch.float32
        )
        .reshape(shape)
        .to(dtype)
    )


@pytest.mark.parametrize("method_name", ["forward_hip", "forward_xpu"])
@pytest.mark.parametrize(
    ("inverse", "with_key", "with_offsets", "dtype", "is_neox_style", "pass_inverse"),
    [
        (False, True, False, torch.float32, False, False),
        (False, False, False, torch.bfloat16, False, False),
        (True, True, True, torch.bfloat16, False, True),
        (True, False, True, torch.bfloat16, True, True),
        (True, False, False, torch.bfloat16, True, True),
    ],
)
def test_forward_hip_and_xpu_match_native(
    method_name: str,
    inverse: bool,
    with_key: bool,
    with_offsets: bool,
    dtype: torch.dtype,
    is_neox_style: bool,
    pass_inverse: bool,
) -> None:
    """`forward_hip` and `forward_xpu` must match `forward_native` exactly."""
    head_size, rotary_dim = 16, 8
    rope = DeepseekV4ScalingRotaryEmbedding(
        head_size, rotary_dim, 32, 10000.0, is_neox_style, 2.0, dtype, mscale=0
    )
    positions = torch.tensor([1, 3, 7, 11, 19], dtype=torch.long)
    offsets = torch.tensor([2, 1, 4, 0, 3], dtype=torch.long) if with_offsets else None
    query = _vals((5, 3, head_size), dtype, offset=0.1)
    key = _vals((5, 2, head_size), dtype, offset=-0.3) if with_key else None

    ref_q, ref_k = rope.forward_native(
        positions, query, key, offsets=offsets, inverse=inverse
    )
    fn = getattr(rope, method_name)
    if not pass_inverse:
        out_q, out_k = fn(positions, query, key)
    elif not with_key and not with_offsets:
        out_q, out_k = fn(positions, query, inverse=inverse)
    else:
        out_q, out_k = fn(positions, query, key, offsets=offsets, inverse=inverse)

    torch.testing.assert_close(out_q, ref_q, rtol=0, atol=0)
    assert rope.cos_sin_cache.dtype == torch.float32
    torch.testing.assert_close(
        out_q[..., :-rotary_dim], query[..., :-rotary_dim], rtol=0, atol=0
    )
    assert not torch.equal(out_q[..., -rotary_dim:], query[..., -rotary_dim:])
    if with_key:
        assert key is not None and out_k is not None and ref_k is not None
        torch.testing.assert_close(out_k, ref_k, rtol=0, atol=0)
        torch.testing.assert_close(
            out_k[..., :-rotary_dim], key[..., :-rotary_dim], rtol=0, atol=0
        )
    else:
        assert out_k is None
    if inverse:
        fwd_q, _ = rope.forward_native(
            positions, query, key, offsets=offsets, inverse=False
        )
        assert not torch.equal(out_q, fwd_q)


@pytest.mark.parametrize("method_name", ["forward_hip", "forward_xpu"])
def test_positional_inverse_roundtrip(method_name: str) -> None:
    """Positional `inverse=True` inverts forward RoPE on 4D inputs with offsets."""
    rope = DeepseekV4ScalingRotaryEmbedding(
        16, 8, 32, 10000.0, False, 2.0, torch.float32, mscale=0
    )
    positions = torch.tensor([[1, 5, 9], [2, 6, 13]], dtype=torch.long)
    offsets = torch.tensor([[0, 2, 1], [3, 1, 2]], dtype=torch.long)
    query = _vals((2, 3, 2, 16), torch.float32, offset=0.2)
    key = _vals((2, 3, 1, 16), torch.float32, offset=-0.4)

    fn = getattr(rope, method_name)
    q_fwd, k_fwd = fn(positions, query, key, offsets, False)
    assert k_fwd is not None
    assert not torch.allclose(q_fwd, query, atol=1e-3, rtol=1e-3)

    q_inv, k_inv = fn(positions, q_fwd, k_fwd, offsets, True)
    assert k_inv is not None
    torch.testing.assert_close(q_inv, query, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(k_inv, key, atol=1e-5, rtol=1e-5)


def test_get_rope_deepseek_v4_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    """`get_rope(..., is_deepseek_v4=True)` builds V4 RoPE and wires dispatch."""
    monkeypatch.setattr(rotary_embedding, "_ROPE_DICT", {})
    cfg = VllmConfig(
        device_config=DeviceConfig("cpu"),
        compilation_config=CompilationConfig(custom_ops=["all"]),
    )
    with set_current_vllm_config(cfg):
        rope = rotary_embedding.get_rope(
            head_size=16,
            max_position=64,
            is_neox_style=False,
            rope_parameters={
                "rope_type": "deepseek_yarn",
                "rope_theta": 10000.0,
                "rope_dim": 8,
                "factor": 2.0,
                "original_max_position_embeddings": 32,
                "mscale": 0,
                "mscale_all_dim": 0,
                "is_deepseek_v4": True,
            },
            dtype=torch.bfloat16,
        )
    assert isinstance(rope, DeepseekV4ScalingRotaryEmbedding)
    assert rope.cos_sin_cache.dtype == torch.float32

    if current_platform.is_rocm() or current_platform.is_xpu():
        expected = rope.forward_hip if current_platform.is_rocm() else rope.forward_xpu
        assert rope._forward_method == expected
        positions = torch.tensor([2, 7, 15], dtype=torch.long)
        query = _vals((3, 2, 16), torch.bfloat16)
        ref_q, ref_k = rope.forward_native(positions, query, None, inverse=True)
        out_q, out_k = rope(positions, query, None, inverse=True)
        assert ref_k is None and out_k is None
        torch.testing.assert_close(out_q, ref_q, rtol=0, atol=0)
