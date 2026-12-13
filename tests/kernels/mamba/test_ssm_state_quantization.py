# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.model_executor.layers.mamba.ops.ssm_state_quantization import (
    dequantize_ssm_state,
    quantize_ssm_state,
)


def _reference_quantize(states: torch.Tensor, dtype: torch.dtype):
    x = states.float()
    amax = x.abs().amax(dim=-1)
    qmax = 127.0 if dtype == torch.int8 else 448.0
    denom = amax if dtype == torch.int8 else torch.clamp(amax, min=qmax * 2.0**-117)
    encode = torch.where(amax == 0, torch.ones_like(amax), qmax / denom)
    if dtype == torch.int8:
        encode = torch.clamp(encode, max=2.0**126)
        quantized = torch.round(torch.clamp(x * encode.unsqueeze(-1), -qmax, qmax)).to(
            torch.int8
        )
    else:
        quantized = torch.clamp(x * encode.unsqueeze(-1), -qmax, qmax).to(
            torch.float8_e4m3fn
        )
    return quantized, 1.0 / encode


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.int8, torch.float8_e4m3fn])
@pytest.mark.parametrize("d_state", [1, 17, 48, 64, 80, 96, 128])
def test_quantize_dequantize_non_power_of_two_d_state(dtype, d_state):
    torch.manual_seed(0)
    states = torch.randn(4, 2, 4, d_state, device="cuda", dtype=torch.float32)
    state = torch.zeros(6, 2, 4, d_state, device="cuda", dtype=dtype)
    scale = torch.ones(6, 2, 4, device="cuda", dtype=torch.float32)
    ids = torch.tensor([1, 2, 3, 4], device="cuda", dtype=torch.int32)
    has_initial = torch.tensor([True, True, False, True], device="cuda")

    quantize_ssm_state(states, state, scale, ids)
    ref_q, ref_sc = _reference_quantize(states, dtype)
    assert torch.equal(state[1:5].view(torch.uint8), ref_q.view(torch.uint8))
    torch.testing.assert_close(scale[1:5], ref_sc, rtol=1e-6, atol=0)

    decoded = dequantize_ssm_state(state, scale, ids, has_initial)
    expected = ref_q.float() * ref_sc.unsqueeze(-1)
    expected[2].zero_()
    torch.testing.assert_close(decoded, expected, rtol=1e-6, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.int8, torch.float8_e4m3fn])
@pytest.mark.parametrize("d_state", [48, 64, 80])
def test_quantize_dequantize_strided_views(dtype, d_state):
    torch.manual_seed(1)
    ids = torch.tensor([2, 0, 1], device="cuda", dtype=torch.int32)
    source_ids = torch.tensor([2, -1, 0], device="cuda", dtype=torch.int64)
    has_initial = torch.tensor([True, False, True], device="cuda")

    states_backing = torch.randn(
        3, 3, 8, d_state * 2, device="cuda", dtype=torch.float32
    )
    states_view = states_backing[:, ::2, :4, ::2]

    state_ref = torch.full((4, 2, 4, d_state), 7, device="cuda", dtype=dtype)
    scale_ref = torch.full((4, 2, 4), 7.0, device="cuda", dtype=torch.float32)
    quantize_ssm_state(
        states_view.contiguous(), state_ref, scale_ref, ids, source_indices=source_ids
    )

    state_backing = torch.full((4, 3, 8, d_state * 2), 7, device="cuda", dtype=dtype)
    scale_backing = torch.full((4, 3, 8), 7.0, device="cuda", dtype=torch.float32)
    state_view = state_backing[:, ::2, :4, ::2]
    scale_view = scale_backing[:, ::2, :4]

    quantize_ssm_state(
        states_view, state_view, scale_view, ids, source_indices=source_ids
    )
    assert torch.equal(
        state_view.contiguous().view(torch.uint8), state_ref.view(torch.uint8)
    )
    torch.testing.assert_close(scale_view, scale_ref, rtol=0, atol=0)
    # Inactive backing storage outside the strided views must remain untouched.
    assert torch.all(state_backing[:, 1, :, :].float() == 7)
    assert torch.all(state_backing[:, :, 4:, :].float() == 7)
    assert torch.all(state_backing[:, :, :, 1::2].float() == 7)
    assert torch.all(scale_backing[:, 1, :] == 7.0)
    assert torch.all(scale_backing[:, :, 4:] == 7.0)

    out_ref = dequantize_ssm_state(state_ref, scale_ref, ids, has_initial)
    out_strided = dequantize_ssm_state(state_view, scale_view, ids, has_initial)
    torch.testing.assert_close(out_strided, out_ref, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_ssm_state_quantization_empty_and_validation():
    ids = torch.tensor([1], device="cuda", dtype=torch.int32)
    has_init = torch.tensor([True], device="cuda")

    # Empty d_state is a no-op rather than a Triton compile error.
    s0 = torch.empty(1, 2, 4, 0, device="cuda", dtype=torch.float32)
    st0 = torch.empty(2, 2, 4, 0, device="cuda", dtype=torch.int8)
    sc0 = torch.ones(2, 2, 4, device="cuda", dtype=torch.float32)
    quantize_ssm_state(s0, st0, sc0, ids)
    out0 = dequantize_ssm_state(st0, sc0, ids, has_init)
    assert out0.shape == (1, 2, 4, 0)

    # Invalid ranks / index dtypes raise ValueError.
    with pytest.raises(ValueError, match="4D"):
        quantize_ssm_state(
            torch.zeros(2, 4, 64, device="cuda"),
            torch.zeros(2, 4, 64, device="cuda", dtype=torch.int8),
            torch.ones(2, 4, device="cuda"),
            ids,
        )
    with pytest.raises(ValueError, match="state_indices"):
        quantize_ssm_state(
            torch.zeros(2, 2, 4, 64, device="cuda"),
            torch.zeros(2, 2, 4, 64, device="cuda", dtype=torch.int8),
            torch.ones(2, 2, 4, device="cuda"),
            torch.ones(2, device="cuda", dtype=torch.float32),
        )
    with pytest.raises(ValueError, match="4D"):
        dequantize_ssm_state(
            torch.zeros(2, 4, 64, device="cuda", dtype=torch.int8),
            torch.ones(2, 4, device="cuda"),
            ids,
            has_init,
        )
