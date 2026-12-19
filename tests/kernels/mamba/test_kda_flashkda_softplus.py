# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.model_executor.layers.mamba.gdn.flashkda import (
    flashkda_prefill,
    supports_softplus_flashkda,
)
from vllm.models.kimi_k3.nvidia.ops.third_party.kda import (
    chunk_kda_with_fused_gate,
)
from vllm.platforms import current_platform

DEVICE = current_platform.device_type


def _softplus_flashkda_inputs(length=64):
    torch.manual_seed(121)
    q, k, v, raw_g = [
        torch.randn(1, length, 16, 128, dtype=torch.bfloat16, device=DEVICE)
        for _ in range(4)
    ]
    raw_beta = torch.randn(1, length, 16, dtype=torch.bfloat16, device=DEVICE)
    a_log = torch.randn(16, dtype=torch.float32, device=DEVICE) * 0.5
    dt_bias = torch.randn(16 * 128, dtype=torch.float32, device=DEVICE) * 0.1
    initial_state = torch.randn(1, 16, 128, 128, dtype=torch.float32, device=DEVICE)
    cu_seqlens = torch.tensor([0, length], dtype=torch.int32, device=DEVICE)
    return q, k, v, raw_g, raw_beta, a_log, dt_bias, initial_state, cu_seqlens


def _triton_prefill(q, k, v, g, beta, a_log, dt_bias, initial_state, cu_seqlens):
    return chunk_kda_with_fused_gate(
        q=q,
        k=k,
        v=v,
        raw_g=g,
        raw_beta=beta,
        A_log=a_log,
        g_bias=dt_bias,
        lower_bound=None,
        initial_state=initial_state,
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
        cu_seqlens=cu_seqlens,
    )


def test_softplus_flashkda_support_boundaries():
    inputs = _softplus_flashkda_inputs()
    q, k, v, g, beta, a_log, dt_bias, initial_state, cu_seqlens = inputs
    expected = current_platform.get_device_capability() == (9, 0)
    assert supports_softplus_flashkda(*inputs, None, None) == expected
    assert not supports_softplus_flashkda(*inputs, -5.0, None)
    assert not supports_softplus_flashkda(*inputs, None, object())
    assert not supports_softplus_flashkda(
        q,
        k,
        v,
        g,
        beta,
        a_log,
        dt_bias,
        initial_state.to(torch.bfloat16),
        cu_seqlens,
        None,
        None,
    )
    assert not supports_softplus_flashkda(
        q,
        k,
        v,
        g,
        beta,
        a_log,
        dt_bias,
        initial_state,
        torch.tensor([0, 16, 64], dtype=torch.int32, device=DEVICE),
        None,
        None,
    )


@torch.inference_mode()
def test_flashkda_softplus_matches_triton_with_state_handoff():
    if current_platform.get_device_capability() != (9, 0):
        pytest.skip("Shared Kimi softplus FlashKDA requires SM90")
    q, k, v, raw_g, raw_beta, a_log, dt_bias, initial_state, cu_seqlens = (
        _softplus_flashkda_inputs(length=96)
    )
    expected_out, expected_state = _triton_prefill(
        q, k, v.clone(), raw_g, raw_beta, a_log, dt_bias, initial_state, cu_seqlens
    )
    import vllm._flashkda_C  # noqa: F401

    workspace = torch.empty(
        torch.ops._flashkda_C.get_workspace_size(q.shape[1], 16, 1),
        dtype=torch.uint8,
        device=DEVICE,
    )
    outputs = []
    state = initial_state
    for start, end in ((0, 32), (32, 64), (64, 96)):
        chunk_cu_seqlens = torch.tensor(
            [0, end - start], dtype=torch.int32, device=DEVICE
        )
        if end <= 64:
            out = torch.empty_like(v[:, start:end])
            final_state = torch.empty_like(initial_state)
            actual_out, state = flashkda_prefill(
                q[:, start:end],
                k[:, start:end],
                v[:, start:end],
                raw_g[:, start:end],
                raw_beta[:, start:end],
                a_log,
                dt_bias,
                None,
                state,
                chunk_cu_seqlens,
                out,
                final_state,
                workspace,
            )
        else:
            actual_out, state = _triton_prefill(
                q[:, start:end],
                k[:, start:end],
                v[:, start:end].clone(),
                raw_g[:, start:end],
                raw_beta[:, start:end],
                a_log,
                dt_bias,
                state,
                chunk_cu_seqlens,
            )
        outputs.append(actual_out)
    actual_out = torch.cat(outputs, dim=1)
    torch.testing.assert_close(actual_out, expected_out, atol=0.03, rtol=0.03)
    torch.testing.assert_close(state, expected_state, atol=0.03, rtol=0.03)


@torch.inference_mode()
def test_capture_falls_back_to_triton_and_replays_changed_inputs():
    if current_platform.get_device_capability() != (9, 0):
        pytest.skip("Shared Kimi softplus FlashKDA requires SM90")
    import vllm._flashkda_C  # noqa: F401

    inputs = _softplus_flashkda_inputs()
    q, k, v, g, beta, a_log, dt_bias, initial_state, cu_seqlens = inputs
    workspace = torch.empty(
        torch.ops._flashkda_C.get_workspace_size(q.shape[1], 16, 1),
        dtype=torch.uint8,
        device=DEVICE,
    )
    capture_selection = []

    def run():
        use_flashkda = supports_softplus_flashkda(*inputs, None, None)
        if torch.cuda.is_current_stream_capturing():
            capture_selection.append(use_flashkda)
        if use_flashkda:
            out = torch.empty_like(v)
            final_state = torch.empty_like(initial_state)
            return flashkda_prefill(
                q,
                k,
                v,
                g,
                beta,
                a_log,
                dt_bias,
                None,
                initial_state,
                cu_seqlens,
                out,
                final_state,
                workspace,
            )
        return _triton_prefill(
            q, k, v, g, beta, a_log, dt_bias, initial_state, cu_seqlens
        )

    _triton_prefill(q, k, v.clone(), g, beta, a_log, dt_bias, initial_state, cu_seqlens)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual_out, actual_state = run()
    assert capture_selection == [False]
    workspace_ptr = workspace.data_ptr()

    for _ in range(2):
        with torch.no_grad():
            q.normal_()
            k.normal_()
            v.normal_()
            g.normal_()
            beta.normal_()
            initial_state.normal_()
        expected_out, expected_state = _triton_prefill(
            q, k, v.clone(), g, beta, a_log, dt_bias, initial_state, cu_seqlens
        )
        graph.replay()
        torch.testing.assert_close(actual_out, expected_out, atol=0, rtol=0)
        torch.testing.assert_close(actual_state, expected_state, atol=0, rtol=0)
        assert workspace.data_ptr() == workspace_ptr
