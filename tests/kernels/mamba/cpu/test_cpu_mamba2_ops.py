# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mamba2 CPU ops, called with the layouts MambaMixer2 uses: x/B/C/dt are
strided views of one in_proj output and the conv state is in the SD layout."""

import pytest
import torch

import vllm._cpu_ops as ops
from vllm.model_executor.layers.mamba.ops.cpu import causal_conv1d as cpu_conv
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_random_seed

if not current_platform.is_cpu():
    pytest.skip("skipping CPU-only tests", allow_module_level=True)

requires_cpp_conv = pytest.mark.skipif(
    not cpu_conv._HAS_CPP_CONV,
    reason="C++ causal_conv1d requires AVX-512BF16 or Arm BF16 support",
)

CONV_DIM = 192
WIDTH = 4
NUM_SLOTS = 8


def _sd_conv_state(num_slots: int, dim: int) -> torch.Tensor:
    # Memory (slots, width - 1, dim), viewed as (slots, dim, width - 1).
    return torch.randn(num_slots, WIDTH - 1, dim, dtype=torch.bfloat16).transpose(
        -1, -2
    )


def _projection(num_tokens: int, dim: int) -> torch.Tensor:
    # A wider in_proj output whose middle columns are the conv input.
    proj = torch.randn(num_tokens, dim + 40, dtype=torch.bfloat16)
    return proj[:, 24 : 24 + dim]


def _count_calls(monkeypatch, name: str) -> list[int]:
    calls = [0]
    real = getattr(ops, name)

    def wrapper(*args, **kwargs):
        calls[0] += 1
        return real(*args, **kwargs)

    monkeypatch.setattr(ops, name, wrapper)
    return calls


@requires_cpp_conv
@pytest.mark.parametrize("seq_lens", [[1], [5, 37, 2], [64, 1, 130]])
@pytest.mark.parametrize("has_bias", [False, True])
@torch.inference_mode()
def test_conv_fn_dispatch_matches_reference(monkeypatch, seq_lens, has_bias):
    """The C++ prefill conv matches the torch reference for varlen batches with
    and without prior state, and only touches the indexed slots."""
    set_random_seed(0)
    num_tokens = sum(seq_lens)
    x = _projection(num_tokens, CONV_DIM)
    weight = torch.randn(CONV_DIM, WIDTH, dtype=torch.bfloat16)
    bias = torch.randn(CONV_DIM, dtype=torch.bfloat16) if has_bias else None
    query_start_loc = torch.tensor(
        [0, *torch.tensor(seq_lens).cumsum(0).tolist()], dtype=torch.int32
    )
    cache_indices = torch.tensor([6, 2, 4][: len(seq_lens)], dtype=torch.int32)
    has_initial_state = torch.tensor([True, False, True][: len(seq_lens)])
    state_ref = _sd_conv_state(NUM_SLOTS, CONV_DIM)
    state_cpp = state_ref.transpose(-1, -2).clone().transpose(-1, -2)

    out_ref = cpu_conv.causal_conv1d_fn_cpu(
        x.transpose(0, 1),
        weight,
        bias,
        state_ref,
        query_start_loc,
        cache_indices,
        has_initial_state,
        "silu",
    )
    calls = _count_calls(monkeypatch, "causal_conv1d_fwd_cpu")
    out_cpp = cpu_conv.causal_conv1d_fn_cpu_dispatch(
        x.transpose(0, 1),
        weight,
        bias,
        state_cpp,
        query_start_loc,
        cache_indices,
        has_initial_state,
        "silu",
    )

    assert calls[0] == 1
    torch.testing.assert_close(out_cpp, out_ref, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(state_cpp, state_ref, atol=0, rtol=0)


@requires_cpp_conv
@pytest.mark.parametrize("batch", [1, 3])
@pytest.mark.parametrize("has_bias", [False, True])
@torch.inference_mode()
def test_conv_update_dispatch_matches_reference(monkeypatch, batch, has_bias):
    """The C++ decode conv matches the vectorized reference over several steps,
    with the (batch, 1) state index table the decode metadata provides."""
    set_random_seed(0)
    weight = torch.randn(CONV_DIM, WIDTH, dtype=torch.bfloat16)
    bias = torch.randn(CONV_DIM, dtype=torch.bfloat16) if has_bias else None
    indices = torch.tensor([[5], [1], [3]][:batch], dtype=torch.int32)
    state_ref = _sd_conv_state(NUM_SLOTS, CONV_DIM)
    state_cpp = state_ref.transpose(-1, -2).clone().transpose(-1, -2)
    calls = _count_calls(monkeypatch, "causal_conv1d_update_cpu")

    for _ in range(3):
        x = _projection(batch, CONV_DIM)
        out_ref = cpu_conv.causal_conv1d_update_cpu(
            x, state_ref, weight, bias, "silu", conv_state_indices=indices
        )
        out_cpp = cpu_conv.causal_conv1d_update_cpu_dispatch(
            x, state_cpp, weight, bias, "silu", conv_state_indices=indices
        )
        torch.testing.assert_close(out_cpp, out_ref, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(state_cpp, state_ref, atol=0, rtol=0)
    assert calls[0] == 3
