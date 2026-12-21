# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Stochastic rounding of the bfloat16 KDA recurrent state on decode."""

import pytest
import torch

from vllm.platforms import current_platform

if not current_platform.is_cuda():
    pytest.skip("KDA stochastic rounding is CUDA-only", allow_module_level=True)

from vllm.models.kimi_k3.nvidia.ops.third_party.kda import (  # noqa: E402
    fused_recurrent_kda,
    fused_recurrent_kda_packed_decode,
)

H, K, V = 2, 128, 128


def _inputs(batch, gate_bias=-8.0, beta_bias=-4.0, device="cuda"):
    mixed_qkv = torch.randn(
        batch, 2 * H * K + H * V, device=device, dtype=torch.bfloat16
    )
    raw_g = torch.randn(1, batch, H, K, device=device, dtype=torch.bfloat16) * 0.5
    raw_beta = (
        torch.randn(1, batch, H, device=device, dtype=torch.bfloat16) * 0.5 + beta_bias
    )
    A_log = torch.zeros(H, device=device)
    # softplus(-8) ~ 3e-4: per-step decay ~0.9997, the regime where nearest
    # rounding of a 16-bit state loses small updates.
    dt_bias = torch.full((H * K,), gate_bias, device=device)
    return mixed_qkv, raw_g, raw_beta, A_log, dt_bias


def _decode(state, inputs, indices, sr):
    return fused_recurrent_kda_packed_decode(
        *inputs,
        lower_bound=None,
        initial_state=state,
        state_indices=indices,
        stochastic_rounding=sr,
    )[0]


def _neighbours(x):
    """The two bf16 values that bracket fp32 `x` (truncation and one ulp up)."""
    lo = (x.view(torch.int32) & -65536).view(torch.float32)
    hi = ((x.view(torch.int32) & -65536) + 65536).view(torch.float32)
    return lo, hi


@torch.inference_mode()
def test_stochastic_rounding_picks_a_neighbour():
    torch.manual_seed(0)
    batch = 4
    indices = torch.arange(1, batch + 1, device="cuda", dtype=torch.int32)
    init = (torch.randn(batch + 1, H, V, K, device="cuda") * 0.1).to(torch.bfloat16)
    inputs = _inputs(batch, gate_bias=0.0, beta_bias=0.0)
    ref = init.float().clone()
    _decode(ref, inputs, indices, sr=False)
    rtn = init.clone()
    _decode(rtn, inputs, indices, sr=False)
    sr = init.clone()
    _decode(sr, inputs, indices, sr=True)

    # Nearest rounding is the plain cast of the fp32 update.
    torch.testing.assert_close(rtn[1:].float(), ref[1:].to(torch.bfloat16).float())
    lo, hi = _neighbours(ref[1:])
    s = sr[1:].float()
    is_neighbour = (s == lo) | (s == hi)
    assert is_neighbour.float().mean() > 0.999
    # Some values round down and some up, so the rounding is not a plain cast.
    assert (s != rtn[1:].float()).any()
    # Slot 0 is the null block and must stay untouched.
    torch.testing.assert_close(sr[0], init[0])


@torch.inference_mode()
def test_stochastic_rounding_is_unbiased():
    torch.manual_seed(0)
    indices = torch.ones(1, device="cuda", dtype=torch.int32)
    init = (torch.randn(2, H, V, K, device="cuda") * 0.1).to(torch.bfloat16)
    inputs = _inputs(1, gate_bias=0.0, beta_bias=0.0)
    ref = init.float().clone()
    _decode(ref, inputs, indices, sr=False)
    acc = torch.zeros_like(ref[1])
    n = 256
    for _ in range(n):
        s = init.clone()
        _decode(s, inputs, indices, sr=True)
        acc += s[1].float()
    bias_sr = (acc / n - ref[1]).abs().mean()
    bias_rtn = (ref[1].to(torch.bfloat16).float() - ref[1]).abs().mean()
    assert bias_sr < 0.25 * bias_rtn


@torch.inference_mode()
def test_stochastic_rounding_lets_a_slowly_decaying_state_forget():
    """Decay-only steps (beta ~ 0) with a per-step decay of ~0.9997.

    Each step shrinks the state by ~0.03 %, below half a bf16 ulp (~0.2 %), so
    nearest rounding writes back the same value and the state never decays.
    Stochastic rounding decays it correctly on average.
    """
    torch.manual_seed(0)
    batch, steps = 2, 512
    indices = torch.arange(1, batch + 1, device="cuda", dtype=torch.int32)
    init = torch.randn(batch + 1, H, V, K, device="cuda").to(torch.bfloat16)
    states = {"fp32": init.float().clone(), "rtn": init.clone(), "sr": init.clone()}
    for _ in range(steps):
        inputs = _inputs(batch, gate_bias=-8.0, beta_bias=-30.0)
        for name, state in states.items():
            _decode(state, inputs, indices, sr=name == "sr")
    ref = states["fp32"][1:]
    # sanity: the fp32 state really decayed by a few percent or more
    assert ref.norm() < 0.97 * init[1:].float().norm()
    err = {
        name: ((states[name][1:].float() - ref).norm() / ref.norm()).item()
        for name in ("rtn", "sr")
    }
    assert err["sr"] < 0.5 * err["rtn"], err


def _spec_decode(state, inputs, cu_seqlens, indices, num_accepted, sr):
    q, k, v, raw_g, raw_beta, A_log, dt_bias = inputs
    return fused_recurrent_kda(
        q=q,
        k=k,
        v=v,
        raw_g=raw_g,
        raw_beta=raw_beta,
        A_log=A_log,
        dt_bias=dt_bias,
        lower_bound=None,
        initial_state=state,
        cu_seqlens=cu_seqlens,
        ssm_state_indices=indices,
        num_accepted_tokens=num_accepted,
        stochastic_rounding=sr,
    )[0]


@torch.inference_mode()
def test_stochastic_rounding_spec_decode_per_token_states():
    """Spec decode writes one state per draft token; each must be a bf16 neighbour.

    The kernel keeps the state in fp32 across the tokens of one call and rounds
    only the stores, so every stored state brackets the fp32-state result.
    """
    torch.manual_seed(0)
    n_seq, spec_len = 2, 3
    T = n_seq * spec_len
    mixed = torch.randn(T, 2 * H * K + H * V, device="cuda", dtype=torch.bfloat16)
    q, k, v = (x.view(1, T, H, -1) for x in mixed.split([H * K, H * K, H * V], dim=-1))
    raw_g = torch.randn(1, T, H, K, device="cuda", dtype=torch.bfloat16) * 0.5
    raw_beta = torch.randn(1, T, H, device="cuda", dtype=torch.bfloat16) * 0.5
    A_log = torch.zeros(H, device="cuda")
    dt_bias = torch.zeros(H * K, device="cuda")
    inputs = (q, k, v, raw_g, raw_beta, A_log, dt_bias)
    cu_seqlens = torch.arange(0, T + 1, spec_len, device="cuda", dtype=torch.int32)
    # Slot 0 is the null block; sequence i, token t writes slot 1 + i*spec_len + t.
    indices = torch.arange(1, T + 1, device="cuda", dtype=torch.int32)
    indices = indices.view(n_seq, spec_len)
    # Sequence 0 starts from its first slot, sequence 1 from its second.
    num_accepted = torch.tensor([1, 2], device="cuda", dtype=torch.int32)
    init = (torch.randn(T + 1, H, V, K, device="cuda") * 0.1).to(torch.bfloat16)

    ref = init.float().clone()
    _spec_decode(ref, inputs, cu_seqlens, indices, num_accepted, sr=False)
    rtn = init.clone()
    _spec_decode(rtn, inputs, cu_seqlens, indices, num_accepted, sr=False)
    sr = init.clone()
    _spec_decode(sr, inputs, cu_seqlens, indices, num_accepted, sr=True)

    torch.testing.assert_close(rtn[1:].float(), ref[1:].to(torch.bfloat16).float())
    lo, hi = _neighbours(ref[1:])
    s = sr[1:].float()
    assert ((s == lo) | (s == hi)).float().mean() > 0.999
    assert (s != rtn[1:].float()).any()
    # Every draft-token slot was written (not left at its initial value).
    assert ((s != init[1:].float()).flatten(1).any(dim=1)).all()
    torch.testing.assert_close(sr[0], init[0])
