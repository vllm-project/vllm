# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The XPU KDA wrappers must match the recurrence of the Triton functions
they replace. The reference transcribes the Triton kernels' per-token math
in PyTorch, so it covers both gate forms on any XPU software stack."""

import pytest
import torch
import torch.nn.functional as F

from vllm.platforms import current_platform

H, D = 4, 128
DTYPE = torch.bfloat16
DEVICE = current_platform.device_type


def _require(op_available: str) -> None:
    if not current_platform.is_xpu():
        pytest.skip("Requires XPU")
    from vllm.models.kimi_k3.xpu.ops import kda

    if not getattr(kda, op_available)():
        pytest.skip("vllm-xpu-kernels lacks the SYCL KDA op")


def _gate_params() -> tuple[torch.Tensor, torch.Tensor]:
    A_log = torch.rand(H, device=DEVICE) * 2
    dt_bias = torch.randn(H * D, device=DEVICE) * 0.5
    return A_log, dt_bias


def _beta(num_tokens: int, strided: bool) -> torch.Tensor:
    if strided:
        # A bf16 view into a wider projection, like the model's beta.
        return torch.randn(1, num_tokens, H + 5, device=DEVICE, dtype=DTYPE)[..., :H]
    return torch.randn(1, num_tokens, H, device=DEVICE)


def _reference_step(
    state: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    raw_g: torch.Tensor,
    raw_beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    lower_bound: float | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One KDA token: state [H, V, K] fp32, q/k/v/raw_g [H, D], raw_beta [H]."""
    q, k, v = (x.float() for x in (q, k, v))
    q = q / torch.sqrt((q * q).sum(-1, keepdim=True) + 1e-6) * D**-0.5
    k = k / torch.sqrt((k * k).sum(-1, keepdim=True) + 1e-6)
    g = raw_g.float() + dt_bias.view(H, D)
    a = A_log.exp()[:, None]
    gate = lower_bound * torch.sigmoid(a * g) if lower_bound else -a * F.softplus(g)
    state = state * gate.exp()[:, None, :]
    v = (v - (state * k[:, None, :]).sum(-1)) * raw_beta.float().sigmoid()[:, None]
    state = state + v[:, :, None] * k[:, None, :]
    return (state * q[:, None, :]).sum(-1), state


def _close(actual: torch.Tensor, expected: torch.Tensor) -> None:
    torch.testing.assert_close(actual.float(), expected.float(), atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("state_dtype", [torch.float32, DTYPE])
@pytest.mark.parametrize("lower_bound", [None, -5.0])
@pytest.mark.parametrize("strided", [False, True])
@torch.inference_mode()
def test_chunk_kda_with_fused_gate(state_dtype, lower_bound, strided) -> None:
    _require("xpu_kda_prefill_available")
    from vllm.models.kimi_k3.xpu.ops import kda as xpu_kda

    torch.manual_seed(0)
    seq_lens = [37, 100, 128]
    offsets = [0, 64, 64]
    num_tokens = sum(seq_lens)
    starts = [0, *torch.tensor(seq_lens).cumsum(0).tolist()]
    cu_seqlens = torch.tensor(starts, dtype=torch.int32, device=DEVICE)
    # Strided Q/K/V are token-strided views of one packed projection.
    q, k, v = torch.randn(1, num_tokens, 3, H, D, device=DEVICE, dtype=DTYPE).unbind(2)
    if not strided:
        q, k, v = (x.contiguous() for x in (q, k, v))
    raw_g = torch.randn(1, num_tokens, H, D, device=DEVICE, dtype=DTYPE)
    raw_beta = _beta(num_tokens, strided)
    A_log, dt_bias = _gate_params()
    initial_state = (0.1 * torch.randn(3, H, D, D, device=DEVICE)).to(state_dtype)
    checkpoint_state = torch.zeros(3, H, D, D, device=DEVICE, dtype=state_dtype)

    out, final_state = xpu_kda.chunk_kda_with_fused_gate(
        q=q,
        k=k,
        v=v,
        raw_g=raw_g,
        raw_beta=raw_beta,
        A_log=A_log,
        g_bias=dt_bias,
        lower_bound=lower_bound,
        initial_state=initial_state,
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
        cu_seqlens=cu_seqlens,
        checkpoint_state=checkpoint_state,
        checkpoint_offsets=torch.tensor(offsets, dtype=torch.int32, device=DEVICE),
    )

    assert final_state is not None
    for n, (start, end) in enumerate(zip(starts, starts[1:])):
        state = initial_state[n].float()
        for t in range(start, end):
            o, state = _reference_step(
                state,
                q[0, t],
                k[0, t],
                v[0, t],
                raw_g[0, t],
                raw_beta[0, t],
                A_log,
                dt_bias,
                lower_bound,
            )
            _close(out[0, t], o)
            if offsets[n] and t - start + 1 == offsets[n]:
                _close(checkpoint_state[n], state)
        _close(final_state[n], state)


def _state_pool(num_slots: int, state_dtype: torch.dtype) -> torch.Tensor:
    return (0.1 * torch.randn(num_slots, H, D, D, device=DEVICE)).to(state_dtype)


@pytest.mark.parametrize("state_dtype", [torch.float32, DTYPE])
@pytest.mark.parametrize("lower_bound", [None, -5.0])
@pytest.mark.parametrize("num_spec", [0, 2])
@torch.inference_mode()
def test_fused_recurrent_kda(state_dtype, lower_bound, num_spec) -> None:
    _require("xpu_kda_recurrent_available")
    from vllm.models.kimi_k3.xpu.ops import kda as xpu_kda

    torch.manual_seed(0)
    num_seqs, seq_len = 5, 1 + num_spec
    num_tokens = num_seqs * seq_len
    cu_seqlens = torch.arange(
        0, num_tokens + 1, seq_len, dtype=torch.int32, device=DEVICE
    )
    slots = (torch.randperm(32, device=DEVICE)[:num_tokens] + 1).to(torch.int32)
    state_indices = slots.view(num_seqs, seq_len) if num_spec else slots
    num_accepted_tokens = (
        torch.randint(1, seq_len + 1, (num_seqs,), dtype=torch.int32, device=DEVICE)
        if num_spec
        else None
    )
    q, k, v = torch.randn(3, 1, num_tokens, H, D, device=DEVICE, dtype=DTYPE)
    raw_g = torch.randn(1, num_tokens, H, D, device=DEVICE, dtype=DTYPE)
    raw_beta = _beta(num_tokens, strided=True)
    A_log, dt_bias = _gate_params()
    pool = _state_pool(40, state_dtype)
    initial_pool = pool.clone()

    out, _ = xpu_kda.fused_recurrent_kda(
        q=q,
        k=k,
        v=v,
        raw_g=raw_g,
        raw_beta=raw_beta,
        A_log=A_log,
        dt_bias=dt_bias,
        lower_bound=lower_bound,
        initial_state=pool,
        cu_seqlens=cu_seqlens,
        ssm_state_indices=state_indices,
        num_accepted_tokens=num_accepted_tokens,
    )

    indices = state_indices.view(num_seqs, seq_len).tolist()
    accepted = num_accepted_tokens.tolist() if num_spec else [1] * num_seqs
    for n in range(num_seqs):
        # Spec decode resumes from the last accepted token's slot and stores
        # the state after each token in that token's slot.
        state = initial_pool[indices[n][accepted[n] - 1]].float()
        for i in range(seq_len):
            t = n * seq_len + i
            o, state = _reference_step(
                state,
                q[0, t],
                k[0, t],
                v[0, t],
                raw_g[0, t],
                raw_beta[0, t],
                A_log,
                dt_bias,
                lower_bound,
            )
            _close(out[0, t], o)
            _close(pool[indices[n][i]], state)


@pytest.mark.parametrize("lower_bound", [None, -5.0])
@torch.inference_mode()
def test_fused_recurrent_kda_packed_decode(lower_bound) -> None:
    _require("xpu_kda_recurrent_available")
    from vllm.models.kimi_k3.xpu.ops import kda as xpu_kda

    torch.manual_seed(0)
    num_tokens = 6
    # Post-conv QKV is a row-strided view of a wider buffer.
    mixed_qkv = torch.randn(num_tokens, 3 * H * D + 64, device=DEVICE, dtype=DTYPE)[
        :, : 3 * H * D
    ]
    raw_g = torch.randn(1, num_tokens, H, D, device=DEVICE, dtype=DTYPE)
    raw_beta = _beta(num_tokens, strided=True)
    A_log, dt_bias = _gate_params()
    slots = (torch.randperm(16, device=DEVICE)[:num_tokens] + 1).to(torch.int32)
    pool = _state_pool(20, torch.float32)
    initial_pool = pool.clone()

    out, _ = xpu_kda.fused_recurrent_kda_packed_decode(
        mixed_qkv=mixed_qkv,
        raw_g=raw_g,
        raw_beta=raw_beta,
        A_log=A_log,
        dt_bias=dt_bias,
        lower_bound=lower_bound,
        initial_state=pool,
        state_indices=slots,
    )

    q, k, v = mixed_qkv.unflatten(-1, (3, H, D)).unbind(1)
    for t, slot in enumerate(slots.tolist()):
        o, state = _reference_step(
            initial_pool[slot],
            q[t],
            k[t],
            v[t],
            raw_g[0, t],
            raw_beta[0, t],
            A_log,
            dt_bias,
            lower_bound,
        )
        _close(out[0, t], o)
        _close(pool[slot], state)


@torch.inference_mode()
def test_fused_rms_norm_gated_xpu(default_vllm_config) -> None:
    if not current_platform.is_xpu() or not hasattr(
        torch.ops._C, "fused_rms_norm_gated"
    ):
        pytest.skip("Requires XPU and the SYCL fused_rms_norm_gated op")
    from vllm.third_party.flash_linear_attention.ops.kda import FusedRMSNormGated

    torch.manual_seed(0)
    num_tokens = 9
    norm = FusedRMSNormGated(D, activation="sigmoid", device=DEVICE, dtype=DTYPE)
    norm.weight.data.normal_(1.0, 0.1)
    x = torch.randn(1, num_tokens, H, D, device=DEVICE, dtype=DTYPE)
    # The model's output gate is a row-strided slice of its projection.
    g = torch.randn(num_tokens, H * D + 16, device=DEVICE, dtype=DTYPE)[:, : H * D]
    g = g.unflatten(-1, (H, D))
    _close(norm.forward_xpu(x, g), norm.forward_native(x, g))
