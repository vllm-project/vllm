# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Focused tests for the ROCm Mistral 5 Gated DeltaProduct path."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from vllm.models.mistral.mistral5.amd import gdp
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_random_seed

needs_rocm = pytest.mark.skipif(
    not current_platform.is_rocm(), reason="requires ROCm Triton kernels"
)


@pytest.mark.parametrize("lower_bound", [None, -20.0])
def test_log_decay_fp32(lower_bound: float | None) -> None:
    logits = torch.tensor([[-15.0, 100.0], [1.0, 0.1]], dtype=torch.bfloat16)
    a_log = torch.tensor([0.3, 0.5])
    dt_bias = torch.tensor([-1.0, -0.5])
    expected = -a_log.exp() * F.softplus(logits.float() + dt_bias)
    if lower_bound is not None:
        expected = expected.clamp_min(lower_bound)
    torch.testing.assert_close(
        gdp.compute_log_decay(a_log, logits, dt_bias, lower_bound), expected
    )


@pytest.mark.parametrize("dim_first", [False, True])
def test_state_shape_with_mtp_history(
    monkeypatch: pytest.MonkeyPatch, dim_first: bool
) -> None:
    monkeypatch.setattr(gdp, "is_conv_state_dim_first", lambda: dim_first)
    config = SimpleNamespace(
        linear_num_key_heads=8,
        linear_num_value_heads=16,
        linear_key_head_dim=128,
        linear_value_head_dim=64,
        linear_num_householder=3,
        linear_conv_kernel_dim=4,
    )
    shape = gdp.MistralGDPAttention.state_shape(config, tp_size=4, num_spec=3)
    assert shape == ((1792, 6) if dim_first else (6, 1792), (4, 64, 128))
    cache = SimpleNamespace(mamba_cache_dtype="auto", mamba_ssm_cache_dtype="auto")
    assert gdp.MistralGDPAttention.state_dtype(torch.bfloat16, cache) == (
        torch.bfloat16,
        torch.float32,
    )


def _inputs(
    tokens: int, updates: int, qk_heads: int, v_heads: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    # Slices from a single projection give the non-dense token strides used
    # by the model. The real Mistral 5 key and value head dimensions are 128/64.
    device = "cuda"
    columns = [qk_heads * 128, qk_heads * updates * 128, v_heads * updates * 64]
    packed = torch.randn(tokens, sum(columns) + 32, dtype=torch.bfloat16, device=device)
    q, k, v, _ = packed.split([*columns, 32], dim=-1)
    logits = torch.randn(tokens, v_heads * (1 + updates), device=device)
    decay, beta = logits.split([v_heads, v_heads * updates], dim=-1)
    return (
        q.unflatten(-1, (qk_heads, 128)),
        k.unflatten(-1, (qk_heads, updates, 128)),
        v.unflatten(-1, (v_heads, updates, 64)),
        -0.4 * F.softplus(decay),
        beta.unflatten(-1, (v_heads, updates)).sigmoid(),
    )


def _reference_window(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Direct FP32 Householder recurrence, including each token's snapshot."""
    state = initial_state.float()
    if not q.size(0):
        return state.new_empty(0, *v.shape[1::2]), state.new_empty(0, *state.shape)
    heads_per_qk = v.size(1) // q.size(1)
    q, k = [
        (
            x.float() * (x.float().square().sum(-1, keepdim=True) + 1e-6).rsqrt()
        ).repeat_interleave(heads_per_qk, dim=1)
        for x in (q, k)
    ]
    outputs, states = [], []
    for t in range(q.size(0)):
        state = state * g[t, :, None, None].exp()
        for u in range(k.size(2)):
            key = k[t, :, u, None, :]
            residual = v[t, :, u].float() - (state * key).sum(-1)
            state = state + (residual * beta[t, :, u, None])[:, :, None] * key
        states.append(state)
        outputs.append((state * q[t, :, None, :]).sum(-1) * q.size(-1) ** -0.5)
    return torch.stack(outputs), torch.stack(states)


@needs_rocm
@pytest.mark.parametrize(("updates", "qk_heads"), [(1, 2), (3, 1), (3, 2)])
@torch.inference_mode()
def test_prefill_packed_householder(updates: int, qk_heads: int) -> None:
    # Includes an empty sequence and an expanded sequence crossing a FLA chunk.
    offsets = [0, 5, 5, 72]
    inputs = _inputs(offsets[-1], updates, qk_heads, v_heads=2)
    initial_state = 0.05 * torch.randn(3, 2, 64, 128, device="cuda")
    output, final = gdp.gated_delta_net_prefill(
        *inputs,
        initial_state,
        torch.tensor(offsets, device="cuda", dtype=torch.int32),
        query_lens_cpu=[1, 5, 0, 67, 0],
        first_prefill=1,
    )

    ref_output, ref_state = [], []
    for i, (start, end) in enumerate(zip(offsets, offsets[1:])):
        out, snapshots = _reference_window(
            *(x[start:end] for x in inputs), initial_state[i]
        )
        ref_output.append(out)
        ref_state.append(snapshots[-1] if end > start else initial_state[i])
    torch.testing.assert_close(
        output.float(), torch.cat(ref_output), atol=3e-3, rtol=2e-2
    )
    torch.testing.assert_close(final, torch.stack(ref_state), atol=5e-3, rtol=3e-2)


@needs_rocm
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("speculative", [False, True])
@torch.inference_mode()
def test_decode_updates_padded_pool(
    state_dtype: torch.dtype, speculative: bool
) -> None:
    offsets = [0, 3, 5, 5] if speculative else [0, 1, 2, 2]
    rows = [[1, 4, 5], [2, 3, 6], [0, 0, 0]] if speculative else [[1], [2], [0]]
    accepted = [2, 3, 1] if speculative else None
    tokens = offsets[-1] + 2
    inputs = _inputs(tokens, updates=3, qk_heads=1, v_heads=2)
    # Simulate page padding: the pool rows are separated by an unused interval.
    backing = 0.05 * torch.randn(16, 2, 64, 128, device="cuda", dtype=state_dtype)
    original = backing.clone()
    pool = backing[::2]
    output = gdp.gated_delta_net_decode(
        *inputs,
        pool,
        torch.tensor(rows, device="cuda", dtype=torch.int32),
        torch.tensor(offsets, device="cuda", dtype=torch.int32),
        None
        if accepted is None
        else torch.tensor(accepted, device="cuda", dtype=torch.int32),
    )

    expected = original.clone()
    expected_output = torch.zeros_like(output.float())
    for i, (start, end) in enumerate(zip(offsets, offsets[1:])):
        if start == end:
            continue
        read_slot = rows[i][0 if accepted is None else accepted[i] - 1]
        out, snapshots = _reference_window(
            *(x[start:end] for x in inputs), original[2 * read_slot]
        )
        expected_output[start:end] = out
        for j, snapshot in enumerate(snapshots):
            expected[2 * rows[i][j]] = snapshot.to(state_dtype)
    torch.testing.assert_close(output.float(), expected_output, atol=8e-4, rtol=4e-3)
    torch.testing.assert_close(backing, expected, atol=2e-3, rtol=1e-2)
    torch.testing.assert_close(backing[1::2], original[1::2], atol=0, rtol=0)
    torch.testing.assert_close(backing[0], original[0], atol=0, rtol=0)


@needs_rocm
@torch.inference_mode()
def test_decode_four_slot_history() -> None:
    """Ragged MTP3 must preserve every snapshot, including after rejection."""
    from vllm.platforms.rocm import get_cdna_version

    if get_cdna_version() != 4:
        pytest.skip("Four-slot decode requires CDNA 4")
    from vllm.models.mistral.mistral5.amd.gdp_decode import run_decode

    # Each live window starts at a different history offset. The last window is
    # empty. Two extra token rows should be zero even with graph-sized inputs.
    set_random_seed(42)
    device = current_platform.device_type
    starts = torch.tensor([0, 4, 5, 8, 10, 10], dtype=torch.int32, device=device)
    slots = torch.arange(1, 17, device=device, dtype=torch.int32).view(4, 4)
    slots = F.pad(slots, (0, 1, 0, 1))
    pool = 0.05 * torch.randn(34, 24, 64, 128, device=device)
    reference = pool.clone()
    for counts in ([4, 3, 2, 1, 1], [2, 1, 3, 2, 1]):
        accepted = torch.tensor(counts, device=device, dtype=torch.int32)
        inputs = _inputs(12, updates=3, qk_heads=24, v_heads=24)
        # The fifth column is never selected. Keeping it uses the general
        # expanded recurrence with the same inputs and padded state stride.
        expected = gdp.gated_delta_net_decode(
            *inputs, reference[::2], slots, starts, accepted
        )
        actual = run_decode(*inputs, pool[::2], slots[:, :4], starts, accepted)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(pool, reference, rtol=0, atol=0)
        assert torch.count_nonzero(actual[10:]) == 0

    # A live window without a source cannot read or update the state. The
    # expanded reference leaves these output rows unspecified.
    slots[:, 0].zero_()
    accepted.fill_(1)
    missing = run_decode(*inputs, pool[::2], slots[:, :4], starts, accepted)
    assert torch.count_nonzero(missing) == 0
    torch.testing.assert_close(pool, reference, rtol=0, atol=0)
