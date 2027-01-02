# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mamba2 CPU ops, called with the layouts MambaMixer2 uses: x/B/C/dt are
strided views of one in_proj output and the conv state is in the SD layout."""

import pytest
import torch
import torch.nn.functional as F

import vllm._cpu_ops as ops
from vllm.model_executor.layers.mamba.ops.cpu import causal_conv1d as cpu_conv
from vllm.model_executor.layers.mamba.ops.cpu import mamba_ssm as cpu_ssm
from vllm.model_executor.layers.mamba.ops.ssd_combined import (
    mamba_chunk_scan_combined_varlen,
)
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_random_seed
from vllm.v1.attention.backends.mamba2_attn import compute_varlen_chunk_metadata

if not current_platform.is_cpu():
    pytest.skip("skipping CPU-only tests", allow_module_level=True)

requires_cpp_conv = pytest.mark.skipif(
    not cpu_conv._HAS_CPP_CONV,
    reason="C++ causal_conv1d requires AVX-512BF16 or Arm BF16 support",
)
requires_ssd_kernel = pytest.mark.skipif(
    not cpu_ssm._HAS_SSD_KERNEL,
    reason="The chunked SSD kernel requires AMX-BF16",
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
@pytest.mark.parametrize("column_view_indices", [False, True])
@torch.inference_mode()
def test_conv_fn_dispatch_matches_reference(
    monkeypatch, seq_lens, has_bias, column_view_indices
):
    """The C++ prefill conv matches the torch reference for varlen batches with
    and without prior state, and only touches the indexed slots. With spec
    decode the prefill slot indices are a strided column of the state table."""
    set_random_seed(0)
    num_tokens = sum(seq_lens)
    x = _projection(num_tokens, CONV_DIM)
    weight = torch.randn(CONV_DIM, WIDTH, dtype=torch.bfloat16)
    bias = torch.randn(CONV_DIM, dtype=torch.bfloat16) if has_bias else None
    query_start_loc = torch.tensor(
        [0, *torch.tensor(seq_lens).cumsum(0).tolist()], dtype=torch.int32
    )
    cache_indices = torch.tensor([6, 2, 4][: len(seq_lens)], dtype=torch.int32)
    if column_view_indices:
        cache_indices = torch.stack([cache_indices, cache_indices + 1], dim=1)[:, 0]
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


@requires_cpp_conv
@torch.inference_mode()
def test_conv_update_dispatch_sees_reloaded_weight():
    """A weight reload writes through `.data` in place; the next call must use
    the new weight, not a previously packed copy."""
    set_random_seed(0)
    weight = torch.randn(CONV_DIM, WIDTH, dtype=torch.bfloat16)
    indices = torch.tensor([[5], [1]], dtype=torch.int32)
    state = _sd_conv_state(NUM_SLOTS, CONV_DIM)
    x = _projection(2, CONV_DIM)
    cpu_conv.causal_conv1d_update_cpu_dispatch(
        x, state.clone(), weight, None, "silu", conv_state_indices=indices
    )

    weight.data.copy_(torch.randn(CONV_DIM, WIDTH, dtype=torch.bfloat16))
    out_ref = cpu_conv.causal_conv1d_update_cpu(
        x, state.clone(), weight, None, "silu", conv_state_indices=indices
    )
    out_cpp = cpu_conv.causal_conv1d_update_cpu_dispatch(
        x, state.clone(), weight, None, "silu", conv_state_indices=indices
    )

    torch.testing.assert_close(out_cpp, out_ref, atol=2e-2, rtol=2e-2)


@requires_cpp_conv
@torch.inference_mode()
def test_conv_fn_dispatch_skips_pad_slots(monkeypatch):
    """A padded prefill row stays on the C++ kernel, touches no state, and the
    real rows match the reference; has_initial_state may be omitted."""
    set_random_seed(0)
    seq_lens = [37, 5, 64]
    x = _projection(sum(seq_lens), CONV_DIM)
    weight = torch.randn(CONV_DIM, WIDTH, dtype=torch.bfloat16)
    bias = torch.randn(CONV_DIM, dtype=torch.bfloat16)
    query_start_loc = torch.tensor([0, 37, 42, 106], dtype=torch.int32)
    pad = -1
    padded = torch.tensor([6, pad, 4], dtype=torch.int32)
    real = torch.tensor([6, 4], dtype=torch.int32)
    real_rows = torch.cat([torch.arange(0, 37), torch.arange(42, 106)])
    state_ref = _sd_conv_state(NUM_SLOTS, CONV_DIM)
    state_cpp = state_ref.transpose(-1, -2).clone().transpose(-1, -2)

    ref_x = torch.cat([x[:37], x[42:]])
    out_ref = cpu_conv.causal_conv1d_fn_cpu(
        ref_x.transpose(0, 1),
        weight,
        bias,
        state_ref,
        torch.tensor([0, 37, 101], dtype=torch.int32),
        real,
        None,
        "silu",
    )
    calls = _count_calls(monkeypatch, "causal_conv1d_fwd_cpu")
    out_cpp = cpu_conv.causal_conv1d_fn_cpu_dispatch(
        x.transpose(0, 1),
        weight,
        bias,
        state_cpp,
        query_start_loc,
        padded,
        None,
        "silu",
        pad_slot_id=pad,
    )

    assert calls[0] == 1
    torch.testing.assert_close(out_cpp[:, real_rows], out_ref, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(state_cpp, state_ref, atol=0, rtol=0)


@requires_cpp_conv
@torch.inference_mode()
def test_conv_update_dispatch_skips_null_block(monkeypatch):
    """A decode row on the null block stays on the C++ kernel, leaves that
    block's state untouched, and the other rows match the reference."""
    set_random_seed(0)
    weight = torch.randn(CONV_DIM, WIDTH, dtype=torch.bfloat16)
    bias = torch.randn(CONV_DIM, dtype=torch.bfloat16)
    indices = torch.tensor([[5], [0], [3]], dtype=torch.int32)
    state_ref = _sd_conv_state(NUM_SLOTS, CONV_DIM)
    state_cpp = state_ref.transpose(-1, -2).clone().transpose(-1, -2)
    x = _projection(3, CONV_DIM)
    calls = _count_calls(monkeypatch, "causal_conv1d_update_cpu")

    out_ref = cpu_conv.causal_conv1d_update_cpu(
        x, state_ref, weight, bias, "silu", conv_state_indices=indices
    )
    out_cpp = cpu_conv.causal_conv1d_update_cpu_dispatch(
        x, state_cpp, weight, bias, "silu", conv_state_indices=indices
    )

    assert calls[0] == 1
    torch.testing.assert_close(out_cpp[[0, 2]], out_ref[[0, 2]], atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(state_cpp, state_ref, atol=0, rtol=0)


NHEADS, NGROUPS, HEADDIM, DSTATE = 8, 2, 64, 128
CHUNK_SIZE = 128


def _ssd_inputs(num_tokens: int):
    """x/B/C/dt as strided views of one projection, like MambaMixer2."""
    widths = [NHEADS * HEADDIM, NGROUPS * DSTATE, NGROUPS * DSTATE, NHEADS]
    proj = torch.randn(num_tokens, sum(widths) + 16, dtype=torch.bfloat16)
    x, B, C, dt = torch.split(proj[:, : sum(widths)], widths, dim=-1)
    return (
        x.view(num_tokens, NHEADS, HEADDIM),
        B.view(num_tokens, NGROUPS, DSTATE),
        C.view(num_tokens, NGROUPS, DSTATE),
        dt,
    )


def _ssd_reference(x, dt, A, B, C, D, dt_bias, init, cu_seqlens, chunk_ends):
    """Per-token fp32 recurrence. Returns the output, the final state of each
    sequence, and the state after each token listed in chunk_ends."""
    heads_per_group = NHEADS // NGROUPS
    xf, Bf, Cf = x.float(), B.float(), C.float()
    dtf = F.softplus(dt.float() + dt_bias.float())
    out = torch.empty(x.shape, dtype=torch.float32)
    finals, chunk_states = [], {}
    for b in range(cu_seqlens.numel() - 1):
        state = init[b].float().clone()
        for t in range(int(cu_seqlens[b]), int(cu_seqlens[b + 1])):
            Bh = Bf[t].repeat_interleave(heads_per_group, 0)
            Ch = Cf[t].repeat_interleave(heads_per_group, 0)
            dA = torch.exp(A * dtf[t])
            state = (
                state * dA[:, None, None]
                + (dtf[t, :, None] * xf[t])[:, :, None] * Bh[:, None, :]
            )
            out[t] = (state * Ch[:, None, :]).sum(-1) + D.float()[:, None] * xf[t]
            if t + 1 in chunk_ends:
                chunk_states[t + 1] = state.clone()
        finals.append(state)
    return out, torch.stack(finals), chunk_states


def _run_ssd(seq_lens, init, state_dtype, return_intermediate_states, indices=None):
    num_tokens = sum(seq_lens)
    x, B, C, dt = _ssd_inputs(num_tokens)
    A = -torch.rand(NHEADS) * 2 - 0.1
    D = torch.randn(NHEADS, dtype=torch.bfloat16)
    dt_bias = torch.randn(NHEADS, dtype=torch.bfloat16) * 0.5 - 2
    cu_seqlens = torch.tensor([0, *torch.tensor(seq_lens).cumsum(0)], dtype=torch.int32)
    cu_chunk, last_chunk, seq_idx = compute_varlen_chunk_metadata(
        cu_seqlens, CHUNK_SIZE
    )
    # A padded cache: slot stride is larger than one state.
    cache = torch.zeros(10, NHEADS * HEADDIM * DSTATE + 64, dtype=state_dtype)
    ssm_state = cache[:, : NHEADS * HEADDIM * DSTATE].view(10, NHEADS, HEADDIM, DSTATE)
    if indices is None:
        indices = torch.tensor([7, 2, 5, 9][: len(seq_lens)], dtype=torch.int32)
    out = torch.empty(num_tokens, NHEADS, HEADDIM, dtype=torch.bfloat16)
    chunk_states = mamba_chunk_scan_combined_varlen(
        x,
        dt,
        A,
        B,
        C,
        CHUNK_SIZE,
        out=out,
        D=D,
        dt_bias=dt_bias,
        seq_idx=seq_idx,
        cu_seqlens=cu_seqlens,
        cu_chunk_seqlens=cu_chunk,
        last_chunk_indices=last_chunk,
        initial_states=None if init is None else init.to(state_dtype),
        return_intermediate_states=return_intermediate_states,
        dt_softplus=True,
        state_dtype=state_dtype,
        final_states_out=None if return_intermediate_states else ssm_state,
        final_state_indices=None if return_intermediate_states else indices,
    )
    init_ref = (
        torch.zeros(len(seq_lens), NHEADS, HEADDIM, DSTATE)
        if init is None
        else init.to(state_dtype)
    )
    ref = _ssd_reference(
        x, dt, A, B, C, D, dt_bias, init_ref, cu_seqlens, set(cu_chunk[1:].tolist())
    )
    return out, chunk_states, ssm_state, indices, cu_chunk, ref, cache


@requires_ssd_kernel
@pytest.mark.parametrize("bad_slot", [-1, 10])
@torch.inference_mode()
def test_ssd_kernel_rejects_out_of_range_slot(bad_slot):
    """A bad final-state slot raises instead of writing outside the cache."""
    set_random_seed(0)
    with pytest.raises(RuntimeError, match="out of range"):
        _run_ssd(
            [40, 9],
            None,
            torch.float32,
            False,
            indices=torch.tensor([7, bad_slot], dtype=torch.int32),
        )


def _assert_close_rel(actual, expected, rel):
    err = (actual.float() - expected).abs().max().item()
    scale = expected.abs().max().item()
    assert err <= rel * scale, f"max err {err:.3e} vs scale {scale:.3e}"


@requires_ssd_kernel
@pytest.mark.parametrize("seq_lens", [[1], [37], [128, 129], [300, 5, 256]])
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("with_init", [False, True])
@torch.inference_mode()
def test_ssd_kernel_matches_recurrence(monkeypatch, seq_lens, state_dtype, with_init):
    """The chunked SSD kernel matches the per-token recurrence, writes each
    final state into its (padded) cache slot, and leaves other slots alone."""
    set_random_seed(0)
    calls = _count_calls(monkeypatch, "mamba_chunk_scan_fwd_ssd_cpu")
    init = (
        torch.randn(len(seq_lens), NHEADS, HEADDIM, DSTATE) * 0.5 if with_init else None
    )
    out, returned, ssm_state, indices, _, ref, cache = _run_ssd(
        seq_lens, init, state_dtype, return_intermediate_states=False
    )
    out_ref, finals_ref, _ = ref

    assert calls[0] == 1
    assert returned is None
    _assert_close_rel(out, out_ref, 1e-2)
    _assert_close_rel(ssm_state[indices.long()], finals_ref, 1e-2)
    untouched = torch.ones(cache.shape[0], dtype=torch.bool)
    untouched[indices.long()] = False
    assert not cache[untouched].any()
    assert not cache[:, NHEADS * HEADDIM * DSTATE :].any()


@requires_ssd_kernel
@pytest.mark.parametrize("seq_lens", [[300], [130, 37]])
@torch.inference_mode()
def test_ssd_kernel_returns_chunk_states(monkeypatch, seq_lens):
    """With return_intermediate_states, the kernel returns the state at every
    chunk end, as align-mode prefix caching expects."""
    set_random_seed(0)
    calls = _count_calls(monkeypatch, "mamba_chunk_scan_fwd_ssd_cpu")
    init = torch.randn(len(seq_lens), NHEADS, HEADDIM, DSTATE) * 0.5
    out, chunk_states, _, _, cu_chunk, ref, _ = _run_ssd(
        seq_lens, init, torch.float32, return_intermediate_states=True
    )
    out_ref, _, chunk_states_ref = ref

    assert calls[0] == 1
    _assert_close_rel(out, out_ref, 1e-2)
    assert chunk_states.shape[0] == cu_chunk.numel() - 1
    for c, end in enumerate(cu_chunk[1:].tolist()):
        _assert_close_rel(chunk_states[c], chunk_states_ref[end], 1e-2)


def _ssu_reference(state, x, dt, A, B, C, D, dt_bias):
    """One decode step for one sequence: returns (new_state, out)."""
    heads_per_group = NHEADS // NGROUPS
    dtf = F.softplus(dt.float() + dt_bias.float())
    dA = torch.exp(A * dtf)
    Bh = B.float().repeat_interleave(heads_per_group, 0)
    Ch = C.float().repeat_interleave(heads_per_group, 0)
    new_state = (
        state.float() * dA[:, None, None]
        + (dtf[:, None] * x.float())[:, :, None] * Bh[:, None, :]
    )
    out = (new_state * Ch[:, None, :]).sum(-1) + D.float()[:, None] * x.float()
    return new_state, out


def _ssu_call(state, x, dt, A, B, C, D, dt_bias, out, **kwargs):
    # The argument layout MambaMixer2 passes for decode.
    ops.selective_state_update_cpu(
        state,
        x,
        dt[:, :, None].expand(-1, -1, HEADDIM),
        A[:, None, None].expand(-1, HEADDIM, DSTATE),
        B,
        C,
        D[:, None].expand(-1, HEADDIM),
        None,
        dt_bias[:, None].expand(-1, HEADDIM),
        True,
        kwargs.get("state_batch_indices"),
        kwargs.get("dst_state_batch_indices"),
        0,
        out,
        kwargs.get("num_accepted_tokens"),
        kwargs.get("cu_seqlens"),
    )


def _ssu_params():
    A = -torch.rand(NHEADS) * 2 - 0.1
    D = torch.randn(NHEADS, dtype=torch.bfloat16)
    dt_bias = torch.randn(NHEADS, dtype=torch.bfloat16) * 0.5 - 2
    return A, D, dt_bias


@pytest.mark.parametrize("batch", [1, 5])
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@torch.inference_mode()
def test_ssu_decode_matches_reference(batch, state_dtype):
    """Decode reads each sequence's slot, writes the updated state to its
    destination slot, and skips rows whose slot is the null block."""
    set_random_seed(0)
    x, B, C, dt = _ssd_inputs(batch)
    A, D, dt_bias = _ssu_params()
    state = torch.randn(12, NHEADS, HEADDIM, DSTATE).to(state_dtype)
    src = torch.tensor([3, 0, 6, 8, 10][:batch], dtype=torch.int32)
    dst = torch.tensor([4, 0, 6, 9, 11][:batch], dtype=torch.int32)
    expected_state = state.clone().float()
    out = torch.zeros(batch, NHEADS, HEADDIM, dtype=torch.bfloat16)
    expected_out = torch.zeros(batch, NHEADS, HEADDIM)
    for b in range(batch):
        if src[b] == 0:
            continue
        new_state, o = _ssu_reference(
            state[src[b]], x[b], dt[b], A, B[b], C[b], D, dt_bias
        )
        expected_state[src[b]] = new_state
        expected_state[dst[b]] = new_state
        expected_out[b] = o

    _ssu_call(
        state,
        x,
        dt,
        A,
        B,
        C,
        D,
        dt_bias,
        out,
        state_batch_indices=src,
        dst_state_batch_indices=dst,
    )

    # out is bf16; the state keeps fp32 precision when stored in fp32.
    _assert_close_rel(out, expected_out, 1e-2)
    _assert_close_rel(
        state, expected_state, 2e-3 if state_dtype == torch.float32 else 1e-2
    )


@torch.inference_mode()
def test_ssu_spec_decode_writes_each_token_state():
    """With num_accepted_tokens, every token's state lands in its own slot."""
    set_random_seed(0)
    batch, tokens = 2, 3
    x, B, C, dt = _ssd_inputs(batch * tokens)
    A, D, dt_bias = _ssu_params()
    state = torch.randn(12, NHEADS, HEADDIM, DSTATE)
    src = torch.tensor([1, 2], dtype=torch.int32)
    dst = torch.tensor([[5, 6, 7], [8, 9, 10]], dtype=torch.int32)
    expected_state = state.clone()
    expected_out = torch.empty(batch * tokens, NHEADS, HEADDIM)
    for b in range(batch):
        s = state[src[b]]
        for t in range(tokens):
            i = b * tokens + t
            s, expected_out[i] = _ssu_reference(
                s, x[i], dt[i], A, B[i], C[i], D, dt_bias
            )
            expected_state[dst[b, t]] = s
        expected_state[src[b]] = s
    out = torch.empty(batch * tokens, NHEADS, HEADDIM, dtype=torch.bfloat16)

    _ssu_call(
        state,
        x,
        dt,
        A,
        B,
        C,
        D,
        dt_bias,
        out,
        state_batch_indices=src,
        dst_state_batch_indices=dst,
        num_accepted_tokens=torch.tensor([tokens, tokens], dtype=torch.int32),
        cu_seqlens=torch.tensor([0, tokens, 2 * tokens], dtype=torch.int32),
    )

    _assert_close_rel(out, expected_out, 1e-2)
    _assert_close_rel(state, expected_state, 2e-3)


@torch.inference_mode()
def test_ssu_spec_decode_ragged_and_2d_indices():
    """Ragged spec-decode sequences honor 2D state_batch_indices (indexed by
    num_accepted_tokens - 1) and both 2D and packed 1D dst_state_batch_indices."""
    set_random_seed(0)
    seq_lens = [3, 1]
    total_tokens = sum(seq_lens)
    x, B, C, dt = _ssd_inputs(total_tokens)
    A, D, dt_bias = _ssu_params()
    state = torch.randn(12, NHEADS, HEADDIM, DSTATE)
    num_accepted = torch.tensor([2, 1], dtype=torch.int32)
    src = torch.tensor([[0, 1, 0], [2, 0, 0]], dtype=torch.int32)
    dst_2d = torch.tensor([[5, 6, 7], [8, 0, 0]], dtype=torch.int32)
    cu_seqlens = torch.tensor([0, 3, 4], dtype=torch.int32)

    expected_state = state.clone()
    expected_out = torch.empty(total_tokens, NHEADS, HEADDIM)
    init_slots = [1, 2]
    for b, slen in enumerate(seq_lens):
        s = state[init_slots[b]]
        bos = int(cu_seqlens[b])
        for t in range(slen):
            s, expected_out[bos + t] = _ssu_reference(
                s, x[bos + t], dt[bos + t], A, B[bos + t], C[bos + t], D, dt_bias
            )
            expected_state[dst_2d[b, t]] = s
        expected_state[init_slots[b]] = s

    out_2d = torch.empty(total_tokens, NHEADS, HEADDIM, dtype=torch.bfloat16)
    state_2d = state.clone()
    _ssu_call(
        state_2d,
        x,
        dt,
        A,
        B,
        C,
        D,
        dt_bias,
        out_2d,
        state_batch_indices=src,
        dst_state_batch_indices=dst_2d,
        num_accepted_tokens=num_accepted,
        cu_seqlens=cu_seqlens,
    )
    _assert_close_rel(out_2d, expected_out, 1e-2)
    _assert_close_rel(state_2d, expected_state, 2e-3)

    dst_1d = torch.tensor([5, 6, 7, 8], dtype=torch.int32)
    out_1d = torch.empty(total_tokens, NHEADS, HEADDIM, dtype=torch.bfloat16)
    state_1d = state.clone()
    _ssu_call(
        state_1d,
        x,
        dt,
        A,
        B,
        C,
        D,
        dt_bias,
        out_1d,
        state_batch_indices=src,
        dst_state_batch_indices=dst_1d,
        num_accepted_tokens=num_accepted,
        cu_seqlens=cu_seqlens,
    )
    _assert_close_rel(out_1d, expected_out, 1e-2)
    _assert_close_rel(state_1d, expected_state, 2e-3)


@torch.inference_mode()
def test_ssu_strided_state_copy_preserves_layout():
    """Copying updated rows across slots respects non-contiguous state dim-2
    strides without overflowing or corrupting adjacent heads."""
    set_random_seed(0)
    x, B, C, dt = _ssd_inputs(1)
    A, D, dt_bias = _ssu_params()
    base = torch.randn(4, HEADDIM, NHEADS, DSTATE)
    state = base.transpose(1, 2)  # (4, NHEADS, HEADDIM, DSTATE), stride(2) != DSTATE
    expected_state = state.clone()
    new_state, expected_out = _ssu_reference(
        state[1], x[0], dt[0], A, B[0], C[0], D, dt_bias
    )
    expected_state[1] = new_state
    expected_state[2] = new_state

    out = torch.empty(1, NHEADS, HEADDIM, dtype=torch.bfloat16)
    _ssu_call(
        state,
        x,
        dt,
        A,
        B,
        C,
        D,
        dt_bias,
        out,
        state_batch_indices=torch.tensor([1], dtype=torch.int32),
        dst_state_batch_indices=torch.tensor([2], dtype=torch.int32),
    )

    _assert_close_rel(out[0], expected_out, 1e-2)
    _assert_close_rel(state, expected_state, 2e-3)
