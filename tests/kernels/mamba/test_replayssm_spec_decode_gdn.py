# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Speculative decoding with the GDN ReplaySSM kernels.

`gdn_replayssm_verify` (the whole-tile and the fp32 kernel, at each launch
config) and `gdn_replayssm_materialize` are driven by the tracker transition of
`_postprocess_replayssm_kernel`. Over many verify steps with random acceptance,
every verified output, the checkpoint advanced by the committed ring rows and
every materialized prefix state must match an fp64 recurrence over the
accepted tokens.
"""

import pytest
import torch
import torch.nn.functional as F

from vllm.model_executor.layers.mamba.ops import gdn_replayssm
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_random_seed
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.worker.replayssm_utils import _cuda_i64_ptrs, _cuda_i64_slot_strides

H, HV, K, V = 2, 4, 128, 128
WINDOW = 16
# Relative error bounds against fp64 of the states and of the outputs. The
# whole-tile kernel reads q in fp16, so with an fp32 state its outputs (16-bit
# in serving) are not fp32-exact.
TOL = {
    torch.float32: (4e-6, 1e-3),
    torch.bfloat16: (2e-2, 2e-2),
    torch.float16: (3e-3, 3e-3),
}

# `gdn_replayssm_verify_variant` values: the whole-tile kernel at each block_v,
# and the fp32 kernel ("fp32", block_v, block_k, block_k_fold, num_stages).
CASES = [
    # Small fp32 values (v and the state at 1e-3) keep fp32 precision too.
    *(
        pytest.param(torch.float32, variant, v_scale, id=f"fp32-{name}-v{v_scale:g}")
        for name, variant in [
            ("tile32", ("tile", 32)),
            ("tile64", ("tile", 64)),
            ("fp32kernel64", ("fp32", 64, 8, 8, 3)),
            ("fp32kernel128", ("fp32", 128, 8, 8, 3)),
        ]
        for v_scale in (1.0, 1e-3)
    ),
    *(
        pytest.param(dtype, ("tile", block_v), 1.0, id=f"{name}-tile{block_v}")
        for name, dtype in [("bf16", torch.bfloat16), ("fp16", torch.float16)]
        for block_v in (32, 64, 128)
    ),
]


def _ref_inputs(mixed_qkv, a, b, A_log, dt_bias, scale):
    """fp64 normalized q (scaled) and k per value head, v, log-decay and beta."""
    x = mixed_qkv.double()
    q, k = x[:, : H * K].view(-1, H, K), x[:, H * K : 2 * H * K].view(-1, H, K)
    q = q * torch.rsqrt((q * q).sum(-1, keepdim=True) + 1e-6) * scale
    k = k * torch.rsqrt((k * k).sum(-1, keepdim=True) + 1e-6)
    q, k = q.repeat_interleave(HV // H, 1), k.repeat_interleave(HV // H, 1)
    g = -torch.exp(A_log.double()) * F.softplus(a.double() + dt_bias.double())
    return q, k, x[:, 2 * H * K :].view(-1, HV, V), g, torch.sigmoid(b.double())


def _step_ref(S, q, k, v, g, beta):
    """One token of the fp64 recurrence on `S` (HV, V, K)."""
    S = S * torch.exp(g)[:, None, None]
    d = beta[:, None] * (v - torch.einsum("hvk,hk->hv", S, k))
    S = S + d[:, :, None] * k[:, None, :]
    return S, torch.einsum("hvk,hk->hv", S, q)


def _ring_state(state, d_cache, k_cache, g_cache, slot, req, start, committed):
    """The checkpoint of `slot` advanced by its committed ring rows, in fp64."""
    S = state[slot].double()
    if committed:
        rows = [(start + j) % d_cache.shape[2] for j in range(committed)]
        G = g_cache[req][:, rows].double()
        d = d_cache[req][:, rows].double()
        k = k_cache[req][:, rows].double().repeat_interleave(HV // H, 0)
        S = S * torch.exp(G[:, -1])[:, None, None] + torch.einsum(
            "hc,hcv,hck->hvk", torch.exp(G[:, -1:] - G), d, k
        )
    return S


def _rel(x, ref):
    return ((x.double() - ref).norm() / ref.norm()).item()


def _run_spec_decode(state_dtype, T, v_scale):
    """Worst relative errors of the outputs, the ring states and the
    materialized states over a run."""
    set_random_seed(0)
    device = current_platform.device_type
    ring_len = WINDOW + T
    batch, num_slots, num_steps = 4, 10, 24
    scale = K**-0.5

    A_log = torch.linspace(-4.0, 1.0, HV, device=device)
    dt_bias = torch.randn(HV, device=device)
    state = (torch.randn(num_slots, HV, V, K, device=device) * v_scale).to(state_dtype)
    # The rings hold the state dtype, and anything past the committed rows.
    d_cache = torch.randn(num_slots, HV, ring_len, V, device=device).to(state_dtype)
    k_cache = torch.randn(num_slots, H, ring_len, K, device=device).to(state_dtype)
    g_cache = torch.randn(num_slots, HV, ring_len, device=device)
    # Request trackers have a non-unit slot stride.
    trackers = torch.zeros(num_slots, 6, device=device, dtype=torch.int32)
    trackers[:, 0] = torch.randint(0, ring_len, (num_slots,), device=device)
    ring_start, num_committed = trackers[:, 0], trackers[:, 1]
    # Rows 1, 3, 4 and 6 hold requests; the last row is CUDA-graph padding.
    slots = torch.tensor([3, 1, 6, 4, NULL_BLOCK_ID], device=device, dtype=torch.int32)
    requests = [2, 0, 3, 1]
    ring_indices = torch.tensor([*requests, -1], device=device)
    true_state = {s: state[s].double() for s in slots[:batch].tolist()}
    out_err = state_err = 0.0

    for _ in range(num_steps):
        seqlens = torch.randint(1, T + 1, (batch + 1,)).tolist()
        cu_seqlens = torch.tensor(
            [0, *torch.tensor(seqlens).cumsum(0).tolist()],
            device=device,
            dtype=torch.int32,
        )
        total = sum(seqlens)
        mixed_qkv = torch.randn(total, 2 * H * K + HV * V, device=device)
        mixed_qkv[:, 2 * H * K :] *= v_scale
        mixed_qkv = mixed_qkv.bfloat16()
        a = torch.randn(total, HV, device=device).bfloat16()
        b = torch.randn(total, HV, device=device).bfloat16()
        out = torch.full((total, HV, V), float("nan"), device=device)
        prev_start, prev_committed = ring_start.clone(), num_committed.clone()
        gdn_replayssm.gdn_replayssm_verify(
            mixed_qkv,
            a,
            b,
            A_log,
            dt_bias,
            state,
            d_cache,
            k_cache,
            g_cache,
            ring_start,
            num_committed,
            slots,
            cu_seqlens,
            out,
            ring_indices=ring_indices,
            max_query_len=T,
            logical_window=WINDOW,
            scale=scale,
        )
        assert out[int(cu_seqlens[batch]) :].eq(0).all(), "padded row must be zero"

        q, k, v, g, beta = _ref_inputs(mixed_qkv, a, b, A_log, dt_bias, scale)
        for row, slot in enumerate(slots[:batch].tolist()):
            bos, seqlen = int(cu_seqlens[row]), seqlens[row]
            accepted = int(torch.randint(1, seqlen + 1, ()))
            S = true_state[slot]
            for t in range(bos, bos + seqlen):
                S, y = _step_ref(S, q[t], k[t], v[t], g[t], beta[t])
                out_err = max(out_err, _rel(out[t], y))
                if t == bos + accepted - 1:
                    true_state[slot] = S
            # Tracker transition of _postprocess_replayssm_kernel.
            req = requests[row]
            if int(prev_committed[req]) + seqlen > WINDOW:
                ring_start[req] = (prev_start[req] + prev_committed[req]) % ring_len
                num_committed[req] = accepted
            else:
                num_committed[req] = prev_committed[req] + accepted
            S = _ring_state(
                state,
                d_cache,
                k_cache,
                g_cache,
                slot,
                req,
                int(ring_start[req]),
                int(num_committed[req]),
            )
            state_err = max(state_err, _rel(S, true_state[slot]))

    # Publishing a prefix snapshot replays the committed ring rows onto the
    # checkpoint in another slot; layer 0 has no work and must be skipped.
    live = slots[:batch].long()
    dst_slots = [2, 5, 7, 8]
    src = torch.full((2, 8), NULL_BLOCK_ID, device=device, dtype=torch.int32)
    dst = src.clone()
    src[1, :batch] = slots[:batch]
    dst[1, :batch] = torch.tensor(dst_slots, device=device)
    active = torch.full((8,), -1, device=device, dtype=torch.int32)
    active[:batch] = torch.arange(batch, device=device).flip(0)
    before = state.clone()
    tables = [
        (_cuda_i64_ptrs([t, t]), _cuda_i64_slot_strides([t, t]))
        for t in (state, d_cache, k_cache, g_cache)
    ]
    gdn_replayssm.gdn_replayssm_materialize(
        *tables[0],
        *tables[1],
        *tables[2],
        *tables[3],
        src,
        dst,
        ring_start[ring_indices[:batch]].contiguous(),
        num_committed[ring_indices[:batch]].contiguous(),
        active,
        ring_indices=ring_indices[:batch],
        num_reqs=batch,
        state_dtype=state_dtype,
        ring_dtype=state_dtype,
        num_k_heads=H,
        num_v_heads=HV,
        head_k_dim=K,
        head_v_dim=V,
        ring_buffer_len=ring_len,
    )
    untouched = [s for s in range(num_slots) if s not in dst_slots]
    assert state[untouched].equal(before[untouched])
    materialize_err = max(
        _rel(state[dst_slot], true_state[slot])
        for slot, dst_slot in zip(live.tolist(), dst_slots)
    )
    return out_err, state_err, materialize_err


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA is required")
@pytest.mark.parametrize("T", [2, 4, 8])
@pytest.mark.parametrize(("state_dtype", "variant", "v_scale"), CASES)
def test_gdn_replayssm_spec_decode_matches_recurrence(
    monkeypatch, state_dtype, variant, v_scale, T
):
    monkeypatch.setattr(
        gdn_replayssm, "gdn_replayssm_verify_variant", lambda *args: variant
    )
    out_err, state_err, materialize_err = _run_spec_decode(state_dtype, T, v_scale)
    state_tol, out_tol = TOL[state_dtype]
    assert out_err < out_tol, f"outputs: {out_err:.2e}"
    assert state_err < state_tol, f"checkpoint and ring rows: {state_err:.2e}"
    assert materialize_err < state_tol, f"materialized states: {materialize_err:.2e}"


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA is required")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_gdn_request_slots_survive_checkpoint_migration(dtype):
    """Keep accepted history across page migration, row reorder and ring wrap."""
    set_random_seed(42)
    device = current_platform.device_type
    pages = torch.tensor([6, 3, 0], dtype=torch.int32, device=device)
    requests = torch.tensor([0, 2, -1], device=device)
    order = [6, 0, 3]
    state = torch.randn(7, 1, 32, 32, device=device, dtype=dtype)
    detached = state.clone()
    rings = [
        torch.randn(7, 1, 20, 32, device=device, dtype=dtype),
        torch.randn(7, 1, 20, 32, device=device, dtype=dtype),
        torch.randn(7, 1, 20, device=device),
    ]
    trackers = torch.zeros(7, 2, device=device, dtype=torch.int32)
    # A reused request slot can contain arbitrary data past the committed rows.
    for ring, stale in zip(rings, (torch.nan, torch.inf, -torch.inf), strict=True):
        ring[6].fill_(stale)
    local = [t[order] for t in rings]
    bias = torch.zeros(1, device=device)
    cu = torch.tensor([0, 4, 6, 7], dtype=torch.int32, device=device)
    for step in range(24):
        if step == 3:
            # With pending history, only the checkpoint moves for request 0.
            for tensor in (state, detached, *rings, trackers):
                tensor[4].copy_(tensor[6])
            pages = torch.where(pages == 6, 4, pages)
            order[0] = 4
        if step % 2:
            pages[:2], requests[:2] = pages[:2].flip(0), requests[:2].flip(0)
        qkv = torch.randn(7, 96, device=device, dtype=torch.bfloat16)
        gate = torch.randn(7, 1, device=device, dtype=torch.bfloat16)
        outputs = []
        for pool, cache, counters, indices in (
            (state, rings, trackers, pages),
            (detached, local, trackers[order], requests),
        ):
            out = qkv.new_empty(7, 1, 32)
            gdn_replayssm.gdn_replayssm_verify(
                qkv,
                gate,
                gate,
                bias,
                bias,
                pool,
                *cache,
                counters[:, 0],
                counters[:, 1],
                torch.where(indices < 0, 1, pages),
                cu,
                out,
                max_query_len=4,
                logical_window=16,
                scale=32**-0.5,
                ring_indices=indices,
            )
            outputs.append(out)
        assert outputs[0].equal(outputs[1]) and outputs[1].isfinite().all()
        assert detached.equal(state)
        for a, b in zip(rings, local, strict=True):
            assert a[order].view(torch.uint8).equal(b.view(torch.uint8))
        for page, length in zip(pages[:2].tolist(), (4, 2), strict=True):
            start, count = trackers[page].tolist()
            if count + length > WINDOW:
                trackers[page, 0] = (start + count) % 20
                count = 0
            trackers[page, 1] = count + 1 + step % length
