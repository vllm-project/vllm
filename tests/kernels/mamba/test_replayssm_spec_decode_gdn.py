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

import numpy as np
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


def _ring_state(state, d_cache, k_cache, g_cache, slot, ring, start, committed):
    """The checkpoint of `slot` advanced by its committed ring rows, in fp64."""
    S = state[slot].double()
    if committed:
        rows = [(start + j) % d_cache.shape[2] for j in range(committed)]
        G = g_cache[ring][:, rows].double()
        d = d_cache[ring][:, rows].double()
        k = k_cache[ring][:, rows].double().repeat_interleave(HV // H, 0)
        S = S * torch.exp(G[:, -1])[:, None, None] + torch.einsum(
            "hc,hcv,hck->hvk", torch.exp(G[:, -1:] - G), d, k
        )
    return S


def _rel(x, ref):
    return ((x.double() - ref).norm() / ref.norm()).item()


def _run_spec_decode(
    state_dtype, T, v_scale, *, extra_capacity=0, use_request_local_replay_ring=False
):
    """Worst relative errors of the outputs, the ring states and the
    materialized states over a run."""
    set_random_seed(0)
    device = current_platform.device_type
    ring_len = WINDOW + T + extra_capacity
    batch, num_slots, num_steps = 4, 10, 24
    scale = K**-0.5

    A_log = torch.linspace(-4.0, 1.0, HV, device=device)
    dt_bias = torch.randn(HV, device=device)
    state = (torch.randn(num_slots, HV, V, K, device=device) * v_scale).to(state_dtype)
    # The rings hold the state dtype, and anything past the committed rows.
    d_cache = torch.randn(num_slots, HV, ring_len, V, device=device).to(state_dtype)
    k_cache = torch.randn(num_slots, H, ring_len, K, device=device).to(state_dtype)
    g_cache = torch.randn(num_slots, HV, ring_len, device=device)
    num_trackers = batch if use_request_local_replay_ring else num_slots
    trackers = torch.zeros(num_trackers, 6, device=device, dtype=torch.int32)
    trackers[:, 0] = torch.randint(0, ring_len, (num_trackers,), device=device)
    ring_start, num_committed = trackers[:, 0], trackers[:, 1]
    # Rows 1, 3, 4 and 6 hold requests; the last row is CUDA-graph padding.
    slots = torch.tensor([3, 1, 6, 4, NULL_BLOCK_ID], device=device, dtype=torch.int32)
    if extra_capacity:
        # The live slot can be a strided first column of the state table.
        slots = torch.stack((slots, torch.zeros_like(slots)), dim=1)[:, 0]
        assert slots.stride(0) == 2
    requests = rings = slots
    if use_request_local_replay_ring:
        requests = slots.new_tensor([2, 0, 3, 1, -1])
        rings = slots.new_tensor([7, 5, 9, 8, NULL_BLOCK_ID])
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
            request_indices=requests if use_request_local_replay_ring else None,
            ring_block_indices=rings if use_request_local_replay_ring else None,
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
            req = int(requests[row])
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
                int(rings[row]),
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
        ring_start[requests[:batch]],
        num_committed[requests[:batch]],
        active,
        ring_tables=_cuda_i64_ptrs([slots, rings])
        if use_request_local_replay_ring
        else None,
        num_reqs=batch,
        state_dtype=state_dtype,
        ring_dtype=state_dtype,
        num_k_heads=H,
        num_v_heads=HV,
        head_k_dim=K,
        head_v_dim=V,
        ring_buffer_len=ring_len,
        logical_window=WINDOW,
    )
    untouched = [s for s in range(num_slots) if s not in dst_slots]
    assert state[untouched].equal(before[untouched])
    materialize_err = max(
        _rel(state[dst_slot], true_state[slot])
        for slot, dst_slot in zip(live.tolist(), dst_slots)
    )
    state_tol, out_tol = TOL[state_dtype]
    assert out_err < out_tol, f"outputs: {out_err:.2e}"
    assert state_err < state_tol, f"checkpoint and ring rows: {state_err:.2e}"
    assert materialize_err < state_tol, f"materialized states: {materialize_err:.2e}"


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA is required")
@pytest.mark.parametrize("T,extra_capacity", [(2, 0), (4, 0), (8, 0), (4, 4)])
@pytest.mark.parametrize(("state_dtype", "variant", "v_scale"), CASES)
def test_gdn_replayssm_spec_decode_matches_recurrence(
    monkeypatch, state_dtype, variant, v_scale, T, extra_capacity
):
    monkeypatch.setattr(
        gdn_replayssm, "gdn_replayssm_verify_variant", lambda *args: variant
    )
    _run_spec_decode(state_dtype, T, v_scale, extra_capacity=extra_capacity)


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA is required")
@pytest.mark.parametrize("state_dtype", [torch.bfloat16, torch.float32])
def test_request_replay_mtp3_matches_recurrence(state_dtype):
    _run_spec_decode(state_dtype, T=4, v_scale=1.0, use_request_local_replay_ring=True)


@pytest.mark.skipif(not current_platform.is_cuda(), reason="requires CUDA graphs")
def test_replay_indices_follow_batch_order_on_graph_replay():
    from vllm.model_executor.layers.mamba.abstract import ReplayIndices
    from vllm.v1.worker.replayssm_utils import ReplayRingContext

    opts = dict(device="cuda", dtype=torch.int32)
    mapping = torch.tensor([5, 2, 7, 3], **opts)
    indices = torch.zeros(2, 3, 8, **opts)
    mask = torch.tensor([True, False, True, False], device="cuda")
    context = ReplayRingContext(
        torch.zeros(8, 1, 2, **opts),
        {i: ReplayIndices(*views.unbind()) for i, views in enumerate(indices)},
    )
    blocks = torch.tensor([[13, 9, 4, 1], [3, 8, 2, 6]], **opts)
    tables = tuple(blocks.unsqueeze(-1).unbind())

    def stage():
        context.prepare(tables, mapping, 4, mask)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        stage()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        stage()
    mapping.copy_(torch.tensor([7, 3, 5, 2], **opts))
    mask.logical_not_()
    blocks.copy_(blocks.roll(1, 1))
    graph.replay()
    assert indices[:, 0, :2].tolist() == [[3, 2], [3, 2]]
    assert indices[:, 1, :2].tolist() == [[13, 4], [3, 2]]
    torch.testing.assert_close(indices[:, 2, :4], blocks)

    # The next graph replay has a padded verify row and a recycled request slot.
    mapping.copy_(torch.tensor([1, -1, 2, 0], **opts))
    graph.replay()
    assert indices[:, 0, :2].tolist() == [[-1, 0], [-1, 0]]
    assert indices[:, 1, :2].tolist() == [[0, 4], [0, 2]]
    assert indices[:, 2, 1].tolist() == [0, 0]


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA is required")
@torch.inference_mode()
def test_mixed_verify_compacts_ring_indices_but_publishes_in_batch_order(dist_init):
    from tests.kernels.mamba.test_gdn_forward_core_split import _request_ring_stack
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu.attn_utils import init_attn_backend
    from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers

    cfg, layers, kv, state, _ = _request_ring_stack(False, drafts=3)
    device = torch.device("cuda")
    groups, _, _ = init_attn_backend(kv, cfg, device)
    # A verify row, a prompt chunk, then a decode without drafts.
    batch = InputBatch.make_dummy(3, 9, InputBuffers(3, 9, device), is_prefill=True)
    batch.num_scheduled_tokens[:] = [4, 4, 1]
    batch.query_start_loc_np[:] = [0, 4, 8, 9]
    batch.query_start_loc.copy_(torch.from_numpy(batch.query_start_loc_np))
    batch.seq_lens_cpu_upper_bound[:] = torch.tensor([8, 4, 5])
    batch.seq_lens.copy_(batch.seq_lens_cpu_upper_bound)
    batch.is_prefilling_np[:] = [False, True, False]
    batch.num_draft_tokens_per_req = np.array([3, 0, 0], dtype=np.int32)
    batch.num_draft_tokens = 3
    tables = torch.tensor([[3, 5, 6], [7, 9, 11]], dtype=torch.int32, device=device)
    state.prepare_attn(
        batch,
        CUDAGraphMode.NONE,
        tuple(tables.unsqueeze(-1).unbind()),
        torch.zeros(2, 9, device=device, dtype=torch.int64),
        groups,
        kv,
    )
    indices = layers[0].replay_indices
    assert indices.request_slots[:2].tolist() == [0, 2]
    assert indices.ring_blocks[:2].tolist() == [7, 11]
    assert indices.batch_ring_blocks[:3].tolist() == [7, 9, 11]


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA is required")
@torch.inference_mode()
def test_request_replay_mtp3_publish(dist_init):
    from tests.kernels.mamba.test_gdn_forward_core_split import _request_ring_stack

    _, layers, _, state, spec = _request_ring_stack(True, drafts=3)
    ctx = state._mamba_ctx.replayssm
    tracker = layers[0].replay_counters
    ids = tracker.new_tensor
    # Both rows cross the block after two accepted tokens. Only the second
    # continues in another block, with a third accepted row still live.
    ctx.block_tables[0][:2, :2] = ids([[3, 4], [5, 6]])
    layers[0].replay_indices.batch_ring_blocks[:2] = ids([7, 9])
    tracker[:2] = ids([[0, 4], [0, 4]])
    expected = []
    for layer in layers:
        s = layer.kv_cache[1]
        d, k, g = layer.replay_rings
        for slot, ring in ((3, 7), (6, 9)):
            s[slot].normal_(0, 0.1)
            for buf in (d, k, g):
                buf[ring].normal_(0, 0.1)
        expected.append(
            (
                _ring_state(s, d, k, g, 3, 7, 0, 6),
                _ring_state(s, d, k, g, 6, 9, 0, 6),
                s[6].clone(),
            )
        )
    ctx.postprocess(
        idx_mapping=ids([1, 0]),
        query_metadata=ids([0, 4, 8]),
        query_metadata_is_cumulative=True,
        num_computed_tokens=ids([spec.block_size + 1, spec.block_size]),
        num_computed_is_post_step=True,
        num_accepted_tokens=ids([3, 2]),
        is_prefilling=torch.zeros(2, dtype=torch.bool, device="cuda"),
        live_cols=ids([1, 0]),
        num_reqs=2,
    )
    assert tracker[:2].tolist() == [[0, 7], [0, 0]]
    for layer, (in_place, snapshot, live) in zip(layers, expected, strict=True):
        s = layer.kv_cache[1]
        assert _rel(s[3], in_place) < TOL[s.dtype][0]
        assert _rel(s[5], snapshot) < TOL[s.dtype][0]
        assert s[6].equal(live)
