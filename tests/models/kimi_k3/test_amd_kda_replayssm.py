# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi-K3 KDA ReplaySSM on ROCm: a ring verify plus a fold commit must equal
the full-state speculative path (one state slot per draft position).

* the fold replays a ring like the sequential recurrence (fp64 reference),
  across layers with packed (fractional-pitch) state slots, a request map and
  the align-mode block-boundary snapshot;
* `fused_recurrent_kda(..., ring=...)` returns the full-state path's outputs
  bit for bit and leaves the state alone;
* several verify + commit steps with random acceptance (conv state included)
  track the full-state path.
"""

from types import SimpleNamespace

import pytest
import torch

from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_rocm(), reason="ROCm Kimi-K3 KDA ReplaySSM"
)

HEAD_DIM = 128
CONV_WIDTH = 4
GATE_LOWER_BOUND = -5.0
DTYPE = torch.bfloat16


def _fold_reference(state, kd, v, beta, n):
    """State [H, V, K]; kd [H, Q, 2K]; v [H, Q, V]; beta [H, Q] -> the state
    after the first n positions (fp64)."""
    s = state.double().clone()
    k, decay = kd[..., :HEAD_DIM].double(), kd[..., HEAD_DIM:].double()
    for t in range(n):
        s = s * decay[:, t, None, :]
        u = (v[:, t].double() - torch.einsum("hvk,hk->hv", s, k[:, t])) * beta[
            :, t, None
        ].double()
        s = s + u[:, :, None] * k[:, t, None, :]
    return s


def _random_ring(ring, gen):
    from torch.nn.functional import normalize

    k = normalize(torch.randn(ring.kd[..., :HEAD_DIM].shape, generator=gen), dim=-1)
    decay = torch.rand(k.shape, generator=gen) * 0.5 + 0.5
    ring.kd.copy_(torch.cat([k, decay], dim=-1))
    ring.v.copy_(torch.randn(ring.v.shape, generator=gen) * 0.5)
    ring.beta.copy_(torch.rand(ring.beta.shape, generator=gen))


def _packed_states(num_layers, num_slots, num_heads, gen, pad=96):
    """Per-layer [slots, H, V, K] fp32 views with a slot pitch that is not a
    multiple of a state row (the packed DSA block layout)."""
    inner = num_heads * HEAD_DIM * HEAD_DIM
    pitch = inner + pad
    buf = torch.randn(num_layers, num_slots * pitch, generator=gen) * 0.1
    buf = buf.cuda()
    return [
        torch.as_strided(
            buf[layer],
            (num_slots, num_heads, HEAD_DIM, HEAD_DIM),
            (pitch, HEAD_DIM * HEAD_DIM, HEAD_DIM, 1),
        )
        for layer in range(num_layers)
    ]


def _conv_state(num_slots, dim, num_spec, gen):
    """The SD conv cache [slots, W - 1 + num_spec, dim] (the layer passes its
    transposed view)."""
    return (
        torch.randn(num_slots, CONV_WIDTH - 1 + num_spec, dim, generator=gen) * 0.5
    ).to(device="cuda", dtype=DTYPE)


def _layer(conv_sd, state, ring):
    return SimpleNamespace(kv_cache=(conv_sd, state), replayssm_ring=ring)


@pytest.mark.parametrize("align", [False, True])
def test_fold_matches_sequential_reference(align):
    from vllm.models.kimi_k3.amd.ops.kda_replayssm import (
        KDAReplaySSMCommitContext,
        KDAReplaySSMRing,
    )

    gen = torch.Generator().manual_seed(0)
    num_layers, num_heads, num_spec, num_slots, batch = 3, 4, 7, 28, 5
    q = num_spec + 1
    dim = 3 * num_heads * HEAD_DIM
    states = _packed_states(num_layers, num_slots, num_heads, gen)
    convs = [_conv_state(num_slots, dim, num_spec, gen) for _ in range(num_layers)]
    rings = []
    for _ in range(num_layers):
        ring = KDAReplaySSMRing.allocate(
            8, num_heads, q, HEAD_DIM, DTYPE, torch.device("cuda")
        )
        _random_ring(ring, gen)
        rings.append(ring)
    layers = [_layer(c, s, r) for c, s, r in zip(convs, states, rings)]
    ctx = KDAReplaySSMCommitContext.create(layers, spec_query_len=q, max_num_reqs=8)

    # Speculative row b is batch row request_indices[b]; row 3 is padding.
    request_indices = torch.tensor([2, 0, 4, 1, 3], dtype=torch.int32)
    query_lens = torch.tensor([q, q, 3, q, q])
    # disjoint from the align block table's slots 1 .. 20
    state_indices = torch.tensor([21, 22, 23, 0, 24], dtype=torch.int32)
    num_sampled = torch.zeros(batch, dtype=torch.int32)
    accepted = [q, 1, 3, 2, 5]  # by speculative row
    for b, r in enumerate(request_indices.tolist()):
        num_sampled[r] = accepted[b]
    query_start_loc = torch.zeros(batch + 1, dtype=torch.int32)
    query_start_loc[1:] = torch.cumsum(query_lens, 0)

    block_size = 16
    block_table = num_computed = None
    final_cols = boundary_cols = None
    if align:
        # 4 blocks a request: slots r * 4 + c + 1
        block_table = (
            torch.arange(batch * 4, dtype=torch.int32).view(batch, 4) + 1
        ).contiguous()
        num_computed = torch.zeros(batch, dtype=torch.int32)
        computed = [14, 3, 30, 0, 12]  # by speculative row
        for b, r in enumerate(request_indices.tolist()):
            num_computed[r] = computed[b]
        final_cols, boundary_cols = {}, {}
        for b, r in enumerate(request_indices.tolist()):
            if state_indices[b] == 0:
                continue
            c, n = computed[b], accepted[b]
            final_cols[b] = (c + n - 1) // block_size
            nb = (c // block_size + 1) * block_size
            if c + n >= nb:
                boundary_cols[b] = (nb // block_size - 1, nb - c)

    before = [s.clone() for s in states]
    conv_before = [c.clone() for c in convs]
    ctx.commit(
        num_sampled.cuda(),
        state_indices.cuda(),
        query_start_loc.cuda(),
        request_indices.cuda(),
        block_table.cuda() if align else None,
        num_computed.cuda() if align else None,
        block_size if align else None,
    )
    torch.cuda.synchronize()

    for layer in range(num_layers):
        ring = rings[layer]
        for b, r in enumerate(request_indices.tolist()):
            src = int(state_indices[b])
            if src == 0:
                continue
            n = min(accepted[b], int(query_lens[b]))
            want = _fold_reference(
                before[layer][src].cpu(),
                ring.kd[b].cpu(),
                ring.v[b].cpu(),
                ring.beta[b].cpu(),
                n,
            )
            dst = src
            if align:
                dst = int(block_table[r, final_cols[b]])
            torch.testing.assert_close(
                states[layer][dst].cpu().double(), want, atol=2e-5, rtol=1e-5
            )
            # conv: the W - 1 inputs ending at the last folded position
            torch.testing.assert_close(
                convs[layer][dst, : CONV_WIDTH - 1],
                conv_before[layer][src, n - 1 : n - 1 + CONV_WIDTH - 1],
                atol=0,
                rtol=0,
            )
            if align and b in boundary_cols:
                col, blen = boundary_cols[b]
                slot = int(block_table[r, col])
                want_b = _fold_reference(
                    before[layer][src].cpu(),
                    ring.kd[b].cpu(),
                    ring.v[b].cpu(),
                    ring.beta[b].cpu(),
                    blen,
                )
                torch.testing.assert_close(
                    states[layer][slot].cpu().double(), want_b, atol=2e-5, rtol=1e-5
                )
                torch.testing.assert_close(
                    convs[layer][slot, : CONV_WIDTH - 1],
                    conv_before[layer][src, blen - 1 : blen - 1 + CONV_WIDTH - 1],
                    atol=0,
                    rtol=0,
                )
        # the padding row's and the untouched slots' states are unchanged
        touched = set()
        for b, r in enumerate(request_indices.tolist()):
            if int(state_indices[b]) == 0:
                continue
            touched.add(int(state_indices[b]))
            if align:
                touched.add(int(block_table[r, final_cols[b]]))
                if b in boundary_cols:
                    touched.add(int(block_table[r, boundary_cols[b][0]]))
        for slot in range(num_slots):
            if slot not in touched:
                assert torch.equal(states[layer][slot], before[layer][slot]), slot


@pytest.mark.parametrize("dim_first", [False, True])
@pytest.mark.parametrize("align", [False, True])
def test_merged_groups_match_per_group_commits(align, dim_first, monkeypatch):
    """One launch for several KV cache groups (each with its own state slots
    and block table) commits what each group's own launch does, bit for bit."""
    from vllm.models.kimi_k3.amd.ops import kda_replayssm
    from vllm.models.kimi_k3.amd.ops.kda_replayssm import (
        KDAReplaySSMCommitContext,
        KDAReplaySSMRing,
    )

    monkeypatch.setattr(kda_replayssm, "is_conv_state_dim_first", lambda: dim_first)
    gen = torch.Generator().manual_seed(3)
    num_groups, layers_per_group, num_heads, num_spec = 3, 2, 12, 7
    q = num_spec + 1
    batch, blocks = 4, 3
    num_slots = 1 + num_groups * batch * blocks
    dim = 3 * num_heads * HEAD_DIM
    groups = []
    for _ in range(num_groups):
        layers = []
        for state in _packed_states(layers_per_group, num_slots, num_heads, gen):
            conv = _conv_state(num_slots, dim, num_spec, gen)
            if dim_first:
                conv = conv.transpose(-1, -2).contiguous()
            ring = KDAReplaySSMRing.allocate(
                batch, num_heads, q, HEAD_DIM, DTYPE, torch.device("cuda")
            )
            _random_ring(ring, gen)
            layers.append(_layer(conv, state, ring))
        groups.append(layers)

    # group g's request b owns slots 1 + (g * batch + b) * blocks + c; row 2 pads
    tables = [
        (
            torch.arange(batch * blocks, dtype=torch.int32).view(batch, blocks)
            + 1
            + g * batch * blocks
        ).cuda()
        for g in range(num_groups)
    ]
    # by batch row; speculative row b is batch row request_indices[b]
    computed = torch.tensor([14, 3, 0, 30], dtype=torch.int32).cuda()
    num_sampled = torch.tensor([q, 3, 2, 5], dtype=torch.int32).cuda()
    request_indices = torch.tensor([1, 0, 3, 2], dtype=torch.int32).cuda()
    block_size = 16
    rows = request_indices.long()
    cols = ((computed.clamp(min=1) - 1) // block_size)[rows].long()
    state_indices = [t[rows, cols].contiguous() for t in tables]
    for s in state_indices:
        s[2] = 0
    query_start_loc = torch.arange(0, (batch + 1) * q, q, dtype=torch.int32).cuda()
    query_start_loc[2:] -= q - 5  # row 1 verified 5 positions
    align_kwargs = {}
    if align:
        align_kwargs = dict(num_computed_tokens=computed, mamba_block_size=block_size)

    def caches():
        return [
            (layer.kv_cache[0].clone(), layer.kv_cache[1].clone())
            for layers in groups
            for layer in layers
        ]

    before = caches()
    for g, layers in enumerate(groups):
        ctx = KDAReplaySSMCommitContext.create(
            layers, spec_query_len=q, max_num_reqs=batch
        )
        ctx.commit(
            num_sampled,
            state_indices[g],
            query_start_loc,
            request_indices,
            block_table=tables[g] if align else None,
            **align_kwargs,
        )
    per_group = caches()
    flat = [layer for layers in groups for layer in layers]
    for layer, (conv, state) in zip(flat, before):
        layer.kv_cache[0].copy_(conv)
        layer.kv_cache[1].copy_(state)

    merged = KDAReplaySSMCommitContext.merge(
        [
            KDAReplaySSMCommitContext.create(
                layers, spec_query_len=q, max_num_reqs=batch
            )
            for layers in groups
        ]
    )
    assert merged.num_groups == num_groups
    merged.commit(
        num_sampled,
        state_indices,
        query_start_loc,
        request_indices,
        block_table=tables if align else None,
        **align_kwargs,
    )
    torch.cuda.synchronize()
    changed = 0
    for (conv, state), (conv_b, state_b), layer in zip(per_group, before, flat):
        assert torch.equal(layer.kv_cache[1], state)
        assert torch.equal(layer.kv_cache[0], conv)
        changed += int(not torch.equal(state, state_b))
    assert changed == len(flat)


def _step_inputs(num_tokens, num_heads, gen):
    dim = num_heads * HEAD_DIM
    mixed_qkv = (torch.randn(num_tokens, 3 * dim, generator=gen) * 0.5).to(
        device="cuda", dtype=DTYPE
    )
    raw_g = (torch.randn(1, num_tokens, num_heads, HEAD_DIM, generator=gen) * 0.5).to(
        device="cuda", dtype=DTYPE
    )
    raw_beta = torch.randn(1, num_tokens, num_heads, generator=gen).to(
        device="cuda", dtype=DTYPE
    )
    return mixed_qkv, raw_g, raw_beta


def _conv_qkv(mixed_qkv, conv_state, conv_weight, conv_indices, num_acc, qsl, q, H):
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import (
        causal_conv1d_update,
    )

    out = causal_conv1d_update(
        mixed_qkv,
        conv_state,
        conv_weight,
        None,
        activation="silu",
        conv_state_indices=conv_indices,
        num_accepted_tokens=num_acc,
        query_start_loc=qsl,
        max_query_len=q,
        validate_data=False,
        out=torch.empty_like(mixed_qkv),
    )
    return [x.view(1, -1, H, HEAD_DIM) for x in out.split(H * HEAD_DIM, dim=-1)]


@pytest.mark.parametrize("num_reqs", [1, 2, 4])
def test_verify_ring_matches_full_state(num_reqs):
    from vllm.models.kimi_k3.amd.ops.kda_replayssm import (
        KDAReplaySSMCommitContext,
        KDAReplaySSMRing,
    )
    from vllm.models.kimi_k3.amd.ops.third_party.kda import fused_recurrent_kda

    gen = torch.Generator().manual_seed(num_reqs)
    H, num_spec = 12, 7
    q = num_spec + 1
    num_slots = 1 + num_reqs * q + 3
    T = num_reqs * q
    q_, k_, v_ = (
        (torch.randn(1, T, H, HEAD_DIM, generator=gen) * 0.5).to("cuda", DTYPE)
        for _ in range(3)
    )
    _, raw_g, raw_beta = _step_inputs(T, H, gen)
    A_log = (torch.randn(H, generator=gen) * 0.5).cuda()
    dt_bias = (torch.randn(H * HEAD_DIM, generator=gen) * 0.1).cuda()
    state = (torch.randn(num_slots, H, HEAD_DIM, HEAD_DIM, generator=gen) * 0.1).cuda()
    qsl = torch.arange(0, T + 1, q, dtype=torch.int32, device="cuda")
    ones = torch.ones(num_reqs, dtype=torch.int32, device="cuda")
    perm = torch.randperm(num_slots - 1, generator=gen)[: num_reqs * q] + 1
    full_idx = perm.view(num_reqs, q).to(torch.int32).cuda()

    full_state = state.clone()
    out_full, _ = fused_recurrent_kda(
        q=q_,
        k=k_,
        v=v_,
        raw_g=raw_g,
        raw_beta=raw_beta,
        A_log=A_log,
        dt_bias=dt_bias,
        lower_bound=GATE_LOWER_BOUND,
        initial_state=full_state,
        cu_seqlens=qsl,
        ssm_state_indices=full_idx,
        num_accepted_tokens=ones,
        uniform_sequence_length=q,
    )

    ring = KDAReplaySSMRing.allocate(8, H, q, HEAD_DIM, DTYPE, torch.device("cuda"))
    ring_state = state.clone()
    ring_idx = full_idx[:, :1].contiguous()
    out_ring, _ = fused_recurrent_kda(
        q=q_,
        k=k_,
        v=v_,
        raw_g=raw_g,
        raw_beta=raw_beta,
        A_log=A_log,
        dt_bias=dt_bias,
        lower_bound=GATE_LOWER_BOUND,
        initial_state=ring_state,
        cu_seqlens=qsl,
        ssm_state_indices=ring_idx,
        num_accepted_tokens=ones,
        uniform_sequence_length=q,
        ring=ring,
    )
    assert torch.equal(out_ring, out_full)
    assert torch.equal(ring_state, state)
    # the ring holds the raw v the verify read
    torch.testing.assert_close(
        ring.v[:num_reqs].transpose(1, 2).reshape(T, H, HEAD_DIM),
        v_[0],
        atol=0,
        rtol=0,
    )

    accepted = torch.randint(1, q + 1, (num_reqs,), generator=gen)
    accepted[0] = q
    conv_sd = _conv_state(num_slots, 3 * H * HEAD_DIM, num_spec, gen)
    ctx = KDAReplaySSMCommitContext.create(
        [_layer(conv_sd, ring_state, ring)], spec_query_len=q, max_num_reqs=8
    )
    ctx.commit(accepted.to(torch.int32).cuda(), ring_idx[:, 0], qsl)
    max_err = 0.0
    for r in range(num_reqs):
        n = int(accepted[r])
        want = full_state[full_idx[r, n - 1]]
        got = ring_state[full_idx[r, 0]]
        max_err = max(max_err, (got - want).abs().max().item())
        torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-5)
    print(f"verify+fold vs full-state per-position state: max |diff| {max_err:.3g}")


@pytest.mark.parametrize("dim_first", [False, True])
@pytest.mark.parametrize("num_reqs", [1, 2])
def test_multi_step_replayssm_matches_full_state(num_reqs, dim_first, monkeypatch):
    """Steps of conv + verify (+ fold), random acceptance: the full-state path
    keeps q state slots a request and the conv window offset by the accepted
    count; ReplaySSM keeps one slot and a compacted conv state. `dim_first`:
    the DS conv cache layout (VLLM_SSM_CONV_STATE_LAYOUT=DS)."""
    from vllm.models.kimi_k3.amd.ops import kda_replayssm
    from vllm.models.kimi_k3.amd.ops.kda_replayssm import (
        KDAReplaySSMCommitContext,
        KDAReplaySSMRing,
    )
    from vllm.models.kimi_k3.amd.ops.third_party.kda import fused_recurrent_kda

    monkeypatch.setattr(kda_replayssm, "is_conv_state_dim_first", lambda: dim_first)
    gen = torch.Generator().manual_seed(10 + num_reqs)
    H, num_spec, steps = 12, 7, 6
    q = num_spec + 1
    dim = H * HEAD_DIM
    num_slots = 1 + num_reqs * q + 2
    T = num_reqs * q
    conv_weight = (torch.randn(3 * dim, CONV_WIDTH, generator=gen) * 0.3).cuda()
    A_log = (torch.randn(H, generator=gen) * 0.5).cuda()
    dt_bias = (torch.randn(dim, generator=gen) * 0.1).cuda()
    state0 = (torch.randn(num_slots, H, HEAD_DIM, HEAD_DIM, generator=gen) * 0.1).cuda()
    conv0 = _conv_state(num_slots, 3 * dim, num_spec, gen)
    if dim_first:
        conv0 = conv0.transpose(-1, -2).contiguous()

    def ds(conv):
        """The [slots, dim, state_len] view the conv kernels take."""
        return conv if dim_first else conv.transpose(-1, -2)

    qsl = torch.arange(0, T + 1, q, dtype=torch.int32, device="cuda")
    ones = torch.ones(num_reqs, dtype=torch.int32, device="cuda")
    full_idx = (
        (torch.randperm(num_slots - 1, generator=gen)[:T] + 1)
        .view(num_reqs, q)
        .to(torch.int32)
        .cuda()
    )
    # the full-state path's initial state sits at its accepted-1 slot (1 at start)
    full_state, full_conv = state0.clone(), conv0.clone()
    rep_state, rep_conv = state0.clone(), conv0.clone()
    rep_idx = full_idx[:, :1].contiguous()
    num_acc = ones.clone()
    ring = KDAReplaySSMRing.allocate(8, H, q, HEAD_DIM, DTYPE, torch.device("cuda"))
    ctx = KDAReplaySSMCommitContext.create(
        [_layer(rep_conv, rep_state, ring)], spec_query_len=q, max_num_reqs=8
    )
    max_state_err = 0.0
    for step in range(steps):
        mixed_qkv, raw_g, raw_beta = _step_inputs(T, H, gen)
        qf, kf, vf = _conv_qkv(
            mixed_qkv,
            ds(full_conv),
            conv_weight,
            full_idx[:, 0],
            num_acc,
            qsl,
            q,
            H,
        )
        out_full, _ = fused_recurrent_kda(
            q=qf,
            k=kf,
            v=vf,
            raw_g=raw_g,
            raw_beta=raw_beta,
            A_log=A_log,
            dt_bias=dt_bias,
            lower_bound=GATE_LOWER_BOUND,
            initial_state=full_state,
            cu_seqlens=qsl,
            ssm_state_indices=full_idx,
            num_accepted_tokens=num_acc,
            uniform_sequence_length=q,
        )
        qr, kr, vr = _conv_qkv(
            mixed_qkv,
            ds(rep_conv),
            conv_weight,
            rep_idx[:, 0],
            ones,
            qsl,
            q,
            H,
        )
        torch.testing.assert_close(qr, qf, atol=0, rtol=0)
        out_rep, _ = fused_recurrent_kda(
            q=qr,
            k=kr,
            v=vr,
            raw_g=raw_g,
            raw_beta=raw_beta,
            A_log=A_log,
            dt_bias=dt_bias,
            lower_bound=GATE_LOWER_BOUND,
            initial_state=rep_state,
            cu_seqlens=qsl,
            ssm_state_indices=rep_idx,
            num_accepted_tokens=ones,
            uniform_sequence_length=q,
            ring=ring,
        )
        torch.testing.assert_close(out_rep, out_full, atol=2e-2, rtol=2e-2)

        accepted = torch.randint(1, q + 1, (num_reqs,), generator=gen).to(
            dtype=torch.int32, device="cuda"
        )
        ctx.commit(accepted, rep_idx[:, 0], qsl)
        num_acc = accepted
        for r in range(num_reqs):
            n = int(accepted[r])
            want = full_state[full_idx[r, n - 1]]
            got = rep_state[rep_idx[r, 0]]
            max_state_err = max(max_state_err, (got - want).abs().max().item())
            torch.testing.assert_close(got, want, atol=1e-4, rtol=1e-4)
            # the next step's conv window: full-state reads at offset n - 1
            torch.testing.assert_close(
                ds(rep_conv)[rep_idx[r, 0], :, : CONV_WIDTH - 1],
                ds(full_conv)[full_idx[r, 0], :, n - 1 : n - 1 + CONV_WIDTH - 1],
                atol=0,
                rtol=0,
            )
    print(
        f"{steps} steps (dim_first={dim_first}): max |state diff| {max_state_err:.3g}"
    )
