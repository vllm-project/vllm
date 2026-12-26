# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Reserve a private convolution offset only when every merged page is consumed."""

from typing import Any


def plan(runtime, step, count, cache_of, merged, kind, switch, allocate, capturing):
    if (
        not capturing
        or not switch
        or step.wide
        or step.q != 6
        or count not in (6, 12, 18, 24, 30, 36, 42, 48)
        or runtime.tp != 8
        or runtime.dcp != 8
        or runtime.hybrid is not None
        or runtime.dep
        or not runtime.single_replica
        or len(runtime.layers) != len(step.metadata)
    ):
        return None
    batch = count // 6
    key = (batch, 6)
    groups: dict[int, tuple[Any, set[tuple[int, int]]]] = {}
    seen = set()
    for layer, md in zip(runtime.layers, step.metadata):
        attn = runtime.attention[layer.layer_idx]
        if attn.kind != "kda":
            continue
        peer = getattr(md, "recoverssm_deferred", None)
        slots = md.spec_state_indices_tensor
        core = attn.core
        if (
            type(core) is not kind
            or key not in core.tap_kernels
            or hasattr(core, "after_flush")
            or md.num_prefills
            or md.num_decodes
            or md.num_spec_decodes != batch
            or md.num_spec_decode_tokens != count
            or md.num_accepted_tokens is None
            or peer is None
            or peer.flushed
            or peer.eager is not None
            or not peer.peers
            or peer.tap_plan is not None
            or peer.tap_ready is not None
            or slots is None
            or tuple(slots.shape) != (batch, 1)
            or tuple(slots.stride()) != (1, 1)
            or tuple(peer.state_indices.shape) != (batch,)
            or peer.state_indices.stride(0) != 1
            or slots.data_ptr() != peer.state_indices.data_ptr()
        ):
            return None
        conv, state = cache_of(layer.self_attn)[:2]
        if conv.shape[1:] != (4608, 8) or state.shape[1:] != (12, 128, 128):
            return None
        pair = (conv.data_ptr(), state.data_ptr())
        if pair in seen:
            return None
        seen.add(pair)
        groups.setdefault(id(peer), (peer, set()))[1].add(pair)
    if len(seen) != 69 or len(groups) < 2:
        return None
    first = next(iter(groups.values()))[0]
    peers = first.peers
    if len(peers) != len(groups) or set(groups) != set(map(id, peers)):
        return None
    for peer in peers:
        if (
            peer.pending is not first.pending
            or peer.record_rows is not first.record_rows
            or peer.peers is not peers
        ):
            return None
        ctx = peer.context
        pages = groups[id(peer)][1]
        if len(ctx.checkpoints) != len(ctx.conv_states) or len(pages) != len(
            ctx.checkpoints
        ):
            return None
        if {
            (c.data_ptr(), s.data_ptr())
            for c, s in zip(ctx.conv_states, ctx.checkpoints)
        } != pages:
            return None
    contexts = [p.context for p in peers]
    slots = [p.state_indices for p in peers]
    if not merged(contexts, slots):
        return None
    # The allocation is part of this graph. First flush publishes one offset per
    # request. Every eligible layer restores all eight history columns on exit.
    window = allocate(first.pending)
    for peer in peers:
        peer.tap_plan = window
    return window
