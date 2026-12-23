# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exact TP8 route and owner-count parity on a single CUDA device."""

from collections import Counter

import pytest
import torch

from vllm.distributed.eplb.eplb_state import EplbLayerState, compute_logical_maps
from vllm.distributed.eplb.local_dispatch import (
    LocalDispatch,
    _LocalCountPrepareFinalize,
    _LocalDispatchRouter,
    pack_local_split_descriptor,
)
from vllm.model_executor.layers.fused_moe.config import FUSED_MOE_UNQUANTIZED_CONFIG
from vllm.model_executor.layers.fused_moe.router.custom_routing_router import (
    CustomRoutingRouter,
)
from vllm.platforms import current_platform
from vllm.utils.math_utils import cdiv


def _reference(ids, inverse, width):
    """Enumerate tile splits, then assign occurrences in token order."""
    routes = ids.flatten().tolist()
    counts = Counter(routes)
    slots = inverse.tolist()
    tiles = [0] * (8 * width)
    splits = {}
    for e, row in enumerate(slots):
        n = counts[e]
        if len(row) == 2 and row[1] >= 0:
            splits[e] = row
            tiles[row[1]] = cdiv(n // 2, 128)
            n -= n // 2
        tiles[row[0]] = cdiv(n, 128)

    def other_load(slot):
        start = slot // width * width
        return sum(tiles[start : start + width]) - tiles[slot]

    for _ in range(2):
        for e, (p, q) in splits.items():
            left, right = other_load(p), other_load(q)
            total = cdiv(counts[e], 128)
            # Minimize peak load, preferring the first slot on ties.
            _, second = min(
                (max(left + total - b, right + b), b) for b in range(total + 1)
            )
            tiles[p], tiles[q] = total - second, second

    remaining = [tiles[row[0]] * 128 for row in slots]
    out = []
    for e in routes:
        if e < 0:
            out.append(-1)
        else:
            remaining[e] -= 1
            out.append(slots[e][int(remaining[e] < 0)])
    return torch.tensor(out, dtype=ids.dtype).view_as(ids)


@pytest.mark.skipif(
    not torch.cuda.is_available() or not current_platform.is_cuda(),
    reason="Local split dispatch requires CUDA",
)
@pytest.mark.parametrize("extra", [0, 8, 16])
def test_local_split_graph_replay(extra):
    current_platform.import_kernels()
    width = 32 + extra // 8
    rows = torch.arange(256).view(8, 32).roll(1, 0)
    live = torch.cat((rows, rows[:, : width - 32].roll(-1, 0)), 1)
    inverse, replicas = compute_logical_maps(live.flatten(), 256)
    initial = torch.full_like(inverse, -1)
    initial[:, 0] = torch.arange(256)

    def descriptor(mapping):
        return pack_local_split_descriptor(mapping, width) if extra else mapping

    rng = torch.Generator().manual_seed(173)
    ids = torch.randint(256, (8191, 6), generator=rng, dtype=torch.int32)
    ids[:, 0], ids[::2, 1], ids[::3, 2] = 0, 1, 32
    ids[::17] = -1
    expected = _reference(ids, inverse, width)

    def histogram(out):
        return torch.bincount(out[out >= 0], minlength=8 * width).int()

    with torch.cuda.stream(torch.cuda.Stream()):
        x = ids.cuda()
        mapping = descriptor(initial).cuda()
        record = torch.tensor(False, device="cuda")
        cutoff = torch.tensor(len(ids), device="cuda", dtype=torch.int32)
        load = torch.full((8, 8 * width), 7, device="cuda", dtype=torch.int32)
        weights = torch.ones_like(x, dtype=torch.float32)
        layers = []
        for rank in range(8):
            state = EplbLayerState(load[rank], inverse, replicas, record, [cutoff])
            router = CustomRoutingRouter(6, 8 * width, lambda **kw: (weights, x), state)
            dispatch = LocalDispatch(mapping, rank, width, 8192)
            layers.append(
                (
                    _LocalDispatchRouter(router, dispatch),
                    _LocalCountPrepareFinalize(dispatch),
                )
            )

        def route():
            outputs, counts = [], []
            for router, prepare in layers:
                w, out = router.select_experts(x, x)
                _, _, meta, _, _ = prepare.prepare(
                    x, w, out, 8 * width, None, False, FUSED_MOE_UNQUANTIZED_CONFIG
                )
                assert meta is not None and meta.expert_num_tokens is not None
                outputs.append(out)
                counts.append(meta.expert_num_tokens)
            return outputs, counts

        route()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            outputs, counts = route()

        graph.replay()
        assert torch.equal(torch.stack(outputs).cpu(), ids.expand(8, -1, -1))
        assert torch.equal(torch.cat(counts).cpu(), histogram(ids))
        assert load.eq(7).all()

        mapping.copy_(descriptor(inverse))
        record.fill_(True)
        cutoff.fill_(4095)
        graph.replay()
        assert torch.equal(torch.stack(outputs).cpu(), expected.expand(8, -1, -1))
        assert torch.equal(torch.cat(counts).cpu(), histogram(expected))
        recorded = histogram(expected[:4095]).chunk(8)
        assert torch.equal(load.cpu(), 7 + torch.block_diag(*recorded))
