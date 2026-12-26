# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The shared gate's tile shape must not change its split-K rounding."""

import pytest
import torch


@pytest.mark.parametrize("rows", [12, 30], ids=lambda n: f"gate_{n}")
@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_wide_shared_gate(seed, rows):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3):
        pytest.skip("GB300 required")

    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.host import (
        stream,
        to_cute,
    )
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.moe import shared

    dev = torch.device("cuda", torch.cuda.current_device())
    rng = torch.Generator(device=dev).manual_seed(seed)
    options = dict(device=dev, dtype=torch.bfloat16)
    x = torch.empty((rows, 7168), **options)
    weights = torch.empty((1536, 7168), **options).normal_(0, 0.02, generator=rng)
    down = torch.empty((7168, 768), **options)
    maps = shared.weight_maps(weights, down)
    counts = torch.zeros(shared.COUNTERS, dtype=torch.int32, device=dev)
    peers = torch.zeros(8, dtype=torch.int64, device=dev)
    outputs = [torch.empty((rows + 2, 768), **options) for _ in range(2)]
    gates = [
        shared.compile_shared(8, rows, dev.index, gate=True, wide_gate=wide)
        for wide in (False, True)
    ]

    def run():
        for code, out in zip(gates, outputs):
            code(
                to_cute(x),
                to_cute(maps, 64),
                to_cute(out[1:-1]),
                to_cute(counts),
                to_cute(peers),
                shared.Int32(0),
                shared.Int32(0),
                shared.Int32(64),
                shared.Float32(4),
                shared.Float32(25),
                stream(dev),
            )

    x.zero_()
    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for scale in (0, 0.01, 0.1, 1, 4, 1):
        x.normal_(0, scale, generator=rng)
        for out in outputs:
            out.fill_(17)
            out[1:-1].fill_(float("nan"))
        graph.replay()
        ref, actual = outputs
        assert torch.isfinite(actual).all()
        assert (actual[[0, -1]] == 17).all()
        assert torch.equal(ref.view(torch.int16), actual.view(torch.int16))
