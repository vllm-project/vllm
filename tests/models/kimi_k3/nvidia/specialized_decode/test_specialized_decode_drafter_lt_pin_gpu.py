# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pinned cuBLASLt drafter GEMMs (`specialized_decode.drafter.lt_pin`) on one GPU:
every TP4 pin passes the algorithm check under the pinned cuBLASLt release and
computes F.linear's product (FP32 accumulation, one BF16 rounding; a split-K pin
sums in another order), including on a strided activation. Skips (with the loaded
version) when the image's cuBLASLt is not the pinned release.

One GPU, about a minute (330 pins, the first call builds the extension)."""

import pytest
import torch

from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda(), reason="cuBLASLt pins need CUDA"
)

TP = 4


def _lt_pin():
    from vllm.models.kimi_k3.nvidia.specialized_decode.drafter import lt_pin

    return lt_pin


def _cases():
    lt_pin = _lt_pin()
    return [
        (shape, rows)
        for shape, pins in sorted(lt_pin.PINS[TP].items())
        for rows in sorted(pins)
    ]


def test_pinned_release_loaded():
    lt_pin = _lt_pin()
    found = lt_pin.version()
    if found != lt_pin.CUBLASLT_VERSION:
        pytest.skip(f"cuBLASLt {found}: pins are for {lt_pin.CUBLASLT_VERSION}")
    assert lt_pin.pins_for((7168, 7168), TP)


def test_pins_match_linear():
    lt_pin = _lt_pin()
    if lt_pin.version() != lt_pin.CUBLASLT_VERSION:
        pytest.skip(f"no pins for cuBLASLt {lt_pin.version()}")
    gen = torch.Generator(device="cuda").manual_seed(0)
    for (n, k), rows in _cases():
        w = (torch.randn((n, k), device="cuda", generator=gen) / k**0.5).bfloat16()
        x = torch.randn((rows, k), device="cuda", generator=gen).bfloat16()
        lin = lt_pin.pinned(w, [rows], TP)
        assert lin is not None and lin.kernels.keys() == {rows}, (n, k, rows)
        assert lin.takes(x)
        out = lin.run(x, x.new_empty((rows, n)))
        ref = x.float() @ w.float().t()
        stock = torch.nn.functional.linear(x, w)
        scale = ref.abs().max().item()
        err = (out.float() - ref).abs().max().item() / scale
        stock_err = (stock.float() - ref).abs().max().item() / scale
        assert err <= max(2 * stock_err, 4e-3), ((n, k), rows, err, stock_err)
        # A strided activation (row stride > K) reads the same rows.
        wide = torch.zeros((rows, k + 64), device="cuda", dtype=torch.bfloat16)
        wide[:, :k] = x
        again = lin.run(wide[:, :k], x.new_empty((rows, n)))
        torch.testing.assert_close(again, out, atol=0, rtol=0)


def test_unpinned_rows_and_shapes():
    lt_pin = _lt_pin()
    w = torch.zeros((7168, 7168), device="cuda", dtype=torch.bfloat16)
    assert lt_pin.pinned(w, [5], TP) is None
    assert lt_pin.pinned(w, [288], 16) is None
    w = torch.zeros((100, 7168), device="cuda", dtype=torch.bfloat16)
    assert lt_pin.pinned(w, [288], TP) is None
    assert lt_pin.with_pins(None, w, [288], TP) is None


def test_bad_descriptor_rejected():
    lt_pin = _lt_pin()
    w = torch.zeros((7168, 7168), device="cuda", dtype=torch.bfloat16)
    bad = lt_pin.PinnedLinear(w, {288: "f" * 128})
    assert bad.rejected == [288] and not bad.kernels


def test_pins_capture_in_a_cuda_graph():
    """The served call site: one pinned GEMM captured and replayed in a graph."""
    lt_pin = _lt_pin()
    if lt_pin.version() != lt_pin.CUBLASLT_VERSION:
        pytest.skip(f"no pins for cuBLASLt {lt_pin.version()}")
    n, k, rows = 40960, 7168, 448  # the k7 LM-head shard at B64
    gen = torch.Generator(device="cuda").manual_seed(1)
    w = (torch.randn((n, k), device="cuda", generator=gen) / k**0.5).bfloat16()
    x = torch.randn((rows, k), device="cuda", generator=gen).bfloat16()
    lin = lt_pin.pinned(w, [rows], TP)
    assert lin is not None
    eager = lin.run(x, x.new_empty((rows, n)))
    out = x.new_empty((rows, n))
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        lin.run(x, out)  # warm on the capture stream
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    out.zero_()
    with torch.cuda.graph(graph):
        lin.run(x, out)
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(out, eager, atol=0, rtol=0)
