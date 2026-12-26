# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import dataclass
from typing import NamedTuple

import pytest
import torch

from vllm.utils.multi_stream_utils import (
    execute_in_parallel,
    maybe_execute_in_parallel,
)


@dataclass
class _AuxDataclass:
    tensor: torch.Tensor
    tag: str = "aux"


class _AuxNamedTuple(NamedTuple):
    primary: torch.Tensor
    secondary: torch.Tensor | None


def test_sequential_fallback_cpu():
    order: list[str] = []

    def fn0():
        order.append("fn0")
        return torch.tensor([1, 2])

    def fn1():
        order.append("fn1")
        return torch.tensor([3, 4])

    r0, r1 = maybe_execute_in_parallel(fn0, fn1, None, None, aux_stream=None)  # type: ignore[arg-type]
    assert order == ["fn0", "fn1"]
    assert torch.equal(r0, torch.tensor([1, 2]))
    assert torch.equal(r1, torch.tensor([3, 4]))

    order.clear()
    d0, aux = execute_in_parallel(
        fn0,
        [None, fn1],
        None,  # type: ignore[arg-type]
        [None, None],  # type: ignore[list-item]
        aux_streams=None,
        enable=False,
    )
    assert order == ["fn0", "fn1"]
    assert torch.equal(d0, torch.tensor([1, 2]))
    assert aux[0] is None
    assert torch.equal(aux[1], torch.tensor([3, 4]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "helper_mode",
    [
        "maybe",
        "execute_default_first",
        "execute_aux_first",
        "nested_tuple",
        "nested_dict",
        "dataclass",
        "namedtuple",
    ],
)
def test_aux_result_lifetime_across_consecutive_calls(helper_mode: str):
    """Regression test for #77957: releasing the last Python reference to a
    previous auxiliary-stream result after enqueuing a calling-stream consumer
    must not allow a concurrent auxiliary-stream allocation to reuse and
    overwrite its storage."""
    torch.manual_seed(0)
    aux_stream = torch.cuda.Stream()
    e0, e1 = torch.cuda.Event(), torch.cuda.Event()

    dim = 2048
    x = torch.randn(dim, dim, device="cuda", dtype=torch.bfloat16)
    w0 = torch.randn(dim, dim, device="cuda", dtype=torch.bfloat16) * 0.02
    w1 = torch.randn(dim, dim, device="cuda", dtype=torch.bfloat16) * 0.02
    w2 = torch.randn(dim, dim, device="cuda", dtype=torch.bfloat16) * 0.02
    w3 = torch.randn(dim, dim, device="cuda", dtype=torch.bfloat16) * 0.02
    w4 = torch.randn(dim, dim, device="cuda", dtype=torch.bfloat16) * 0.02
    ref = ((x @ w1) @ w2) @ w3

    # Warm up cuBLAS handles on both streams before timed overlap iterations.
    _ = x @ w0
    with torch.cuda.stream(aux_stream):
        _ = x @ w1
    torch.accelerator.synchronize()

    for _ in range(8):
        if helper_mode == "maybe":
            _, r1 = maybe_execute_in_parallel(
                lambda: (x @ w0) @ w0, lambda: x @ w1, e0, e1, aux_stream
            )
        elif helper_mode == "execute_default_first":
            _, [r1] = execute_in_parallel(
                lambda: (x @ w0) @ w0,
                [lambda: x @ w1],
                e0,
                [e1],
                [aux_stream],
                enable=True,
                default_first=True,
            )
        elif helper_mode == "execute_aux_first":
            _, [r1] = execute_in_parallel(
                lambda: (x @ w0) @ w0,
                [lambda: x @ w1],
                e0,
                [e1],
                [aux_stream],
                enable=True,
                default_first=False,
            )
        elif helper_mode == "nested_tuple":
            _, (r1, _) = maybe_execute_in_parallel(
                lambda: (x @ w0) @ w0,
                lambda: (x @ w1, torch.tensor([1])),
                e0,
                e1,
                aux_stream,
            )
        elif helper_mode == "nested_dict":
            _, container = maybe_execute_in_parallel(
                lambda: (x @ w0) @ w0,
                lambda: {"out": [x @ w1]},
                e0,
                e1,
                aux_stream,
            )
            r1 = container["out"].pop()
            del container
        elif helper_mode == "dataclass":
            _, bundle = maybe_execute_in_parallel(
                lambda: (x @ w0) @ w0,
                lambda: _AuxDataclass(tensor=x @ w1),
                e0,
                e1,
                aux_stream,
            )
            r1 = bundle.tensor
            del bundle
        elif helper_mode == "namedtuple":
            _, nt = maybe_execute_in_parallel(
                lambda: (x @ w0) @ w0,
                lambda: _AuxNamedTuple(primary=x @ w1, secondary=None),
                e0,
                e1,
                aux_stream,
            )
            r1 = nt.primary
            del nt
        else:
            raise AssertionError(f"Unknown mode {helper_mode}")

        box = [r1]
        del r1

        def consume_and_release(b: list[torch.Tensor] = box) -> torch.Tensor:
            busy = ((x @ w0) @ w0) @ w0
            return (b.pop() @ w2) @ w3 + busy * 0.0

        if helper_mode.startswith("execute_"):
            out, [_r2] = execute_in_parallel(
                consume_and_release,
                [lambda: x @ w4],
                e0,
                [e1],
                [aux_stream],
                enable=True,
                default_first=(helper_mode == "execute_default_first"),
            )
        else:
            out, _r2 = maybe_execute_in_parallel(
                consume_and_release, lambda: x @ w4, e0, e1, aux_stream
            )

        torch.accelerator.synchronize()
        assert torch.equal(out, ref)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_multi_stream_cudagraph_capture_and_replay():
    capture_stream = torch.cuda.Stream()
    aux_stream = torch.cuda.Stream()
    e0, e1 = torch.cuda.Event(), torch.cuda.Event()
    inp = torch.ones(256, device="cuda")
    out = torch.zeros(256, device="cuda")

    with torch.cuda.stream(capture_stream):
        a, b = maybe_execute_in_parallel(
            lambda: inp * 2.0, lambda: inp * 3.0, e0, e1, aux_stream
        )
        out.copy_(a + b)
    capture_stream.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=capture_stream):
        a, (b,) = execute_in_parallel(
            lambda: inp * 2.0,
            [lambda: inp * 3.0],
            e0,
            [e1],
            [aux_stream],
            enable=True,
            default_first=True,
        )
        out.copy_(a + b)

    inp.fill_(5.0)
    graph.replay()
    capture_stream.synchronize()
    assert torch.allclose(out, torch.full_like(out, 25.0))
