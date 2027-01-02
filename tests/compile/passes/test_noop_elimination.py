# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

import vllm
from tests.compile.backend import TestBackend
from vllm.compilation.passes.utility.noop_elimination import NoOpEliminationPass
from vllm.config import (
    CompilationConfig,
    CompilationMode,
    PassConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.platforms import current_platform

DEVICE_TYPE = current_platform.device_type


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
# Important edge case is when `num_tokens == buffer_size`
@pytest.mark.parametrize(
    ("num_tokens", "buffer_size"), [(256, 256), (256, 512), (1024, 1024), (1024, 1025)]
)
@pytest.mark.parametrize("hidden_size", [64, 4096])
def test_noop_elimination(dtype, num_tokens, hidden_size, buffer_size):
    torch.set_default_device(DEVICE_TYPE)
    torch.set_default_dtype(dtype)
    torch.manual_seed(1)

    class Model(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            # Avoid using empty, since on rocm torch.empty
            # does not initialize the memory.
            self.pos_embed = torch.randn(buffer_size, hidden_size, dtype=dtype)

        def forward(self, x):
            # Avoid += to prevent inplace addition.
            x = x + self.pos_embed[: x.shape[0]]
            # Chain of reshapes
            y = x.reshape(-1, 128, 32)
            z = y.reshape(-1, 4096)
            # No-op reshape
            a = z.reshape(-1, 4096)
            # Final reshape that should remain
            b = a.reshape(-1, 128, 32)
            # No-op slice
            c = b[0 : b.shape[0]]
            # The pass should replace the result of this op with `c`.
            d = torch.slice_scatter(
                torch.ones_like(c),  # Dummy tensor to be scattered into
                c,  # Source tensor
                0,  # dim
                0,  # start
                c.shape[0],  # end
            )
            return d

    vllm_config = VllmConfig(
        compilation_config=CompilationConfig(
            mode=CompilationMode.VLLM_COMPILE,
            pass_config=PassConfig(eliminate_noops=True),
        )
    )
    with vllm.config.set_current_vllm_config(vllm_config):
        noop_pass = NoOpEliminationPass(vllm_config)

        backend = TestBackend(noop_pass)

        model = Model()
        # First dimension dynamic
        x = torch.rand(num_tokens, hidden_size)
        torch._dynamo.mark_dynamic(x, 0)

        result = model(x)

        model2 = torch.compile(model, backend=backend)
        result2 = model2(x)

        ATOL, RTOL = (2e-3, 2e-3)
        torch.testing.assert_close(result, result2, atol=ATOL, rtol=RTOL)

        # The no-op reshape and slice should be eliminated.
        # The initial slice on the positional embedding should remain.
        # The chain of reshapes should be fused into a single reshape.
        assert backend.op_count(torch.ops.aten.reshape.default) == 1
        assert backend.op_count(torch.ops.aten.slice.Tensor) == 1
        assert backend.op_count(torch.ops.aten.slice_scatter.default) == 0


def test_non_noop_slice_preserved():
    """Ensure that a slice with end=-1 (dropping last row) is NOT eliminated.

    Regression test for a bug where end=-1 was treated like an inferred
    dimension (reshape semantics) leading to incorrect elimination.
    """
    torch.set_default_device(DEVICE_TYPE)
    x = torch.randn(16, 16)

    class SliceModel(torch.nn.Module):
        def forward(self, x):
            base = x.clone()
            src = torch.ones(15, 16)
            y = torch.slice_scatter(base, src, dim=0, start=0, end=-1)
            return x[0:-1, :], y

    vllm_config = VllmConfig(
        compilation_config=CompilationConfig(
            mode=CompilationMode.VLLM_COMPILE,
            pass_config=PassConfig(eliminate_noops=True),
        )
    )
    with vllm.config.set_current_vllm_config(vllm_config):
        noop_pass = NoOpEliminationPass(vllm_config)
        backend = TestBackend(noop_pass)
        model = SliceModel()
        ref = model(x)
        compiled = torch.compile(model, backend=backend)
        out = compiled(x)
        torch.testing.assert_close(ref, out)
        # The slice should remain (not a no-op).
        assert backend.op_count(torch.ops.aten.slice.Tensor) == 1
        assert backend.op_count(torch.ops.aten.slice_scatter.default) == 1


def test_slice_scatter_with_omitted_end_preserved():
    """A `slice_scatter` traced without its trailing default arguments compiles
    and, as it is not a no-op, stays in the graph."""
    torch.set_default_device(DEVICE_TYPE)
    x = torch.randn(12, 16)

    class Model(torch.nn.Module):
        def forward(self, x):
            return torch.slice_scatter(torch.ones(16, 16), x + 1, start=4)

    vllm_config = VllmConfig(
        compilation_config=CompilationConfig(
            mode=CompilationMode.VLLM_COMPILE,
            pass_config=PassConfig(eliminate_noops=True),
        )
    )
    with set_current_vllm_config(vllm_config):
        backend = TestBackend(NoOpEliminationPass(vllm_config))
        model = Model()
        ref = model(x)
        out = torch.compile(model, backend=backend)(x)
        torch.testing.assert_close(ref, out)
        assert backend.op_count(torch.ops.aten.slice_scatter.default) == 1


def test_view_chain_eliminated():
    """View chains collapse like reshape chains. Inductor turns Dynamo's views
    into reshapes, but vLLM IR lowering traces impls in as aten.view; a leftover
    view round-trip blocks Inductor fusions (e.g. QK-norm + RoPE)."""
    from torch.fx.experimental.proxy_tensor import make_fx

    def f(x):
        a = x * 2
        b = a.view(-1, 32, 128).view(-1, 4096).view(-1, 32, 128)
        c = a.view(8, 4096)
        return b + 1, c + 1

    x = torch.randn(8, 4096)
    gm = make_fx(f, tracing_mode="fake")(x)
    view = torch.ops.aten.view.default
    assert len(gm.graph.find_nodes(op="call_function", target=view)) == 4

    vllm_config = VllmConfig(
        compilation_config=CompilationConfig(
            pass_config=PassConfig(eliminate_noops=True),
        )
    )
    with vllm.config.set_current_vllm_config(vllm_config):
        NoOpEliminationPass(vllm_config)(gm.graph)
    gm.recompile()

    assert len(gm.graph.find_nodes(op="call_function", target=view)) == 1
    torch.testing.assert_close(gm(x), f(x))


def test_copying_reshape_not_bypassed():
    """After IR lowering the graph may hold in-place ops. A reshape of a
    non-contiguous tensor copies, so a later view must keep reading the mutated
    copy instead of being rebound to the base."""
    from torch.fx.experimental.proxy_tensor import make_fx

    def f(x):
        a = x.t().reshape(32)
        a.add_(1)
        return a.view(8, 4)

    x = torch.randn(4, 8)
    gm = make_fx(f, tracing_mode="fake", pre_dispatch=True)(x)
    (reshape,) = gm.graph.find_nodes(
        op="call_function", target=torch.ops.aten.reshape.default
    )
    (view,) = gm.graph.find_nodes(
        op="call_function", target=torch.ops.aten.view.default
    )
    # As in lowered graphs, read the mutated tensor via its producer node.
    view.update_arg(0, reshape)
    gm.recompile()

    vllm_config = VllmConfig(
        compilation_config=CompilationConfig(
            pass_config=PassConfig(eliminate_noops=True),
        )
    )
    with vllm.config.set_current_vllm_config(vllm_config):
        NoOpEliminationPass(vllm_config, graph_may_mutate=True)(gm.graph)
    gm.recompile()

    assert view.args[0] is reshape
    torch.testing.assert_close(gm(x), f(x))
