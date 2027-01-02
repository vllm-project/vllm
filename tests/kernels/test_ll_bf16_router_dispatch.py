# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Device-free dispatch and split-K default tests for the ll_bf16 router path."""

import pytest
import torch

_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class _Platform:
    def __init__(self, *, capability: int, is_cuda: bool = True):
        self._capability = capability
        self._is_cuda = is_cuda

    def is_cuda(self) -> bool:
        return self._is_cuda

    def is_rocm(self) -> bool:
        return False

    def is_device_capability(self, capability) -> bool:
        if isinstance(capability, tuple):
            capability = 10 * capability[0] + capability[1]
        return self._capability == capability

    def is_device_capability_family(self, capability: int) -> bool:
        return self._capability // 10 == capability // 10


def _make_router_gate_linear(
    monkeypatch,
    *,
    capability: int = 120,
    input_size: int = 5120,
    output_size: int = 384,
    bias: bool = False,
    params_dtype: torch.dtype = torch.bfloat16,
    out_dtype: torch.dtype | None = torch.float32,
    force_fp32_compute: bool = False,
    ll_bf16_available: bool = True,
):
    for target in (
        "vllm.model_executor.layers.linear",
        "vllm.model_executor.parameter",
    ):
        monkeypatch.setattr(f"{target}.get_tensor_model_parallel_rank", lambda: 0)
        monkeypatch.setattr(f"{target}.get_tensor_model_parallel_world_size", lambda: 1)

    from vllm.model_executor.layers.fused_moe.router import gate_linear

    monkeypatch.setattr(
        gate_linear,
        "current_platform",
        _Platform(capability=capability),
    )
    monkeypatch.setattr(
        "vllm.model_executor.kernels.linear.cute_dsl.ll_bf16.is_available",
        lambda: ll_bf16_available,
    )
    return gate_linear.GateLinear(
        input_size=input_size,
        output_size=output_size,
        bias=bias,
        out_dtype=out_dtype,
        params_dtype=params_dtype,
        force_fp32_compute=force_fp32_compute,
    )


# =================================================================
# SM12x ll_bf16 router dispatch
# =================================================================


@pytest.mark.parametrize(
    ("input_size", "output_size"),
    [(5120, 384), (2048, 64), (3072, 512), (7168, 384)],
)
def test_sm120_gate_linear_enables_ll_bf16_for_router_shapes(
    monkeypatch, input_size, output_size
):
    gate = _make_router_gate_linear(
        monkeypatch, input_size=input_size, output_size=output_size
    )

    assert not gate.allow_specialized_router_gemm
    assert not gate.allow_fp32_router_gemm
    assert not gate.allow_bf16x3_router_gemm
    assert not gate.allow_ll_fp32w_gemm
    assert gate.allow_ll_bf16_gemm
    assert gate.LL_BF16_MAX_TOKENS == 32


@pytest.mark.parametrize("ll_bf16_available", [True, False])
def test_sm120_gate_linear_force_fp32_compute(monkeypatch, ll_bf16_available):
    # Mistral 5 and Nemotron-H build their router with force_fp32_compute.
    gate = _make_router_gate_linear(
        monkeypatch,
        input_size=3072,
        output_size=512,
        force_fp32_compute=True,
        ll_bf16_available=ll_bf16_available,
    )

    expected = torch.bfloat16 if ll_bf16_available else torch.float32
    assert gate.weight.dtype == expected
    assert gate.allow_ll_bf16_gemm == ll_bf16_available


def test_sm120_gate_linear_set_out_dtype_enables_ll_bf16(monkeypatch):
    gate = _make_router_gate_linear(monkeypatch, out_dtype=None)
    assert not gate.allow_ll_bf16_gemm

    gate.set_out_dtype(torch.float32)

    assert gate.allow_ll_bf16_gemm
    assert gate.LL_BF16_MAX_TOKENS == 32


@pytest.mark.parametrize(
    ("params_dtype", "bias", "out_dtype"),
    [
        (torch.bfloat16, True, torch.float32),
        (torch.float32, False, torch.float32),
        (torch.bfloat16, False, torch.bfloat16),
    ],
)
def test_sm120_gate_linear_ll_bf16_guards(monkeypatch, params_dtype, bias, out_dtype):
    gate = _make_router_gate_linear(
        monkeypatch,
        params_dtype=params_dtype,
        bias=bias,
        out_dtype=out_dtype,
    )

    assert not gate.allow_ll_bf16_gemm


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize(("capability", "limit"), [(90, 16), (100, 16), (120, 32)])
@pytest.mark.parametrize("small_first", [False, True])
def test_gate_linear_dispatch_limit(
    monkeypatch, compiled, capability, limit, small_first
):
    """The batch size selects the kernel at run time, also in a compiled graph.

    vLLM drops the Dynamo guards, so a Python branch on the batch size keeps
    the choice of the first traced batch.
    """
    gate = _make_router_gate_linear(monkeypatch, capability=capability).to(_DEVICE)
    from vllm.model_executor.kernels.linear.cute_dsl import ll_bf16

    calls = []

    def fake_ll_bf16(x, weight):
        calls.append(("ll_bf16", x.shape[0]))
        return x.new_zeros((x.shape[0], weight.shape[0]), dtype=torch.float32)

    def fake_mm(a, b, out_dtype=None):
        calls.append(("mm", a.shape[0]))
        return a.new_zeros((a.shape[0], b.shape[1]), dtype=out_dtype)

    monkeypatch.setattr(ll_bf16, "ll_bf16_gemm", fake_ll_bf16)
    monkeypatch.setattr(torch, "mm", fake_mm)
    if compiled:
        # Dropped guards can reuse a previous case's platform-specific limit.
        torch.compiler.reset()
        gate.compile(
            backend="eager",
            fullgraph=True,
            dynamic=True,
            options={"guard_filter_fn": torch.compiler.skip_all_guards_unsafe},
        )
    cases = [(40, "mm"), (limit + 1, "mm"), (limit, "ll_bf16"), (1, "ll_bf16")]
    if small_first:
        cases = cases[2:3] + cases[:2] + cases[3:]
    for tokens, kernel in cases:
        x = torch.randn(tokens, 5120, dtype=torch.bfloat16, device=_DEVICE)
        out, bias = gate(x)
        assert bias is None
        assert out.shape == (tokens, 384)
        assert out.dtype == torch.float32
        assert calls.pop() == (kernel, tokens)

    empty = x.new_empty((0, x.shape[1]))
    out, _ = gate(empty)
    assert out.shape == (0, 384)
    assert out.dtype == torch.float32
    assert not calls


@pytest.mark.parametrize(
    ("capability", "K", "N", "M", "backend", "split_k", "num_stages", "bs"),
    [
        (120, 5120, 384, 1, "dotprod", 0, 0, 128),
        (120, 5120, 384, 4, "dotprod", 0, 0, 128),
        (120, 5120, 384, 5, "splitk", 2, 4, 0),
        (120, 5120, 384, 32, "splitk", 2, 4, 0),
        (120, 3072, 512, 12, "splitk", 2, 4, 0),
        (120, 7168, 256, 32, "splitk", 2, 4, 0),
        (100, 5120, 384, 12, "splitk", 6, 4, 0),
        (100, 4096, 256, 9, "splitk", 8, 2, 0),
    ],
)
def test_ll_bf16_sm120_default_splitk(
    monkeypatch, capability, K, N, M, backend, split_k, num_stages, bs
):
    import vllm.platforms as platforms
    from vllm.model_executor.kernels.linear.cute_dsl import ll_bf16

    monkeypatch.setattr(platforms, "current_platform", _Platform(capability=capability))
    key = ll_bf16.LLBf16Gemm().dispatch(M=M, K=K, N=N)

    assert key.backend == backend
    if backend == "dotprod":
        assert key.bs == bs
    else:
        assert (key.split_k, key.num_stages) == (split_k, num_stages)
