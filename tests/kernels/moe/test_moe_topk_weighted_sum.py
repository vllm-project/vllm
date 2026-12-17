# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the fused MoE top-k weighted reduction and Marlin dispatch."""

from __future__ import annotations

import types
from types import SimpleNamespace

import pytest
import torch

import vllm._custom_ops as ops
import vllm.model_executor.layers.fused_moe.experts.marlin_moe as marlin
from vllm.model_executor.layers.fused_moe import MoEActivation
from vllm.model_executor.layers.fused_moe.experts.marlin_moe import (
    MarlinExperts,
    fused_marlin_moe,
)
from vllm.model_executor.layers.quantization.utils.marlin_utils_fp4 import (
    rand_marlin_weight_nvfp4_like,
)
from vllm.platforms import current_platform
from vllm.scalar_type import scalar_types


def _kernel_available() -> bool:
    try:
        return torch.cuda.is_available() and ops.moe_topk_weighted_sum_supported()
    except Exception:
        return False


KERNEL_AVAILABLE = _kernel_available()
requires_kernel = pytest.mark.skipif(
    not KERNEL_AVAILABLE,
    reason="needs a supported device with the moe_topk_weighted_sum op loaded",
)


class _FakePlatform:
    def __init__(
        self, capability: tuple[int, int] = (7, 5), is_cuda: bool = True
    ) -> None:
        self.capability = capability
        self._is_cuda = is_cuda

    def is_cuda(self) -> bool:
        return self._is_cuda

    def get_device_capability(self, device_id: int = 0) -> tuple[int, int]:
        return self.capability

    def has_device_capability(
        self, capability: tuple[int, int] | int, device_id: int = 0
    ) -> bool:
        required = (
            capability
            if isinstance(capability, tuple)
            else (capability // 10, capability % 10)
        )
        return self.capability >= required


def _eager_topk_weighted_sum(
    x: torch.Tensor, topk_weights: torch.Tensor
) -> torch.Tensor:
    weighted = x.clone()
    weighted.mul_(topk_weights[:, :, None].float())
    out = torch.empty((x.shape[0], x.shape[2]), dtype=x.dtype, device=x.device)
    if x.shape[0] > 0:
        ops.moe_sum(weighted, out)
    return out


def _manual_topk_weighted_sum(
    x: torch.Tensor, topk_weights: torch.Tensor
) -> torch.Tensor:
    acc = torch.zeros((x.shape[0], x.shape[2]), dtype=torch.float32, device=x.device)
    for t in range(x.shape[1]):
        product = (x[:, t, :].float() * topk_weights[:, t : t + 1]).to(x.dtype)
        acc += product.float()
    return acc.to(x.dtype)


def test_supported_requires_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        ops, "current_platform", _FakePlatform(capability=(7, 5), is_cuda=False)
    )
    assert not ops.moe_topk_weighted_sum_supported()


@pytest.mark.parametrize(
    ("capability", "expected"),
    [((7, 0), False), ((7, 5), True), ((8, 0), True), ((9, 0), True)],
)
def test_supported_uses_minimum_capability(
    monkeypatch: pytest.MonkeyPatch,
    capability: tuple[int, int],
    expected: bool,
) -> None:
    monkeypatch.setattr(ops, "current_platform", _FakePlatform(capability))
    monkeypatch.setattr(ops, "_moe_topk_weighted_sum_op_loaded", lambda: True)
    assert ops.moe_topk_weighted_sum_supported(device_index=0) is expected


def test_supported_caches_capability_per_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    platform = _FakePlatform((7, 5))
    calls: list[int] = []

    def has_device_capability(
        capability: tuple[int, int] | int, device_id: int = 0
    ) -> bool:
        calls.append(device_id)
        return _FakePlatform.has_device_capability(platform, capability, device_id)

    monkeypatch.setattr(platform, "has_device_capability", has_device_capability)
    monkeypatch.setattr(ops, "current_platform", platform)
    monkeypatch.setattr(ops, "_moe_topk_weighted_sum_op_loaded", lambda: True)
    monkeypatch.setattr(ops, "_moe_topk_weighted_sum_support_cache", {})
    assert ops.moe_topk_weighted_sum_supported(device_index=0)
    assert ops.moe_topk_weighted_sum_supported(device_index=0)
    assert ops.moe_topk_weighted_sum_supported(device_index=1)
    assert calls == [0, 1]


@requires_kernel
def test_supported_when_op_loaded() -> None:
    assert ops.moe_topk_weighted_sum_supported()


@requires_kernel
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    ("m", "topk", "k"),
    [
        (1, 1, 8),
        (1, 8, 2048),
        (7, 3, 24),
        (32, 8, 2048),
        (33, 4, 4096),
        (5, 8, 2056),
        (64, 6, 128),
        (3, 5, 16),
    ],
)
def test_moe_topk_weighted_sum_matches_eager_bit_exact(
    m: int, topk: int, k: int, dtype: torch.dtype
) -> None:
    torch.manual_seed(0)
    device = torch.device("cuda")
    x = torch.randn((m, topk, k), dtype=dtype, device=device)
    topk_weights = torch.rand((m, topk), dtype=torch.float32, device=device)
    out = torch.full((m, k), float("nan"), dtype=dtype, device=device)

    ops.moe_topk_weighted_sum(x, topk_weights, out)
    torch.accelerator.synchronize()

    assert torch.equal(out, _eager_topk_weighted_sum(x, topk_weights))
    assert torch.equal(out, _manual_topk_weighted_sum(x, topk_weights))


@requires_kernel
def test_moe_topk_weighted_sum_opcheck() -> None:
    from tests.kernels.utils import opcheck

    x = torch.randn((4, 8, 2048), dtype=torch.float16, device="cuda")
    topk_weights = torch.rand((4, 8), dtype=torch.float32, device="cuda")
    out = torch.empty((4, 2048), dtype=torch.float16, device="cuda")
    opcheck(torch.ops._moe_C.moe_topk_weighted_sum, (x, topk_weights, out))


@requires_kernel
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_moe_topk_weighted_sum_large_products_and_zeros(dtype: torch.dtype) -> None:
    device = torch.device("cuda")
    x = torch.rand((4, 5, 64), dtype=dtype, device=device) * 2000.0
    topk_weights = torch.rand((4, 5), dtype=torch.float32, device=device) * 10.0
    topk_weights[0].zero_()
    x[1].zero_()
    out = torch.empty((4, 64), dtype=dtype, device=device)

    ops.moe_topk_weighted_sum(x, topk_weights, out)
    torch.accelerator.synchronize()

    assert torch.equal(out, _eager_topk_weighted_sum(x, topk_weights))
    assert torch.equal(out, _manual_topk_weighted_sum(x, topk_weights))
    assert torch.count_nonzero(out[0]) == 0
    assert torch.count_nonzero(out[1]) == 0


@requires_kernel
def test_moe_topk_weighted_sum_empty_tokens_noop() -> None:
    device = torch.device("cuda")
    for topk, k in ((8, 2048), (8, 0), (0, 16)):
        x = torch.empty((0, topk, k), dtype=torch.float16, device=device)
        topk_weights = torch.empty((0, topk), dtype=torch.float32, device=device)
        out = torch.empty((0, k), dtype=torch.float16, device=device)

        ops.moe_topk_weighted_sum(x, topk_weights, out)
        torch.accelerator.synchronize()
        assert out.numel() == 0


@requires_kernel
def test_moe_topk_weighted_sum_rejects_invalid_inputs() -> None:
    device = torch.device("cuda")
    x = torch.randn((2, 3, 16), dtype=torch.float16, device=device)
    topk_weights = torch.rand((2, 3), dtype=torch.float32, device=device)
    out = torch.empty((2, 16), dtype=torch.float16, device=device)
    misaligned_x = torch.randn((2 * 3 * 16 + 1,), dtype=torch.float16, device=device)[
        1:
    ].view(2, 3, 16)
    misaligned_out = torch.empty((2 * 16 + 1,), dtype=torch.float16, device=device)[
        1:
    ].view(2, 16)
    noncontig_x = torch.randn((2, 16, 3), dtype=torch.float16, device=device).transpose(
        1, 2
    )
    noncontig_weights = (
        torch.rand((3, 2), dtype=torch.float32, device=device)
        .contiguous()
        .transpose(0, 1)
    )
    noncontig_out = (
        torch.empty((16, 2), dtype=torch.float16, device=device)
        .contiguous()
        .transpose(0, 1)
    )
    assert misaligned_x.is_contiguous() and misaligned_x.data_ptr() % 16 != 0
    assert misaligned_out.is_contiguous() and misaligned_out.data_ptr() % 16 != 0
    assert not noncontig_x.is_contiguous()
    assert not noncontig_weights.is_contiguous()
    assert not noncontig_out.is_contiguous()
    shared_x_weights = torch.zeros(
        (2 * 3 * 16 // 2,), dtype=torch.float32, device=device
    )
    overlapping_x = shared_x_weights.view(torch.float16).view(2, 3, 16)
    overlapping_weights = shared_x_weights[: 2 * 3].view(2, 3)
    shared_weights_out = torch.zeros((16,), dtype=torch.float32, device=device)
    overlapping_out = shared_weights_out.view(torch.float16).view(2, 16)
    overlapping_out_weights = shared_weights_out[: 2 * 3].view(2, 3)

    cases = {
        "x_bf16_out_fp16": (x.to(torch.bfloat16), topk_weights, out),
        "w_fp16": (x, topk_weights.to(torch.float16), out),
        "out_bf16_x_fp16": (x, topk_weights, out.to(torch.bfloat16)),
        "x_fp32": (x.float(), topk_weights, out.float()),
        "x_dim2": (x[0], topk_weights, out),
        "w_dim1": (x, topk_weights[0], out),
        "out_dim3": (x, topk_weights, out.unsqueeze(0)),
        "w_rows": (x, torch.rand((1, 3), dtype=torch.float32, device=device), out),
        "w_cols": (x, torch.rand((2, 2), dtype=torch.float32, device=device), out),
        "out_rows": (
            x,
            topk_weights,
            torch.empty((1, 16), dtype=torch.float16, device=device),
        ),
        "out_cols": (
            x,
            topk_weights,
            torch.empty((2, 8), dtype=torch.float16, device=device),
        ),
        "k_not_mult8": (
            torch.randn((2, 3, 12), dtype=torch.float16, device=device),
            topk_weights,
            torch.empty((2, 12), dtype=torch.float16, device=device),
        ),
        "k_zero": (
            torch.empty((2, 3, 0), dtype=torch.float16, device=device),
            topk_weights,
            torch.empty((2, 0), dtype=torch.float16, device=device),
        ),
        "topk_zero": (
            torch.empty((2, 0, 16), dtype=torch.float16, device=device),
            torch.empty((2, 0), dtype=torch.float32, device=device),
            out,
        ),
        "x_noncontig": (noncontig_x, topk_weights, out),
        "w_noncontig": (x, noncontig_weights, out),
        "out_noncontig": (x, topk_weights, noncontig_out),
        "x_misaligned": (misaligned_x, topk_weights, out),
        "out_misaligned": (x, topk_weights, misaligned_out),
        "x_out_overlap": (x, topk_weights, x.view(-1)[: 2 * 16].view(2, 16)),
        "x_weights_overlap": (overlapping_x, overlapping_weights, out),
        "weights_out_overlap": (x, overlapping_out_weights, overlapping_out),
        "x_cpu_w_cuda": (x.cpu(), topk_weights, out),
        "x_wrong_device": (x, topk_weights.cpu(), out),
    }
    for name, args in cases.items():
        with pytest.raises(RuntimeError):
            ops.moe_topk_weighted_sum(*args)
            pytest.fail(f"expected RuntimeError for {name}")

    with pytest.raises((NotImplementedError, RuntimeError)):
        ops.moe_topk_weighted_sum(x.cpu(), topk_weights.cpu(), out.cpu())


@requires_kernel
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_moe_topk_weighted_sum_cuda_graph_capture_and_replay(
    dtype: torch.dtype,
) -> None:
    device = torch.device("cuda")
    m, topk, k = 16, 8, 512
    torch.manual_seed(0)
    x = torch.randn((m, topk, k), dtype=dtype, device=device)
    topk_weights = torch.rand((m, topk), dtype=torch.float32, device=device)
    out = torch.empty((m, k), dtype=dtype, device=device)

    # Warm up outside capture.
    ops.moe_topk_weighted_sum(x, topk_weights, out)
    torch.accelerator.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        ops.moe_topk_weighted_sum(x, topk_weights, out)
    graph.replay()
    torch.accelerator.synchronize()
    first = out.clone()
    assert torch.equal(first, _eager_topk_weighted_sum(x, topk_weights))

    new_x = torch.randn_like(x)
    new_weights = torch.rand_like(topk_weights)
    x.copy_(new_x)
    topk_weights.copy_(new_weights)
    graph.replay()
    torch.accelerator.synchronize()
    assert torch.equal(out, _eager_topk_weighted_sum(new_x, new_weights))


@requires_kernel
@pytest.mark.parametrize("capability", [(7, 5), (8, 0), (9, 0)])
def test_warmup_launches_expected_shapes(
    monkeypatch: pytest.MonkeyPatch, capability: tuple[int, int]
) -> None:
    calls: list[tuple[torch.dtype, tuple[int, ...], tuple[int, ...]]] = []
    monkeypatch.setattr(ops, "_moe_topk_weighted_sum_op_loaded", lambda: True)
    monkeypatch.setattr(ops, "current_platform", _FakePlatform(capability))
    monkeypatch.setattr(
        ops,
        "moe_topk_weighted_sum",
        lambda x, weights, out: calls.append(
            (x.dtype, tuple(x.shape), tuple(out.shape))
        ),
    )
    ops.warmup_moe_topk_weighted_sum(device_index=0)
    assert calls == [
        (torch.float16, (1, 8, 2048), (1, 2048)),
        (torch.float16, (32, 8, 2048), (32, 2048)),
        (torch.bfloat16, (1, 8, 2048), (1, 2048)),
        (torch.bfloat16, (32, 8, 2048), (32, 2048)),
    ]


def test_warmup_noop_when_unavailable_or_unsupported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[object] = []
    monkeypatch.setattr(
        ops,
        "moe_topk_weighted_sum",
        lambda *args: calls.append(args),
    )
    monkeypatch.setattr(ops, "current_platform", _FakePlatform((7, 5)))
    monkeypatch.setattr(ops, "_moe_topk_weighted_sum_op_loaded", lambda: False)
    ops.warmup_moe_topk_weighted_sum(device_index=0)
    assert calls == []

    monkeypatch.setattr(ops, "_moe_topk_weighted_sum_op_loaded", lambda: True)
    monkeypatch.setattr(ops, "current_platform", _FakePlatform((7, 0)))
    ops.warmup_moe_topk_weighted_sum(device_index=0)
    assert calls == []

    monkeypatch.setattr(ops, "current_platform", _FakePlatform((7, 5), is_cuda=False))
    ops.warmup_moe_topk_weighted_sum(device_index=0)
    assert calls == []


def _marlin_worker(device: object, *, matching: bool = True) -> SimpleNamespace:
    experts = object.__new__(MarlinExperts)
    experts.quant_config = SimpleNamespace(
        use_int4_w4a16=False,
        use_int8_w8a16=False,
        use_mxfp4_w4a16=not matching,
        use_nvfp4_w4a16=matching,
        g2_alphas=torch.zeros(1) if matching else None,
    )
    layer = SimpleNamespace(
        quant_method=SimpleNamespace(moe_kernel=SimpleNamespace(fused_experts=experts))
    )
    model = SimpleNamespace(modules=lambda: [layer])
    return SimpleNamespace(device=device, get_model=lambda: model)


def _worker_without_marlin(device: object) -> SimpleNamespace:
    model = SimpleNamespace(modules=lambda: [])
    return SimpleNamespace(device=device, get_model=lambda: model)


def test_kernel_warmup_calls_vllm_warmup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm.model_executor.warmup import kernel_warmup as warmup_module

    monkeypatch.setattr(warmup_module.current_platform, "is_cuda", lambda: True)
    called: list[int | None] = []
    monkeypatch.setattr(
        ops,
        "warmup_moe_topk_weighted_sum",
        lambda device_index=None: called.append(device_index),
    )
    worker = _worker_without_marlin(torch.device("cuda", 3))
    warmup_module._warmup_moe_topk_weighted_sum(worker)
    assert called == []

    worker = _marlin_worker(torch.device("cuda", 3))
    warmup_module._warmup_moe_topk_weighted_sum(worker)
    assert called == [3]

    worker = _marlin_worker(2)
    warmup_module._warmup_moe_topk_weighted_sum(worker)
    assert called == [3, 2]

    worker = _marlin_worker(torch.device("cuda", 3), matching=False)
    warmup_module._warmup_moe_topk_weighted_sum(worker)
    assert called == [3, 2]

    worker = _worker_without_marlin(torch.device("cuda", 3))
    worker.get_draft_model = lambda: _marlin_worker(torch.device("cuda", 3)).get_model()
    warmup_module._warmup_moe_topk_weighted_sum(worker)
    assert called == [3, 2, 3]

    worker = _worker_without_marlin(torch.device("cuda", 3))
    worker.get_draft_model = lambda: _marlin_worker(
        torch.device("cuda", 3), matching=False
    ).get_model()
    warmup_module._warmup_moe_topk_weighted_sum(worker)
    assert called == [3, 2, 3]

    monkeypatch.setattr(warmup_module.current_platform, "is_cuda", lambda: False)
    warmup_module._warmup_moe_topk_weighted_sum(worker)
    assert called == [3, 2, 3]


@requires_kernel
def test_warmup_runs_real_kernel_and_enables_cuda_graph(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    device_index = torch.accelerator.current_device_index()
    calls: list[tuple[torch.dtype, tuple[int, ...]]] = []
    real_op = ops.moe_topk_weighted_sum

    def spy_op(x: torch.Tensor, weights: torch.Tensor, out: torch.Tensor) -> None:
        calls.append((x.dtype, tuple(x.shape)))
        real_op(x, weights, out)

    monkeypatch.setattr(ops, "moe_topk_weighted_sum", spy_op)
    ops.warmup_moe_topk_weighted_sum(device_index=device_index)
    torch.accelerator.synchronize()
    assert calls == [
        (torch.float16, (1, 8, 2048)),
        (torch.float16, (32, 8, 2048)),
        (torch.bfloat16, (1, 8, 2048)),
        (torch.bfloat16, (32, 8, 2048)),
    ]

    device = torch.device("cuda", device_index)
    torch.manual_seed(0)
    x = torch.randn((4, 8, 2048), dtype=torch.float16, device=device)
    weights = torch.rand((4, 8), dtype=torch.float32, device=device)
    out = torch.empty((4, 2048), dtype=torch.float16, device=device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        ops.moe_topk_weighted_sum(x, weights, out)
    graph.replay()
    torch.accelerator.synchronize()
    assert torch.equal(out, _manual_topk_weighted_sum(x, weights))


@requires_kernel
def test_kernel_warmup_helper_runs_real_kernel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm.model_executor.warmup import kernel_warmup as warmup_module

    device_index = torch.accelerator.current_device_index()
    warmup_devices: list[int | None] = []
    kernel_calls: list[tuple[torch.dtype, tuple[int, ...]]] = []
    real_warmup = ops.warmup_moe_topk_weighted_sum
    real_op = ops.moe_topk_weighted_sum

    def spy_warmup(device_index_arg: int | None = None) -> None:
        warmup_devices.append(device_index_arg)
        real_warmup(device_index_arg)

    def spy_op(x: torch.Tensor, weights: torch.Tensor, out: torch.Tensor) -> None:
        kernel_calls.append((x.dtype, tuple(x.shape)))
        real_op(x, weights, out)

    monkeypatch.setattr(ops, "warmup_moe_topk_weighted_sum", spy_warmup)
    monkeypatch.setattr(ops, "moe_topk_weighted_sum", spy_op)
    worker = _marlin_worker(torch.device("cuda", device_index))
    warmup_module._warmup_moe_topk_weighted_sum(worker)
    torch.accelerator.synchronize()
    assert warmup_devices == [device_index]
    assert kernel_calls == [
        (torch.float16, (1, 8, 2048)),
        (torch.float16, (32, 8, 2048)),
        (torch.bfloat16, (1, 8, 2048)),
        (torch.bfloat16, (32, 8, 2048)),
    ]


def _make_experts(
    *,
    hooked: bool = False,
    custom_moe_sum: object | None = None,
    lora_context: object | None = None,
    **overrides: object,
) -> SimpleNamespace:
    experts = SimpleNamespace()
    experts.w1_scale = torch.empty(0)
    experts.w2_scale = torch.empty(0)
    experts.w1_bias = None
    experts.w2_bias = None
    experts.g1_alphas = torch.zeros(1)
    experts.g2_alphas = torch.zeros(1)
    experts.w1_zp = None
    experts.w2_zp = None
    experts.quant_type_id = scalar_types.float4_e2m1f.id
    experts.activation_config = None
    experts.activation = lambda *args, **kwargs: None
    experts.emulate_mxfp8_activations = False
    experts._lora_context = lora_context
    experts._hooked = hooked
    experts._uses_post_gemm2_hook = lambda m: experts._hooked
    experts._maybe_emulate_act_quant = lambda x: x
    experts.hook_calls = []
    experts._run_post_gemm2_hook = lambda routed, out: experts.hook_calls.append(
        (routed, out)
    )
    if custom_moe_sum is None:
        experts.moe_sum = types.MethodType(MarlinExperts.moe_sum, experts)
    else:
        experts.moe_sum = custom_moe_sum
    for name, value in overrides.items():
        setattr(experts, name, value)
    return experts


def _setup_marlin_dispatch(
    monkeypatch: pytest.MonkeyPatch,
    *,
    capability: tuple[int, int] = (7, 5),
    op_supported: bool = True,
    invoke_callback: bool = True,
) -> dict[str, object]:
    record: dict[str, object] = {
        "op_calls": [],
        "moe_sum_calls": [],
        "fused_kwargs": None,
        "invoke_callback": invoke_callback,
    }
    monkeypatch.setattr(marlin, "current_platform", _FakePlatform(capability))
    monkeypatch.setattr(ops, "current_platform", _FakePlatform(capability))
    monkeypatch.setattr(ops, "_moe_topk_weighted_sum_op_loaded", lambda: op_supported)

    def fake_fused_op(x: torch.Tensor, weights: torch.Tensor, out: torch.Tensor):
        record["op_calls"].append((x, weights, out))

    monkeypatch.setattr(marlin.ops, "moe_topk_weighted_sum", fake_fused_op)

    def fake_moe_sum(*args: object, **kwargs: object):
        record["moe_sum_calls"].append((args, kwargs))

    monkeypatch.setattr(marlin.ops, "moe_sum", fake_moe_sum)

    def fake_fused_marlin_moe(**kwargs):
        record["fused_kwargs"] = kwargs
        if record["invoke_callback"]:
            hidden = kwargs["hidden_states"]
            topk = kwargs["topk_ids"].shape[1]
            row_x = torch.zeros(
                (hidden.shape[0], topk, hidden.shape[1]), dtype=hidden.dtype
            )
            kwargs["moe_sum"](
                row_x, kwargs["output"], kwargs["topk_ids"], kwargs["expert_map"]
            )
        return kwargs["output"]

    monkeypatch.setattr(marlin, "fused_marlin_moe", fake_fused_marlin_moe)
    return record


def _call_marlin_apply(
    experts: SimpleNamespace,
    *,
    hidden_states: torch.Tensor,
    output: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    expert_map: torch.Tensor | None = None,
    apply_router_weight_on_input: bool = False,
    workspace2: torch.Tensor | None = None,
) -> None:
    if workspace2 is None:
        workspace2 = torch.empty(0)
    MarlinExperts.apply(
        experts,
        output=output,
        hidden_states=hidden_states,
        w1=torch.empty(0),
        w2=torch.empty(0),
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        activation=MoEActivation.SILU,
        global_num_experts=4,
        expert_map=expert_map,
        a1q_scale=None,
        a2_scale=None,
        workspace13=torch.empty(0),
        workspace2=workspace2,
        expert_tokens_meta=None,
        apply_router_weight_on_input=apply_router_weight_on_input,
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("capability", [(7, 5), (8, 0), (9, 0)])
def test_marlin_apply_fuses_when_supported(
    monkeypatch: pytest.MonkeyPatch,
    dtype: torch.dtype,
    capability: tuple[int, int],
) -> None:
    record = _setup_marlin_dispatch(monkeypatch, capability=capability)
    experts = _make_experts()
    m, topk, k = 2, 4, 32
    hidden_states = torch.randn((m, k), dtype=dtype)
    output = torch.empty((m, k), dtype=dtype)
    topk_weights = torch.rand((m, topk), dtype=torch.float32)
    topk_ids = torch.zeros((m, topk), dtype=torch.int32)

    _call_marlin_apply(
        experts,
        hidden_states=hidden_states,
        output=output,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
    )

    kwargs = record["fused_kwargs"]
    assert kwargs["mul_topk_weights_in_gemm2"] is False
    assert len(record["op_calls"]) == 1
    x_arg, weights_arg, out_arg = record["op_calls"][0]
    assert x_arg.shape == (m, topk, k)
    assert x_arg.dtype == dtype
    assert weights_arg is topk_weights
    assert out_arg is output
    assert out_arg.dtype == dtype
    assert record["moe_sum_calls"] == []


def _expect_fallback(
    monkeypatch: pytest.MonkeyPatch,
    *,
    capability: tuple[int, int] = (7, 5),
    op_supported: bool = True,
    experts_overrides: dict[str, object] | None = None,
    hidden_states: torch.Tensor | None = None,
    output: torch.Tensor | None = None,
    topk_weights: torch.Tensor | None = None,
    topk_ids: torch.Tensor | None = None,
    expert_map: torch.Tensor | None = None,
    apply_router_weight_on_input: bool = False,
    workspace2: torch.Tensor | None = None,
    kernel_topk_weighting: bool = True,
) -> dict[str, object]:
    m, topk, k = 2, 4, 32
    if hidden_states is None:
        hidden_states = torch.randn((m, k), dtype=torch.float16)
    if output is None:
        output = torch.empty((m, k), dtype=torch.float16)
    if topk_weights is None:
        topk_weights = torch.rand((m, topk), dtype=torch.float32)
    if topk_ids is None:
        topk_ids = torch.zeros((m, topk), dtype=torch.int32)
    experts = _make_experts(**(experts_overrides or {}))
    record = _setup_marlin_dispatch(
        monkeypatch, capability=capability, op_supported=op_supported
    )
    _call_marlin_apply(
        experts,
        hidden_states=hidden_states,
        output=output,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        expert_map=expert_map,
        apply_router_weight_on_input=apply_router_weight_on_input,
        workspace2=workspace2,
    )
    kwargs = record["fused_kwargs"]
    assert kwargs["mul_topk_weights_in_gemm2"] is kernel_topk_weighting
    assert record["op_calls"] == []
    assert len(record["moe_sum_calls"]) == 1
    return record


def test_marlin_apply_falls_back_when_conditions_not_met(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    m, topk, k = 2, 4, 32
    hidden = torch.randn((m, k), dtype=torch.float16)
    output = torch.empty((m, k), dtype=torch.float16)
    weights = torch.rand((m, topk), dtype=torch.float32)

    _expect_fallback(monkeypatch, capability=(7, 0))
    _expect_fallback(monkeypatch, op_supported=False)
    _expect_fallback(monkeypatch, expert_map=torch.zeros((m,), dtype=torch.int32))
    _expect_fallback(
        monkeypatch, apply_router_weight_on_input=True, kernel_topk_weighting=True
    )
    _expect_fallback(
        monkeypatch,
        experts_overrides={"quant_type_id": scalar_types.uint4b8.id},
        kernel_topk_weighting=True,
    )
    _expect_fallback(
        monkeypatch,
        experts_overrides={"g2_alphas": None},
        kernel_topk_weighting=True,
    )
    _expect_fallback(
        monkeypatch,
        hidden_states=hidden.to(torch.bfloat16),
        output=output.to(torch.bfloat16),
        topk_weights=weights.to(torch.float16),
    )
    _expect_fallback(monkeypatch, hidden_states=hidden.to(torch.bfloat16))
    _expect_fallback(monkeypatch, topk_weights=weights.to(torch.float16))
    _expect_fallback(monkeypatch, output=output.to(torch.bfloat16))

    noncontig_hidden = torch.randn((k, m), dtype=torch.float16).t()
    noncontig_weights = torch.rand((topk, m), dtype=torch.float32).t()
    noncontig_output = torch.empty((k, m), dtype=torch.float16).t()
    noncontig_workspace2 = torch.empty((k, m), dtype=torch.float16).t()
    assert not noncontig_hidden.is_contiguous()
    assert not noncontig_weights.is_contiguous()
    assert not noncontig_output.is_contiguous()
    assert not noncontig_workspace2.is_contiguous()
    _expect_fallback(monkeypatch, hidden_states=noncontig_hidden)
    _expect_fallback(monkeypatch, topk_weights=noncontig_weights)
    _expect_fallback(monkeypatch, output=noncontig_output)
    _expect_fallback(monkeypatch, workspace2=noncontig_workspace2)

    _expect_fallback(
        monkeypatch,
        hidden_states=torch.empty((0, k), dtype=torch.float16),
        output=torch.empty((0, k), dtype=torch.float16),
        topk_weights=torch.empty((0, topk), dtype=torch.float32),
        topk_ids=torch.empty((0, topk), dtype=torch.int32),
    )
    _expect_fallback(
        monkeypatch,
        hidden_states=torch.randn((m, 12), dtype=torch.float16),
        output=torch.empty((m, 12), dtype=torch.float16),
    )
    _expect_fallback(
        monkeypatch,
        hidden_states=torch.empty((m, 0), dtype=torch.float16),
        output=torch.empty((m, 0), dtype=torch.float16),
    )
    _expect_fallback(
        monkeypatch,
        topk_weights=torch.rand((m, topk - 1), dtype=torch.float32),
        kernel_topk_weighting=True,
    )
    _expect_fallback(
        monkeypatch,
        topk_ids=torch.zeros((m, topk + 1), dtype=torch.int32),
        kernel_topk_weighting=True,
    )
    _expect_fallback(
        monkeypatch,
        topk_ids=torch.zeros((m - 1, topk), dtype=torch.int32),
        kernel_topk_weighting=True,
    )
    _expect_fallback(
        monkeypatch,
        output=torch.empty((m, k // 2), dtype=torch.float16),
    )

    misaligned_output = torch.empty((m * k + 1,), dtype=torch.float16)[1:].view(m, k)
    assert misaligned_output.is_contiguous()
    assert misaligned_output.data_ptr() % 16 != 0
    _expect_fallback(monkeypatch, output=misaligned_output)
    misaligned_workspace2 = torch.empty((m * k + 1,), dtype=torch.float16)[1:].view(
        m, k
    )
    assert misaligned_workspace2.is_contiguous()
    assert misaligned_workspace2.data_ptr() % 16 != 0
    _expect_fallback(monkeypatch, workspace2=misaligned_workspace2)

    noncontig_topk_ids = torch.zeros((topk, m), dtype=torch.int32).t()
    assert noncontig_topk_ids.shape == (m, topk)
    assert not noncontig_topk_ids.is_contiguous()
    _expect_fallback(monkeypatch, topk_ids=noncontig_topk_ids)
    _expect_fallback(
        monkeypatch,
        hidden_states=torch.randn((m, 1, k), dtype=torch.float16),
    )
    _expect_fallback(
        monkeypatch,
        topk_ids=torch.zeros((m, topk, 1), dtype=torch.int32),
        kernel_topk_weighting=True,
    )
    _expect_fallback(
        monkeypatch,
        experts_overrides={"w2_bias": torch.zeros(k, dtype=torch.float16)},
        kernel_topk_weighting=True,
    )
    _expect_fallback(
        monkeypatch,
        topk_weights=torch.empty((m, 0), dtype=torch.float32),
        topk_ids=torch.empty((m, 0), dtype=torch.int32),
    )


def test_marlin_apply_respects_custom_moe_sum(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    record = _setup_marlin_dispatch(monkeypatch)
    calls: list[tuple[torch.Size, torch.Tensor, torch.Tensor, torch.Tensor | None]] = []

    def custom_moe_sum(
        input: torch.Tensor,
        output: torch.Tensor,
        topk_ids: torch.Tensor,
        expert_map: torch.Tensor | None,
    ) -> None:
        calls.append((input.shape, output, topk_ids, expert_map))

    experts = _make_experts(custom_moe_sum=custom_moe_sum)
    m, topk, k = 2, 4, 32
    output = torch.empty((m, k), dtype=torch.float16)
    topk_ids = torch.zeros((m, topk), dtype=torch.int32)
    _call_marlin_apply(
        experts,
        hidden_states=torch.randn((m, k), dtype=torch.float16),
        output=output,
        topk_weights=torch.rand((m, topk), dtype=torch.float32),
        topk_ids=topk_ids,
    )
    assert record["fused_kwargs"]["mul_topk_weights_in_gemm2"] is True
    assert record["op_calls"] == []
    assert record["moe_sum_calls"] == []
    assert len(calls) == 1
    assert calls[0][0] == (m, topk, k)
    assert calls[0][1] is output
    assert calls[0][2] is topk_ids


def test_marlin_apply_post_gemm2_hook_falls_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    record = _setup_marlin_dispatch(monkeypatch)
    routed = object()
    monkeypatch.setattr(
        marlin,
        "route_major_moe_output",
        lambda input, topk_weights, topk_ids, expert_map: routed,
    )
    experts = _make_experts(hooked=True)
    m, topk, k = 2, 4, 32
    output = torch.empty((m, k), dtype=torch.float16)
    _call_marlin_apply(
        experts,
        hidden_states=torch.randn((m, k), dtype=torch.float16),
        output=output,
        topk_weights=torch.rand((m, topk), dtype=torch.float32),
        topk_ids=torch.zeros((m, topk), dtype=torch.int32),
    )
    assert record["fused_kwargs"]["mul_topk_weights_in_gemm2"] is False
    assert record["op_calls"] == []
    assert record["moe_sum_calls"] == []
    assert len(experts.hook_calls) == 1
    hook_routed, hook_output = experts.hook_calls[0]
    assert hook_routed is routed
    assert hook_output is output


def test_marlin_apply_lora_path_does_not_fuse(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    record = _setup_marlin_dispatch(monkeypatch, invoke_callback=False)
    experts = _make_experts(lora_context=object())
    m, topk, k = 2, 4, 32
    output = torch.empty((m, k), dtype=torch.float16)
    _call_marlin_apply(
        experts,
        hidden_states=torch.randn((m, k), dtype=torch.float16),
        output=output,
        topk_weights=torch.rand((m, topk), dtype=torch.float32),
        topk_ids=torch.zeros((m, topk), dtype=torch.int32),
    )
    kwargs = record["fused_kwargs"]
    assert "mul_topk_weights_in_gemm2" not in kwargs
    assert kwargs["moe_sum"].__name__ == "moe_sum_with_lora"
    assert record["op_calls"] == []
    assert record["moe_sum_calls"] == []


def _make_nvfp4_marlin_weights(
    w: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    qweights = []
    scales = []
    global_scales = []
    for i in range(w.shape[0]):
        _, qweight, scale, global_scale = rand_marlin_weight_nvfp4_like(w[i], 16)
        qweights.append(qweight)
        scales.append(scale)
        global_scales.append(global_scale)
    return (
        torch.stack(qweights).contiguous(),
        torch.stack(scales),
        torch.stack(global_scales),
    )


@requires_kernel
def test_marlin_moe_fused_reduction_matches_eager_weighted_sum() -> None:
    torch.manual_seed(0)
    device = torch.device("cuda")
    dtype = torch.float16
    m, k, n, e, topk = 2, 128, 128, 2, 2
    a = torch.randn((m, k), device=device, dtype=dtype) * 0.5
    w1 = torch.randn((e, 2 * n, k), device=device, dtype=dtype)
    w2 = torch.randn((e, k, n), device=device, dtype=dtype)
    w1_q, w1_s, w1_g = _make_nvfp4_marlin_weights(w1)
    w2_q, w2_s, w2_g = _make_nvfp4_marlin_weights(w2)
    topk_weights = torch.tensor(
        [[0.7, 0.3], [0.2, 0.8]], device=device, dtype=torch.float32
    )
    topk_ids = torch.tensor([[0, 1], [1, 0]], device=device, dtype=torch.int32)
    common = dict(
        hidden_states=a,
        w1=w1_q,
        w2=w2_q,
        bias1=None,
        bias2=None,
        w1_scale=w1_s,
        w2_scale=w2_s,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        quant_type_id=scalar_types.float4_e2m1f.id,
        global_num_experts=e,
        activation=MoEActivation.SILU,
        global_scale1=w1_g,
        global_scale2=w2_g,
        w1_zeros=None,
        w2_zeros=None,
        expert_map=None,
        mul_topk_weights_in_gemm2=False,
    )

    captured: dict[str, torch.Tensor] = {}

    def capture(
        input: torch.Tensor,
        output: torch.Tensor,
        topk_ids_arg: torch.Tensor,
        expert_map: torch.Tensor | None,
    ) -> None:
        captured["x"] = input.clone()

    raw_output = torch.empty((m, k), device=device, dtype=dtype)
    fused_marlin_moe(**common, moe_sum=capture, output=raw_output)
    torch.accelerator.synchronize()
    x = captured["x"]
    assert x.shape == (m, topk, k)
    assert x.dtype == dtype

    eager_weighted = x.clone()
    eager_weighted.mul_(topk_weights[:, :, None].float())
    eager_out = torch.empty((m, k), device=device, dtype=dtype)
    ops.moe_sum(eager_weighted, eager_out)
    manual_out = _manual_topk_weighted_sum(x, topk_weights)

    fused_out = torch.full((m, k), float("nan"), device=device, dtype=dtype)
    fused_marlin_moe(
        **common,
        moe_sum=lambda input, output, ids, emap: ops.moe_topk_weighted_sum(
            input, topk_weights, output
        ),
        output=fused_out,
    )
    torch.accelerator.synchronize()
    assert torch.isfinite(fused_out).all()
    torch.testing.assert_close(fused_out, eager_out, atol=0, rtol=0)
    torch.testing.assert_close(fused_out, manual_out, atol=0, rtol=0)

    unweighted_out = torch.empty((m, k), device=device, dtype=dtype)
    ops.moe_sum(x, unweighted_out)
    assert not torch.equal(fused_out, unweighted_out)

    # Legacy kernel-side weighting rounds topk weights to the output dtype
    # inside GEMM2, so it is a close reference rather than bit-exact with the
    # new post-GEMM2 FP32 weighting path.
    legacy_out = torch.full((m, k), float("nan"), device=device, dtype=dtype)
    fused_marlin_moe(
        **{**common, "mul_topk_weights_in_gemm2": True},
        output=legacy_out,
    )
    torch.accelerator.synchronize()
    assert torch.isfinite(legacy_out).all()
    torch.testing.assert_close(fused_out, legacy_out, atol=5e-2, rtol=1e-2)


def _make_real_marlin_experts(
    w1_s: torch.Tensor,
    w2_s: torch.Tensor,
    w1_g: torch.Tensor,
    w2_g: torch.Tensor,
    *,
    w2_bias: torch.Tensor | None = None,
) -> SimpleNamespace:
    experts = SimpleNamespace(
        w1_scale=w1_s,
        w2_scale=w2_s,
        w1_bias=None,
        w2_bias=w2_bias,
        g1_alphas=w1_g,
        g2_alphas=w2_g,
        w1_zp=None,
        w2_zp=None,
        quant_type_id=scalar_types.float4_e2m1f.id,
        activation_config=None,
        activation=None,
        emulate_mxfp8_activations=False,
        _lora_context=None,
        _uses_post_gemm2_hook=lambda m_tokens: False,
        _maybe_emulate_act_quant=lambda hidden: hidden,
    )
    experts.moe_sum = types.MethodType(MarlinExperts.moe_sum, experts)
    return experts


@requires_kernel
@pytest.mark.parametrize(
    ("m", "k", "n", "e", "topk"),
    [(2, 128, 128, 2, 2), (2, 512, 128, 4, 4)],
)
@pytest.mark.parametrize(
    "dtype",
    [
        torch.float16,
        pytest.param(
            torch.bfloat16,
            marks=pytest.mark.skipif(
                not current_platform.has_device_capability(80),
                reason="bfloat16 Marlin activation requires a newer GPU",
            ),
        ),
    ],
)
def test_marlin_experts_apply_nvfp4_fused_matches_eager(
    dtype: torch.dtype,
    m: int,
    k: int,
    n: int,
    e: int,
    topk: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(0)
    device = torch.device("cuda")
    a = torch.randn((m, k), device=device, dtype=dtype) * 0.5
    w1 = torch.randn((e, 2 * n, k), device=device, dtype=dtype)
    w2 = torch.randn((e, k, n), device=device, dtype=dtype)
    w1_q, w1_s, w1_g = _make_nvfp4_marlin_weights(w1)
    w2_q, w2_s, w2_g = _make_nvfp4_marlin_weights(w2)
    topk_weights = torch.rand((m, topk), device=device, dtype=torch.float32)
    topk_ids = torch.arange(topk, device=device, dtype=torch.int32).repeat(m, 1)
    topk_ids[1::2] = topk_ids[1::2].flip(-1)

    captured: dict[str, torch.Tensor] = {}

    def capture(
        input: torch.Tensor,
        output: torch.Tensor,
        topk_ids_arg: torch.Tensor,
        expert_map: torch.Tensor | None,
    ) -> None:
        captured["x"] = input.clone()

    fused_marlin_moe(
        hidden_states=a,
        w1=w1_q,
        w2=w2_q,
        bias1=None,
        bias2=None,
        w1_scale=w1_s,
        w2_scale=w2_s,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        quant_type_id=scalar_types.float4_e2m1f.id,
        global_num_experts=e,
        activation=MoEActivation.SILU,
        global_scale1=w1_g,
        global_scale2=w2_g,
        w1_zeros=None,
        w2_zeros=None,
        expert_map=None,
        mul_topk_weights_in_gemm2=False,
        moe_sum=capture,
        output=torch.empty((m, k), device=device, dtype=dtype),
    )
    torch.accelerator.synchronize()
    x = captured["x"]
    eager_weighted = x.clone()
    eager_weighted.mul_(topk_weights[:, :, None].float())
    eager_out = torch.empty((m, k), device=device, dtype=dtype)
    ops.moe_sum(eager_weighted, eager_out)
    torch.testing.assert_close(
        eager_out, _manual_topk_weighted_sum(x, topk_weights), atol=0, rtol=0
    )

    fused_calls: list[torch.Tensor] = []
    real_moe_topk_weighted_sum = ops.moe_topk_weighted_sum

    def spy_moe_topk_weighted_sum(
        fused_input: torch.Tensor,
        fused_weights: torch.Tensor,
        fused_output: torch.Tensor,
    ) -> None:
        fused_calls.append(fused_input)
        real_moe_topk_weighted_sum(fused_input, fused_weights, fused_output)

    monkeypatch.setattr(ops, "moe_topk_weighted_sum", spy_moe_topk_weighted_sum)

    experts = _make_real_marlin_experts(w1_s, w2_s, w1_g, w2_g)
    fused_out = torch.full((m, k), float("nan"), device=device, dtype=dtype)
    MarlinExperts.apply(
        experts,
        output=fused_out,
        hidden_states=a,
        w1=w1_q,
        w2=w2_q,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        activation=MoEActivation.SILU,
        global_num_experts=e,
        expert_map=None,
        a1q_scale=None,
        a2_scale=None,
        workspace13=torch.empty((m * topk, n), device=device, dtype=dtype),
        workspace2=torch.empty((m * topk * max(2 * n, k),), device=device, dtype=dtype),
        expert_tokens_meta=None,
        apply_router_weight_on_input=False,
    )
    torch.accelerator.synchronize()
    assert torch.isfinite(fused_out).all()
    assert torch.equal(fused_out, eager_out)
    assert len(fused_calls) == 1

    graph_out = torch.full((m, k), float("nan"), device=device, dtype=dtype)
    graph_workspace13 = torch.empty((m * topk, n), device=device, dtype=dtype)
    graph_workspace2 = torch.empty(
        (m * topk * max(2 * n, k),), device=device, dtype=dtype
    )
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        MarlinExperts.apply(
            experts,
            output=graph_out,
            hidden_states=a,
            w1=w1_q,
            w2=w2_q,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            activation=MoEActivation.SILU,
            global_num_experts=e,
            expert_map=None,
            a1q_scale=None,
            a2_scale=None,
            workspace13=graph_workspace13,
            workspace2=graph_workspace2,
            expert_tokens_meta=None,
            apply_router_weight_on_input=False,
        )
    graph_out.fill_(float("nan"))
    graph.replay()
    torch.accelerator.synchronize()
    assert torch.isfinite(graph_out).all()
    assert torch.equal(graph_out, fused_out)
    assert len(fused_calls) == 2

    # Fallback keeps the legacy kernel-side weighting and does not call the
    # fused reduction.
    monkeypatch.setattr(ops, "moe_topk_weighted_sum_supported", lambda *_: False)
    fallback_out = torch.full((m, k), float("nan"), device=device, dtype=dtype)
    MarlinExperts.apply(
        experts,
        output=fallback_out,
        hidden_states=a,
        w1=w1_q,
        w2=w2_q,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        activation=MoEActivation.SILU,
        global_num_experts=e,
        expert_map=None,
        a1q_scale=None,
        a2_scale=None,
        workspace13=torch.empty((m * topk, n), device=device, dtype=dtype),
        workspace2=torch.empty((m * topk * max(2 * n, k),), device=device, dtype=dtype),
        expert_tokens_meta=None,
        apply_router_weight_on_input=False,
    )
    torch.accelerator.synchronize()
    assert len(fused_calls) == 2
    assert torch.isfinite(fallback_out).all()

    legacy_out = torch.full((m, k), float("nan"), device=device, dtype=dtype)
    fused_marlin_moe(
        hidden_states=a,
        w1=w1_q,
        w2=w2_q,
        bias1=None,
        bias2=None,
        w1_scale=w1_s,
        w2_scale=w2_s,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        quant_type_id=scalar_types.float4_e2m1f.id,
        global_num_experts=e,
        activation=MoEActivation.SILU,
        global_scale1=w1_g,
        global_scale2=w2_g,
        w1_zeros=None,
        w2_zeros=None,
        expert_map=None,
        mul_topk_weights_in_gemm2=True,
        moe_sum=lambda input, output, ids, emap: ops.moe_sum(input, output),
        output=legacy_out,
    )
    torch.accelerator.synchronize()
    assert torch.isfinite(legacy_out).all()
    assert torch.equal(fallback_out, legacy_out)
    # Legacy kernel-side weighting rounds to the output dtype inside GEMM2, so
    # it is only close (not bit-exact) to the post-GEMM2 FP32 weighting path.
    max_abs = float(fused_out.abs().max())
    if dtype == torch.float16:
        atol, rtol = max(5e-2, 1e-3 * max_abs), 1e-2
    else:
        atol, rtol = max(1e-1, 5e-3 * max_abs), 2e-2
    torch.testing.assert_close(fallback_out, fused_out, atol=atol, rtol=rtol)


@requires_kernel
@pytest.mark.parametrize("fallback", ["expert_map", "w2_bias"])
@pytest.mark.parametrize(
    "dtype",
    [
        torch.float16,
        pytest.param(
            torch.bfloat16,
            marks=pytest.mark.skipif(
                not current_platform.has_device_capability(80),
                reason="bfloat16 Marlin activation requires a newer GPU",
            ),
        ),
    ],
)
def test_marlin_experts_apply_nvfp4_fallback_matches_legacy(
    fallback: str,
    dtype: torch.dtype,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(0)
    device = torch.device("cuda")
    m, k, n, e, topk = 2, 128, 128, 2, 2
    a = torch.randn((m, k), device=device, dtype=dtype) * 0.5
    w1 = torch.randn((e, 2 * n, k), device=device, dtype=dtype)
    w2 = torch.randn((e, k, n), device=device, dtype=dtype)
    w1_q, w1_s, w1_g = _make_nvfp4_marlin_weights(w1)
    w2_q, w2_s, w2_g = _make_nvfp4_marlin_weights(w2)
    topk_weights = torch.tensor(
        [[0.7, 0.3], [0.2, 0.8]], device=device, dtype=torch.float32
    )
    topk_ids = torch.tensor([[0, 1], [1, 0]], device=device, dtype=torch.int32)
    expert_map = (
        torch.arange(e, device=device, dtype=torch.int32)
        if fallback == "expert_map"
        else None
    )
    w2_bias = (
        torch.randn((e, k), device=device, dtype=dtype) * 0.25
        if fallback == "w2_bias"
        else None
    )

    op_calls: list[object] = []
    monkeypatch.setattr(
        ops, "moe_topk_weighted_sum", lambda *args: op_calls.append(args)
    )
    experts = _make_real_marlin_experts(w1_s, w2_s, w1_g, w2_g, w2_bias=w2_bias)
    fallback_out = torch.full((m, k), float("nan"), device=device, dtype=dtype)
    MarlinExperts.apply(
        experts,
        output=fallback_out,
        hidden_states=a,
        w1=w1_q,
        w2=w2_q,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        activation=MoEActivation.SILU,
        global_num_experts=e,
        expert_map=expert_map,
        a1q_scale=None,
        a2_scale=None,
        workspace13=torch.empty((m * topk, n), device=device, dtype=dtype),
        workspace2=torch.empty((m * topk * max(2 * n, k),), device=device, dtype=dtype),
        expert_tokens_meta=None,
        apply_router_weight_on_input=False,
    )
    torch.accelerator.synchronize()
    assert op_calls == []
    assert torch.isfinite(fallback_out).all()

    legacy_out = torch.full((m, k), float("nan"), device=device, dtype=dtype)
    if expert_map is None:

        def legacy_moe_sum(input, output, ids, emap):
            ops.moe_sum(input, output)

    else:

        def legacy_moe_sum(input, output, ids, emap):
            ops.moe_sum(input, output, ids, emap)

    fused_marlin_moe(
        hidden_states=a,
        w1=w1_q,
        w2=w2_q,
        bias1=None,
        bias2=w2_bias,
        w1_scale=w1_s,
        w2_scale=w2_s,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        quant_type_id=scalar_types.float4_e2m1f.id,
        global_num_experts=e,
        activation=MoEActivation.SILU,
        global_scale1=w1_g,
        global_scale2=w2_g,
        w1_zeros=None,
        w2_zeros=None,
        expert_map=expert_map,
        mul_topk_weights_in_gemm2=True,
        moe_sum=legacy_moe_sum,
        output=legacy_out,
    )
    torch.accelerator.synchronize()
    assert torch.equal(fallback_out, legacy_out)
