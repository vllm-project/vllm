# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Dual act + NVFP4 producers: bitwise equal to the stock single-output ops."""

import pytest
import torch
import torch.nn.functional as F

from vllm.model_executor.layers.activation import (
    GELU,
    ReLUSquaredActivation,
    SiluAndMul,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import kNvfp4Dynamic
from vllm.platforms import current_platform
from vllm.utils.math_utils import round_up

if not (current_platform.is_cuda() and current_platform.has_device_capability(100)):
    pytest.skip("Act + NVFP4 fusion requires SM100+", allow_module_level=True)

from vllm.model_executor.layers.fusion.act_nvfp4_quant import (  # noqa: E402
    act_nvfp4_quant_dual,
)
from vllm.model_executor.layers.fusion.fused_act_quant import (  # noqa: E402
    maybe_fused_act_quant,
)
from vllm.model_executor.layers.fusion.quant_activation import (  # noqa: E402
    QuantizedActivation,
)

DEVICE = "cuda"


class _Linear(torch.nn.Module):
    def __init__(self, global_scale: float, dual: bool = True):
        super().__init__()
        self.input_global_scale_inv = torch.tensor(
            [global_scale], dtype=torch.float32, device=DEVICE
        )
        self._input_quant_key = kNvfp4Dynamic
        self.needs_unquantized_rows = dual


def _stock_silu(x: torch.Tensor, gs: torch.Tensor):
    m, d = x.shape[0], x.shape[1] // 2
    y = torch.empty((m, d), dtype=x.dtype, device=x.device)
    torch.ops._C.silu_and_mul(y, x)
    q = torch.empty((m, d // 2), dtype=torch.uint8, device=x.device)
    # Stale bytes in the padding: the kernels must zero it.
    sf = torch.full(
        (round_up(m, 128), round_up(d // 16, 4) // 4),
        -1,
        dtype=torch.int32,
        device=x.device,
    ).view(torch.float8_e4m3fn)
    torch.ops._C.silu_and_mul_nvfp4_quant(q, sf, x, gs)
    return q, sf, y


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.view(torch.int16) if t.element_size() == 2 else t.view(torch.uint8)


def _assert_bitwise(actual, expected, what):
    a, e = _bits(actual), _bits(expected)
    bad = (a != e).nonzero()
    assert bad.numel() == 0, (
        f"{what}: {bad.shape[0]} of {a.numel()} differ, first at "
        f"{bad[0].tolist()}: {a[tuple(bad[0])]} vs {e[tuple(bad[0])]}"
    )


def _check_silu(x: torch.Tensor, gs: float):
    gs_t = torch.tensor([gs], dtype=torch.float32, device=DEVICE)
    q_ref, sf_ref, y_ref = _stock_silu(x, gs_t)
    q, sf, y = torch.ops.vllm.act_nvfp4_quant_dual(x, gs_t, "silu_mul", None)
    _assert_bitwise(y, y_ref, "bf16 output vs _C.silu_and_mul")
    _assert_bitwise(q, q_ref, "e2m1 vs silu_and_mul_nvfp4_quant")
    _assert_bitwise(
        sf.view(torch.uint8), sf_ref.view(torch.uint8), "scales (with padding)"
    )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    "m,d",
    [(1, 64), (7, 128), (128, 1536), (129, 5120), (300, 2048), (1, 17408), (33, 17408)],
)
@pytest.mark.parametrize("gs", [1.0, 17.125, 2688.0])
@torch.inference_mode()
def test_silu_mul_dual_bitwise(dtype, m, d, gs):
    torch.manual_seed(m * 7 + d)
    x = (torch.randn((m, 2 * d), device=DEVICE) * 3).to(dtype)
    _check_silu(x, gs)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("up_kind", ["randn", "signs"])
@torch.inference_mode()
def test_silu_mul_dual_exhaustive_gate(dtype, up_kind):
    """Every 16-bit gate value, including subnormals, infinities and NaN."""
    gate = torch.arange(-(2**15), 2**15, dtype=torch.int32, device=DEVICE)
    gate = gate.to(torch.int16).view(dtype).view(64, 1024)
    if up_kind == "randn":
        torch.manual_seed(0)
        up = torch.randn((64, 1024), device=DEVICE).to(dtype)
    else:
        # +-1 and +-0 expose the beta = 0 add in silu_and_mul.
        up = torch.tensor([1.0, -1.0, 0.0, -0.0], dtype=dtype, device=DEVICE)
        up = up.repeat(64 * 256).view(64, 1024)
    for gs in (1.0, 448.0 * 6.0):
        _check_silu(torch.cat([gate, up], dim=1).contiguous(), gs)


@pytest.mark.parametrize("m,k", [(1, 64), (129, 5120), (300, 17408)])
@torch.inference_mode()
def test_relu2_dual_bitwise(m, k):
    act = "relu2"
    torch.manual_seed(m + k)
    x = (torch.randn((m, k), device=DEVICE) * 3).to(torch.bfloat16)
    gs = torch.tensor([17.125], dtype=torch.float32, device=DEVICE)
    q_ref, sf_ref = torch.ops.vllm.act_nvfp4_quant(x, gs, act)
    y_ref = torch.square(F.relu(x))
    q, sf, y = torch.ops.vllm.act_nvfp4_quant_dual(x, gs, act, None)
    _assert_bitwise(y, y_ref, "16-bit activation")
    _assert_bitwise(q, q_ref, "e2m1")
    _assert_bitwise(sf.view(torch.uint8), sf_ref.view(torch.uint8), "scales")


@pytest.mark.parametrize("m,k", [(1, 64), (129, 5120), (300, 17408)])
@torch.inference_mode()
def test_relu2_cuda_dual_bitwise(m, k):
    """relu2_cuda: the 16-bit rows are bitwise _C.relu_squared (NaN -> 0) and
    the NVFP4 output is bitwise the NVFP4 quantization of those rows."""
    from vllm import _custom_ops as ops

    torch.manual_seed(m + k + 1)
    x = (torch.randn((m, k), device=DEVICE) * 3).to(torch.bfloat16)
    x.view(-1)[:: max(7, k // 3)] = float("nan")
    x.view(-1)[1::11] = -0.0
    gs = torch.tensor([17.125], dtype=torch.float32, device=DEVICE)
    y_ref = torch.empty_like(x)
    torch.ops._C.relu_squared(y_ref, x)
    q, sf, y = torch.ops.vllm.act_nvfp4_quant_dual(x, gs, "relu2_cuda", None)
    _assert_bitwise(y, y_ref, "16-bit activation vs _C.relu_squared")
    q_ref, sf_ref = ops.scaled_fp4_quant(y_ref, gs, True)
    _assert_bitwise(q, q_ref.view(torch.uint8), "e2m1")
    rows = torch.arange(m, device=DEVICE)
    got = sf.view(torch.uint8).reshape((m + 127) // 128, -1, 32, 4, 4)
    want = sf_ref.view(torch.uint8).reshape((m + 127) // 128, -1, 32, 4, 4)
    _assert_bitwise(
        got[rows // 128, :, rows % 32, (rows // 32) % 4],
        want[rows // 128, :, rows % 32, (rows // 32) % 4],
        "scales",
    )


@torch.inference_mode()
def test_row_bound_and_cuda_graph():
    """y_rows limits the 16-bit rows; the bound is read on the device."""
    m, d = 200, 1024
    torch.manual_seed(1)
    x = torch.randn((m, 2 * d), device=DEVICE).to(torch.bfloat16)
    gs = torch.tensor([17.125], dtype=torch.float32, device=DEVICE)
    q_ref, sf_ref, y_ref = _stock_silu(x, gs)
    rows = torch.zeros(1, dtype=torch.int32, device=DEVICE)

    def step():
        q, sf, y = torch.ops.vllm.act_nvfp4_quant_dual(x, gs, "silu_mul", rows)
        return q, sf, y

    # Warm up (compile), then capture once and replay with changing bounds.
    step()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        q, sf, y = step()
    for d_rows in (0, 1, 17, 128, 199, 200):
        y.fill_(float("nan"))
        rows.fill_(d_rows)
        graph.replay()
        torch.accelerator.synchronize()
        _assert_bitwise(q, q_ref, "e2m1")
        _assert_bitwise(sf.view(torch.uint8), sf_ref.view(torch.uint8), "scales")
        _assert_bitwise(y[:d_rows], y_ref[:d_rows], f"rows < {d_rows}")
        assert torch.isnan(y[d_rows:]).all(), "rows >= bound were written"


def _config(custom_ops: list[str]):
    from vllm.config import (
        CompilationConfig,
        CompilationMode,
        VllmConfig,
        set_current_vllm_config,
    )

    return set_current_vllm_config(
        VllmConfig(
            compilation_config=CompilationConfig(
                mode=CompilationMode.VLLM_COMPILE, custom_ops=custom_ops
            )
        )
    )


# (activation factory, custom_ops, fuses): ReLU2 fuses only with native
# dispatch, SiLU-mul only with the CUDA op its unquantized output reproduces.
_DISPATCH = [
    (SiluAndMul, ["all"], True),
    (SiluAndMul, ["none"], False),
    (lambda: ReLUSquaredActivation(compile_native=False), ["none"], True),
    # CUDA-dispatched ReLU2 (eager and breakable graphs): the relu2_cuda dual.
    (lambda: ReLUSquaredActivation(compile_native=False), ["all"], True),
    # No dual GELU: its Triton erf differs from F.gelu in the last bit.
    (GELU, ["none"], False),
]


@pytest.mark.parametrize("make_act, custom_ops, fuses", _DISPATCH)
@torch.inference_mode()
def test_maybe_fused_act_quant_dual(make_act, custom_ops, fuses):
    with _config(custom_ops):
        act_fn = make_act()
        gated = isinstance(act_fn, SiluAndMul)
        x = torch.randn((37, 2048 if gated else 1024), device=DEVICE)
        x = x.to(torch.bfloat16)
        cuda_relu2 = isinstance(act_fn, ReLUSquaredActivation) and custom_ops == ["all"]
        if cuda_relu2:
            # _C.relu_squared maps NaN to 0: only the relu2_cuda dual matches.
            x.view(-1)[::97] = float("nan")
        dual = maybe_fused_act_quant(act_fn, x, _Linear(17.125, dual=True))
        if not fuses:
            assert isinstance(dual, torch.Tensor)
            _assert_bitwise(dual, act_fn(x), "plain activation")
            return
        assert isinstance(dual, QuantizedActivation)
        assert dual.unquantized is not None
        assert dual.unquantized.shape == dual.orig_shape == (37, 1024)
        _assert_bitwise(dual.unquantized, act_fn(x), "unquantized vs act_fn")
        if cuda_relu2:
            from vllm import _custom_ops as ops

            gs = torch.tensor([17.125], dtype=torch.float32, device=DEVICE)
            q_ref, _ = ops.scaled_fp4_quant(act_fn(x), gs, True)
            _assert_bitwise(dual.data, q_ref.view(torch.uint8), "e2m1 of act_fn")
        single = maybe_fused_act_quant(act_fn, x, _Linear(17.125, dual=False))
        if isinstance(single, QuantizedActivation):
            _assert_bitwise(dual.data, single.data, "dual vs single e2m1")
            _assert_bitwise(
                dual.scale.view(torch.uint8), single.scale.view(torch.uint8), "scales"
            )
        # Unsupported width (not a multiple of 16): plain activation, no NVFP4.
        x_odd = torch.randn((5, 48 if gated else 24), device=DEVICE)
        out = maybe_fused_act_quant(
            act_fn, x_odd.to(torch.bfloat16), _Linear(17.125, dual=True)
        )
        assert isinstance(out, torch.Tensor)


@torch.inference_mode()
def test_dual_opcheck_and_compile():
    x = torch.randn((9, 512), device=DEVICE).to(torch.bfloat16)
    gs = torch.tensor([17.125], dtype=torch.float32, device=DEVICE)
    rows = torch.tensor([4], dtype=torch.int32, device=DEVICE)
    torch.library.opcheck(
        torch.ops.vllm.act_nvfp4_quant_dual, (x, gs, "silu_mul", None)
    )
    eager = act_nvfp4_quant_dual(x, _Linear(17.125), "silu_mul", rows)

    @torch.compile(fullgraph=True)
    def fn(x, gs, rows):
        return torch.ops.vllm.act_nvfp4_quant_dual(x, gs, "silu_mul", rows)

    q, sf, y = fn(x, gs, rows)
    _assert_bitwise(q, eager.data, "compiled e2m1")
    _assert_bitwise(y[:4], eager.unquantized[:4], "compiled rows")


@torch.inference_mode()
def test_dual_rejects_bad_inputs():
    gs = torch.tensor([1.0], dtype=torch.float32, device=DEVICE)
    x = torch.randn((4, 128), device=DEVICE).to(torch.bfloat16)
    op = torch.ops.vllm.act_nvfp4_quant_dual
    with pytest.raises(AssertionError):
        op(x[:, ::2], gs, "silu_mul", None)  # strided
    with pytest.raises(AssertionError):
        op(x[:, :34].contiguous(), gs, "silu_mul", None)  # width 17
    with pytest.raises(AssertionError):
        op(x, gs, "silu_mul", torch.empty(0, dtype=torch.int32, device=DEVICE))


class _PrqLike(torch.nn.Module):
    """A consumer flagged as a PRQ layer is: the key comes per step from the
    real PrqLinearRuntime.nvfp4_input_key (always offered under compile)."""

    def __init__(self):
        super().__init__()
        from vllm.model_executor.layers.quantization import modelopt_prq as prq

        self.input_global_scale_inv = torch.ones(1, dtype=torch.float32, device=DEVICE)
        self.needs_unquantized_rows = True
        runtime = object.__new__(prq.PrqLinearRuntime)
        runtime.decode_capacity, runtime.decode_query = 8, 1
        self.input_quant_key_for_step = runtime.nvfp4_input_key


@pytest.mark.parametrize("make_act, custom_ops, fuses", _DISPATCH)
@torch.inference_mode()
def test_compiled_producers_never_hand_nvfp4_only_to_dual_consumers(
    make_act, custom_ops, fuses
):
    """Under torch.compile a PRQ-like consumer offers kNvfp4Dynamic on every
    step. The traced graph then holds the dual producer or the plain activation,
    never a single-output NVFP4 producer, and its outputs are bitwise those of
    the eager producer (decode rows read `unquantized`)."""
    with _config(custom_ops):
        act_fn = make_act()
        gated = isinstance(act_fn, SiluAndMul)
        linear = _PrqLike()
        x = torch.randn((37, 2048 if gated else 1024), device=DEVICE).bfloat16()
        torch.compiler.reset()
        graphs = []

        def backend(gm, inputs):
            graphs.append(gm)
            return gm.forward

        @torch.compile(backend=backend, fullgraph=True, dynamic=True)
        def fn(x):
            out = maybe_fused_act_quant(act_fn, x, linear)
            if isinstance(out, QuantizedActivation):
                assert out.unquantized is not None
                return out.data, out.scale, out.unquantized
            return (out,)

        outs = fn(x)
        targets = {
            str(n.target)
            for g in graphs
            for n in g.graph.nodes
            if n.op == "call_function"
        }
        assert not any(
            "act_nvfp4_quant.default" in t
            or "scaled_fp4_quant" in t
            or "silu_and_mul_nvfp4_quant" in t
            for t in targets
        ), targets
        dual = any("act_nvfp4_quant_dual" in t for t in targets)
        # As in eager: SiLU-mul fuses only with the CUDA op, ReLU2 only native.
        assert dual == fuses and (len(outs) == 3) == fuses
        if len(outs) == 3:
            # Plain activations may run Inductor-compiled native code
            # (compile_native), so only the dual output is compared bitwise.
            _assert_bitwise(outs[-1], act_fn(x), "compiled 16-bit rows vs act_fn")
            q, sf, _ = torch.ops.vllm.act_nvfp4_quant_dual(
                x,
                linear.input_global_scale_inv,
                "silu_mul" if gated else "relu2",
                None,
            )
            _assert_bitwise(outs[0], q, "compiled e2m1")
            _assert_bitwise(outs[1].view(torch.uint8), sf.view(torch.uint8), "scales")
