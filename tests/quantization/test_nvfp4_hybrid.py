# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NVFP4 hybrid linear (SM12x): FlashInfer CUTLASS W4A4 for prefill rows, B12X
W4A16 for decode rows, on one weight set. CPU tests cover kernel selection,
the row routing of a step, the scale check, the producer contract and the
compiled graph; GPU tests compare a mixed step with separate A16 and A4 calls
bitwise, under CUDA graph replay and torch.compile."""

import gc
from types import SimpleNamespace

import pytest
import torch

import vllm.forward_context as forward_context
import vllm.model_executor.kernels.linear.nvfp4.hybrid as hybrid
from vllm.config import CUDAGraphMode
from vllm.model_executor.kernels.linear import (
    _LINEAR_BACKEND_KERNEL_MAP,
    _POSSIBLE_NVFP4_KERNELS,
)
from vllm.model_executor.kernels.linear.nvfp4 import NvFp4LinearLayerConfig
from vllm.model_executor.kernels.linear.nvfp4.flashinfer import (
    FlashInferCutlassNvFp4LinearKernel,
)
from vllm.model_executor.layers.fusion.quant_activation import (
    QuantizedActivation,
    get_input_quant_key,
    needs_unquantized_rows,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import kNvfp4Dynamic
from vllm.platforms import PlatformEnum

Hybrid = hybrid.NvFp4HybridLinearKernel
K, N = 64, 8


def _context(monkeypatch, mode, metadata, tokens=None):
    descriptor = None if tokens is None else SimpleNamespace(num_tokens=tokens)
    context = SimpleNamespace(
        cudagraph_runtime_mode=mode,
        attn_metadata=metadata,
        batch_descriptor=descriptor,
        no_compile_layers={},
    )
    monkeypatch.setattr(forward_context, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(forward_context, "get_forward_context", lambda: context)
    return context


def _split(decode, prefills=1):
    return {
        "mamba": SimpleNamespace(
            num_decodes=decode, num_decode_tokens=decode, num_prefills=prefills
        )
    }


def _kernel(decode_query=1, single_request=False):
    kernel = object.__new__(Hybrid)
    kernel.decode_capacity, kernel.decode_query = 8, decode_query
    kernel.single_request = single_request
    kernel.forward_layers, kernel.layer_name, kernel.check = {}, "layer.0", True
    return kernel


def _layer():
    return SimpleNamespace(input_size_per_partition=K, output_size_per_partition=N)


class _Recorder:
    """Stub GEMMs: A16 rows get 1, A4 rows get 2; calls are recorded."""

    def __init__(self, kernel):
        self.calls = []
        kernel.a16 = self.a16
        kernel.a4 = self.a4

    def a16(self, layer, x, out=None):
        assert x.dtype == torch.bfloat16 and x.shape[-1] == K
        self.calls.append(("a16", x.shape[0]))
        return out.fill_(1.0)

    def a4(self, layer, x, out=None):
        rows = x.shape[0] if isinstance(x, torch.Tensor) else x.orig_shape[0]
        self.calls.append(("a4", rows))
        return out.fill_(2.0)


def _modes(out):
    return [{1.0: "a16", 2.0: "a4"}[v] for v in out[:, 0].tolist()]


def test_hybrid_is_the_first_cuda_nvfp4_kernel():
    assert _POSSIBLE_NVFP4_KERNELS[PlatformEnum.CUDA][0] is Hybrid
    # --linear-backend b12x and flashinfer_cutlass keep A16 decode rows too.
    assert Hybrid in _LINEAR_BACKEND_KERNEL_MAP["b12x"]
    assert Hybrid in _LINEAR_BACKEND_KERNEL_MAP["flashinfer_cutlass"]
    assert issubclass(Hybrid, FlashInferCutlassNvFp4LinearKernel)


def test_hybrid_is_supported_only_on_sm12x_with_b12x(monkeypatch):
    import vllm.model_executor.utils as model_utils

    family = [120]
    blockscaled = [SimpleNamespace(is_supported=lambda: True)]
    monkeypatch.setattr(
        hybrid,
        "current_platform",
        SimpleNamespace(
            is_cuda=lambda: True,
            is_device_capability_family=lambda f: f == family[0],
        ),
    )
    monkeypatch.setattr(hybrid, "_import_b12x_blockscaled", lambda: blockscaled[0])
    monkeypatch.setattr(
        FlashInferCutlassNvFp4LinearKernel,
        "is_supported",
        classmethod(lambda cls, cc=None: (True, None)),
    )
    assert Hybrid.is_supported() == (True, None)
    # Other GPUs (SM100, SM90) keep their W4A4 kernels.
    family[0] = 100
    assert not Hybrid.is_supported()[0]
    family[0] = 120
    blockscaled[0] = None
    assert "B12X" in str(Hybrid.is_supported()[1])
    blockscaled[0] = SimpleNamespace(is_supported=lambda: True)
    monkeypatch.setattr(hybrid.envs, "VLLM_STRICT_QUANT_SCHEME", True)
    assert "STRICT" in str(Hybrid.is_supported()[1])
    monkeypatch.setattr(hybrid.envs, "VLLM_STRICT_QUANT_SCHEME", False)
    # Automatic selection of a W4A4 layer picks the hybrid on SM12x and the
    # stock CUTLASS kernel where the hybrid is unsupported.
    import vllm.model_executor.kernels.linear as linear

    monkeypatch.setattr(
        linear, "current_platform", SimpleNamespace(_enum=PlatformEnum.CUDA)
    )
    assert type(linear.init_nvfp4_linear_kernel()) is Hybrid
    family[0] = 100
    assert type(linear.init_nvfp4_linear_kernel()) is not Hybrid
    family[0] = 120
    monkeypatch.setattr(model_utils, "is_weights_pre_processed", lambda: True)
    assert not Hybrid.is_supported()[0]


def test_hybrid_needs_bf16_no_full_cudagraph_mode_and_no_offload(monkeypatch):
    import vllm.config as vllm_config
    from vllm.config.offload import OffloadConfig

    config = SimpleNamespace(
        model_config=SimpleNamespace(dtype=torch.bfloat16),
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE
        ),
        offload_config=OffloadConfig(),
        load_config=SimpleNamespace(load_format="auto"),
        lora_config=None,
    )
    monkeypatch.setattr(vllm_config, "get_current_vllm_config_or_none", lambda: config)
    assert Hybrid.can_implement(NvFp4LinearLayerConfig())[0]
    # An explicit FP16 activation dtype, also without an engine config.
    fp16 = NvFp4LinearLayerConfig(act_dtype=torch.float16)
    assert not Hybrid.can_implement(fp16)[0]
    monkeypatch.setattr(vllm_config, "get_current_vllm_config_or_none", lambda: None)
    assert not Hybrid.can_implement(fp16)[0]
    monkeypatch.setattr(vllm_config, "get_current_vllm_config_or_none", lambda: config)
    # The weight caches skip process_weights_after_loading (the A16 view).
    for fmt in ("ipc_cache", "peer_cache"):
        config.load_config.load_format = fmt
        assert "process_weights" in str(
            Hybrid.can_implement(NvFp4LinearLayerConfig())[1]
        )
    config.load_config.load_format = "auto"
    # Dual-stream LoRA hides the base kernel inside an opaque op.
    config.lora_config = object()
    monkeypatch.setenv("VLLM_LORA_ENABLE_DUAL_STREAM", "1")
    assert "LoRA" in str(Hybrid.can_implement(NvFp4LinearLayerConfig())[1])
    monkeypatch.delenv("VLLM_LORA_ENABLE_DUAL_STREAM")
    assert Hybrid.can_implement(NvFp4LinearLayerConfig())[0]
    config.lora_config = None
    config.compilation_config.cudagraph_mode = CUDAGraphMode.FULL
    assert "FULL" in str(Hybrid.can_implement(NvFp4LinearLayerConfig())[1])
    config.compilation_config.cudagraph_mode = CUDAGraphMode.FULL_DECODE_ONLY
    config.offload_config.uva.cpu_offload_gb = 4
    assert "offloading" in str(Hybrid.can_implement(NvFp4LinearLayerConfig())[1])
    config.offload_config = OffloadConfig()
    # Sequence-parallel MoE splits the rows over ranks: the step's decode count
    # does not hold for one rank's rows.
    config.parallel_config = SimpleNamespace(use_sequence_parallel_moe=True)
    assert "sequence-parallel" in str(Hybrid.can_implement(NvFp4LinearLayerConfig())[1])
    config.parallel_config.use_sequence_parallel_moe = False
    assert Hybrid.can_implement(NvFp4LinearLayerConfig())[0]
    config.model_config.dtype = torch.float16
    assert not Hybrid.can_implement(NvFp4LinearLayerConfig())[0]


def test_hybrid_adds_its_splitting_op_for_piecewise_graphs():
    def config(ops, mode=CUDAGraphMode.FULL_AND_PIECEWISE):
        return SimpleNamespace(
            compilation_config=SimpleNamespace(splitting_ops=ops, cudagraph_mode=mode)
        )

    # Any split graph: FULL_DECODE_ONLY can resolve to PIECEWISE later.
    split = config(["vllm::unified_attention"])
    hybrid._add_splitting_op(split)
    hybrid._add_splitting_op(split)
    ops = split.compilation_config.splitting_ops
    assert ops == ["vllm::unified_attention", hybrid.SPLITTING_OP]
    # An explicit empty list (attention fusion) can still keep piecewise graphs.
    flat = config([])
    hybrid._add_splitting_op(flat)
    assert flat.compilation_config.splitting_ops == [hybrid.SPLITTING_OP]
    # Without CUDA graphs there is no piecewise capture: keep no splits.
    eager = config([], CUDAGraphMode.NONE)
    hybrid._add_splitting_op(eager)
    assert eager.compilation_config.splitting_ops == []
    breakable = config(None)  # no torch.compile: eager breaks instead
    hybrid._add_splitting_op(breakable)
    assert breakable.compilation_config.splitting_ops is None


def test_hybrid_rejects_weight_transfer_and_sleep_mode(monkeypatch):
    import vllm.config as vllm_config
    from vllm.config.offload import OffloadConfig

    config = SimpleNamespace(
        model_config=SimpleNamespace(dtype=torch.bfloat16, enable_sleep_mode=False),
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE
        ),
        offload_config=OffloadConfig(),
        weight_transfer_config=object(),
        load_config=SimpleNamespace(load_format="auto"),
        lora_config=None,
    )
    monkeypatch.setattr(vllm_config, "get_current_vllm_config_or_none", lambda: config)
    assert "weight transfer" in str(Hybrid.can_implement(NvFp4LinearLayerConfig())[1])
    config.weight_transfer_config = None
    config.model_config.enable_sleep_mode = True
    assert "sleep mode" in str(Hybrid.can_implement(NvFp4LinearLayerConfig())[1])


@pytest.mark.parametrize("checkpoint_format", [True, False])
def test_weight_reload_of_a_hybrid_layer_is_refused_before_any_write(
    checkpoint_format,
):
    """A reload would pack the A16 view on the temporary loading tensors: the
    reload entry refuses it before it writes any parameter."""
    from vllm.config import LoadConfig
    from vllm.model_executor.model_loader.reload.inplace import reload_weights

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = torch.nn.Module()
            self.embed.weight = torch.nn.Parameter(
                torch.zeros(4, 4), requires_grad=False
            )
            self.proj = torch.nn.Module()
            self.proj.weight = torch.nn.Parameter(
                torch.zeros(2, 4), requires_grad=False
            )
            self.proj._hybrid_no_reload = hybrid.HybridNoReload()

        def load_weights(self, weights):
            params = dict(self.named_parameters())
            for name, tensor in weights:
                params[name].data.copy_(tensor)
            return {name for name, _ in weights}

    model = Model()
    config = SimpleNamespace(
        model_config=SimpleNamespace(quantization="modelopt"),
        load_config=LoadConfig(),
        device_config=SimpleNamespace(device="cpu"),
        lora_config=None,
    )
    weights = [
        ("embed.weight", torch.ones(4, 4)),
        ("proj.weight", torch.ones(2, 4)),
    ]
    with pytest.raises(RuntimeError, match="VLLM_STRICT_QUANT_SCHEME=1"):
        reload_weights(config, model, iter(weights), None, checkpoint_format)
    assert torch.equal(model.embed.weight, torch.zeros(4, 4))
    assert torch.equal(model.proj.weight, torch.zeros(2, 4))


def test_hybrid_routes_decode_rows_a16_and_prefill_rows_a4(monkeypatch):
    kernel, layer = _kernel(), _layer()
    stub = _Recorder(kernel)
    x = torch.zeros(10, K, dtype=torch.bfloat16)

    def run(bias=None):
        out = torch.zeros(10, N, dtype=torch.bfloat16)
        stub.calls.clear()
        kernel.run(layer, x, bias, out)
        return out

    # Mixed step: the decode rows (the first ones) A16, the prefill rows A4.
    _context(monkeypatch, CUDAGraphMode.PIECEWISE, _split(3))
    assert _modes(run()) == ["a16"] * 3 + ["a4"] * 7
    assert stub.calls == [("a4", 7), ("a16", 3)]
    out = run(bias=torch.full((N,), 0.5, dtype=torch.bfloat16))
    assert out[0, 0] == 1.5 and out[9, 0] == 2.5
    # Pure prefill: all rows A4; a FULL graph step: all rows A16.
    _context(monkeypatch, CUDAGraphMode.NONE, _split(0))
    assert _modes(run()) == ["a4"] * 10
    _context(monkeypatch, CUDAGraphMode.FULL, None)
    assert _modes(run()) == ["a16"] * 10
    # Unknown split with prefill tokens: decode rows may be among them, so all
    # rows run A16 (one scheduled request: the step is pure prefill, A4).
    flash = {"attn": SimpleNamespace(num_decode_tokens=0, max_query_len=7)}
    _context(monkeypatch, CUDAGraphMode.PIECEWISE, flash)
    assert _modes(run()) == ["a16"] * 10
    kernel.single_request = True
    assert _modes(run()) == ["a4"] * 10
    kernel.single_request = False
    # Speculative decoding (1 + K rows per decode request) follows PRQ: without
    # a split that counts verification queries as decode, all rows run A16.
    kernel.decode_query = 3
    _context(monkeypatch, CUDAGraphMode.PIECEWISE, _split(2))
    assert _modes(run()) == ["a16"] * 10


def test_hybrid_takes_a_producer_quantized_input_with_the_unquantized_rows(
    monkeypatch,
):
    kernel, layer = _kernel(), _layer()
    stub = _Recorder(kernel)

    def activation(rows, unquantized=True):
        return QuantizedActivation(
            torch.zeros(rows, K // 2, dtype=torch.uint8),
            torch.zeros(128, 4),
            torch.bfloat16,
            torch.Size((rows, K)),
            kNvfp4Dynamic,
            unquantized=torch.zeros(rows, K, dtype=torch.bfloat16)
            if unquantized
            else None,
        )

    out = torch.zeros(10, N, dtype=torch.bfloat16)
    _context(monkeypatch, CUDAGraphMode.PIECEWISE, _split(3))
    kernel.run(layer, activation(10), None, out)
    # A4 runs on all rows of the NVFP4 data, then A16 replaces the decode rows.
    assert stub.calls == [("a4", 10), ("a16", 3)]
    assert _modes(out) == ["a16"] * 3 + ["a4"] * 7
    # T1: an NVFP4-only input never feeds decode rows.
    with pytest.raises(RuntimeError, match="unquantized rows"):
        kernel.run(layer, activation(10, unquantized=False), None, out)
    # Without decode rows an NVFP4-only input is fine; with only decode rows
    # the NVFP4 data is not used.
    _context(monkeypatch, CUDAGraphMode.NONE, _split(0))
    stub.calls.clear()
    kernel.run(layer, activation(10, unquantized=False), None, out)
    assert stub.calls == [("a4", 10)]
    _context(monkeypatch, CUDAGraphMode.FULL, None)
    stub.calls.clear()
    kernel.run(layer, activation(10), None, out)
    assert stub.calls == [("a16", 10)]


def test_hybrid_offers_the_nvfp4_input_only_to_steps_with_prefill_rows(monkeypatch):
    """T1: producers see the NVFP4 key only for steps with prefill rows, and
    the layer asks them for the unquantized rows too."""
    kernel = _kernel()
    layer = torch.nn.Module()
    layer.needs_unquantized_rows = True
    layer.input_quant_key_for_step = kernel.input_key_for_step
    layer._input_quant_key = kNvfp4Dynamic
    assert needs_unquantized_rows(layer)
    assert get_input_quant_key(layer) is None  # no forward context
    _context(monkeypatch, CUDAGraphMode.FULL, None, tokens=8)
    assert get_input_quant_key(layer) is None  # decode-only step
    _context(monkeypatch, CUDAGraphMode.PIECEWISE, _split(3), tokens=64)
    assert get_input_quant_key(layer) == kNvfp4Dynamic
    layer.requires_unquantized_input = True  # e.g. LoRA
    assert get_input_quant_key(layer) is None
    layer.requires_unquantized_input = False
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    assert get_input_quant_key(layer) is None  # traced graphs keep BF16


def test_hybrid_capture_holds_only_a16_rows(monkeypatch):
    _context(monkeypatch, CUDAGraphMode.PIECEWISE, _split(4, 0))
    with pytest.raises(RuntimeError, match="piecewise"):
        hybrid._check_capture(4, 4)
    _context(monkeypatch, CUDAGraphMode.NONE, _split(4, 0))  # Model Runner V2 FULL
    hybrid._check_capture(4, 4)
    with pytest.raises(RuntimeError, match="A4 rows"):
        hybrid._check_capture(3, 4)
    # Encoder graphs (no step metadata, or no forward context) are prefill.
    _context(monkeypatch, CUDAGraphMode.NONE, None)
    hybrid._check_capture(0, 4)
    monkeypatch.setattr(forward_context, "is_forward_context_available", lambda: False)
    hybrid._check_capture(0, 4)


def test_hybrid_scale_check_compares_a16_with_a4():
    """The load-time check fails when the A16 GEMM reads a global scale with
    the input scale folded in (alpha) instead of the weight-only scale."""
    kernel = _kernel()
    input_scale = 0.01
    layer = SimpleNamespace(
        input_size_per_partition=K,
        weight=torch.zeros(N, K // 2, dtype=torch.uint8),
        input_global_scale_inv=torch.tensor(1 / input_scale),
    )
    weight = torch.randn(N, K, generator=torch.Generator().manual_seed(1))
    seen = []

    def a4(layer, x, out=None):
        seen.append(x.float().abs().max().item())
        return x.float() @ weight.T

    kernel.a4 = a4
    kernel.a16 = lambda layer, x, out=None: (x.float() @ weight.T) * 1.05
    kernel.check_scales(layer)
    # The input stays inside the static input range: half of its amax.
    assert seen[0] == pytest.approx(6 * 448 * input_scale * 0.5, rel=1e-2)
    kernel.a16 = lambda layer, x, out=None: (x.float() @ weight.T) * input_scale
    with pytest.raises(RuntimeError, match="scale check failed"):
        kernel.check_scales(layer)


def test_hybrid_splitting_op_writes_into_a_traced_output(monkeypatch):
    kernel, layer = _kernel(), _layer()
    seen = []

    def run(layer, x, bias, out):
        seen.append(out)
        out.fill_(7.0)

    kernel.run = run
    layer.nvfp4_hybrid_kernel = kernel
    context = _context(monkeypatch, CUDAGraphMode.PIECEWISE, None)
    context.no_compile_layers["layer.0"] = layer
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    out = kernel.apply_weights(layer, torch.zeros(2, 3, K, dtype=torch.bfloat16))
    assert out.shape == (2, 3, N) and torch.equal(out, torch.full((2, 3, N), 7.0))
    assert seen[0].data_ptr() == out.data_ptr()


def test_hybrid_breakable_capture_runs_the_call_as_an_eager_break(monkeypatch):
    from vllm.compilation import breakable_cudagraph

    recorded = []
    capture = SimpleNamespace(_capturing=True, add_eager=recorded.append)
    monkeypatch.setattr(breakable_cudagraph, "_weak_ref_capture_arg", lambda a: a)
    monkeypatch.setattr(
        breakable_cudagraph.BreakableCUDAGraphCapture, "current", lambda: capture
    )
    kernel, layer = _kernel(), _layer()
    calls = []
    kernel.run = lambda layer, x, bias, out: calls.append(1) or out.fill_(3.0)
    layer.nvfp4_hybrid_kernel = kernel
    out = kernel.apply_weights(layer, torch.zeros(2, K, dtype=torch.bfloat16))
    assert len(recorded) == 1 and not calls
    recorded[0]()  # replay: the step's rows are chosen again
    assert calls and torch.equal(out, torch.full((2, N), 3.0, dtype=torch.bfloat16))
    capture._capturing = False
    kernel.apply_weights(layer, torch.zeros(2, K, dtype=torch.bfloat16))
    assert len(recorded) == 1 and len(calls) == 2  # eager steps call directly


def test_hybrid_layer_names_are_unique():
    kernel = _kernel()
    a, b, c = (torch.nn.Module() for _ in range(3))
    a.prefix = b.prefix = "model.layers.0.mlp.down_proj"
    c.prefix = ""
    for layer in (a, b, c, a):
        kernel._register(layer)
    assert kernel.forward_layers == {
        "model.layers.0.mlp.down_proj": a,
        "model.layers.0.mlp.down_proj.nvfp4_hybrid_1": b,
        "nvfp4_hybrid": c,
    }


def test_compiled_graph_has_no_nvfp4_quant_before_the_hybrid(monkeypatch):
    """T3: under torch.compile a producer sees no NVFP4 key for the hybrid
    layer, so the traced graph holds no NVFP4 quantization in front of it; the
    hybrid call is the opaque splitting op (it quantizes prefill rows inside)."""
    lib = torch.library.Library("nvhd_test", "FRAGMENT")  # noqa: TID251
    lib.define("fake_fp4_quant(Tensor x) -> Tensor")
    lib.impl("fake_fp4_quant", lambda x: x.clone(), "CompositeExplicitAutograd")
    kernel, layer = _kernel(), torch.nn.Module()
    layer.input_size_per_partition, layer.output_size_per_partition = K, N
    layer.needs_unquantized_rows = True
    layer.input_quant_key_for_step = kernel.input_key_for_step
    layer._input_quant_key = kNvfp4Dynamic
    layer.nvfp4_hybrid_kernel = kernel
    kernel.run = lambda layer, x, bias, out: out.copy_(x[:, :N] * 2)
    context = _context(monkeypatch, CUDAGraphMode.PIECEWISE, _split(1), tokens=4)
    context.no_compile_layers["layer.0"] = layer
    # Outside tracing a mixed step offers NVFP4 to the producer.
    assert get_input_quant_key(layer) == kNvfp4Dynamic

    def block(x):
        y = torch.nn.functional.rms_norm(x, (K,))
        if get_input_quant_key(layer) is not None:  # a fused norm + quant
            y = torch.ops.nvhd_test.fake_fp4_quant(y)
        return kernel.apply_weights(layer, y)

    graphs = []

    def backend(gm, example_inputs):
        graphs.append(gm)
        return gm.forward

    x = torch.randn(4, K, dtype=torch.bfloat16)
    out = torch.compile(block, backend=backend, fullgraph=True)(x)
    targets = [str(n.target) for g in graphs for n in g.graph.nodes]
    assert any("nvfp4_hybrid_linear_out" in t for t in targets)
    assert not any("fp4_quant" in t for t in targets)
    torch.testing.assert_close(out, torch.nn.functional.rms_norm(x, (K,))[:, :N] * 2)


# --------------------------------------------------------------------------
# GPU (SM12x with B12X and FlashInfer).
# --------------------------------------------------------------------------


def _sm12x_b12x() -> bool:
    if not torch.cuda.is_available():
        return False
    if torch.cuda.get_device_capability()[0] != 12:
        return False
    return Hybrid.is_supported()[0]


_GPU_SKIP = pytest.mark.skipif(
    not _sm12x_b12x(), reason="requires an SM12x GPU with B12X and FlashInfer"
)
E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _gpu_layer(k, n, x_amax=8.0, seed=0):
    """A ModelOpt-style NVFP4 W4A4 layer from a random BF16 matrix."""
    from vllm._custom_ops import scaled_fp4_quant

    gen = torch.Generator(device="cuda").manual_seed(seed)
    w = (torch.randn(n, k, generator=gen, device="cuda") * 0.02).bfloat16()
    w_inv = (448.0 * 6.0 / w.float().abs().max()).reshape(1)
    packed, scale = scaled_fp4_quant(w, w_inv, is_sf_swizzled_layout=False)
    layer = torch.nn.Module()

    def param(t):
        return torch.nn.Parameter(t, requires_grad=False)

    layer.weight = param(packed.view(torch.uint8).reshape(n, k // 2).contiguous())
    layer.weight_scale = param(
        scale.view(torch.float8_e4m3fn).reshape(n, k // 16).contiguous()
    )
    layer.weight_global_scale = param((1.0 / w_inv).reshape(()).float())
    in_gs = torch.tensor(x_amax / (448.0 * 6.0), device="cuda", dtype=torch.float32)
    layer.input_global_scale = param(in_gs)
    layer.input_global_scale_inv = param(1.0 / in_gs)
    layer.alpha = param(in_gs * layer.weight_global_scale.data)
    layer.input_size_per_partition, layer.output_size_per_partition = k, n
    layer.logical_widths, layer.prefix = [n], f"test.{k}x{n}.{seed}"
    return layer


def _gpu_kernels(k, n):
    """(hybrid layer and kernel, stock CUTLASS W4A4 layer and kernel)."""
    config = NvFp4LinearLayerConfig()
    kernel, layer = Hybrid(config), _gpu_layer(k, n)
    kernel.process_weights_after_loading(layer)
    # Compiled calls find the hybrid through this attribute.
    assert layer.nvfp4_hybrid_kernel is kernel
    stock, stock_layer = FlashInferCutlassNvFp4LinearKernel(config), _gpu_layer(k, n)
    stock.process_weights_after_loading(stock_layer)
    return layer, kernel, stock_layer, stock


def _dequant(layer_source):
    packed = layer_source.weight.data
    lut = torch.tensor(E2M1 + tuple(-v for v in E2M1), device=packed.device)
    values = torch.stack(
        (lut[(packed & 0xF).long()], lut[(packed >> 4).long()]), dim=-1
    ).reshape(packed.shape[0], -1)
    scales = layer_source.weight_scale.data.float().repeat_interleave(16, dim=1)
    return values * scales * layer_source.weight_global_scale.data


@_GPU_SKIP
@torch.inference_mode()
@pytest.mark.parametrize("k,n", [(512, 256), (2048, 1040), (5120, 1088)])
def test_hybrid_mixed_step_equals_separate_a16_and_a4_calls(monkeypatch, k, n):
    """One mixed call == A16 on the decode rows and the stock W4A4 kernel on
    the prefill rows, bitwise, row by row; A16 is close to the dequantized
    reference (N 1040 is padded by CUTLASS, K 2048 / 5120 are not)."""
    reference = _dequant(_gpu_layer(k, n))
    layer, kernel, stock_layer, stock = _gpu_kernels(k, n)
    gen = torch.Generator(device="cuda").manual_seed(1)
    rows, decode = 300, 7
    x = (torch.randn(rows, k, generator=gen, device="cuda") * 2).bfloat16()
    bias = torch.randn(n, generator=gen, device="cuda").bfloat16()
    _context(monkeypatch, CUDAGraphMode.PIECEWISE, _split(decode), tokens=rows)
    mixed = kernel.apply_weights(layer, x, bias)
    a16 = kernel.a16(layer, x[:decode].contiguous()) + bias
    a4 = stock.apply_weights(stock_layer, x[decode:].contiguous(), bias)
    assert torch.equal(mixed[:decode], a16)
    assert torch.equal(mixed[decode:], a4)
    exact = x[:decode].float() @ reference.T + bias.float()
    rel = (a16.float() - exact).norm() / exact.norm()
    assert rel < 1e-2
    # Pure prefill equals the stock kernel on all rows.
    _context(monkeypatch, CUDAGraphMode.NONE, _split(0), tokens=rows)
    assert torch.equal(
        kernel.apply_weights(layer, x), stock.apply_weights(stock_layer, x)
    )
    # A producer-quantized input with the unquantized rows gives the same.
    from vllm._custom_ops import scaled_fp4_quant

    data, scale = scaled_fp4_quant(
        x, layer.input_global_scale_inv, is_sf_swizzled_layout=True
    )
    qa = QuantizedActivation(data, scale, x.dtype, x.shape, kNvfp4Dynamic, x)
    _context(monkeypatch, CUDAGraphMode.PIECEWISE, _split(decode), tokens=rows)
    from_qa = kernel.apply_weights(layer, qa, bias)
    assert torch.equal(from_qa[:decode], a16)
    if layer.weight.shape[1] * 2 == k:  # producers only feed unpadded K
        assert torch.equal(from_qa[decode:], a4)


@_GPU_SKIP
@torch.inference_mode()
def test_hybrid_scale_check_passes_on_real_weights_and_catches_alpha():
    layer, kernel, _, _ = _gpu_kernels(2048, 512)
    kernel.check_scales(layer)  # ran at load too
    blockscaled = hybrid._import_b12x_blockscaled()
    layer.b12x_nvfp4_packed_weight = blockscaled.pack_weight(
        layer.weight.data,
        layer.weight_scale.data,
        recipe="nvfp4",
        global_scale=layer.alpha.data.reshape(1),  # the bug: input scale folded in
    )
    with pytest.raises(RuntimeError, match="scale check failed"):
        kernel.check_scales(layer)


@_GPU_SKIP
@torch.inference_mode()
def test_hybrid_planned_a16_writes_into_the_caller_output():
    """In an engine the A16 calls run on a plan prepared at load (no first-use
    preparation after CUDA graph capture), also into a caller output."""
    from vllm.config import VllmConfig, set_current_vllm_config

    with set_current_vllm_config(VllmConfig()):
        layer, kernel, _, _ = _gpu_kernels(2048, 1024)
    assert layer.b12x_nvfp4_plan is not None
    x = torch.randn(8, 2048, device="cuda").bfloat16()
    out = torch.empty(8, 1024, device="cuda", dtype=torch.bfloat16)
    expected = kernel.a16(layer, x)
    assert kernel.a16(layer, x, out) is out
    assert torch.equal(out, expected)


@_GPU_SKIP
@torch.inference_mode()
def test_hybrid_decode_graph_replay_equals_eager(monkeypatch):
    layer, kernel, _, _ = _gpu_kernels(2048, 1024)
    _context(monkeypatch, CUDAGraphMode.FULL, None, tokens=8)
    x = torch.randn(8, 2048, device="cuda").bfloat16()
    eager = kernel.apply_weights(layer, x)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = kernel.apply_weights(layer, x)
    x.copy_(torch.randn_like(x))
    eager = kernel.apply_weights(layer, x)
    graph.replay()
    torch.accelerator.synchronize()
    assert torch.equal(captured, eager)


@_GPU_SKIP
@torch.inference_mode()
def test_hybrid_under_torch_compile_matches_eager(monkeypatch):
    layer, kernel, _, _ = _gpu_kernels(2048, 1024)
    context = _context(monkeypatch, CUDAGraphMode.PIECEWISE, _split(5), tokens=64)
    context.no_compile_layers[kernel.layer_name] = layer
    x = torch.randn(64, 2048, device="cuda").bfloat16()
    compiled = torch.compile(
        lambda t: kernel.apply_weights(layer, t), fullgraph=True, dynamic=True
    )
    for decode in (5, 0, 64):
        _context(monkeypatch, CUDAGraphMode.PIECEWISE, _split(decode), tokens=64)
        forward_context.get_forward_context().no_compile_layers[kernel.layer_name] = (
            layer
        )
        assert torch.equal(compiled(x), kernel.apply_weights(layer, x))


def _hybrid_dual_input(producer, rows, k, gs):
    """A dual producer output for the hybrid layer (its own global scale)."""
    import vllm.model_executor.layers.fusion.rms_nvfp4_quant  # noqa: F401

    gen = torch.Generator(device="cuda").manual_seed(2)
    x = (torch.randn(rows, k, generator=gen, device="cuda") * 2).bfloat16()
    if producer == "relu2":
        data, scale, y = torch.ops.vllm.act_nvfp4_quant_dual(x, gs, "relu2", None)
    elif producer == "silu_mul":
        x2 = torch.cat([x, x.flip(0)], dim=1).contiguous()
        data, scale, y = torch.ops.vllm.act_nvfp4_quant_dual(x2, gs, "silu_mul", None)
    elif producer == "rms_norm":
        w = (torch.rand(k, generator=gen, device="cuda") * 2).bfloat16()
        residual = torch.randn(rows, k, generator=gen, device="cuda").bfloat16()
        data, scale, y = torch.ops.vllm.rms_norm_nvfp4_dual(x, residual, w, 1e-5, gs)
    else:
        w = (torch.rand(k, generator=gen, device="cuda") * 2).bfloat16()
        gate = torch.randn(rows, k, generator=gen, device="cuda").bfloat16()
        data, scale, y = torch.ops.vllm.gated_rms_norm_nvfp4_dual(
            x, gate, w, 1e-5, 128, gs, False, True, True
        )
    return QuantizedActivation(data, scale, y.dtype, y.shape, kNvfp4Dynamic, y)


@_GPU_SKIP
@torch.inference_mode()
@pytest.mark.parametrize("producer", ["relu2", "silu_mul", "rms_norm", "gated_norm"])
def test_hybrid_mixed_step_on_dual_producer_outputs(monkeypatch, producer):
    """The dual producers feed the hybrid in eager and breakable-graph steps:
    decode rows equal A16 on the unquantized rows, prefill rows equal the
    pure-prefill call on the same NVFP4 input, bitwise."""
    k, n, rows, decode = 2048, 1024, 200, 5
    layer, kernel, _, _ = _gpu_kernels(k, n)
    qa = _hybrid_dual_input(producer, rows, k, layer.input_global_scale_inv)
    _context(monkeypatch, CUDAGraphMode.PIECEWISE, _split(decode), tokens=rows)
    assert get_input_quant_key(layer) == kNvfp4Dynamic
    mixed = kernel.apply_weights(layer, qa)
    _context(monkeypatch, CUDAGraphMode.PIECEWISE, _split(0), tokens=rows)
    prefill = kernel.apply_weights(layer, qa)
    a16 = kernel.a16(layer, qa.unquantized[:decode].contiguous())
    assert torch.equal(mixed[:decode], a16)
    assert torch.equal(mixed[decode:], prefill[decode:])


def test_hybrid_splits_rows_on_the_gpu_count(monkeypatch):
    """With the runner's GPU decode count, a call of more rows than a step can
    hold decode rows runs A4 on all rows and A16 on the first `bound` rows; the
    rows below the count keep the A16 result. Shapes never depend on the count."""
    kernel, layer = _kernel(), _layer()
    kernel.decode_bound = 4
    stub = _Recorder(kernel)
    context = _context(monkeypatch, CUDAGraphMode.PIECEWISE, None)
    context.num_decode_tokens = torch.tensor([3], dtype=torch.int32)
    out = torch.zeros(10, N, dtype=torch.bfloat16)
    kernel.run(layer, torch.zeros(10, K, dtype=torch.bfloat16), None, out)
    assert stub.calls == [("a4", 10), ("a16", 4)]
    assert _modes(out) == ["a16"] * 3 + ["a4"] * 7
    # Count 0 (pure prefill): every row keeps A4; the host data is not read.
    context.num_decode_tokens.fill_(0)
    kernel.run(layer, torch.zeros(10, K, dtype=torch.bfloat16), None, out)
    assert _modes(out) == ["a4"] * 10
    # A producer-quantized input: the same rows from the unquantized rows.
    context.num_decode_tokens.fill_(2)
    stub.calls.clear()
    data = QuantizedActivation(
        torch.zeros(10, K // 2, dtype=torch.uint8),
        torch.zeros(128, 4),
        torch.bfloat16,
        torch.Size((10, K)),
        kNvfp4Dynamic,
        unquantized=torch.zeros(10, K, dtype=torch.bfloat16),
    )
    kernel.run(layer, data, None, out)
    assert stub.calls == [("a4", 10), ("a16", 4)]
    assert _modes(out) == ["a16"] * 2 + ["a4"] * 8
    # A call of at most `bound` rows runs all rows A16.
    small = torch.zeros(4, N, dtype=torch.bfloat16)
    kernel.run(layer, torch.zeros(4, K, dtype=torch.bfloat16), None, small)
    assert _modes(small) == ["a16"] * 4


def test_shared_expert_hybrid_asks_for_the_moe_splitting_op(monkeypatch):
    """A hybrid linear in a MoE's shared experts, next to routed experts of
    another kernel: MoERunner takes the PRQ MoE entry from the linear kernel,
    so the whole MoE call is a piecewise splitting op and no compiled graph
    holds the hybrid's step-dependent choice."""
    import vllm.model_executor.layers.quantization.modelopt_prq as prq
    from vllm.model_executor.layers.fused_moe import nvfp4_hybrid
    from vllm.model_executor.layers.fused_moe.runner import moe_runner

    kernel = _kernel()
    monkeypatch.setattr(
        moe_runner.MoERunner, "_quant_method", property(lambda self: object())
    )
    # ModelOpt keeps the kernel on the quant method; compressed-tensors and
    # Quark on the layer's scheme.
    for owner in ("quant_method", "scheme"):
        config = SimpleNamespace(
            compilation_config=SimpleNamespace(
                use_breakable_cudagraph=False,
                splitting_ops=[],
                cudagraph_mode=SimpleNamespace(name="FULL_AND_PIECEWISE"),
            )
        )
        monkeypatch.setattr(
            "vllm.config.get_current_vllm_config_or_none", lambda c=config: c
        )
        shared = torch.nn.Module()
        shared.up_proj = torch.nn.Module()
        setattr(shared.up_proj, owner, SimpleNamespace(kernel=kernel))
        runner = object.__new__(moe_runner.MoERunner)
        runner.gate = runner.shared_expert_gate = None
        object.__setattr__(runner, "_shared_experts", torch.nn.Sequential(shared))
        assert runner._select_forward() is prq._prq_moe_shared_entry
        # The compiler cannot see the layer inside the MoE op: the whole MoE op
        # splits the graph.
        assert config.compilation_config.splitting_ops == [nvfp4_hybrid.SPLITTING_OP]
        assert kernel.w4a4_reason is None


def test_weight_cache_ipc_refuses_hybrid_layers():
    """The weight cache IPC loader skips process_weights_after_loading, which
    packs the hybrid's A16 view: check_ipc_quant_support refuses the layer."""
    from vllm.preload import protocol

    model = torch.nn.Module()
    model.proj = torch.nn.Module()
    model.proj.quant_method = SimpleNamespace(kernel=_kernel())
    with pytest.raises(protocol.UnsupportedQuantForIPCError):
        protocol.check_ipc_quant_support(model)
    model.proj.quant_method = SimpleNamespace(kernel=object())
    protocol.check_ipc_quant_support(model)


def test_shared_expert_hybrid_keeps_w4a4_on_the_shared_stream(monkeypatch):
    """Breakable CUDA graphs with the shared-experts stream: an eager break
    would end a capture segment while the auxiliary stream runs, so the
    shared-expert hybrid runs every row W4A4 (the stock kernel) and asks for
    no MoE entry."""
    config = SimpleNamespace(
        compilation_config=SimpleNamespace(
            use_breakable_cudagraph=True, splitting_ops=None
        )
    )
    monkeypatch.setattr("vllm.config.get_current_vllm_config_or_none", lambda: config)
    monkeypatch.delenv("VLLM_DISABLE_SHARED_EXPERTS_STREAM", raising=False)
    kernel = _kernel()
    assert kernel.moe_forward_entry(True) is None
    assert kernel.w4a4_reason is not None
    calls = []
    monkeypatch.setattr(
        FlashInferCutlassNvFp4LinearKernel,
        "apply_weights",
        lambda self, layer, x, bias=None: calls.append(x.shape) or x,
    )
    _context(monkeypatch, CUDAGraphMode.PIECEWISE, _split(2), tokens=4)
    x = torch.zeros(4, K, dtype=torch.bfloat16)
    assert kernel.apply_weights(_layer(), x) is x and calls == [x.shape]
    assert kernel.input_key_for_step() == kNvfp4Dynamic  # stock contract
    # With the stream disabled the hybrid stays on and asks for the entry.
    monkeypatch.setenv("VLLM_DISABLE_SHARED_EXPERTS_STREAM", "1")
    assert _kernel().moe_forward_entry(True) is not None


def test_hybrid_without_a_forward_context_runs_all_rows_a4(monkeypatch):
    """A compiled multimodal encoder runs before the decoder step sets a
    forward context: the splitting op finds the layer by name and the call
    runs every row A4 (encoder rows are prefill rows)."""
    monkeypatch.setattr(forward_context, "is_forward_context_available", lambda: False)
    monkeypatch.setattr(hybrid, "_LAYERS", {})
    kernel = _kernel()
    recorder = _Recorder(kernel)
    layer = _layer()
    layer.nvfp4_hybrid_kernel = kernel
    module = torch.nn.Module()
    for name, value in vars(layer).items():
        setattr(module, name, value)
    kernel.forward_layers = {}
    kernel._register(module)
    out = torch.empty(5, N, dtype=torch.bfloat16)
    torch.ops.vllm.nvfp4_hybrid_linear_out(
        torch.zeros(5, K, dtype=torch.bfloat16), None, out, kernel.layer_name
    )
    assert recorder.calls == [("a4", 5)]
    # A second live model with the same layer name: refuse, do not pick one.
    other = torch.nn.Module()
    second = _kernel()
    second.forward_layers = {}
    other.prefix = getattr(module, "prefix", "")
    second._register(other)
    assert second.layer_name == kernel.layer_name
    with pytest.raises(RuntimeError, match="2 live layers"):
        torch.ops.vllm.nvfp4_hybrid_linear_out(
            torch.zeros(5, K, dtype=torch.bfloat16), None, out, kernel.layer_name
        )
    # Once that model is gone, the remaining layer serves the call again.
    del other, second
    gc.collect()
    torch.ops.vllm.nvfp4_hybrid_linear_out(
        torch.zeros(5, K, dtype=torch.bfloat16), None, out, kernel.layer_name
    )
    assert recorder.calls == [("a4", 5), ("a4", 5)]
