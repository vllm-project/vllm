# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Contract tests for torch.ops.vllm.quack_fp8_mlp: exact weight-scale
expansion, bit-identical small-M fallback, numerics against an FP32 reference
at every M bucket, and CUDA-graph capture."""

import gc

import pytest
import torch

from vllm.model_executor.kernels.linear.scaled_mm import deep_gemm  # noqa: F401
from vllm.model_executor.layers import quack_fp8_mlp as qm
from vllm.utils.deep_gemm import is_deep_gemm_e8m0_used

pytestmark = pytest.mark.skipif(
    not (qm.quack_fp8_mlp_available() and is_deep_gemm_e8m0_used()),
    reason="needs SM100/SM103, quack-kernels, flashinfer and DeepGEMM UE8M0",
)

SHAPES = [(1024, 3072), (4096, 12288)]  # (hidden, intermediate)
MS = [1, 7, 127, 128, 129, 255, 256, 300, 511, 512, 777, 2048]


def _block_fp8(w: torch.Tensor):
    """Quantize like a block-FP8 checkpoint, then post-process like
    DeepGemmFp8BlockScaledMMKernel does with UE8M0 on. Returns the FP8
    weight, the packed scales and the dequantized FP32 weight."""
    from vllm.model_executor.layers.quantization.utils.fp8_utils import (
        deepgemm_post_process_fp8_weight_block,
    )

    n, k = w.shape
    blocks = w.float().reshape(n // 128, 128, k // 128, 128)
    scale = blocks.abs().amax(dim=(1, 3)) / 448.0
    wq = (blocks / scale[:, None, :, None]).reshape(n, k).to(torch.float8_e4m3fn)
    scale = scale.contiguous()
    # Rounds `scale` to powers of two and re-quantizes `wq`, both in place.
    wq, packed = deepgemm_post_process_fp8_weight_block(
        wq=wq, ws=scale, quant_block_shape=(128, 128), use_e8m0=True
    )
    deq = wq.float() * scale.repeat_interleave(128, 0).repeat_interleave(128, 1)
    return wq, packed, deq


class _Layer(torch.nn.Module):
    """Stands in for a block-FP8 linear layer: owns the weight tensors."""

    def __init__(self, prefix, w, ws):
        super().__init__()
        self.prefix, self.weight, self.weight_scale_inv = prefix, w, ws
        self.output_partition_sizes = [w.shape[0] // 2] * 2


def _prepare(layer):
    qm.prepare_fp8_mlp_weight(layer, layer.weight, layer.weight_scale_inv)


_LAYERS: list = []  # keeps a test's registered layers (and operands) alive


@pytest.fixture(autouse=True)
def _release_layers():
    yield
    _LAYERS.clear()


def _mxfp8(x, wg, sg, wd, sd):
    """The op at min_tokens=0; fails if it takes the DeepGEMM path."""

    def no_fallback(*args, **kwargs):
        raise AssertionError("quack_fp8_mlp fell back to the DeepGEMM path")

    fallback, qm._deepgemm_mlp = qm._deepgemm_mlp, no_fallback
    try:
        return torch.ops.vllm.quack_fp8_mlp(x, wg, sg, wd, sd, 0)
    finally:
        qm._deepgemm_mlp = fallback


def _mlp(hidden: int, inter: int, seed: int = 0, register: bool = True):
    """A block-FP8 MLP. With `register`, its two weights go through the load
    hook as `gate_up_proj` / `down_proj`, which is what lets the op use the
    MXFP8 path for them."""
    torch.manual_seed(seed)
    w_gu = torch.randn(2 * inter, hidden, device="cuda") * 0.02
    w_dn = torch.randn(hidden, inter, device="cuda") * 0.02
    gate_up, down = _block_fp8(w_gu), _block_fp8(w_dn)
    if register:
        for prefix, (w, ws, _) in (("gate_up_proj", gate_up), ("down_proj", down)):
            _LAYERS.append(_Layer("m.mlp." + prefix, w, ws))
            _prepare(_LAYERS[-1])
    return gate_up, down


def _ref_fp32(x, w_gu, w_dn):
    inter = w_gu.shape[0] // 2
    h = x.float() @ w_gu.t()
    return (torch.nn.functional.silu(h[:, :inter]) * h[:, inter:]) @ w_dn.t()


def _rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


@pytest.mark.parametrize("n,k", [(128, 128), (384, 640), (3072, 1024), (2048, 4096)])
def test_scale_expansion_is_exact(n, k):
    """The MXFP8 operand built from the DeepGEMM weight dequantizes to the
    same values bit for bit, without touching the FP8 bytes."""
    from quack.blockscaled import MXFP8_E4M3, BlockScaledOperand
    from quack.blockscaled.quantize import pack_scale_2d_to_blocked_contig

    torch.manual_seed(n + k)
    w = torch.randn(n, k, device="cuda") * torch.rand(n, 1, device="cuda") * 0.1
    wq, packed, deq = _block_fp8(w)
    assert qm._weight_ok(wq, packed)
    scale = qm.expand_deepgemm_weight_scale(packed, n, k)
    assert scale.shape == (n, k // 32)
    blocked = qm._swizzle(scale)
    ref_blocked = pack_scale_2d_to_blocked_contig(
        scale.contiguous().view(torch.float8_e8m0fnu)
    )[0]
    assert torch.equal(blocked, ref_blocked.view(torch.uint8))
    op = BlockScaledOperand.from_parts(
        wq, blocked.view(torch.float8_e8m0fnu), MXFP8_E4M3
    )
    assert op.qdata.data_ptr() == wq.data_ptr()
    assert torch.equal(op.dequantize().float(), deq)


def _native_silu_and_mul(x):
    d = x.shape[-1] // 2
    return torch.nn.functional.silu(x[..., :d]) * x[..., d:]


@pytest.mark.parametrize("M", [1, 7, 64, 127])
@pytest.mark.parametrize("std", [0.3, 1.0, 5.0, 30.0, 300.0])
def test_silu_and_mul_matches_inductor(M, std):
    """The fallback's SiLU-and-mul is bit-identical to the kernel Inductor
    generates for the native form, including non-finite values."""
    compiled = torch.compile(_native_silu_and_mul, dynamic=True)
    torch.manual_seed(M)
    x = (torch.randn(M, 2 * 3072, device="cuda") * std).bfloat16()
    x[0, :4] = torch.tensor([0.0, -0.0, 1e4, -1e4]).bfloat16()
    x[0, 3072:3076] = torch.tensor([float("inf"), 3.0, -2.0, 1e30]).bfloat16()
    out, ref = qm._silu_and_mul_native(x), compiled(x)
    assert torch.equal(out.view(torch.int16), ref.view(torch.int16))


def test_released_weight_drops_registry_entry():
    """Weights released after load (param.data replaced, layer kept) must
    not stay allocated through the registry."""
    torch.manual_seed(3)
    wq, packed, _ = _block_fp8(torch.randn(256, 512, device="cuda") * 0.02)
    layer = _Layer("m.mlp.down_proj", wq, packed)
    del wq, packed
    _prepare(layer)
    key = layer.__dict__["_quack_fp8_mlp_key"][0]
    assert key in qm._WEIGHTS
    qm.release_freed_fp8_mlp_weights(layer)  # weights still there: kept
    assert key in qm._WEIGHTS
    layer.weight = layer.weight.new_empty(0)
    qm.release_freed_fp8_mlp_weights(layer)
    assert key not in qm._WEIGHTS


def test_silu_and_mul_source_offsets_past_int32():
    """Rows whose gate/up element offset is past 2**31 are read correctly."""
    d, M = 32768, 32772  # the last four rows start past 2**31 elements
    x = torch.empty(M, 2 * d, device="cuda", dtype=torch.bfloat16)
    torch.manual_seed(0)
    x[-8:] = torch.randn(8, 2 * d, device="cuda").bfloat16()
    out = qm._silu_and_mul_native(x)[-8:].clone()
    ref = qm._silu_and_mul_native(x[-8:].contiguous())
    assert torch.equal(out.view(torch.int16), ref.view(torch.int16))


@pytest.mark.parametrize("hidden,inter", SHAPES)
@pytest.mark.parametrize("M", [1, 16, 127])
def test_below_threshold_is_bit_identical(hidden, inter, M):
    """Below min_tokens the op is the unfused DeepGEMM MLP as compiled by
    default (SiLU-and-mul in its native form, through Inductor)."""
    from vllm.model_executor.layers.quantization.utils.fp8_utils import (
        per_token_group_quant_fp8_packed_for_deepgemm as quant,
    )

    compiled = torch.compile(_native_silu_and_mul, dynamic=True)
    (wg, sg, _), (wd, sd, _) = _mlp(hidden, inter)
    x = torch.randn(M, hidden, device="cuda", dtype=torch.bfloat16)
    out = torch.ops.vllm.quack_fp8_mlp(x, wg, sg, wd, sd, 128)

    q, s = quant(x, 128, use_ue8m0=True)
    h = torch.empty(M, 2 * inter, device="cuda", dtype=torch.bfloat16)
    torch.ops.vllm.fp8_gemm_nt_op(q, s, wg, sg, h, True)
    q, s = quant(compiled(h), 128, use_ue8m0=True)
    ref = torch.empty(M, hidden, device="cuda", dtype=torch.bfloat16)
    torch.ops.vllm.fp8_gemm_nt_op(q, s, wd, sd, ref, True)
    assert torch.equal(out, ref)

    # With the silu_and_mul custom op matched, the fallback uses that kernel.
    out = torch.ops.vllm.quack_fp8_mlp(x, wg, sg, wd, sd, 128, True)
    act = torch.empty(M, inter, device="cuda", dtype=torch.bfloat16)
    torch.ops._C.silu_and_mul(act, h)
    q, s = quant(act, 128, use_ue8m0=True)
    torch.ops.vllm.fp8_gemm_nt_op(q, s, wd, sd, ref, True)
    assert torch.equal(out, ref)


@pytest.mark.parametrize("hidden,inter", SHAPES)
@pytest.mark.parametrize("M", MS)
def test_numerics_vs_fp32(hidden, inter, M):
    (wg, sg, dg), (wd, sd, dd) = _mlp(hidden, inter)
    x = torch.randn(M, hidden, device="cuda", dtype=torch.bfloat16)
    ref = _ref_fp32(x, dg, dd)
    out = _mxfp8(x, wg, sg, wd, sd)
    base = torch.ops.vllm.quack_fp8_mlp(x, wg, sg, wd, sd, 1 << 30)
    assert out.shape == ref.shape and out.dtype == x.dtype
    assert torch.isfinite(out.float()).all()
    err, base_err = _rel(out, ref), _rel(base, ref)
    # Activation quantization error dominates both paths; 1x32 scales must
    # not be worse than DeepGEMM's 1x128.
    assert err < 0.05, (err, base_err)
    assert err <= base_err * 1.05, (err, base_err)


def test_outlier_rows_and_columns():
    """Per-32 scales must follow a wide dynamic range inside one 128 group."""
    hidden, inter, M = 1024, 3072, 300
    (wg, sg, dg), (wd, sd, dd) = _mlp(hidden, inter)
    x = torch.randn(M, hidden, device="cuda")
    x[:, ::37] *= 50.0
    x[5] *= 1e-3
    x = x.bfloat16()
    ref = _ref_fp32(x, dg, dd)
    out = _mxfp8(x, wg, sg, wd, sd)
    base = torch.ops.vllm.quack_fp8_mlp(x, wg, sg, wd, sd, 1 << 30)
    assert _rel(out, ref) <= _rel(base, ref) * 1.05


def test_weight_operand_is_built_once_and_shares_values():
    (wg, sg, _), (wd, sd, _) = _mlp(1024, 3072, seed=3)
    x = torch.randn(256, 1024, device="cuda", dtype=torch.bfloat16)
    _mxfp8(x, wg, sg, wd, sd)
    down = qm._WEIGHTS[(wd.data_ptr(), sd.data_ptr())][2]
    gate_up = qm._WEIGHTS[(wg.data_ptr(), sg.data_ptr())][2]
    assert down.qdata.data_ptr() == wd.data_ptr()
    if qm._quack_has_concat_quant_postact():
        assert gate_up.qdata.data_ptr() == wg.data_ptr()
    n = len(qm._WEIGHTS)
    _mxfp8(x, wg, sg, wd, sd)
    assert len(qm._WEIGHTS) == n
    assert qm._WEIGHTS[(wd.data_ptr(), sd.data_ptr())][2] is down


class _Kernel:
    """Duck-types DeepGemmFp8BlockScaledMMKernel for the load hook."""

    use_deep_gemm_e8m0 = True
    is_deep_gemm_supported = True

    def get_deep_gemm_warmup_weights(self, layer):
        return layer.weight, layer.weight_scale_inv


class _QuantMethod:
    def __init__(self):
        self.fp8_linear = _Kernel()


@pytest.mark.parametrize("flag", [True, False])
def test_post_load_hook_walks_deepgemm_layers(flag):
    """`finalize_model_weights` calls `refresh_fp8_mlp_weights` after every
    load and reload path; it must reach DeepGEMM UE8M0 layers through their
    warmup provider, and do nothing with the fusion off."""
    from vllm.config import (
        CompilationConfig,
        PassConfig,
        VllmConfig,
        set_current_vllm_config,
    )

    (wg, sg, _), (wd, sd, _) = _mlp(1024, 3072, seed=11, register=False)
    model = torch.nn.Module()
    model.gate_up = _Layer("m.mlp.gate_up_proj", wg, sg)
    model.down = _Layer("m.mlp.down_proj", wd, sd)
    model.other = torch.nn.Linear(4, 4)
    model.gate_up.quant_method = _QuantMethod()
    model.down.quant_method = _QuantMethod()
    keys = [(wg.data_ptr(), sg.data_ptr()), (wd.data_ptr(), sd.data_ptr())]
    config = VllmConfig(
        compilation_config=CompilationConfig(
            pass_config=PassConfig(fuse_gemm_swiglu_quack=flag)
        )
    )
    with set_current_vllm_config(config):
        qm.refresh_fp8_mlp_weights(model)
    assert all((k in qm._WEIGHTS) == flag for k in keys)


def _hooked_model(seed: int):
    from vllm.config import CompilationConfig, PassConfig, VllmConfig

    (wg, sg, _), (wd, sd, _) = _mlp(1024, 3072, seed=seed, register=False)
    model = torch.nn.Module()
    model.gate_up = _Layer("m.mlp.gate_up_proj", wg, sg)
    model.down = _Layer("m.mlp.down_proj", wd, sd)
    model.gate_up.quant_method = _QuantMethod()
    model.down.quant_method = _QuantMethod()
    keys = [(wg.data_ptr(), sg.data_ptr()), (wd.data_ptr(), sd.data_ptr())]
    config = VllmConfig(
        compilation_config=CompilationConfig(
            pass_config=PassConfig(fuse_gemm_swiglu_quack=True)
        )
    )
    return model, keys, config, (wg, sg, wd, sd)


def test_operands_are_released_when_no_graph_has_the_op(caplog_vllm):
    """A model whose compiled graph does not have the block-FP8 MLP pattern
    (the pass rewrote nothing) never runs the op: the operands built at load
    are released, with one warning, and a later weight reload does not build
    them again. The op then runs the DeepGEMM path. Another model in the same
    process is not affected, in either direction."""
    from vllm.config import set_current_vllm_config

    model, keys, config, (wg, sg, wd, sd) = _hooked_model(seed=21)
    used_model, used_keys, _, used = _hooked_model(seed=22)
    with set_current_vllm_config(config):
        qm.refresh_fp8_mlp_weights(model)
        qm.refresh_fp8_mlp_weights(used_model)
        assert all(k in qm._WEIGHTS for k in keys + used_keys)
        nbytes = qm._operand_nbytes(qm._WEIGHTS[k] for k in keys)

        # Any call counts, also one below the threshold.
        x = torch.randn(4, 1024, device="cuda", dtype=torch.bfloat16)
        torch.ops.vllm.quack_fp8_mlp(x, *used, 128)

        with caplog_vllm.at_level("WARNING", logger=qm.logger.name):
            assert qm.release_unused_fp8_mlp_weights(used_model) == 0
            assert qm.release_unused_fp8_mlp_weights(model) == nbytes > 0
            assert qm.release_unused_fp8_mlp_weights(model) == 0
        assert not any(k in qm._WEIGHTS for k in keys)
        assert all(k in qm._WEIGHTS for k in used_keys)
        warnings = [r for r in caplog_vllm.records if r.levelname == "WARNING"]
        assert len(warnings) == 1 and "Released" in warnings[0].getMessage()

        qm.refresh_fp8_mlp_weights(model)  # reload: not built again
        assert not any(k in qm._WEIGHTS for k in keys)
        # A model loaded afterwards gets its operands.
        later_model, later_keys, _, _ = _hooked_model(seed=23)
        qm.refresh_fp8_mlp_weights(later_model)
        assert all(k in qm._WEIGHTS for k in later_keys)

    x = torch.randn(256, 1024, device="cuda", dtype=torch.bfloat16)
    out = torch.ops.vllm.quack_fp8_mlp(x, wg, sg, wd, sd, 0)
    torch.testing.assert_close(out, qm._deepgemm_mlp(x, wg, sg, wd, sd, False))


def test_used_mark_goes_with_the_weight():
    (wg, sg, _), (wd, sd, _) = _mlp(1024, 3072, seed=24)
    x = torch.randn(4, 1024, device="cuda", dtype=torch.bfloat16)
    torch.ops.vllm.quack_fp8_mlp(x, wg, sg, wd, sd, 128)
    key = (wg.data_ptr(), sg.data_ptr())
    assert key in qm._USED
    _LAYERS.clear()
    gc.collect()
    assert key not in qm._USED


def test_finalize_model_weights_runs_the_hook(monkeypatch):
    from vllm.model_executor.model_loader.weight_utils import finalize_model_weights

    seen: list[torch.nn.Module] = []
    monkeypatch.setattr(qm, "refresh_fp8_mlp_weights", seen.append)
    model = torch.nn.Linear(4, 4)
    finalize_model_weights(model)
    assert seen == [model]


def test_reload_in_place_refreshes_scales_and_layer_release_frees_them():
    """Weights reloaded into the same storage must not keep the old MXFP8
    scales, and a captured graph must see the new ones; deleting the layer
    releases the derived tensors."""
    import gc

    hidden, inter, M = 1024, 3072, 256
    (wg, sg, _), (wd, sd, _) = _mlp(hidden, inter, seed=5, register=False)
    # New weights with different block scales (other power-of-two exponents).
    torch.manual_seed(6)
    w = torch.randn(2 * inter, hidden, device="cuda") * 0.02
    w[:, : hidden // 2] *= 16
    wg2, sg2, dg2 = _block_fp8(w)
    w = torch.randn(hidden, inter, device="cuda") * 0.02
    w[: hidden // 2] *= 0.125
    wd2, sd2, dd2 = _block_fp8(w)
    assert not torch.equal(sg, sg2)
    gate_up, down = (
        _Layer("m.mlp.gate_up_proj", wg, sg),
        _Layer("m.mlp.down_proj", wd, sd),
    )
    _prepare(gate_up)
    _prepare(down)
    keys = [(wg.data_ptr(), sg.data_ptr()), (wd.data_ptr(), sd.data_ptr())]
    assert all(k in qm._WEIGHTS for k in keys)

    x = torch.randn(M, hidden, device="cuda", dtype=torch.bfloat16)
    _mxfp8(x, wg, sg, wd, sd)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = _mxfp8(x, wg, sg, wd, sd)

    for dst, src in ((wg, wg2), (sg, sg2), (wd, wd2), (sd, sd2)):
        dst.copy_(src)
    _prepare(gate_up)
    _prepare(down)
    ref = _ref_fp32(x, dg2, dd2)
    assert _rel(_mxfp8(x, wg, sg, wd, sd), ref) < 0.05
    graph.replay()
    assert _rel(out, ref) < 0.05

    del gate_up, down, graph
    gc.collect()
    assert not any(k in qm._WEIGHTS for k in keys)


def test_unregistered_weights_use_the_deepgemm_path():
    """The op never builds operands itself. Weights the load hook did not
    register (other layer names, CPU / temporary tensors) run the DeepGEMM
    path at every M and leave no cache entry behind."""
    hidden, inter, M = 1024, 3072, 256
    (wg, sg, _), (wd, sd, _) = _mlp(hidden, inter, seed=7, register=False)
    other = _Layer("m.ffn.w13", wg, sg), _Layer("m.ffn.w2", wd, sd)
    for layer in other:
        _prepare(layer)
    cpu = _Layer("m.mlp.down_proj", wd.cpu(), sd.cpu())
    _prepare(cpu)
    n = len(qm._WEIGHTS)
    x = torch.randn(M, hidden, device="cuda", dtype=torch.bfloat16)
    out = torch.ops.vllm.quack_fp8_mlp(x, wg, sg, wd, sd, 0)
    ref = torch.ops.vllm.quack_fp8_mlp(x, wg, sg, wd, sd, 1 << 30)
    assert torch.equal(out, ref)
    # Temporary copies of a registered weight (e.g. an offloader's .to()).
    (wg, sg, _), (wd, sd, _) = _mlp(hidden, inter, seed=9)
    n = len(qm._WEIGHTS)
    for _ in range(3):
        out = torch.ops.vllm.quack_fp8_mlp(x, wg.clone(), sg.clone(), wd, sd, 0)
    assert len(qm._WEIGHTS) == n
    assert torch.equal(out, torch.ops.vllm.quack_fp8_mlp(x, wg, sg, wd, sd, 1 << 30))


def test_roles_are_not_interchangeable():
    """A weight registered as down_proj is not used as a gated operand."""
    hidden = inter = 1024
    (wg, sg, _), (wd, sd, _) = _mlp(hidden, inter, seed=10, register=False)
    wrong = _Layer("m.mlp.down_proj", wg, sg), _Layer("m.mlp.gate_up_proj", wd, sd)
    wrong[1].output_partition_sizes = [hidden // 2] * 2
    for layer in wrong:
        _prepare(layer)
    x = torch.randn(256, hidden, device="cuda", dtype=torch.bfloat16)
    out = torch.ops.vllm.quack_fp8_mlp(x, wg, sg, wd, sd, 0)
    assert torch.equal(out, torch.ops.vllm.quack_fp8_mlp(x, wg, sg, wd, sd, 1 << 30))


def test_registry_does_not_keep_a_layer_with_parameters_alive():
    """Real linear layers hold Parameters whose weight loader is bound to the
    layer; the registry must keep the storage, not the Parameter."""
    import gc
    import weakref

    (wg, sg, _), _ = _mlp(1024, 3072, seed=14, register=False)
    layer = _Layer(
        "m.mlp.gate_up_proj",
        torch.nn.Parameter(wg, requires_grad=False),
        torch.nn.Parameter(sg, requires_grad=False),
    )
    layer.weight.weight_loader = layer.extra_repr  # a bound method of the layer
    _prepare(layer)
    key = (wg.data_ptr(), sg.data_ptr())
    assert key in qm._WEIGHTS
    assert not any(isinstance(t, torch.nn.Parameter) for t in qm._WEIGHTS[key][:2])
    ref = weakref.ref(layer)
    del layer
    gc.collect()
    assert ref() is None and key not in qm._WEIGHTS


def test_uva_offloaded_weights_are_not_registered():
    (wg, sg, _), _ = _mlp(1024, 3072, seed=15, register=False)
    wg._vllm_is_uva_offloaded = True
    layer = _Layer("m.mlp.gate_up_proj", wg, sg)
    _prepare(layer)
    assert (wg.data_ptr(), sg.data_ptr()) not in qm._WEIGHTS


@pytest.mark.parametrize("where", ["quant_method", "scheme", "provider"])
def test_kernel_discovery(where):
    layer = torch.nn.Linear(4, 4)
    assert qm._deepgemm_ue8m0_kernel(layer) is None
    kernel = _Kernel()
    if where == "provider":
        layer.deep_gemm_warmup_provider = kernel
    else:
        setattr(layer, where, _QuantMethod())
        kernel = getattr(layer, where).fp8_linear
    assert qm._deepgemm_ue8m0_kernel(layer) is kernel
    layer.is_bmm = True
    assert qm._deepgemm_ue8m0_kernel(layer) is None


def test_new_weight_tensors_drop_the_old_operand():
    import gc

    (wg, sg, _), _ = _mlp(1024, 3072, seed=12, register=False)
    (wg2, sg2, _), _ = _mlp(1024, 3072, seed=13, register=False)
    layer = _Layer("m.mlp.gate_up_proj", wg, sg)
    _prepare(layer)
    old, new = (wg.data_ptr(), sg.data_ptr()), (wg2.data_ptr(), sg2.data_ptr())
    assert old in qm._WEIGHTS
    layer.weight, layer.weight_scale_inv = wg2, sg2
    _prepare(layer)
    assert old not in qm._WEIGHTS and new in qm._WEIGHTS
    del layer
    gc.collect()
    assert new not in qm._WEIGHTS


def test_falls_back_when_quack_is_unavailable(monkeypatch):
    """A cached graph can call the op on a host where QuACK is gone."""
    (wg, sg, _), (wd, sd, _) = _mlp(1024, 3072)
    x = torch.randn(300, 1024, device="cuda", dtype=torch.bfloat16)
    ref = torch.ops.vllm.quack_fp8_mlp(x, wg, sg, wd, sd, 1 << 30)
    monkeypatch.setattr(qm, "quack_fp8_mlp_available", lambda: False)
    assert torch.equal(torch.ops.vllm.quack_fp8_mlp(x, wg, sg, wd, sd, 0), ref)


@pytest.mark.parametrize("M", [128, 256, 512])
def test_cuda_graph_capture(M):
    hidden, inter = 1024, 3072
    (wg, sg, _), (wd, sd, _) = _mlp(hidden, inter)
    x = torch.randn(M, hidden, device="cuda", dtype=torch.bfloat16)
    ref = _mxfp8(x, wg, sg, wd, sd).clone()
    static_x = x.clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_out = _mxfp8(static_x, wg, sg, wd, sd)
    graph.replay()
    assert torch.equal(static_out, ref)
    x2 = torch.randn(M, hidden, device="cuda", dtype=torch.bfloat16)
    static_x.copy_(x2)
    graph.replay()
    assert torch.equal(static_out, _mxfp8(x2, wg, sg, wd, sd))


def test_unsupported_inputs_fall_back():
    """A non-contiguous or misaligned input, or a weight without packed
    UE8M0 scales, must not reach QuACK."""
    hidden, inter = 1024, 3072
    (wg, sg, _), (wd, sd, _) = _mlp(hidden, inter)
    assert not qm._weight_ok(wg, sg.float())
    assert not qm._weight_ok(wg[:, :1000].contiguous(), sg)
    x = torch.randn(600, hidden, device="cuda", dtype=torch.bfloat16)[::2]
    assert not x.is_contiguous()
    out = torch.ops.vllm.quack_fp8_mlp(x, wg, sg, wd, sd, 0)
    ref = torch.ops.vllm.quack_fp8_mlp(x.contiguous(), wg, sg, wd, sd, 1 << 30)
    assert torch.equal(out, ref)
    # Contiguous, but not at the 32-byte alignment the MXFP8 quantizer needs.
    flat = torch.randn(256 * hidden + 8, device="cuda").bfloat16()
    x = flat[8:].view(256, hidden)
    assert x.is_contiguous() and x.data_ptr() % 32 != 0
    out = torch.ops.vllm.quack_fp8_mlp(x, wg, sg, wd, sd, 0)
    ref = torch.ops.vllm.quack_fp8_mlp(x.clone(), wg, sg, wd, sd, 1 << 30)
    assert torch.equal(out, ref)
