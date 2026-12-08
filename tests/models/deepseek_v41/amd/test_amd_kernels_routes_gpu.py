# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4.1 amd_kernels routes against the stock vLLM path they replace,
on one gfx950 GPU: the router, the shared expert and the mHC seam, at row
counts inside and outside each route's range, eager and under graph replay.

These check the glue (argument order, layouts, fallbacks) through the
`amd_kernels` op entries; the kernels' own numerics are amd-kernels' tests.
The stock references are the served ROCm path, so the module needs
`VLLM_ROCM_USE_AITER=1` in the environment (read at import time)."""

import types

import pytest
import torch

from vllm.platforms import current_platform

H = 5120
HC = 4


def _entries_available() -> bool:
    if not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import on_gfx950

    if not on_gfx950():
        return False
    try:
        import amd_kernels.gemm as gemm
    except ImportError:
        return False
    return hasattr(gemm, "prepare_mxfp8_linear")


def _aiter_enabled() -> bool:
    from vllm._aiter_ops import rocm_aiter_ops

    return bool(rocm_aiter_ops.is_enabled())


pytestmark = [
    pytest.mark.skipif(
        not _entries_available(), reason="needs gfx950 and the amd_kernels op entries"
    ),
    # without AITER the stock MXFP8 linears keep no preshuffled weight (the
    # GEMM chain tests would skip one by one) and the stock routers and
    # shared-expert activation take paths DSv4.1 on ROCm does not serve
    pytest.mark.skipif(
        not _aiter_enabled(), reason="needs VLLM_ROCM_USE_AITER=1 (the served path)"
    ),
    # the module fixture owns the distributed state for all its tests
    pytest.mark.skip_global_cleanup,
]


def cos(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.float().flatten(), b.float().flatten()
    return float(torch.nn.functional.cosine_similarity(a, b, dim=0))


@pytest.fixture(scope="module")
def vllm_config():
    from vllm.config import ModelConfig, VllmConfig, set_current_vllm_config
    from vllm.distributed import (
        cleanup_dist_env_and_memory,
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm.models.deepseek_v41.amd.akr_routes import ROUTES
    from vllm.utils.network_utils import get_open_port

    model_config = ModelConfig(
        "deepseek-ai/DeepSeek-V4.1-Flash",
        language_model_only=True,
        max_model_len=4096,
    )
    cfg = VllmConfig(model_config=model_config)
    with set_current_vllm_config(cfg):
        init_distributed_environment(
            world_size=1,
            rank=0,
            local_rank=0,
            distributed_init_method=f"tcp://127.0.0.1:{get_open_port()}",
        )
        initialize_model_parallel(1, 1)
        ROUTES.reset()
        assert ROUTES.routes() == frozenset(ROUTES.names)
        yield cfg
        ROUTES.reset()
        cleanup_dist_env_and_memory()


def _replayed(fn, x: torch.Tensor):
    """fn(x) captured once in a CUDA graph, then replayed on new data."""
    fn(x)
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        fn(x)
    torch.accelerator.synchronize()
    with torch.cuda.graph(graph, stream=stream):
        out = fn(x)
    x.copy_(torch.randn_like(x))
    graph.replay()
    torch.accelerator.synchronize()
    return out


def _load_random(module: torch.nn.Module, seed: int) -> None:
    """Random MXFP8 codes and E8M0 scales, then the stock post-processing."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    for p in module.parameters():
        if p.dtype == torch.float8_e4m3fn:
            values = torch.randn(p.shape, device="cuda", generator=gen) * 0.5
            p.data.copy_(values.to(p.dtype))
        elif p.element_size() == 1:
            # E8M0 scales of 32 x 32 blocks (2^-9 .. 2^-4), expanded per row
            # as the checkpoint loader does
            shape = (-(-p.shape[0] // 32), *p.shape[1:])
            blocks = torch.randint(118, 124, shape, device="cuda", generator=gen)
            rows = blocks.repeat_interleave(32, dim=0)[: p.shape[0]]
            p.data.copy_(rows.to(torch.uint8).view(p.dtype))
        else:
            p.data.copy_(torch.randn(p.shape, device="cuda", generator=gen) * 0.02)
    for sub in module.modules():
        method = getattr(sub, "quant_method", None)
        if method is not None:
            method.process_weights_after_loading(sub)


def _mxfp8_linear(vllm_config, n, k, prefix, seed, bmm_batch_size=None):
    from vllm.model_executor.layers.linear import ReplicatedLinear
    from vllm.utils.torch_utils import set_default_torch_dtype

    with set_default_torch_dtype(torch.bfloat16):
        linear = ReplicatedLinear(
            k, n, bias=False, quant_config=vllm_config.quant_config, prefix=prefix
        ).cuda()
    if bmm_batch_size is not None:
        linear.bmm_batch_size = bmm_batch_size
    _load_random(linear, seed)
    return linear


# ---------------------------------------------------------------- dense GEMMs


def _codes(x: torch.Tensor):
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        mxfp8_e4m3_quantize,
    )
    from vllm.models.deepseek_v41.amd.akr_routes import quant_activation

    codes, scale = mxfp8_e4m3_quantize(x)
    return quant_activation(codes, scale.view(torch.uint8), x.dtype)


@pytest.mark.parametrize("m", [16, 128, 384, 1024])
def test_dense_mxfp8_matches_stock(vllm_config, m):
    """wq_a | wkv (`dense_gemm`) on the entry where its blocker serves `m`."""
    from vllm.models.deepseek_v41.amd.akr_routes import linear_call, mxfp8_linear

    linear = _mxfp8_linear(vllm_config, 1792, 5120, "model.layers.0.attn.wq_a", 1)
    gemm = mxfp8_linear(linear)
    assert not isinstance(gemm, str | None)
    x = torch.randn(m, 5120, device="cuda", dtype=torch.bfloat16)
    out = linear_call(gemm, x)
    if out is not None:
        ref, _ = linear(x)
        assert cos(out, ref) > 0.9999


def test_dense_mxfp8_codes_match_stock(vllm_config):
    """The indexer wq_b (`dense_gemm`) on `norm_dual`'s row-major MXFP8 codes."""
    from vllm.models.deepseek_v4.amd.model import takes_rocm_mxfp8_input
    from vllm.models.deepseek_v41.amd.akr_routes import linear_call, mxfp8_linear

    linear = _mxfp8_linear(
        vllm_config, 4096, 1280, "model.layers.2.attn.indexer.wq_b", 2
    )
    gemm = mxfp8_linear(linear)
    assert not isinstance(gemm, str | None) and takes_rocm_mxfp8_input(linear)
    qx = _codes(torch.randn(32, 1280, device="cuda", dtype=torch.bfloat16))
    out = linear_call(gemm, qx)
    assert out is not None
    ref, _ = linear(qx)
    assert cos(out, ref) > 0.9999


def _codes_of(x: torch.Tensor):
    """`norm_dual`'s output form: MXFP8 rows whose scales are the first rows of a
    buffer padded to 32 rows."""
    qx = _codes(x)
    m = x.shape[0]
    padded = torch.empty(
        (m + 31) // 32 * 32, qx.scale.shape[1], dtype=torch.uint8, device=x.device
    )
    padded[:m] = qx.scale
    qx.scale = padded[:m]
    return qx


@pytest.mark.parametrize("m", [768, 769, 800, 848, 960, 1024])
def test_wq_b_codes_match_stock(vllm_config, m):
    """wq_b on `norm_dual`'s MXFP8 rows: the entry from 769 rows (AITER's GEMM
    on the same codes wins below), the stock linear's result."""
    from vllm.models.deepseek_v4.amd.model import takes_rocm_mxfp8_input
    from vllm.models.deepseek_v41.amd.akr_routes import linear_call, mxfp8_linear

    linear = _mxfp8_linear(vllm_config, 32768, 1280, "model.layers.0.attn.wq_b", 5)
    gemm = mxfp8_linear(linear)
    assert not isinstance(gemm, str | None) and takes_rocm_mxfp8_input(linear)
    qx = _codes_of(torch.randn(m, 1280, device="cuda", dtype=torch.bfloat16))
    out = linear_call(gemm, qx)
    assert (out is not None) == (m >= 769)
    if out is not None:
        ref, _ = linear(qx)
        assert cos(out, ref) > 0.99999


def _attn(vllm_config, seed):
    """An attention layer's state with the wo_a / wo_b routes bound as at load."""
    from amd_kernels.gemm import prepare_mxfp8_grouped_gemm

    from vllm.models.deepseek_v41.amd.akr_routes import mxfp8_linear

    wo_a = _mxfp8_linear(
        vllm_config,
        8 * 1024,
        4096,
        "model.layers.0.attn.wo_a",
        seed,
        bmm_batch_size=8,
    )
    wo_b = _mxfp8_linear(vllm_config, 5120, 8192, "model.layers.0.attn.wo_b", seed + 1)
    w = getattr(wo_a, "weight_preshuffled", None)
    if w is None:
        pytest.skip("the stock wo_a kept no AITER-preshuffled weight")
    akr = types.SimpleNamespace(
        wo_a=prepare_mxfp8_grouped_gemm(w, wo_a.weight_scale, 8),
        wo_a_bf16=prepare_mxfp8_grouped_gemm(w, wo_a.weight_scale, 8, mxfp8_out=False),
        wo_b=mxfp8_linear(wo_b),
        want_codes=False,
    )
    assert not isinstance(akr.wo_a, str) and not isinstance(akr.wo_b, str | None)
    layer = types.SimpleNamespace(akr=akr, gemm_rs=None, n_local_groups=8)
    return layer, wo_a, wo_b


@pytest.mark.parametrize("m", [768, 769, 848, 1024])
def test_wo_a_wo_b_chain_matches_stock(vllm_config, m):
    """The `wo_b` route through `akr_mla.wo_a_wo_b` (wo_a's bf16 output, then
    the dense entry) against the stock chain (stock grouped wo_a, stock wo_b)
    and against the route's neighbour below 769 rows (wo_a's MXFP8 epilogue +
    the stock wo_b on its codes); None, having launched nothing, below."""
    from vllm.models.deepseek_v41.amd import akr_mla
    from vllm.v1.attention.ops.rocm_aiter_mla_sparse import rocm_mxfp8_wo_a_bmm

    layer, wo_a, wo_b = _attn(vllm_config, 7)
    qx = _codes(torch.randn(m, 8 * 4096, device="cuda", dtype=torch.bfloat16))
    out = akr_mla.wo_a_wo_b(layer, qx)
    assert (out is not None) == (m >= 769)
    if out is None:
        return
    assert out.shape == (m, 5120) and out.dtype == torch.bfloat16
    z = rocm_mxfp8_wo_a_bmm(qx.data, qx.scale, wo_a, 8, 1024)
    ref, _ = wo_b(z.flatten(1).contiguous())
    assert cos(out, ref) > 0.999
    z_codes = akr_mla.wo_a(layer, qx)
    assert z_codes is not None
    epilogue, _ = wo_b(z_codes)
    assert cos(out, epilogue) > 0.999
    # captured once, replayed on new codes: same result as an eager call
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        akr_mla.wo_a_wo_b(layer, qx)
    torch.accelerator.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        replayed = akr_mla.wo_a_wo_b(layer, qx)
    new = _codes(torch.randn(m, 8 * 4096, device="cuda", dtype=torch.bfloat16))
    qx.data.copy_(new.data)
    qx.scale.copy_(new.scale)
    graph.replay()
    torch.accelerator.synchronize()
    assert torch.equal(replayed, akr_mla.wo_a_wo_b(layer, qx))


@pytest.mark.parametrize("m", [16, 192, 1024])
def test_grouped_wo_a_matches_stock(vllm_config, m):
    """wo_a with the MXFP8 epilogue vs the stock grouped GEMM (bf16 out)."""
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        dequant_mxfp8_to_bf16,
    )
    from vllm.models.deepseek_v41.amd import akr_mla
    from vllm.v1.attention.ops.rocm_aiter_mla_sparse import rocm_mxfp8_wo_a_bmm

    layer, wo_a, _ = _attn(vllm_config, 4)
    assert akr_mla.wo_a_rows_ok(layer, m)
    qx = _codes(torch.randn(m, 8 * 4096, device="cuda", dtype=torch.bfloat16))
    z = akr_mla.wo_a(layer, qx)
    assert z is not None
    ref = rocm_mxfp8_wo_a_bmm(qx.data, qx.scale, wo_a, 8, 1024)
    out = dequant_mxfp8_to_bf16(z.data, z.scale)
    assert cos(out, ref.flatten(1)) > 0.999


def test_lm_head_matches_logits_processor():
    from amd_kernels.gemm import prepare_bf16_gemm

    from vllm.model_executor.layers.logits_processor import LogitsProcessor
    from vllm.models.deepseek_v41.amd import akr_draft

    weight = torch.randn(129280, H, device="cuda", dtype=torch.bfloat16) * 0.02
    head = types.SimpleNamespace(
        weight=weight,
        tp_size=1,
        akr_lm_head=prepare_bf16_gemm(weight, shuffle=False),
    )
    processor = LogitsProcessor(129280)
    x = torch.randn(128, H, device="cuda", dtype=torch.bfloat16)
    out = akr_draft.lm_head_logits(processor, head, x)
    assert out is not None and cos(out, x @ weight.T) > 0.9999
    # vLLM's dispatch wins at 64 rows
    assert akr_draft.lm_head_logits(processor, head, x[:64]) is None


# ---------------------------------------------------------------- router


@pytest.fixture(scope="module")
def moe(vllm_config):
    from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear
    from vllm.models.deepseek_v41.amd import akr_moe

    gate = GateLinear(
        input_size=H,
        output_size=384,
        bias=False,
        out_dtype=torch.float32,
        params_dtype=torch.bfloat16,
    ).cuda()
    gen = torch.Generator(device="cuda").manual_seed(5)
    gate.weight.data.copy_(torch.randn(384, H, device="cuda", generator=gen) * 0.05)
    gate.e_score_correction_bias = torch.randn(384, device="cuda", generator=gen) * 0.1
    gate.tid2eid = None
    gate.bias_vl = None
    module = types.SimpleNamespace(
        gate=gate,
        n_activated_experts=6,
        scoring_func="sqrtsoftplus",
        renormalize=True,
        routed_scaling_factor=1.5,
        image_sentinel_lo=0,
    )
    module.akr_router = akr_moe._router(module)
    assert module.akr_router is not None and not isinstance(module.akr_router, str)
    return module


def _stock_router(moe, x):
    from vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router import (
        fused_topk_bias,
    )

    logits, _ = moe.gate(x)
    return fused_topk_bias(
        hidden_states=x,
        gating_output=logits,
        scoring_func="sqrtsoftplus",
        e_score_correction_bias=moe.gate.e_score_correction_bias,
        topk=6,
        renormalize=True,
        input_tokens=None,
        hash_indices_table=None,
        routed_scaling_factor=1.5,
        bias_vl=None,
        image_sentinel_lo=0,
    )


@pytest.mark.parametrize("m", [1, 16, 192, 768, 769, 848, 1024, 1025])
def test_router_matches_stock(moe, m):
    from vllm.models.deepseek_v41.amd import akr_moe

    x = torch.randn(m, H, device="cuda", dtype=torch.bfloat16)
    out = akr_moe.router_topk(moe, x)
    if m > 1024:
        assert out is None
        return
    assert out is not None
    weights, ids = out
    ref_weights, ref_ids = _stock_router(moe, x)
    # the 6th and 7th scores may tie within the GEMMs' fp32 rounding
    same = (ids.sort(dim=1).values == ref_ids.sort(dim=1).values).all(dim=1)
    assert same.float().mean() >= 0.99
    exact = (ids == ref_ids).all(dim=1)
    torch.testing.assert_close(weights[exact], ref_weights[exact], rtol=1e-4, atol=1e-5)


def test_router_graph_replay(moe):
    from vllm.models.deepseek_v41.amd import akr_moe

    x = torch.randn(192, H, device="cuda", dtype=torch.bfloat16)
    weights, ids = _replayed(lambda t: akr_moe.router_topk(moe, t), x)
    ref = akr_moe.router_topk(moe, x)
    assert ref is not None
    ref_weights, ref_ids = ref
    assert torch.equal(ids, ref_ids) and torch.equal(weights, ref_weights)


# ---------------------------------------------------------------- shared expert


@pytest.fixture(scope="module")
def mlp(vllm_config):
    from vllm.models.deepseek_v4.amd.model import DeepseekV4MLP
    from vllm.models.deepseek_v41.amd import akr_moe
    from vllm.utils.torch_utils import set_default_torch_dtype

    hf = vllm_config.model_config.hf_config
    with set_default_torch_dtype(torch.bfloat16):
        module = DeepseekV4MLP(
            hidden_size=hf.hidden_size,
            intermediate_size=hf.moe_intermediate_size * hf.n_shared_experts,
            hidden_act=hf.hidden_act,
            swiglu_limit=hf.swiglu_limit,
            quant_config=vllm_config.quant_config,
            reduce_results=False,
            prefix="model.layers.5.ffn.shared_experts",
        ).cuda()
    _load_random(module, seed=3)
    gate_up = akr_moe._shared_gate_up(module)
    if gate_up is None or isinstance(gate_up, str):
        pytest.skip("the stock linears did not keep a preshuffled MXFP8 weight")
    module.akr = akr_moe.SharedExpert(module, gate_up)
    module.akr.warmup(module)
    return module


@pytest.mark.parametrize("m", [16, 48, 128, 192, 193, 384])
def test_shared_expert_matches_stock(mlp, m):
    """The mhc_ffn epilogue's input (gate_up + clamped SiLU-mul as MXFP8, here
    through the stock down) vs the stock chain."""
    gen = torch.Generator(device="cuda").manual_seed(m)
    x = torch.randn(m, H, device="cuda", dtype=torch.bfloat16, generator=gen) * 0.5
    ref = mlp(x)
    qx = _codes(x)
    for x_quant in (None, qx):
        out = mlp.akr.chain(mlp, x, x_quant)
        if m > 192:
            assert out is None
            continue
        assert out is not None and out.shape == ref.shape and out.dtype == ref.dtype
        assert cos(out, ref) > 0.9999


def test_shared_expert_graph_replay(mlp):
    x = torch.randn(16, H, device="cuda", dtype=torch.bfloat16)
    out = _replayed(lambda t: mlp.akr.chain(mlp, t, None), x)
    assert cos(out, mlp(x)) > 0.9999


# ---------------------------------------------------------------- mHC seam


@pytest.fixture(scope="module")
def seam(vllm_config):
    from vllm.model_executor.layers.mhc import MHCPreDelayedOp
    from vllm.models.deepseek_v41.amd import akr_mhc

    gen = torch.Generator(device="cuda").manual_seed(0)
    fn = torch.randn(24, HC * H, device="cuda", generator=gen) * 0.02
    layer = types.SimpleNamespace(
        hc_attn_fn=fn,
        hc_ffn_fn=fn.flip(0).contiguous(),
        attn_norm=types.SimpleNamespace(
            weight=(1 + 0.1 * torch.randn(H, device="cuda", generator=gen)).bfloat16()
        ),
    )
    mhc = akr_mhc.AkrMhc(layer, vllm_config)
    mhc.post_load()
    assert mhc.ready
    return types.SimpleNamespace(mhc=mhc, layer=layer, stock=MHCPreDelayedOp())


def _seam_call(seam, m, *, ours, aux=False, quant=False):
    gen = torch.Generator(device="cuda").manual_seed(m)
    residual = (torch.randn(m, HC, H, device="cuda", generator=gen) * 2).bfloat16()
    sublayer_out = torch.randn(m, H, device="cuda", generator=gen).bfloat16()
    post = torch.sigmoid(torch.randn(m, HC, 1, device="cuda", generator=gen)) * 2
    comb = torch.softmax(torch.randn(m, HC, HC, device="cuda", generator=gen), -1)
    pre = torch.sigmoid(torch.randn(m, HC, device="cuda", generator=gen)) + 1e-6
    args = (
        residual,
        seam.layer.hc_ffn_fn,
        torch.tensor([0.5, 0.7, 0.9], device="cuda"),
        torch.linspace(-0.5, 0.5, 24, device="cuda"),
        1e-20,
        1e-6,
        1e-6,
        2.0,
        20,
    )
    kwargs = dict(
        pre_mix=pre,
        norm_weight=seam.layer.attn_norm.weight,
        norm_eps=1e-6,
        sublayer_out=sublayer_out,
        post_layer_mix=post,
        comb_res_mix=comb,
    )
    if not ours:
        return seam.stock(*args, **kwargs)
    seam.mhc.want_aux, seam.mhc.want_quant = aux, quant
    return seam.mhc.pre(seam.stock, *args, **kwargs)


@pytest.mark.parametrize("m", [16, 192, 384, 385])
def test_mhc_seam_matches_stock(seam, m):
    ref = _seam_call(seam, m, ours=False)
    out = _seam_call(seam, m, ours=True)
    for got, want in zip(out, ref):
        assert got.shape == want.shape and got.dtype == want.dtype
        assert cos(got, want) > 0.9999


@pytest.mark.parametrize("m", [16, 768])
def test_mhc_seam_extra_outputs(seam, m):
    """The stream mean (DSpark aux hidden state) at any row count, and the
    MXFP8 copy of the layer input for the MoE."""
    ref = _seam_call(seam, m, ours=False)
    out = _seam_call(seam, m, ours=True, aux=True, quant=m <= 384)
    assert cos(seam.mhc.last_aux, ref[0].float().mean(dim=1)) > 0.9999
    assert cos(out[3], ref[3]) > 0.9999
    if m <= 384:
        codes = seam.mhc.quant_output(torch.bfloat16)
        assert codes is not None and codes.data.shape == (m, H)


def test_mhc_wo_b_chain_rows(vllm_config, seam):
    """`mhc_wo_b` takes a step only at the post-mix entry's rows (1-64)."""
    from vllm.models.deepseek_v41.amd import akr_mhc

    wo_b = _mxfp8_linear(vllm_config, 5120, 8192, "model.layers.0.attn.wo_b", 9)
    gemm = akr_mhc._postmix(wo_b, routed=False)
    assert gemm is not None and not isinstance(gemm, str)
    seam.layer.use_sequence_parallel = False
    seam.layer.mono = None
    seam.mhc.wo_b = gemm
    try:
        assert [m for m in (1, 64, 65, 288) if seam.mhc.wo_b_chain_ok(m)] == [1, 64]
    finally:
        seam.mhc.wo_b = None
