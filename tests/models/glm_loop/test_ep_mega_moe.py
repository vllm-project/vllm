# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The DP + EP MegaMoE experts built from MXFP8 and NVFP4 checkpoint weights
against FP64, and the backend selection."""

import types

import pytest
import torch
import torch.nn.functional as F

from vllm import _custom_ops as ops
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.platforms import current_platform

EXPERTS, HIDDEN, INTER, TOP_K = 16, 1024, 512, 4
FP8 = torch.float8_e4m3fn

pytestmark = pytest.mark.skipif(
    not current_platform.is_device_capability_family(100), reason="Requires SM100"
)


def _mxfp8(n, k, g):
    """[E, n, k] MXFP8 checkpoint weights: E4M3 codes and power-of-two FP32
    scales (as loaded from UE8M0) per 1x32, whose magnitudes differ by up to
    2^8 between groups, so a misplaced scale shows."""
    w = torch.randn(EXPERTS, n, k, generator=g).cuda() * 0.02
    mag = torch.randint(-4, 5, (EXPERTS, n, k // 32, 1), generator=g).cuda()
    groups = w.view(EXPERTS, n, k // 32, 32) * torch.exp2(mag)
    s = torch.exp2(torch.ceil(torch.log2(groups.abs().amax(-1) / 448)))
    q = (groups / s[..., None]).to(FP8).view(EXPERTS, n, k)
    return q, s


def _dequant(q, s):
    return q.double() * s.double().repeat_interleave(32, -1)


def _mx(v):
    """MXFP8 round trip: E4M3 with one power-of-two scale per 32 values."""
    g = v.view(*v.shape[:-1], -1, 32)
    s = torch.exp2(torch.ceil(torch.log2(g.abs().amax(-1, keepdim=True) / 448)))
    return ((g / s).float().to(FP8).double() * s).view(v.shape)


def _moe(
    x,
    w13,
    w2,
    ids,
    weights,
    quant,
    shared: tuple[torch.Tensor, torch.Tensor] | None = None,
):
    out = torch.zeros(x.shape[0], HIDDEN, dtype=torch.float64, device=x.device)
    xq = quant(x.double())

    def mlp(w1, w2_, v):
        h = w1 @ v
        return w2_ @ quant(F.silu(h[:INTER]) * h[INTER:])

    for t in range(x.shape[0]):
        for j in range(TOP_K):
            e = int(ids[t, j])
            out[t] += float(weights[t, j]) * mlp(w13[e], w2[e], xq[t])
        if shared is not None:
            out[t] += mlp(shared[0], shared[1], xq[t])
    return out


def _linear(w, s):
    return types.SimpleNamespace(
        weight=torch.nn.Parameter(w, requires_grad=False),
        weight_scale_inv=torch.nn.Parameter(
            s.to(torch.float8_e8m0fnu), requires_grad=False
        ),
        weight_block_size=[1, 32],
        quant_method=types.SimpleNamespace(),
    )


@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("fuse_shared", [False, True])
@pytest.mark.parametrize("num_tokens", [3, 96])
def test_ep_mega_moe_error_within_mxfp8(dist_init, seed, fuse_shared, num_tokens):
    """MegaMoE on the checkpoint's MXFP8 weights, optionally with the shared
    expert in the same launch, must be as close to FP64 (BF16 inputs,
    unquantized activations) as an exact MXFP8 pipeline on the same weights;
    a swapped gate/up or a misplaced scale is far off."""
    from vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe import (
        MEGA_MOE_MXFP8,
    )
    from vllm.models.glm_loop.nvidia.ep_mega_moe import (
        _kernel_fuses_shared_expert,
        _MegaExperts,
    )

    if fuse_shared and not _kernel_fuses_shared_expert(MEGA_MOE_MXFP8):
        pytest.skip("DeepGEMM MegaMoE without shared experts")
    g = torch.Generator(device="cpu").manual_seed(seed)
    w13, s13 = _mxfp8(2 * INTER, HIDDEN, g)
    w2, s2 = _mxfp8(HIDDEN, INTER, g)
    ref13, ref2 = _dequant(w13, s13), _dequant(w2, s2)
    layer = types.SimpleNamespace(
        w13_weight=torch.nn.Parameter(w13, requires_grad=False),
        w2_weight=torch.nn.Parameter(w2, requires_grad=False),
        w13_weight_scale_inv=torch.nn.Parameter(s13, requires_grad=False),
        w2_weight_scale_inv=torch.nn.Parameter(s2, requires_grad=False),
        top_k=TOP_K,
    )
    config = VllmConfig()
    shared_mlp, shared_ref = None, None
    if fuse_shared:
        (g13, gs13), (g2, gs2) = (
            _mxfp8(n, k, g) for n, k in ((2 * INTER, HIDDEN), (HIDDEN, INTER))
        )
        shared_mlp = types.SimpleNamespace(
            gate_up_proj=_linear(g13[0], gs13[0]), down_proj=_linear(g2[0], gs2[0])
        )
    with set_current_vllm_config(config):
        moe = types.SimpleNamespace(
            n_logical_experts=EXPERTS, shared_experts=shared_mlp
        )
        experts = _MegaExperts(moe, config, f"test.mlp{seed}{int(fuse_shared)}")
        if fuse_shared:
            assert shared_mlp is not None
            experts.stash_shared(shared_mlp)
            for linear in (shared_mlp.gate_up_proj, shared_mlp.down_proj):
                linear.quant_method.process_weights_after_loading(linear)
            shared_ref = (_dequant(g13[0], gs13[0]), _dequant(g2[0], gs2[0]))
        experts.build(layer)

    x = torch.randn(num_tokens, HIDDEN, generator=g).bfloat16().cuda()
    logits = torch.randn(num_tokens, EXPERTS, generator=g).cuda()
    bias = (torch.randn(EXPERTS, generator=g) * 0.1).cuda()
    weights, ids = ops.grouped_topk(logits, 1, 1, TOP_K, True, 2.5, bias, 1, None)
    assert experts.mega is not None
    out = experts.mega(x, weights, ids).double()

    exact = _moe(x, ref13, ref2, ids, weights, lambda v: v, shared_ref)
    ideal = _moe(x, ref13, ref2, ids, weights, _mx, shared_ref)

    def rel(a):
        return ((a - exact).norm() / exact.norm()).item()

    assert rel(out) <= 1.1 * rel(ideal)


E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float64)


def _nvfp4(v, scale):
    """NVFP4 round trip of `v` [..., K] with dequantization scale `scale`
    (broadcast over K): E2M1 codes with one E4M3 scale per 16 values.
    Returns the dequantized values, the codes and the E4M3 block scales."""
    grid = E2M1.to(v.device)
    b = v.double().view(*v.shape[:-1], -1, 16)
    scale = torch.as_tensor(scale, dtype=torch.float64, device=v.device)
    scale = scale.reshape(*scale.shape, 1) if scale.dim() else scale
    sf = (b.abs().amax(-1) / 6 / scale).float().to(FP8)
    unit = sf.double() * scale
    r = (b / unit.clamp_min(1e-30).unsqueeze(-1)).clamp(-6, 6)
    idx = (r.abs().unsqueeze(-1) - grid).abs().argmin(-1)
    deq = grid[idx] * r.sign() * unit.unsqueeze(-1)
    codes = (idx | ((r < 0) & (idx > 0)).long() << 3).to(torch.uint8)
    return deq.view(v.shape), codes.view(v.shape), sf


def _nvfp4_weight(n, k, g):
    """[E, n, k] compressed-tensors NVFP4: packed codes (low nibble first),
    E4M3 1x16 scales and the FP32 quantization global scale; plus the FP64
    dequantized weight. Block magnitudes differ by up to 2^8."""
    w = torch.randn(EXPERTS, n, k, generator=g).cuda() * 0.02
    mag = torch.randint(-4, 5, (EXPERTS, n, k // 16, 1), generator=g).cuda()
    w = (w.view(EXPERTS, n, k // 16, 16) * torch.exp2(mag)).view(EXPERTS, n, k)
    gs = 448 * 6 / w.abs().amax((1, 2)).double()
    deq, codes, sf = _nvfp4(w, (1 / gs).view(EXPERTS, 1))
    packed = codes[..., 0::2] | (codes[..., 1::2] << 4)
    return packed, sf, gs.float(), deq


@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("fuse_shared", [False, True])
@pytest.mark.parametrize("num_tokens", [3, 96])
def test_ep_mega_moe_nvfp4_error_within_nvfp4(dist_init, seed, fuse_shared, num_tokens):
    """MegaMoE built from compressed-tensors NVFP4 experts must be as close to
    FP64 as an exact NVFP4 pipeline on the same weights (per-token NVFP4
    dispatch, NVFP4 L2 input at the checkpoint scale, MXFP8 shared expert);
    a swapped gate/up, nibble order or misplaced scale is far off."""
    from vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe import (
        MEGA_MOE_NVFP4,
    )
    from vllm.models.glm_loop.nvidia.ep_mega_moe import (
        _kernel_fuses_shared_expert,
        _MegaExperts,
    )

    if fuse_shared and not _kernel_fuses_shared_expert(MEGA_MOE_NVFP4):
        pytest.skip("DeepGEMM NVFP4 MegaMoE without shared experts")
    g = torch.Generator(device="cpu").manual_seed(seed)
    p13, sf13, gs13, ref13 = _nvfp4_weight(2 * INTER, HIDDEN, g)
    p2, sf2, gs2, ref2 = _nvfp4_weight(HIDDEN, INTER, g)
    x = torch.randn(num_tokens, HIDDEN, generator=g).bfloat16().cuda()
    logits = torch.randn(num_tokens, EXPERTS, generator=g).cuda()
    bias = (torch.randn(EXPERTS, generator=g) * 0.1).cuda()
    weights, ids = ops.grouped_topk(logits, 1, 1, TOP_K, True, 2.5, bias, 1, None)
    # Calibrated L2 input scale: the amax of the exact SwiGLU outputs.
    h = torch.einsum("enk,tk->ten", ref13, x.double())
    act = F.silu(h[..., :INTER]) * h[..., INTER:]
    a2 = act.abs().amax() / (448 * 6)

    layer = torch.nn.Module()
    for name, t in {
        "w13_weight_packed": p13,
        "w13_weight_scale": sf13,
        "w13_weight_global_scale": gs13[:, None].repeat(1, 2),
        "w13_input_global_scale": torch.ones(EXPERTS, 2).cuda(),
        "w2_weight_packed": p2,
        "w2_weight_scale": sf2,
        "w2_weight_global_scale": gs2,
        "w2_input_global_scale": torch.full((EXPERTS,), 1 / a2.item()).cuda(),
    }.items():
        layer.register_parameter(name, torch.nn.Parameter(t, requires_grad=False))
    layer.top_k = TOP_K

    config = VllmConfig()
    shared_mlp, shared_ref = None, None
    if fuse_shared:
        (g13, gsh13), (g2, gsh2) = (
            _mxfp8(n, k, g) for n, k in ((2 * INTER, HIDDEN), (HIDDEN, INTER))
        )
        shared_mlp = types.SimpleNamespace(
            gate_up_proj=_linear(g13[0], gsh13[0]), down_proj=_linear(g2[0], gsh2[0])
        )
    with set_current_vllm_config(config):
        moe = types.SimpleNamespace(
            n_logical_experts=EXPERTS, shared_experts=shared_mlp
        )
        experts = _MegaExperts(moe, config, f"test.nv{seed}{int(fuse_shared)}")
        if fuse_shared:
            assert shared_mlp is not None
            experts.stash_shared(shared_mlp)
            for linear in (shared_mlp.gate_up_proj, shared_mlp.down_proj):
                linear.quant_method.process_weights_after_loading(linear)
            shared_ref = tuple(
                _dequant(w[None], s[None])[0]
                for _, w, s in (experts.shared["l1"], experts.shared["l2"])
            )
        experts.build(layer)
    assert experts.mega is not None and experts.mega.weight_format is MEGA_MOE_NVFP4
    assert layer.w13_weight_packed.numel() == 0
    out = experts.mega(x, weights, ids).double()

    def ref(quant_x, quant_l2, quant_shared):
        y = torch.zeros(num_tokens, HIDDEN, dtype=torch.float64, device=x.device)
        for t in range(num_tokens):
            xt = quant_x(x[t : t + 1].double())[0]
            for j in range(TOP_K):
                e = int(ids[t, j])
                hh = ref13[e] @ xt
                y[t] += float(weights[t, j]) * (
                    ref2[e] @ quant_l2(F.silu(hh[:INTER]) * hh[INTER:])
                )
            if shared_ref is not None:
                xs = quant_shared(x[t].double())
                hh = shared_ref[0] @ xs
                y[t] += shared_ref[1] @ quant_shared(F.silu(hh[:INTER]) * hh[INTER:])
        return y

    def per_token(v):
        return _nvfp4(v, (v.abs().amax(-1) / (448 * 6)))[0]

    exact = ref(lambda v: v, lambda v: v, lambda v: v)
    ideal = ref(per_token, lambda v: _nvfp4(v, a2)[0], _mx)

    def rel(a):
        return ((a - exact).norm() / exact.norm()).item()

    assert rel(out) <= 1.25 * rel(ideal), (rel(out), rel(ideal))


@pytest.mark.parametrize(
    ("backend", "dp", "pcp", "block_size", "expected"),
    [
        ("auto", 8, 1, [1, 32], True),  # MegaMoE by default on DP + EP
        ("auto", 1, 4, [1, 32], True),  # ... and on PCP + EP
        ("auto", 1, 1, [1, 32], False),  # ... only where it can run
        ("flashinfer_cutedsl", 8, 1, [1, 32], False),
        ("deep_gemm_mega_moe", 8, 1, [1, 32], True),
        ("deep_gemm_mega_moe", 1, 1, [1, 32], ValueError),
        ("auto", 8, 1, None, False),
        ("deep_gemm_mega_moe", 8, 1, None, ValueError),
        ("auto", 8, 1, [128, 128], False),  # FP32 block scales
        ("deep_gemm_mega_moe", 8, 1, [128, 128], ValueError),
    ],
)
@pytest.mark.parametrize("resolved", [False, True])
def test_ep_mega_moe_selection(
    tmp_path, backend, dp, pcp, block_size, expected, resolved
):
    """`auto` and `--moe-backend deep_gemm_mega_moe` pick MegaMoE on a DP/PCP +
    EP instance; an explicit request it cannot serve fails."""
    from vllm.config import KernelConfig, LoadConfig, ModelConfig, ParallelConfig
    from vllm.models.glm_loop.nvidia.ep_mega_moe import (
        ep_mega_moe_enabled,
        stock_moe_backend,
    )
    from vllm.transformers_utils.configs.glm_loop import GlmLoopConfig

    metadata = {"quant_method": "fp8" if block_size == [128, 128] else "mxfp8"}
    if block_size is not None:
        metadata.update(weight_block_size=block_size, activation_scheme="dynamic")
    GlmLoopConfig(
        architectures=["GlmLoopForConditionalGeneration"], quantization_config=metadata
    ).save_pretrained(tmp_path)
    # Selection also runs before VllmConfig resolves the layer quantization config.
    config = VllmConfig(kernel_config=KernelConfig(moe_backend=backend))
    config.model_config = ModelConfig(
        model=str(tmp_path), dtype="bfloat16", skip_tokenizer_init=True
    )
    config.parallel_config = ParallelConfig(
        enable_expert_parallel=True,
        data_parallel_size=dp,
        prefill_context_parallel_size=pcp,
        distributed_executor_backend="mp",
    )
    if resolved:  # as in a worker: the block size is only on `quant_config`
        config.quant_config = VllmConfig._get_quantization_config(
            config.model_config, LoadConfig()
        )
        config.model_config.model_arch_config.quantization_config = None
    if expected is ValueError:
        reason = "expert parallel" if block_size == [1, 32] else "expert weights"
        with pytest.raises(ValueError, match=reason):
            ep_mega_moe_enabled(config)
        return
    assert ep_mega_moe_enabled(config) is expected
    with stock_moe_backend(config):
        assert config.kernel_config.moe_backend != "deep_gemm_mega_moe"
    assert config.kernel_config.moe_backend == backend


def test_ep_mega_moe_rejects_old_option():
    from vllm.models.glm_loop.nvidia.ep_mega_moe import ep_mega_moe_enabled

    config = types.SimpleNamespace(additional_config={"prefill_backend": "mega_moe"})
    with pytest.raises(ValueError, match="--moe-backend deep_gemm_mega_moe"):
        ep_mega_moe_enabled(config)
