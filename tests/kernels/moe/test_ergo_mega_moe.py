# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo on DeepGEMM MegaMoE: the ReLU² MXFP8 experts, their loading, norm
scales and fused BF16 shared expert. Kernel numerics live in
`test_deep_gemm_mega_moe.py`."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from vllm.config.quantization import QuantizationConfigArgs
from vllm.distributed.eplb.rebalance_execute import copy_rows
from vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe import (
    MEGA_MOE_BF16,
    MEGA_MOE_MXFP4,
    MEGA_MOE_MXFP8,
    DeepGemmMegaMoEExperts,
    MegaMoEActivation,
    check_deep_gemm_mega_moe_kernel_options,
)
from vllm.model_executor.layers.quantization.online.base import (
    OnlineQuantizationConfig,
)
from vllm.model_executor.layers.quantization.online.mxfp8 import (
    Mxfp8OnlineMoEMethod,
)
from vllm.model_executor.model_loader.reload import (
    finalize_layerwise_reload,
    initialize_layerwise_reload,
    record_metadata_for_reloading,
)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.models.ergo.nvidia.mega_moe import (
    ErgoMegaMoE,
    ErgoMegaMoEExperts,
    _check_online_mxfp8,
)
from vllm.platforms import current_platform

HIDDEN, INTER = 256, 128
# Where the model would run: custom ops dispatch on the platform's device and
# the MXFP8 quantizer picks its kernel by device.
DEVICE = torch.device("cuda" if current_platform.is_cuda_alike() else "cpu")
MODULE = "vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe"


@pytest.fixture(autouse=True)
def skip_mega_moe_support_check(monkeypatch):
    monkeypatch.setattr(f"{MODULE}.check_deep_gemm_mega_moe_supported", lambda *a: None)
    monkeypatch.setattr(
        f"{MODULE}.check_deep_gemm_mega_moe_kernel_options", lambda *a: None
    )


def _relu2_experts(
    num_experts: int = 2,
    num_local_experts: int = 2,
    experts_start_idx: int = 0,
    num_logical_experts: int | None = None,
    **kwargs,
) -> DeepGemmMegaMoEExperts:
    vllm_config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_batched_tokens=4),
        compilation_config=SimpleNamespace(static_forward_context={}),
    )
    kwargs.setdefault("weight_format", MEGA_MOE_MXFP8)
    kwargs.setdefault("post_expert_norm_eps", 1e-12)
    kwargs.setdefault("activation", MegaMoEActivation("relu2"))
    # Ergo's subclass when it fuses a shared expert.
    fuses_shared = "shared_intermediate_size" in kwargs
    if fuses_shared:
        kwargs.setdefault("prequantized", True)
    cls = ErgoMegaMoEExperts if fuses_shared else DeepGemmMegaMoEExperts
    return cls(
        vllm_config,
        num_experts=num_experts,
        num_local_experts=num_local_experts,
        experts_start_idx=experts_start_idx,
        num_logical_experts=num_logical_experts,
        top_k=2,
        hidden_size=HIDDEN,
        intermediate_size=INTER,
        **kwargs,
    )


SHARED_INTER = 2 * INTER


def _fake_deep_gemm(launches: list | None = None, buffers: list | None = None):
    """The `fp8_fp4_mega_moe` API with BF16 shared experts; records calls."""

    def get_symm_buffer_for_mega_moe(
        group,
        num_experts,
        num_max_tokens_per_rank,
        num_topk,
        hidden,
        intermediate_hidden,
        num_shared_experts=0,
        mma_type="fp8xfp4",
        activation="swiglu",
        shared_dtype=None,
        with_post_expert_norm=False,
    ):
        if buffers is not None:
            buffers.append(
                (
                    num_shared_experts,
                    mma_type,
                    activation,
                    shared_dtype,
                    with_post_expert_norm,
                )
            )
        return SimpleNamespace(
            x=torch.empty(4, HIDDEN),
            x_sf=torch.empty(4, 2),
            topk_idx=torch.empty(4, 2),
            topk_weights=torch.empty(4, 2),
        )

    def fp8_fp4_mega_moe(
        y,
        l1_weights,
        l2_weights,
        sym_buffer,
        shared_l1_weights=None,
        shared_l2_weights=None,
        x_bf16=None,
        **kwargs,
    ):
        if launches is not None:
            launches.append(
                dict(
                    kwargs,
                    l1_weights=l1_weights,
                    shared_l1_weights=shared_l1_weights,
                    shared_l2_weights=shared_l2_weights,
                    x_bf16=x_bf16,
                )
            )

    return SimpleNamespace(
        FP8_FP4_MEGA_MOE_ACTIVATIONS=("relu2",),
        get_symm_buffer_for_mega_moe=get_symm_buffer_for_mega_moe,
        fp8_fp4_mega_moe=fp8_fp4_mega_moe,
        get_block_m_for_mega_moe=lambda *args: 8,
    )


def _shared_experts(monkeypatch, **kwargs) -> DeepGemmMegaMoEExperts:
    """ReLU² experts that fuse a BF16 shared expert of two routed slices."""
    monkeypatch.setattr(
        "vllm.utils.deep_gemm._import_deep_gemm", lambda: _fake_deep_gemm()
    )
    kwargs.setdefault("shared_intermediate_size", SHARED_INTER)
    return _relu2_experts(**kwargs)


def _utccp(packed: torch.Tensor) -> torch.Tensor:
    """DeepGEMM's UTCCP order of packed `[..., MN, K / 128]` int32 scales."""
    *outer, mn, k = packed.shape
    return packed.reshape(*outer, -1, 4, 32, k).transpose(-3, -2).reshape(packed.shape)


def _kernel_scale(sf: torch.Tensor) -> torch.Tensor:
    """`[..., N, K / 32]` UE8M0 scales in the MegaMoE kernel layout."""
    return _utccp(sf.view(torch.uint8).contiguous().view(torch.int32))


def test_relu2_activation_is_non_gated():
    act = MegaMoEActivation("relu2")
    assert not act.is_gated and MegaMoEActivation().is_gated
    assert act.kernel_kwargs() == {"activation_clamp": None, "activation": "relu2"}
    with pytest.raises(ValueError, match="ReLU² takes no clamp"):
        MegaMoEActivation("relu2", clamp=1.0)
    # MXFP4 experts (fp8xfp4) take ReLU² too, with intermediate-size L1 rows.
    mxfp4 = _relu2_experts(weight_format=MEGA_MOE_MXFP4)
    assert mxfp4.w13_weight.shape[:2] == (2, INTER)


def test_relu2_l1_has_intermediate_rows_and_eplb_moves_the_norm_scale():
    experts = _relu2_experts()
    assert experts.w13_weight.shape == (2, INTER, HIDDEN)
    assert experts.w13_weight_scale.shape == (2, INTER, HIDDEN // 128)
    assert experts.w2_weight.shape == (2, HIDDEN, INTER)
    assert experts.w2_weight_scale.shape == (2, HIDDEN, INTER // 128)
    scale = experts.post_expert_norm_scale
    assert scale.shape == (2, HIDDEN) and scale.dtype == torch.float32
    # EPLB moves every routed parameter, the norm scale included.
    eplb = experts.get_expert_weights()
    assert len(eplb) == 5 and all(t.shape[0] == 2 for t in eplb)
    assert any(t.data_ptr() == scale.data_ptr() for t in eplb)
    assert experts.l1_weights[0].data_ptr() == experts.w13_weight.data_ptr()


def test_relu2_loader_writes_l1_without_gate_up_interleave():
    """A non-gated `w1` shard lands as is, its scales in the UTCCP order of
    `w2`; there is no `w3`."""
    experts = _relu2_experts()
    g = torch.Generator().manual_seed(0)
    w1 = torch.randint(0, 256, (INTER, HIDDEN), dtype=torch.uint8, generator=g)
    sf = torch.randint(118, 130, (INTER, HIDDEN // 32), dtype=torch.uint8, generator=g)
    for suffix, tensor in (("weight", w1), ("weight_scale", sf)):
        param = getattr(experts, f"w13_{suffix}")
        assert experts.weight_loader(
            param,
            tensor,
            f"w13_{suffix}",
            shard_id="w1",
            expert_id=1,
            return_success=True,
        )
    assert torch.equal(experts.w13_weight[1].view(torch.uint8), w1)
    assert torch.equal(experts.w13_weight_scale[1], _kernel_scale(sf))
    assert torch.count_nonzero(experts.w13_weight[0].view(torch.uint8)) == 0
    with pytest.raises(ValueError, match="w3"):
        experts.weight_loader(
            experts.w13_weight, w1, "w13_weight", shard_id="w3", expert_id=0
        )


def test_norm_scale_loader_fills_every_replica_of_the_local_slots():
    """Rank 1 of 2 holds physical experts 3, 4, 5 of 4 logical + 2 redundant,
    i.e. logical 3, 0, 1."""
    experts = _relu2_experts(
        num_experts=6, num_local_experts=3, experts_start_idx=3, num_logical_experts=4
    )
    checkpoint = torch.randn(4, HIDDEN)
    param = experts.post_expert_norm_scale
    param.weight_loader(param, checkpoint)
    assert torch.equal(param.data, checkpoint[[3, 0, 1]])
    with pytest.raises(ValueError, match="post-expert norm scale shape"):
        param.weight_loader(param, checkpoint[:3])


def test_ergo_prequant_mxfp8_experts_load_untransposed_into_local_slots(
    monkeypatch,
):
    """Pre-quantized MXFP8 `[E, out, in]` experts (`Amazon-FMR/Ergo-mxfp8`)
    land untransposed in this rank's slots; the others are skipped."""
    experts = _shared_experts(
        monkeypatch,
        num_experts=4,
        num_local_experts=2,
        experts_start_idx=2,
        num_logical_experts=4,
    )
    g = torch.Generator().manual_seed(0)
    checkpoint = {
        "up_proj": torch.randn(4, INTER, HIDDEN, generator=g),
        "up_proj_scale": torch.randint(118, 136, (4, INTER, HIDDEN // 32)),
        "down_proj": torch.randn(4, HIDDEN, INTER, generator=g),
        "down_proj_scale": torch.randint(118, 136, (4, HIDDEN, INTER // 32)),
    }
    checkpoint = {
        name: t.to(torch.float8_e4m3fn) if "scale" not in name else t.to(torch.uint8)
        for name, t in checkpoint.items()
    }

    loaded = set(experts.load_weights(checkpoint.items()))

    assert loaded == {"w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale"}
    for param, name in (("w13_weight", "up_proj"), ("w2_weight", "down_proj")):
        weight = getattr(experts, param).view(torch.uint8)
        assert torch.equal(weight, checkpoint[name][2:].view(torch.uint8)), param
    for param, name in (("w13", "up_proj"), ("w2", "down_proj")):
        scale = getattr(experts, f"{param}_weight_scale")
        assert torch.equal(scale, _kernel_scale(checkpoint[f"{name}_scale"][2:]))


def test_ergo_bf16_load_is_bit_identical_to_online_mxfp8(monkeypatch):
    """MegaMoE quantizes each BF16 expert with the online MXFP8 MoE method's
    own quantization, so the codes and scales equal the FusedMoE path."""
    num_logical = 4
    # Physical experts 2..5 of 4 logical + 2 redundant: logical 2, 3, 0, 1.
    with DEVICE:
        experts = _shared_experts(
            monkeypatch,
            num_experts=6,
            num_local_experts=4,
            experts_start_idx=2,
            num_logical_experts=4,
            prequantized=False,
        )
    g = torch.Generator().manual_seed(0)
    # BF16 checkpoint experts are [E, in, out].
    up = (torch.randn(num_logical, HIDDEN, INTER, generator=g) / 16).bfloat16()
    down = (torch.randn(num_logical, INTER, HIDDEN, generator=g) / 8).bfloat16()
    up, down = up.to(DEVICE), down.to(DEVICE)
    up[1, :, 5] = 0  # an all-zero block

    loaded = set(experts.load_weights([("up_proj", up), ("down_proj", down)]))

    assert loaded == {"w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale"}
    logical = [2, 3, 0, 1]
    for name, checkpoint in (("w13", up), ("w2", down)):
        # What Mxfp8OnlineMoEMethod quantizes: the [E, N, K] FusedMoE weight.
        values, scales = Mxfp8OnlineMoEMethod._quantize_mxfp8_moe_weight(
            None, checkpoint.transpose(1, 2).contiguous()
        )
        weight = getattr(experts, f"{name}_weight")
        scale = getattr(experts, f"{name}_weight_scale")
        assert torch.equal(weight.view(torch.uint8), values[logical].view(torch.uint8))
        assert torch.equal(scale, _kernel_scale(scales[logical]))


@pytest.mark.parametrize(
    ("supports_relu2", "buffer_takes_norm", "kernel_takes_norm", "missing"),
    [
        (True, True, True, None),
        (False, True, True, "the relu2 activation"),
        (False, False, True, "the relu2 activation and the post-expert norm"),
        (True, False, True, "the post-expert norm"),
        (True, True, False, "the post-expert norm"),
    ],
)
def test_relu2_and_post_expert_norm_need_a_deep_gemm_that_takes_them(
    monkeypatch, supports_relu2, buffer_takes_norm, kernel_takes_norm, missing
):
    """A DeepGEMM build without ReLU² or the post-expert norm fails at layer
    construction, naming the build to install."""

    def fp8_fp4_mega_moe(y, post_expert_norm_scales=None, post_expert_norm_eps=None):
        pass

    def old_kernel(y):
        pass

    def buffer(group, with_post_expert_norm=False):
        pass

    def old_buffer(group):
        pass

    fake = SimpleNamespace(
        FP8_FP4_MEGA_MOE_ACTIVATIONS=("relu2",) if supports_relu2 else ("swiglu",),
        get_symm_buffer_for_mega_moe=buffer if buffer_takes_norm else old_buffer,
        fp8_fp4_mega_moe=fp8_fp4_mega_moe if kernel_takes_norm else old_kernel,
    )
    monkeypatch.setattr("vllm.utils.deep_gemm._import_deep_gemm", lambda: fake)
    monkeypatch.setattr(
        f"{MODULE}.check_deep_gemm_mega_moe_kernel_options",
        check_deep_gemm_mega_moe_kernel_options,
    )
    if missing is None:
        _relu2_experts()
        return
    with pytest.raises(RuntimeError, match=f"need {missing}.*DEEPGEMM_SRC_DIR"):
        _relu2_experts()


def test_post_expert_norm_needs_the_fp8_fp4_kernel():
    with pytest.raises(NotImplementedError, match="post-expert norm"):
        _relu2_experts(weight_format=MEGA_MOE_BF16, activation=MegaMoEActivation())


def test_bf16_shared_expert_is_unsharded_non_gated_and_owns_a_norm_row(
    monkeypatch,
):
    """The fused shared expert is whole on every rank: L1 `[Is, H]` and L2
    `[H, Is]` BF16 without scales; the kernel's norm table gains its row."""
    experts = _shared_experts(monkeypatch)
    assert experts.num_shared_experts == SHARED_INTER // INTER
    assert experts.shared_l1_weight.shape == (SHARED_INTER, HIDDEN)
    assert experts.shared_l2_weight.shape == (HIDDEN, SHARED_INTER)
    assert experts.shared_l1_weight.dtype == torch.bfloat16
    assert not hasattr(experts, "shared_l1_weight_scale")
    assert experts.post_expert_norm_scale.shape == (2, HIDDEN)
    assert experts.shared_post_expert_norm_scale.shape == (HIDDEN,)
    # EPLB moves neither the shared weights nor the shared norm row.
    eplb = experts.get_expert_weights()
    assert len(eplb) == 5 and all(t.shape[0] == 2 for t in eplb)


def _old_kernel(y, shared_l1_weights=None, shared_l2_weights=None):
    """`fp8_fp4_mega_moe` from before BF16 shared experts."""


@pytest.mark.parametrize(
    ("shared_size", "api", "match"),
    [(INTER + 64, True, "multiple"), (SHARED_INTER, False, "deepgemm.cmake")],
    ids=["size", "old_api"],
)
def test_ergo_shared_expert_that_cannot_fuse_raises(
    monkeypatch, shared_size, api, match
):
    """Ergo has no shared MLP to fall back on when the kernel cannot fuse."""
    fake = _fake_deep_gemm()
    if not api:
        fake.fp8_fp4_mega_moe = _old_kernel
    monkeypatch.setattr("vllm.utils.deep_gemm._import_deep_gemm", lambda: fake)
    with pytest.raises(NotImplementedError, match=match):
        _relu2_experts(shared_intermediate_size=shared_size)


def test_ergo_loads_norm_scales_and_the_shared_expert_into_the_fused_layer(
    monkeypatch,
):
    """After the model's mapper and `[in, out]` transpose, the shared expert
    lands as L1 `[Is, H]` and L2 `[H, Is]` rounded to BF16, the routed norm
    scales in the local slots and the shared one in the kernel table's last
    row."""
    experts = _shared_experts(monkeypatch)
    moe = ErgoMegaMoE.__new__(ErgoMegaMoE)
    nn.Module.__init__(moe)
    moe.experts = experts
    g = torch.Generator().manual_seed(0)
    up = torch.randn(SHARED_INTER, HIDDEN, generator=g)
    down = torch.randn(HIDDEN, SHARED_INTER, generator=g)
    routed_scale = torch.randn(2, HIDDEN, generator=g)
    shared_scale = torch.randn(HIDDEN, generator=g)

    loaded = moe.load_weights(
        [
            ("shared_up_proj.weight", up),
            ("shared_down_proj.weight", down),
            ("experts.routed_experts.expert_output_norm_scale", routed_scale),
            ("shared_expert_output_norm.scale", shared_scale),
        ]
    )

    assert loaded == {
        "experts.shared_l1_weight",
        "experts.shared_l2_weight",
        "experts.post_expert_norm_scale",
        "experts.shared_post_expert_norm_scale",
    }
    assert torch.equal(experts.shared_l1_weight, up.bfloat16())
    assert torch.equal(experts.shared_l2_weight, down.bfloat16())
    table = experts._post_expert_norm_kwargs()["post_expert_norm_scales"]
    assert torch.equal(table[:2], routed_scale)
    assert torch.equal(table[2], shared_scale)


def test_eplb_moves_routed_rows_and_keeps_the_shared_expert(monkeypatch):
    """EPLB's row copy over `get_expert_weights()` swaps the two local experts:
    every routed tensor, the routed norm rows of the kernel's table included,
    moves, while the shared norm row and shared weights stay."""
    with DEVICE:
        experts = _shared_experts(monkeypatch)
    g = torch.Generator(DEVICE).manual_seed(0)
    for _, param in experts.named_parameters():
        if param.dtype == torch.float8_e4m3fn:
            # Finite E4M3 bytes; 0x7f is NaN.
            data = param.data.view(torch.uint8)
            data.copy_(torch.randint_like(data, 0x7F, generator=g))
        elif param.dtype == torch.int32:
            param.data.copy_(torch.randint_like(param, 1 << 30, generator=g))
        else:
            param.data.copy_(torch.randn(param.shape, generator=g, device=DEVICE))
    eplb = experts.get_expert_weights()
    before = {n: p.detach().clone() for n, p in experts.named_parameters()}
    buffers = [t.clone() for t in eplb]

    copy_rows(eplb, [0, 1], buffers, [1, 0])

    for name, param in experts.named_parameters():
        if name.startswith("shared_"):
            assert torch.equal(param, before[name]), name
            continue
        assert torch.equal(param[0], before[name][1]), name
        assert torch.equal(param[1], before[name][0]), name
    table = experts._post_expert_norm_kwargs()["post_expert_norm_scales"]
    assert torch.equal(table[:2], experts.post_expert_norm_scale)
    assert torch.equal(table[2], before["shared_post_expert_norm_scale"])


def test_layerwise_reload_rewrites_the_shared_norm_row(monkeypatch):
    """A layerwise reload replays only weight-loader calls into fresh zeroed
    tensors, then copies them into the live ones: the shared norm row must
    come through the loader, or the reload zeroes the shared output."""
    with DEVICE:
        experts = _shared_experts(monkeypatch)
    table = experts._post_expert_norm_kwargs()["post_expert_norm_scales"]

    def load(seed: int) -> tuple[torch.Tensor, torch.Tensor]:
        g = torch.Generator().manual_seed(seed)
        routed, shared = torch.randn(2, HIDDEN, generator=g), torch.randn(HIDDEN)
        for param, weight in (
            (experts.post_expert_norm_scale, routed),
            (experts.shared_post_expert_norm_scale, shared),
        ):
            getattr(param, "weight_loader", default_weight_loader)(param, weight)
        return routed, shared

    load(0)
    record_metadata_for_reloading(experts)
    initialize_layerwise_reload(experts)
    routed, shared = load(1)
    finalize_layerwise_reload(experts, model_config=None)

    reloaded = experts._post_expert_norm_kwargs()["post_expert_norm_scales"]
    assert reloaded.data_ptr() == table.data_ptr()
    assert torch.equal(table[:2].cpu(), routed)
    assert torch.equal(table[2].cpu(), shared)


@pytest.mark.parametrize("shared", [False, True])
def test_relu2_norm_and_shared_expert_reach_the_kernel(monkeypatch, shared):
    """The launch takes ReLU² and the per-expert norm; a fused BF16 shared
    expert adds its unscaled weights, the BF16 input as `x_bf16` and a
    symmetric buffer laid out for it."""
    launches: list = []
    buffers: list = []
    monkeypatch.setattr(
        "vllm.utils.deep_gemm._import_deep_gemm",
        lambda: _fake_deep_gemm(launches, buffers),
    )
    monkeypatch.setattr(f"{MODULE}.prepare_megamoe_inputs", lambda *a, **k: None)
    monkeypatch.setattr(
        f"{MODULE}.get_ep_group", lambda: SimpleNamespace(device_group=object())
    )
    monkeypatch.setattr(DeepGemmMegaMoEExperts, "_symm_buffers", {})
    kwargs = {"shared_intermediate_size": SHARED_INTER} if shared else {}
    experts = _relu2_experts(post_expert_norm_eps=1e-5, **kwargs)
    monkeypatch.setattr(experts, "_synchronize_first_launch", lambda: None)
    hidden_states = torch.randn(3, HIDDEN).bfloat16()

    experts(hidden_states, torch.ones(3, 2), torch.zeros(3, 2, dtype=torch.int32))

    (kwargs,) = launches
    assert kwargs["l1_weights"][0] is experts.w13_weight
    assert kwargs["activation"] == "relu2"
    scales = kwargs["post_expert_norm_scales"]
    assert scales.shape == (2 + shared, HIDDEN)
    assert scales.data_ptr() == experts.post_expert_norm_scale.data_ptr()
    assert kwargs["post_expert_norm_eps"] == 1e-5
    if not shared:
        assert kwargs["shared_l1_weights"] is None
        return
    assert buffers == [(2, "fp8xfp8", "relu2", torch.bfloat16, True)]
    assert kwargs["shared_l1_weights"] is experts.shared_l1_weight
    assert kwargs["shared_l2_weights"] is experts.shared_l2_weight
    assert kwargs["x_bf16"] is hidden_states


@pytest.mark.parametrize("moe", ["mxfp8", "fp8_per_channel_static", None])
def test_mega_moe_requires_online_mxfp8_experts(moe):
    prefix = "model.layers.1.feed_forward.experts"
    quant_config = (
        None
        if moe is None
        else OnlineQuantizationConfig(QuantizationConfigArgs(moe=moe))
    )
    vllm_config = SimpleNamespace(quant_config=quant_config)
    if moe != "mxfp8":
        with pytest.raises(NotImplementedError, match="mxfp8"):
            _check_online_mxfp8(vllm_config, prefix)
        return
    _check_online_mxfp8(vllm_config, prefix)
    assert quant_config is not None and prefix in quant_config.quantized_layers
