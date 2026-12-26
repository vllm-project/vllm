# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Nemotron Shortcut's MoE layer: numerics, checkpoint loading and graph replay."""

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from vllm.config import get_current_vllm_config
from vllm.forward_context import set_forward_context
from vllm.model_executor.models.utils import AutoWeightsLoader
from vllm.models.nemotron_shortcut.nvidia.moe import NemotronShortcutMoE
from vllm.models.nemotron_shortcut.nvidia.moe.flashinfer import has_cute_dsl_options
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_default_torch_dtype

from ..utils import build, make_config

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda(), reason="Triton experts need CUDA"
)


@pytest.fixture(autouse=True)
def _forward_context(dist_init, workspace_init):
    with torch.inference_mode(), set_forward_context(None, get_current_vllm_config()):
        yield


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("top_k,shared_size", [(1, None), (2, 16)])
@pytest.mark.parametrize("bias_space", ["score", "logit"])
def test_matches_a_per_expert_reference(dtype, top_k, shared_size, bias_space):
    """Selection-only bias, weighting before the down projection, FP32 sum.

    `"logit"` selects on `logits + bias` instead of `sigmoid(logits) + bias`;
    the mixing weights are the unbiased sigmoid scores either way.
    """
    config = make_config(
        num_experts_per_tok=top_k,
        moe_shared_expert_intermediate_size=shared_size,
        moe_router_bias_space=bias_space,
    )
    with set_default_torch_dtype(dtype):
        moe = build(lambda: NemotronShortcutMoE(config))
    experts = moe.experts.routed_experts
    # Exercise the soft clamp and the low-precision rounding.
    experts.w13_weight.mul_(100)
    bias = moe.gate.e_score_correction_bias
    bias.copy_(torch.linspace(-0.6, 0.6, config.n_routed_experts, device="cuda"))
    routed = torch.randn(7, config.hidden_size, device="cuda", dtype=dtype) * 3
    shared = torch.randn_like(routed)

    logits = F.linear(routed.float(), moe.gate.weight.float())
    scores = logits.sigmoid()
    ids = ((logits if bias_space == "logit" else scores) + bias).topk(top_k).indices
    if bias_space == "logit":
        # Otherwise this case would not tell the two spaces apart.
        score_ids = (scores + bias).topk(top_k).indices
        assert not torch.equal(ids.sort(-1).values, score_ids.sort(-1).values)
    torch.testing.assert_close(
        moe(routed, shared),
        reference(
            moe, config, routed, shared, ids, experts.w13_weight, experts.w2_weight
        ),
        atol=2e-3 if dtype == torch.bfloat16 else 2e-6,
        rtol=2e-2 if dtype == torch.bfloat16 else 2e-5,
    )


def reference(moe, config, routed, shared, ids, w13, w2):
    """The MoE output for the selected experts `ids`, one expert at a time."""
    dtype = routed.dtype
    scores = F.linear(routed.float(), moe.gate.weight.float()).sigmoid()
    weights = scores.gather(1, ids)
    if ids.shape[1] > 1:
        weights /= weights.sum(-1, keepdim=True) + 1e-20
    weights *= config.routed_scaling_factor
    clamp = config.activation_clamp_value
    latent = F.linear(routed, moe.fc1_latent_proj.weight)
    expected = torch.zeros_like(latent, dtype=torch.float32)
    for expert in range(config.n_routed_experts):
        token, slot = torch.where(ids == expert)
        hidden = F.linear(latent[token], w13[expert])
        hidden = (clamp * torch.tanh(hidden.float() / clamp)).to(dtype)
        hidden = (hidden.relu().square().float() * weights[token, slot, None]).to(dtype)
        expected[token] += F.linear(hidden, w2[expert]).float()
    expected = expected.to(dtype).float()
    expected *= torch.rsqrt(
        expected.square().mean(-1, keepdim=True) + config.rms_norm_eps
    )
    expected = expected.to(dtype) * moe.fc2_norm.weight
    expected = F.linear(expected, moe.fc2_latent_proj.weight)
    if moe.shared_experts is not None:
        hidden = F.linear(shared, moe.shared_experts.up_proj.weight)
        hidden = (clamp * torch.tanh(hidden.float() / clamp)).to(dtype)
        expected += F.linear(
            hidden.relu().square(), moe.shared_experts.down_proj.weight
        )
    return expected


@pytest.mark.parametrize("layerwise", [False, True], ids=["cold", "layerwise"])
def test_loads_packed_experts_and_router_bias(layerwise):
    """Loading overwrites every declared checkpoint tensor, experts included."""
    from vllm.model_executor.model_loader.reload.layerwise import (
        finalize_layerwise_reload,
        initialize_layerwise_reload,
        record_metadata_for_reloading,
    )

    moe = build(lambda: NemotronShortcutMoE(make_config()))
    weights = {name: torch.randn_like(param) for name, param in moe.named_parameters()}
    wrapper = nn.Module()
    wrapper.moe = moe
    checkpoint = {
        "moe."
        + name.replace("experts.routed_experts.w13_weight", "experts.up_proj").replace(
            "experts.routed_experts.w2_weight", "experts.down_proj"
        ): value
        for name, value in weights.items()
    }

    experts = moe.experts.routed_experts
    if layerwise:
        with torch.device(current_platform.device_type):
            record_metadata_for_reloading(experts)
        initialize_layerwise_reload(experts)
    assert AutoWeightsLoader(wrapper).load_weights(checkpoint.items()) == {
        "moe." + name for name in weights
    }
    if layerwise:
        finalize_layerwise_reload(experts, get_current_vllm_config().model_config)
    for name, param in moe.named_parameters():
        torch.testing.assert_close(param, weights[name], atol=0, rtol=0)


@pytest.mark.skipif(
    not current_platform.is_device_capability(90),
    reason="tests the Hopper Marlin route",
)
def test_nvfp4_marlin_experts_match_the_dequantized_reference():
    """W4A16 NVFP4 experts on Hopper: the clamp, the routing weight before the
    down projection, and no activation scale folded into the weights."""
    from vllm.model_executor.layers.quantization.modelopt import ModelOptNvFp4Config

    quant = ModelOptNvFp4Config(
        is_checkpoint_nvfp4_serialized=True,
        exclude_modules=["*.fc1_latent_proj", "*.fc2_latent_proj"],
    )
    config = make_config(
        hidden_size=256,
        moe_latent_size=256,
        moe_intermediate_size=512,
        moe_shared_expert_intermediate_size=None,
    )
    with set_default_torch_dtype(torch.bfloat16), torch.device("cuda"):
        moe = NemotronShortcutMoE(config, quant_config=quant, prefix="moe")
    torch.manual_seed(0)
    for param in moe.parameters():
        if param.dtype in (torch.bfloat16, torch.float32):
            param.data.uniform_(-0.1, 0.1)
    experts = moe.experts.routed_experts
    # Global scales that put the up projection's output around the clamp.
    for name, global_scale in (("w13", 0.02), ("w2", 0.01)):
        getattr(experts, f"{name}_weight").random_(256)
        weight_scale = getattr(experts, f"{name}_weight_scale")
        weight_scale.copy_(
            torch.empty_like(weight_scale, dtype=torch.float32).uniform_(0.5, 2)
        )
        getattr(experts, f"{name}_weight_scale_2").fill_(global_scale)
        getattr(experts, f"{name}_input_scale").fill_(0.25)
    w13, w2 = (
        torch.cat(parts)
        for parts in zip(
            *(chunk[1:] for chunk in experts.quant_method.dequantize_weight(experts))
        )
    )
    experts.quant_method.process_weights_after_loading(experts)
    routed = torch.randn(7, config.hidden_size, device="cuda", dtype=torch.bfloat16) * 3
    logits = F.linear(routed.float(), moe.gate.weight.float())
    bias = moe.gate.e_score_correction_bias
    ids = (logits.sigmoid() + bias).topk(config.num_experts_per_tok).indices

    torch.testing.assert_close(
        moe(routed, routed),
        reference(moe, config, routed, routed, ids, w13, w2),
        atol=2e-3,
        rtol=2e-2,
    )


@pytest.mark.skipif(
    not current_platform.is_device_capability_family(100)
    or not has_cute_dsl_options("routing_weights_before_fc2", "clamped_relu2_limit"),
    reason="NVFP4 experts need SM10x and FlashInfer's routing_weights_before_fc2",
)
def test_loads_nvfp4_expert_scales_without_folding_twice():
    """Fused checkpoint keys keep each expert's own global scales."""
    from vllm.model_executor.layers.quantization.modelopt import ModelOptNvFp4Config

    quant = ModelOptNvFp4Config(
        is_checkpoint_nvfp4_serialized=True,
        exclude_modules=["*.fc1_latent_proj", "*.fc2_latent_proj"],
    )
    with set_default_torch_dtype(torch.bfloat16), torch.device("cuda"):
        moe = NemotronShortcutMoE(
            make_config(
                hidden_size=256,
                moe_latent_size=256,
                moe_intermediate_size=512,
                moe_shared_expert_intermediate_size=None,
            ),
            quant_config=quant,
            prefix="moe",
        )
    experts = moe.experts.routed_experts
    checkpoint, expected = {}, {}
    per_expert = torch.arange(1, 9, device="cuda").float()
    for projection, parameter, rows, width, byte in (
        ("up_proj", "w13", 512, 256, 17),
        ("down_proj", "w2", 256, 512, 91),
    ):
        tensors = {
            ("", "_weight"): (per_expert[:, None, None] + byte)
            .expand(8, rows, width // 2)
            .to(torch.uint8)
            .contiguous(),
            ("_scale", "_weight_scale"): (per_expert[:, None, None] / 4)
            .expand(8, rows, width // 16)
            .to(torch.float8_e4m3fn)
            .contiguous(),
            ("_scale_2", "_weight_scale_2"): per_expert / 128,
            ("_input_scale", "_input_scale"): per_expert / 1024,
        }
        for (source, target), tensor in tensors.items():
            checkpoint[f"moe.experts.{projection}{source}"] = tensor
            expected[parameter + target] = tensor.reshape_as(
                getattr(experts, parameter + target)
            )
    wrapper = nn.Module()
    wrapper.moe = moe

    assert AutoWeightsLoader(wrapper).load_weights(checkpoint.items()) == {
        "moe.experts.routed_experts." + name for name in expected
    }
    for name, tensor in expected.items():
        actual = getattr(experts, name)
        assert actual.dtype == tensor.dtype
        torch.testing.assert_close(actual.float(), tensor.float(), atol=0, rtol=0)
    experts.quant_method.process_weights_after_loading(experts)
    assert experts.quant_method.moe_kernel is not None
    kernel = experts.quant_method.moe_kernel.fused_experts
    # The ModelOpt loader folds the shared activation scale exactly once.
    for alphas, weight, activation in (
        (kernel.g1_alphas, "w13_weight_scale_2", "w13_input_scale"),
        (kernel.g2_alphas, "w2_weight_scale_2", "w2_input_scale"),
    ):
        assert alphas is not None
        torch.testing.assert_close(
            alphas.flatten(), expected[weight].flatten() * expected[activation].max()
        )


def test_padding_rows_get_no_experts():
    """Rows the runner marks as CUDA graph or DP padding run no experts; the
    other rows come out exactly as without the mask."""
    config = make_config(
        moe_router_bias_space="logit", moe_shared_expert_intermediate_size=None
    )
    with set_default_torch_dtype(torch.bfloat16):
        moe = build(lambda: NemotronShortcutMoE(config))
    routed = torch.randn(40, config.hidden_size, device="cuda", dtype=torch.bfloat16)
    shared = torch.randn_like(routed)
    unmasked = moe(routed, shared)
    is_padding = torch.zeros(routed.size(0), dtype=torch.bool, device="cuda")
    is_padding[29:] = True
    is_padding[3] = True
    with set_forward_context(None, get_current_vllm_config(), is_padding=is_padding):
        masked = moe(routed, shared)
    real = ~is_padding
    assert torch.equal(masked[real], unmasked[real])
    assert not torch.equal(masked[is_padding], unmasked[is_padding])


@pytest.mark.parametrize("compiled", [False, True])
def test_graph_replay_routes_the_new_inputs(compiled):
    """A replayed capture routes the new inputs, not the captured ones."""
    moe = build(lambda: NemotronShortcutMoE(make_config()))
    forward = torch.compile(moe, fullgraph=True) if compiled else moe
    moe.gate.e_score_correction_bias.zero_()
    # More than 32 tokens: torch.compile cannot trace GateLinear's CuTe-DSL tier
    # for at most 32 tokens, which vLLM never traces (it compiles at
    # max_num_batched_tokens).
    routed = torch.randn(48, 32, device="cuda")
    shared = torch.randn_like(routed)
    warmup = torch.cuda.Stream()
    warmup.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warmup):
        for _ in range(3):
            forward(routed, shared)
    torch.cuda.current_stream().wait_stream(warmup)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = forward(routed, shared)
    graph.replay()
    first = output.clone()
    routed.neg_()  # Top-2 of eight logits becomes the bottom-2.
    shared.add_(1)
    graph.replay()

    torch.testing.assert_close(output, moe(routed, shared), atol=2e-6, rtol=2e-5)
    assert not torch.equal(output, first)
