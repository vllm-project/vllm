# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import importlib

import pytest
import torch
from transformers import Qwen3_5Config, Qwen3NextConfig

from tests.config_utils import create_test_model_config, create_test_vllm_config
from vllm.config import LoRAConfig, WeightTransferConfig, set_current_vllm_config
from vllm.engine.arg_utils import EngineArgs
from vllm.model_executor.model_loader import reload
from vllm.model_executor.model_loader.reload.direct import reloads_directly
from vllm.model_executor.model_loader.utils import process_weights_after_loading
from vllm.model_executor.model_loader.weight_utils import finalize_model_weights
from vllm.model_executor.utils import weights_already_processed
from vllm.platforms import current_platform


def _gated_attention(
    *,
    hidden_size=128,
    bias=True,
    gate=True,
    deinterleave=True,
    quant_config=None,
    **kwargs,
):
    from vllm.model_executor.models.qwen3_next import Qwen3NextAttention

    config = Qwen3NextConfig(
        architectures=["Qwen3NextForCausalLM"],
        hidden_size=hidden_size,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        max_position_embeddings=32,
    )
    config.update({"qkv_bias": bias, "attn_output_gate": gate})
    with set_current_vllm_config(create_test_vllm_config(config, **kwargs)):
        return Qwen3NextAttention(
            config, quant_config=quant_config, deinterleave_q_gate=deinterleave
        )


@pytest.mark.parametrize("scale", [None, "weight_scale", "weight_scale_inv", "scalar"])
@torch.no_grad()
def test_deinterleaved_q_gate_matches_interleaved_projection(dist_init, scale):
    attn = _gated_attention(bias=scale is not None)
    proj = attn.qkv_proj
    rng = torch.Generator().manual_seed(42)
    proj.weight.normal_(generator=rng)
    if scale:
        proj.bias.normal_(generator=rng)
        size = () if scale == "scalar" else (proj.weight.size(0),)
        scale = "weight_scale" if scale == "scalar" else scale
        proj.register_buffer(scale, torch.rand(size, generator=rng))
    x = torch.randn(8, attn.hidden_size, generator=rng)
    positions = torch.arange(x.size(0))

    def project():
        weight = proj.weight
        if scale:
            weight = weight * getattr(proj, scale).reshape(-1, 1)
        qkv = torch.nn.functional.linear(x, weight, proj.bias)
        return qkv, attn._project_qkv_gate(qkv, positions)

    _, expected = project()
    ptr = proj.weight.data_ptr()
    finalize_model_weights(attn)
    with weights_already_processed():
        finalize_model_weights(attn)
    qkv, actual = project()
    assert proj.weight.data_ptr() == ptr
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert actual[-1].untyped_storage().data_ptr() == qkv.untyped_storage().data_ptr()


@pytest.mark.parametrize("square", [False, True])
@pytest.mark.parametrize("scale", [None, "weight_scale", "scalar"])
@torch.no_grad()
def test_deinterleaved_q_gate_tpu_flipped_layout(dist_init, square, scale):
    # hidden_size=384 matches rows=2*(4+2)*32=384 (square weight matrix).
    attn = _gated_attention(hidden_size=384 if square else 128, bias=scale is not None)
    proj = attn.qkv_proj
    rng = torch.Generator().manual_seed(42)
    proj.weight.normal_(generator=rng)
    rows = proj.weight.size(0)
    if scale:
        proj.bias.normal_(generator=rng)
        size = () if scale == "scalar" else (rows,)
        proj.register_buffer("weight_scale", torch.rand(size, generator=rng))
    x = torch.randn(8, attn.hidden_size, generator=rng)
    positions = torch.arange(x.size(0))

    # Reference output before TPU transpose and de-interleaving.
    ref_weight = proj.weight
    if scale:
        ref_weight = ref_weight * proj.weight_scale.reshape(-1, 1)
    ref_qkv = x @ ref_weight.t()
    if proj.bias is not None:
        ref_qkv = ref_qkv + proj.bias
    expected = attn._project_qkv_gate(ref_qkv, positions)

    # Simulate vllm-torchtpu's [hidden, rows] transpose and marker.
    proj.weight.data = proj.weight.data.transpose(0, 1).contiguous()
    proj._tpu_weight_flipped = True
    ptr = proj.weight.data_ptr()

    finalize_model_weights(attn)
    with weights_already_processed():
        finalize_model_weights(attn)
    assert attn.use_deinterleaved_q_gate
    assert proj.weight.data_ptr() == ptr

    weight = proj.weight
    if scale:
        weight = weight * proj.weight_scale.reshape(1, -1)
    qkv = x @ weight
    if proj.bias is not None:
        qkv = qkv + proj.bias
    actual = attn._project_qkv_gate(qkv, positions)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert actual[-1].untyped_storage().data_ptr() == qkv.untyped_storage().data_ptr()


@pytest.mark.parametrize(
    "mode, online_expert, update_qkv",
    [
        ("direct", False, True),
        ("layerwise", False, True),
        ("layerwise", False, False),
        ("auto", False, True),
        ("auto", True, True),
        ("auto", True, False),
    ],
)
@torch.no_grad()
def test_q_gate_reload(dist_init, monkeypatch, mode, online_expert, update_qkv):
    monkeypatch.setenv("VLLM_RELOAD_MODE", mode)
    attn = _gated_attention().double()  # Avoid CPU weight prepacking.
    model = torch.nn.ModuleDict({"attn": attn})
    if online_expert:
        # An online-quantized sibling forces the whole model to reload layerwise.
        model["experts"] = torch.nn.Module()
        model["experts"].shared_expert_online_loader = object()
    config, device = create_test_model_config(attn.config), torch.device("cpu")
    proj = attn.qkv_proj
    rng = torch.Generator().manual_seed(42)
    proj.weight.normal_(generator=rng)
    proj.bias.normal_(generator=rng)
    raw = {name: p.clone() for name, p in proj.named_parameters()}
    reload.record_metadata_for_reloading(model)
    process_weights_after_loading(model, config, device)
    direct = mode != "layerwise" and not online_expert
    assert reloads_directly(model) == direct
    assert attn.use_deinterleaved_q_gate == direct
    expected = (
        {name: p.clone() for name, p in proj.named_parameters()} if direct else raw
    )
    reload.start_reload(model)
    if update_qkv:
        for name, param in list(proj.named_parameters()):
            param.weight_loader(param, raw[name] + 1, None)
    reload.finish_reload(model, config, device)
    assert attn.use_deinterleaved_q_gate == direct
    for name, param in proj.named_parameters():
        target = expected[name] + 1 if update_qkv else expected[name]
        assert torch.equal(param, target)


@pytest.mark.parametrize(
    "case",
    [
        "default",
        "off",
        "no_gate",
        "fused",
        "packed",
        "block",
        "lora",
        "weight_transfer",
        "transposed",
    ],
)
def test_q_gate_activation_policy(dist_init, case):
    from vllm.model_executor.parameter import PackedvLLMParameter

    attn = _gated_attention(
        gate=case != "no_gate",
        deinterleave=None if case == "default" else case != "off",
        lora_config=LoRAConfig() if case == "lora" else None,
        weight_transfer_config=(
            WeightTransferConfig() if case == "weight_transfer" else None
        ),
    )
    proj = attn.qkv_proj
    if case == "fused":
        attn.use_fused_qk_norm_rope_gate = True
    elif case == "packed":
        proj.weight = PackedvLLMParameter(
            data=proj.weight.detach(),
            packed_dim=1,
            packed_factor=2,
            input_dim=1,
            output_dim=0,
            weight_loader=proj.weight.weight_loader,
        )
    elif case == "block":
        proj.register_buffer("weight_scale_inv", torch.ones(3, 1))
    elif case == "transposed":
        proj.weight.data = proj.weight.data.transpose(0, 1).contiguous()
        proj.processed_weight_dims = (0, 1)
    proj.weight.normal_(generator=torch.Generator().manual_seed(42))
    original = proj.weight.clone()
    finalize_model_weights(attn)
    expected = case in ("default", "transposed") and current_platform.is_tpu()
    assert attn.use_deinterleaved_q_gate == expected
    if not expected:
        assert torch.equal(proj.weight, original)


@torch.no_grad()
def test_transposed_fp8_q_gate_keeps_projection(dist_init):
    from vllm.model_executor.layers.quantization.fp8 import Fp8Config

    attn = _gated_attention(quant_config=Fp8Config())
    proj = attn.qkv_proj
    rng = torch.Generator().manual_seed(42)
    proj.weight.copy_(torch.randn(proj.weight.shape, generator=rng))
    proj.weight_scale.fill_(1)
    proj.bias.zero_()
    proj.quant_method.process_weights_after_loading(proj)
    x = torch.randn(8, attn.hidden_size, generator=rng)
    expected = proj(x)[0]
    finalize_model_weights(attn)
    assert not attn.use_deinterleaved_q_gate
    torch.testing.assert_close(proj(x)[0], expected, rtol=0, atol=0)


def test_qwen3_5_models_use_platform_specific_implementation():
    from vllm.models.qwen3_5 import Qwen3_5ForCausalLM, Qwen3_5MTP

    # NVIDIA, XPU and ROCm variants drop torch.compile; other platforms
    # keep the previous torch.compile implementation in
    # vllm/model_executor/models/qwen3_5{,_mtp}.py.
    if current_platform.is_cuda():
        model_module = "vllm.models.qwen3_5.nvidia.model"
        mtp_module = "vllm.models.qwen3_5.nvidia.mtp"
    elif current_platform.is_xpu():
        model_module = "vllm.models.qwen3_5.xpu.model"
        mtp_module = "vllm.models.qwen3_5.xpu.mtp"
    elif current_platform.is_rocm():
        model_module = "vllm.models.qwen3_5.amd.model"
        mtp_module = "vllm.models.qwen3_5.amd.mtp"
    else:
        model_module = "vllm.model_executor.models.qwen3_5"
        mtp_module = "vllm.model_executor.models.qwen3_5_mtp"
    assert Qwen3_5ForCausalLM.__module__ == model_module
    assert Qwen3_5MTP.__module__ == mtp_module


@pytest.mark.parametrize("platform", ["nvidia", "xpu", "amd"])
def test_qwen3_5_platform_models_do_not_use_torch_compile_wrapper(platform: str):
    # Import the platform modules directly so the assertion is independent of
    # the platform this test runs on.
    from vllm.compilation.wrapper import TorchCompileWithNoGuardsWrapper

    model_module = importlib.import_module(f"vllm.models.qwen3_5.{platform}.model")
    mtp_module = importlib.import_module(f"vllm.models.qwen3_5.{platform}.mtp")

    assert not issubclass(model_module.Qwen3_5Model, TorchCompileWithNoGuardsWrapper)
    assert not issubclass(
        mtp_module.Qwen3_5MultiTokenPredictor, TorchCompileWithNoGuardsWrapper
    )
    assert not issubclass(mtp_module.Qwen3_5MTP, TorchCompileWithNoGuardsWrapper)


def test_qwen3_5_legacy_models_keep_torch_compile_wrapper():
    # The legacy implementation in vllm/model_executor/models/ serves the
    # other platforms; it must keep the torch.compile wrapper.
    from vllm.compilation.wrapper import TorchCompileWithNoGuardsWrapper
    from vllm.model_executor.models import qwen3_5 as model_module
    from vllm.model_executor.models import qwen3_5_mtp as mtp_module

    assert issubclass(model_module.Qwen3_5Model, TorchCompileWithNoGuardsWrapper)
    assert issubclass(
        mtp_module.Qwen3_5MultiTokenPredictor, TorchCompileWithNoGuardsWrapper
    )
    assert issubclass(mtp_module.Qwen3_5MTP, TorchCompileWithNoGuardsWrapper)


def test_clef_flash_uses_checkpoint_ssm_dtype(tmp_path):
    (tmp_path / "joint_head_config.json").write_text("{}")
    Qwen3_5Config(
        architectures=["Qwen3_5ForConditionalGeneration"],
        text_config={"mamba_ssm_dtype": "bfloat16"},
    ).save_pretrained(tmp_path)

    config = EngineArgs(
        model=str(tmp_path), skip_tokenizer_init=True
    ).create_engine_config()
    assert config.cache_config.mamba_ssm_cache_dtype == "bfloat16"


@pytest.mark.parametrize(
    "module",
    [
        "vllm.model_executor.models.qwen3_5",
        "vllm.models.qwen3_5.nvidia.model",
        "vllm.models.qwen3_5.xpu.model",
        "vllm.models.qwen3_5.amd.model",
    ],
)
def test_qwen3_5_text_only_mapper_accepts_vl_checkpoint(module: str):
    mapper = importlib.import_module(module).Qwen3_5ForCausalLM.hf_to_vllm_mapper

    assert mapper.apply_list(
        [
            "model.language_model.layers.0.mlp.up_proj.weight",
            "model.visual.patch_embed.proj.weight",
            # Bare `Qwen3_5Model`
            "language_model.embed_tokens.weight",
            "visual.merger.linear_fc1.weight",
            "score.weight",
        ]
    ) == [
        "model.layers.0.mlp.up_proj.weight",
        "model.embed_tokens.weight",
        "score.weight",
    ]
