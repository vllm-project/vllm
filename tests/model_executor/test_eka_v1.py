# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json

import pytest
import torch

from vllm.config import (
    AttentionConfig,
    CacheConfig,
    DeviceConfig,
    ModelConfig,
    VllmConfig,
)
from vllm.config.vllm import set_current_vllm_config
from vllm.forward_context import set_forward_context
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.layers.rotary_embedding.deepseek_scaling_rope import (
    DeepseekScalingRotaryEmbedding,
)
from vllm.model_executor.model_loader.utils import (
    get_model_architecture,
    process_weights_after_loading,
)
from vllm.model_executor.models.eka_v1 import (
    EkaMixer2RMSNormGated,
    EkaV1ForCausalLM,
    EkaV1MoE,
    _deepseek_yarn_rope_parameters,
)
from vllm.model_executor.models.interfaces import MixtureOfExperts, SupportsQuant
from vllm.platforms import current_platform
from vllm.transformers_utils.configs.eka_v1 import EkaV1Config
from vllm.utils.torch_utils import set_default_torch_dtype
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.worker.workspace import (
    init_workspace_manager,
    is_workspace_manager_initialized,
)

L = "model.decoder.layers.3."
TINY_MOE = {
    "hidden_size": 256,
    "moe_latent_size": 128,
    "moe_intermediate_size": 128,
    "n_routed_experts": 8,
    "num_experts_per_tok": 2,
    "n_shared_experts": 1,
}


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    ("ckpt_name", "expected"),
    [
        ("model.embedding.word_embeddings.weight", ("model.embed_tokens.weight", None)),
        ("output_layer.weight", ("lm_head.weight", None)),
        (L + "mixer.in_proj.layer_norm_weight", ("model.layers.3.norm.weight", None)),
        (L + "mixer.in_proj.weight.dt", ("model.layers.3.mixer.in_proj.weight", 4)),
        (L + "mixer.conv1d.bias.C", ("model.layers.3.mixer.conv1d.bias", 2)),
        (L + "mixer.A_log", ("model.layers.3.mixer.A", None)),
        (L + "mixer.dt_bias", ("model.layers.3.mixer.dt_bias", None)),
        (
            L + "mlp.shared_experts.linear_fc1.up_proj.weight",
            ("model.layers.3.mixer.shared_experts.gate_up_proj.weight", 1),
        ),
        (
            L + "mlp.fc1_latent_proj.weight",
            ("model.layers.3.mixer.fc1_latent_proj.weight", None),
        ),
        (
            L + "mlp.experts.0.linear_fc1.gate_proj.weight_scale",
            ("model.layers.3.mixer.experts.0.gate_proj.weight_scale", None),
        ),
        (
            L + "self_attention.linear_kv_down_proj.weight",
            ("model.layers.3.mixer.fused_qkv_a_proj.weight", 1),
        ),
        ("mtp.layers.0.enorm.weight", None),
    ],
)
def test_weights_mapper(ckpt_name, expected):
    out = list(EkaV1ForCausalLM.hf_to_vllm_mapper.apply([(ckpt_name, torch.zeros(1))]))
    if expected is None:
        assert out == []
    else:
        (mapped_name, tensor), (expected_name, expected_shard) = out[0], expected
        assert mapped_name == expected_name
        assert getattr(tensor, "shard_id", None) == expected_shard


@pytest.mark.cpu_test
def test_quant_rename_mapper_excludes_unquantized_modules():
    rename_mapper = EkaV1ForCausalLM.hf_to_vllm_mapper.get_rename_mapper()
    ignored = [
        "output_layer",
        "model.embedding.word_embeddings",
        L + "mlp.router",
        L + "mlp.shared_experts.linear_fc1.gate_proj",
        L + "mlp.shared_experts.linear_fc2",
        L + "self_attention.linear_q_down_proj",
        L + "self_attention.linear_proj",
    ]
    assert rename_mapper.apply_list(ignored) == [
        "lm_head",
        "model.embed_tokens",
        "model.layers.3.mixer.gate",
        "model.layers.3.mixer.shared_experts.gate_proj",
        "model.layers.3.mixer.shared_experts.down_proj",
        "model.layers.3.mixer.linear_q_down_proj",
        "model.layers.3.mixer.o_proj",
    ]


def _rms(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


@torch.inference_mode()
def test_eka_mixer2_rms_norm_gated_matches_reference(dist_init):
    with pytest.raises(ValueError, match="divisible"):
        EkaMixer2RMSNormGated(full_hidden_size=64, full_n_groups=7)

    is_cpu = current_platform.is_cpu()
    device = torch.device("cpu" if is_cpu else "cuda")
    dtype = torch.float32 if is_cpu else torch.bfloat16
    vllm_config = VllmConfig(device_config=DeviceConfig(device=device.type))

    with set_current_vllm_config(vllm_config), set_default_torch_dtype(dtype), device:
        norm = EkaMixer2RMSNormGated(
            full_hidden_size=64,
            full_n_groups=8,
            use_rms_norm=True,
            eps=1e-5,
        )
        torch.manual_seed(0)
        norm.weight.data.normal_(1.0, 0.1)
        x = torch.randn(5, 64, device=device, dtype=dtype)
        gate = torch.randn(5, 64, device=device, dtype=dtype)
        out = norm(x, gate).float()

    gated = (x.float() * torch.nn.functional.silu(gate.float())).view(5, 8, 8)
    ref_grouped = gated * torch.rsqrt(gated.pow(2).mean(-1, keepdim=True) + 1e-5)
    ref = ref_grouped.view(5, 64) * norm.weight.float()
    tol = 1e-5 if is_cpu else 1e-2
    torch.testing.assert_close(out, ref, rtol=tol, atol=tol)


@torch.inference_mode()
def test_eka_moe_matches_reference(dist_init, tmp_path):
    is_cpu = current_platform.is_cpu()
    device = torch.device("cpu" if is_cpu else "cuda")
    dtype = torch.float32 if is_cpu else torch.bfloat16
    if not is_cpu and not is_workspace_manager_initialized():
        init_workspace_manager(device)
    (tmp_path / "config.json").write_text(
        json.dumps({"model_type": "eka_v1", **TINY_MOE})
    )
    model_config = ModelConfig(
        str(tmp_path),
        skip_tokenizer_init=True,
        dtype="float32" if is_cpu else "bfloat16",
    )
    vllm_config = VllmConfig(
        model_config=model_config,
        cache_config=CacheConfig(enable_prefix_caching=False),
        device_config=DeviceConfig(device=device.type),
    )
    cfg = vllm_config.model_config.hf_config

    with set_current_vllm_config(vllm_config), set_default_torch_dtype(dtype), device:
        moe = EkaV1MoE(cfg, parallel_config=vllm_config.parallel_config)
        torch.manual_seed(0)
        for p in moe.parameters():
            p.data.normal_(0, 0.1)
        # Large fp32 bias on experts 6 and 7 shifts selection without shifting weights.
        moe.gate.e_score_correction_bias.data = torch.tensor(
            [0.0] * 6 + [10.0] * 2, device=device, dtype=torch.float32
        )
        experts = moe.experts.routed_experts
        w13 = experts.w13_weight.float().clone()
        w2 = experts.w2_weight.float().clone()
        process_weights_after_loading(moe, vllm_config.model_config, device)
        x = torch.randn(5, cfg.hidden_size, device=device, dtype=dtype)
        with set_forward_context(None, vllm_config):
            out = moe(x).float()

    xf = x.float()
    eps = cfg.rms_norm_eps
    scores = torch.sigmoid(xf @ moe.gate.weight.float().T)
    ids = torch.full((5, 2), 6, device=device) + torch.arange(2, device=device)
    weights = scores.gather(1, ids)
    weights = cfg.routed_scaling_factor * weights / weights.sum(-1, keepdim=True)
    latent = _rms(
        xf @ moe.fc1_latent_proj.weight.float().T,
        moe.fc1_latent_norm.weight.float(),
        eps,
    )
    routed = torch.zeros_like(latent)
    for t in range(5):
        for k in range(2):
            e = int(ids[t, k].item())
            gate, up = (w13[e] @ latent[t]).chunk(2)
            routed[t] += weights[t, k] * (w2[e] @ (torch.nn.functional.silu(gate) * up))
    routed = (
        _rms(routed, moe.fc2_latent_norm.weight.float(), eps)
        @ moe.fc2_latent_proj.weight.float().T
    )
    assert moe.shared_experts is not None
    shared_gate, shared_up = (
        xf @ moe.shared_experts.gate_up_proj.weight.float().T
    ).chunk(2, -1)
    shared = (torch.nn.functional.silu(shared_gate) * shared_up) @ (
        moe.shared_experts.down_proj.weight.float().T
    )
    tol = 1e-4 if is_cpu else 2e-2
    torch.testing.assert_close(out, routed + shared, rtol=tol, atol=tol)


@pytest.mark.cpu_test
def test_yarn_rope_resolution_and_validation():
    bad_cfg = EkaV1Config(
        rope_parameters={"rope_type": "linear", "factor": 2.0, "rope_theta": 10000.0}
    )
    with pytest.raises(ValueError, match="expects yarn RoPE"):
        _deepseek_yarn_rope_parameters(bad_cfg)

    short_yarn_cfg = EkaV1Config(
        max_position_embeddings=131072,
        rope_parameters={
            "type": "yarn",
            "factor": 16,
            "original_max_position_embeddings": 4096,
        },
    )
    assert short_yarn_cfg.rope_parameters["rope_type"] == "yarn"
    assert short_yarn_cfg.rope_theta == 10000.0
    with pytest.raises(ValueError, match="YaRN cache length"):
        _deepseek_yarn_rope_parameters(short_yarn_cfg)

    cfg = EkaV1Config()
    rope_params = _deepseek_yarn_rope_parameters(cfg)
    with set_current_vllm_config(VllmConfig(device_config=DeviceConfig(device="cpu"))):
        rope = get_rope(
            cfg.qk_rope_head_dim,
            max_position=cfg.max_position_embeddings,
            is_neox_style=False,
            rope_parameters=rope_params,
            dtype=torch.bfloat16,
        )
    assert isinstance(rope, DeepseekScalingRotaryEmbedding)
    assert rope.cos_sin_cache.shape == (4096 * 16, 64)

    positions = torch.tensor([0, 1024, 65535])
    q = torch.randn(3, 4, 64, dtype=torch.bfloat16)
    k = torch.randn(3, 1, 64, dtype=torch.bfloat16)
    q_rot, k_rot = rope.forward_native(positions, q, k)
    assert k_rot is not None
    assert q_rot.shape == q.shape
    assert k_rot.shape == k.shape


@pytest.mark.cpu_test
def test_eka_config_and_vllm_defaults(tmp_path):
    ckpt_cfg = {
        "architectures": ["EkaV1ForCausalLM"],
        "model_type": "eka_v1",
        "auto_map": {
            "AutoConfig": "configuration_eka.EkaV1Config",
            "AutoModelForCausalLM": "modeling_eka.EkaV1ForCausalLM",
        },
        "num_hidden_layers": 3,
        "hybrid_override_pattern": "ME*",
        "max_position_embeddings": 32768,
        "rope_theta": 10000.0,
        "rope_parameters": {
            "beta_fast": 32,
            "beta_slow": 1,
            "factor": 8,
            "mscale": 1.0,
            "mscale_all_dim": 1.0,
            "original_max_position_embeddings": 4096,
            "rope_theta": 10000.0,
            "rope_type": "yarn",
        },
    }
    (tmp_path / "config.json").write_text(json.dumps(ckpt_cfg))

    model_config = ModelConfig(str(tmp_path), skip_tokenizer_init=True)
    assert isinstance(model_config.hf_config, EkaV1Config)
    assert model_config.hf_config.mamba_chunk_size == 128
    assert _deepseek_yarn_rope_parameters(model_config.hf_config)["factor"] == 8
    assert model_config.use_mla
    assert model_config.is_hybrid
    assert model_config.has_inner_state
    model_cls, arch = get_model_architecture(model_config)
    assert arch == "EkaV1ForCausalLM"
    assert model_cls is EkaV1ForCausalLM
    assert MixtureOfExperts in model_cls.__mro__
    assert issubclass(model_cls, SupportsQuant)

    # MLA on CPU does not support prefix caching for hybrid models.
    cache_config = CacheConfig(enable_prefix_caching=False)
    vllm_config = VllmConfig(
        model_config=model_config,
        cache_config=cache_config,
        device_config=DeviceConfig(device="cpu"),
    )
    if current_platform.is_cuda() or current_platform.is_rocm():
        assert vllm_config.attention_config.backend == AttentionBackendEnum.TRITON_MLA
    else:
        assert vllm_config.attention_config.backend is None

    assert (
        len(EkaV1ForCausalLM.get_mamba_state_shape_from_config(vllm_config))
        == len(EkaV1ForCausalLM.get_mamba_state_dtype_from_config(vllm_config))
        == 2
    )

    pinned = VllmConfig(
        model_config=model_config,
        cache_config=cache_config,
        device_config=DeviceConfig(device="cpu"),
        attention_config=AttentionConfig(backend=AttentionBackendEnum.FLASHMLA),
    )
    assert pinned.attention_config.backend == AttentionBackendEnum.FLASHMLA
