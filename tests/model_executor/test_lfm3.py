# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest
import torch

from vllm.config import (
    CompilationConfig,
    DeviceConfig,
    KernelConfig,
    ModelConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.model_executor.kernels.linear import CutlassFp8BlockLinearKernel
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.quantization.fp8 import Fp8Config
from vllm.model_executor.models.lfm3 import Lfm3MLP, get_rotary_embedding
from vllm.platforms import current_platform
from vllm.transformers_utils.configs.lfm3 import Lfm3Config
from vllm.utils.torch_utils import set_default_torch_dtype

# rope_parameters as written by the released hub checkpoints
HUB_ROPE_PARAMETERS = {
    "full_attention": {
        "rope_type": "default",
        "rope_theta": 1_000_000.0,
        "partial_rotary_factor": 0.5,
    },
    "sliding_attention": {"rope_type": "default", "rope_theta": 10_000.0},
}


@pytest.fixture
def cpu_vllm_config():
    # get_rope uses the default dtype, which earlier tests can leave at bf16
    with (
        set_current_vllm_config(VllmConfig(device_config=DeviceConfig("cpu"))),
        set_default_torch_dtype(torch.float32),
    ):
        yield


def _reference_rope(x: torch.Tensor, positions: torch.Tensor, params: dict):
    # Hub remote code: the rotated frequencies follow the full head dimension
    # and the unrotated tail gets zero frequency. Transformers' proportional
    # RoPE also divides them by `factor`.
    head_dim = x.shape[-1]
    num_freqs = int(params.get("partial_rotary_factor", 1.0) * head_dim) // 2
    exponent = torch.arange(0, 2 * num_freqs, 2, dtype=torch.float) / head_dim
    inv_freq = torch.cat(
        [params["rope_theta"] ** -exponent, torch.zeros(head_dim // 2 - num_freqs)]
    ) / params.get("factor", 1.0)
    freqs = positions[:, None].float() * inv_freq
    emb = torch.cat([freqs, freqs], dim=-1)[:, None]
    x1, x2 = x.chunk(2, dim=-1)
    return x * emb.cos() + torch.cat([-x2, x1], dim=-1) * emb.sin()


def test_hub_config():
    config = Lfm3Config(
        rope_parameters={k: dict(v) for k, v in HUB_ROPE_PARAMETERS.items()},
        tie_embedding=False,
        is_causal=True,
    )
    assert config.rope_parameters["full_attention"]["rope_type"] == "proportional"
    assert config.rope_parameters["sliding_attention"]["rope_type"] == "default"
    assert config.use_attention_gate and config.use_sandwich_norm
    assert not config.tie_word_embeddings
    assert config.layer_types[:5] == [
        "conv",
        "conv",
        "full_attention",
        "conv",
        "sliding_attention",
    ]


@pytest.mark.parametrize(
    ("layer_type", "factor"),
    [("full_attention", None), ("full_attention", 8.0), ("sliding_attention", None)],
)
def test_rotary_embedding_matches_hub(cpu_vllm_config, layer_type: str, factor):
    rope_parameters = {k: dict(v) for k, v in HUB_ROPE_PARAMETERS.items()}
    if factor is not None:
        rope_parameters[layer_type]["factor"] = factor
    config = Lfm3Config(
        hidden_size=64,
        head_dim=32,
        num_attention_heads=2,
        num_key_value_heads=1,
        max_position_embeddings=128,
        rope_parameters=rope_parameters,
    )
    rotary_emb = get_rotary_embedding(config, layer_type)

    torch.manual_seed(0)
    query = torch.randn(4, 2, 32)
    key = torch.randn(4, 1, 32)
    positions = torch.tensor([0, 1, 63, 127])
    actual_q, actual_k = rotary_emb.forward_native(
        positions, query.flatten(1).clone(), key.flatten(1).clone()
    )
    params = rope_parameters[layer_type]
    expected_q = _reference_rope(query, positions, params).flatten(1)
    expected_k = _reference_rope(key, positions, params).flatten(1)
    torch.testing.assert_close(actual_q, expected_q, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(actual_k, expected_k, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("num_tokens", [1, 17])
@pytest.mark.parametrize("block_fp8", [False, True])
@pytest.mark.skipif(not current_platform.is_cuda(), reason="Requires CUDA")
@torch.inference_mode()
def test_mlp_manual_fusion(tmp_path, dist_init, num_tokens, block_fp8):
    """LFM3 consumes fused block FP8 and preserves the unquantized MLP path."""
    if block_fp8:
        supported, reason = CutlassFp8BlockLinearKernel.is_supported()
        if not supported:
            pytest.skip(reason)
    hf_config = Lfm3Config(
        hidden_size=256,
        intermediate_size=512,
        architectures=["Lfm3ForCausalLM"],
    )
    hf_config.save_pretrained(tmp_path)
    config = VllmConfig(
        model_config=ModelConfig(model=str(tmp_path), dtype="bfloat16"),
        compilation_config=CompilationConfig(mode=0, custom_ops=["all"]),
        kernel_config=KernelConfig(linear_backend="cutlass"),
    )
    quant_config = Fp8Config(weight_block_size=[128, 128]) if block_fp8 else None
    generator = torch.Generator(device="cuda").manual_seed(0)
    with (
        set_current_vllm_config(config),
        set_default_torch_dtype(torch.bfloat16),
        torch.device("cuda"),
    ):
        mlp = Lfm3MLP(hf_config, quant_config=quant_config)
        for linear in (mlp.w13, mlp.w2):
            linear.weight.copy_(torch.randn(linear.weight.shape, generator=generator))
            if block_fp8:
                linear.weight_scale_inv.fill_(0.01)
                linear.quant_method.process_weights_after_loading(linear)
        x = torch.randn(num_tokens, hf_config.hidden_size, generator=generator)
        gate_up, _ = mlp.w13(x)
        expected, _ = mlp.w2(mlp.act_fn(gate_up))
        inputs = []
        with mlp.w2.register_forward_pre_hook(
            lambda module, args: inputs.append(args[0])
        ):
            actual = mlp(x)
        assert isinstance(inputs[0], QuantizedActivation) == block_fp8
        if block_fp8:
            # The fused kernel quantizes before rounding the activation to BF16.
            assert (
                actual.float() - expected.float()
            ).norm() / expected.float().norm() < 0.03
        else:
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
