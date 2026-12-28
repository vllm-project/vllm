# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from vllm.config import VllmConfig, set_current_vllm_config
from vllm.engine.arg_utils import EngineArgs
from vllm.model_executor.models.cosmos4 import Cosmos4ForCausalLM
from vllm.transformers_utils.configs.cosmos4 import Cosmos4TextConfig
from vllm.utils.torch_utils import set_default_torch_dtype


def _cosmos4_config(
    tmp_path: Path, *, fp8: bool = False, head_dtype: str | None = None
) -> VllmConfig:
    text_config = Cosmos4TextConfig(
        architectures=["Cosmos4ForCausalLM"],
        vocab_size=256,
        hidden_size=128,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=64,
        use_attention_sinks=False,
    )
    if fp8:
        text_config.quantization_config = {
            "quant_method": "modelopt",
            "quant_algo": "FP8",
        }
    text_config.save_pretrained(tmp_path)
    return EngineArgs(
        model=str(tmp_path),
        dtype="bfloat16",
        skip_tokenizer_init=True,
        hf_overrides={"head_dtype": head_dtype} if head_dtype else {},
        enforce_eager=True,
    ).create_engine_config()


@pytest.mark.parametrize("packed", [False, True])
@torch.inference_mode()
def test_cosmos4_mlp_checkpoint_matches_split_swiglu(tmp_path, dist_init, packed):
    config = _cosmos4_config(tmp_path)
    with (
        set_current_vllm_config(config),
        set_default_torch_dtype(torch.bfloat16),
        torch.device("cuda"),
    ):
        model = Cosmos4ForCausalLM(vllm_config=config)
        prefix = "model.layers.0.mlp"
        down = torch.eye(128, dtype=torch.bfloat16)
        gate = down.roll(1, dims=0)
        up = -down.roll(2, dims=0)
        weights = [(f"{prefix}.down_proj.weight", down)]
        if packed:
            weights.append((f"{prefix}.gate_up_proj.weight", torch.cat((gate, up))))
        else:
            weights.extend(
                [(f"{prefix}.up_proj.weight", up), (f"{prefix}.gate_proj.weight", gate)]
            )
        assert model.load_weights(weights) == {
            f"{prefix}.down_proj.weight",
            f"{prefix}.gate_up_proj.weight",
        }
        x = torch.linspace(-2, 2, 384, dtype=torch.bfloat16).reshape(3, 128)
        product = F.silu(F.linear(x, gate).float()) * F.linear(x, up).float()
        expected = F.linear(product.to(x.dtype), down)
        actual = model.model.layers[0].mlp(x)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@torch.inference_mode()
def test_cosmos4_fused_qkv_scales(tmp_path: Path, dist_init: None) -> None:
    config = _cosmos4_config(tmp_path, fp8=True)
    with (
        set_current_vllm_config(config),
        set_default_torch_dtype(torch.bfloat16),
        torch.device("cuda"),
    ):
        model = Cosmos4ForCausalLM(vllm_config=config)
        prefix = "model.layers.0.self_attn.qkv_proj"
        scales = {"weight_scale": 0.125, "input_scale": 0.25}
        model.load_weights(
            (f"{prefix}.{key}", torch.tensor(value, dtype=torch.float32))
            for key, value in scales.items()
        )
        for key, value in scales.items():
            actual = model.get_parameter(f"{prefix}.{key}")
            torch.testing.assert_close(actual, torch.full_like(actual, value))


@pytest.mark.parametrize("head_dtype", [None, "model"])
@torch.inference_mode()
def test_cosmos4_logits_match_dense_projection(tmp_path, dist_init, head_dtype):
    config = _cosmos4_config(tmp_path, head_dtype=head_dtype)
    with (
        set_current_vllm_config(config),
        set_default_torch_dtype(torch.bfloat16),
        torch.device("cuda"),
    ):
        model = Cosmos4ForCausalLM(vllm_config=config)
        generator = torch.Generator(device="cuda").manual_seed(0)
        weight = torch.randn(256, 128, generator=generator)
        x = torch.randn(3, 128, generator=generator)
        model.load_weights([("lm_head.weight", weight)])
        expected = (
            torch.mm(x, weight.T, out_dtype=torch.float32)
            if head_dtype is None
            else F.linear(x, weight)
        )
        torch.testing.assert_close(model.compute_logits(x), expected, rtol=0, atol=0)


@pytest.mark.parametrize("multimodal", [False, True])
@pytest.mark.parametrize(
    "layers,width,heads",
    [(48, 2048, 32), (94, 4096, 64)],
    ids=["super", "ultra"],
)
def test_cosmos4_head_default(tmp_path, multimodal, layers, width, heads):
    config = {
        "model_type": "cosmos4_text",
        "architectures": ["Cosmos4ForCausalLM"],
        "num_hidden_layers": layers,
        "hidden_size": width,
        "num_attention_heads": heads,
    }
    if multimodal:
        config = {
            "model_type": "cosmos4",
            "architectures": ["Cosmos4ForConditionalGeneration"],
            "text_config": config,
        }
    (tmp_path / "config.json").write_text(json.dumps(config))
    args = EngineArgs(model=str(tmp_path), dtype="bfloat16", skip_tokenizer_init=True)
    assert args.create_engine_config().model_config.head_dtype == torch.float32
