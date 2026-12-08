# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepseekV2MoE MegaMoE wiring helpers (no GPU needed)."""

from types import SimpleNamespace

import pytest
from torch import nn

from vllm.model_executor.models import deepseek_v2
from vllm.model_executor.models.deepseek_v2 import (
    finalize_mega_moe_weights,
    mega_moe_routed_experts_prefix,
)


class _FakeMoE(deepseek_v2.DeepseekV2MoE):
    """A DeepseekV2MoE without __init__: only the attributes the helpers read."""

    def __init__(self, use_mega_moe: bool):
        nn.Module.__init__(self)
        self.use_mega_moe = use_mega_moe
        self.requantized = 0
        self.experts = SimpleNamespace(requantize_block_fp8=self._requantize)

    def _requantize(self):
        self.requantized += 1


def test_routed_experts_prefix_is_empty_for_mega_moe():
    dense = nn.Identity()
    assert mega_moe_routed_experts_prefix([dense, _FakeMoE(False)]) == "routed_experts"
    assert mega_moe_routed_experts_prefix([dense, _FakeMoE(True)]) == ""
    assert mega_moe_routed_experts_prefix(iter([_FakeMoE(True)])) == ""


def test_finalize_requantizes_mega_moe_layers_only():
    mega, fused = _FakeMoE(True), _FakeMoE(False)
    finalize_mega_moe_weights([mega, fused, nn.Identity()])
    assert mega.requantized == 1
    assert fused.requantized == 0


def test_finalize_skips_experts_loaded_as_is():
    moe = _FakeMoE(True)
    moe.experts = SimpleNamespace()  # NVFP4/BF16 experts: no requantization
    finalize_mega_moe_weights([moe])


class _FakeQuantConfig:
    def __init__(self, name: str, algos: dict[str, str] | None = None):
        self.name, self.algos = name, algos or {}

    def get_name(self) -> str:
        return self.name

    def _resolve_quant_algo(self, prefix: str) -> str | None:
        return self.algos.get(prefix)


def test_mega_moe_weight_format():
    from vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe import (
        MEGA_MOE_BF16,
        MEGA_MOE_NVFP4,
    )

    select = deepseek_v2.DeepseekV2MoE._mega_moe_weight_format
    prefix = "model.layers.3.mlp"
    assert select(None, prefix) is MEGA_MOE_BF16
    assert select(_FakeQuantConfig("modelopt_fp4"), prefix) is MEGA_MOE_NVFP4
    mixed = _FakeQuantConfig("modelopt_mixed", {f"{prefix}.experts": "NVFP4"})
    assert select(mixed, prefix) is MEGA_MOE_NVFP4
    # Excluded from quantization (e.g. a BF16 MTP layer).
    assert select(mixed, "model.layers.78.mlp") is MEGA_MOE_BF16
    # Block FP8 experts keep the requantizing path.
    assert select(_FakeQuantConfig("fp8"), prefix) is None
    fp8_mixed = _FakeQuantConfig("modelopt_mixed", {f"{prefix}.experts": "FP8_PB"})
    assert select(fp8_mixed, prefix) is None


def _ct_config(ignore):
    from compressed_tensors.quantization import QuantizationArgs

    from vllm.model_executor.layers.quantization.compressed_tensors import (
        compressed_tensors as ct,
    )

    def args(**kwargs):
        return QuantizationArgs(
            num_bits=4, type="float", strategy="tensor_group", group_size=16, **kwargs
        )

    config = ct.CompressedTensorsConfig.__new__(ct.CompressedTensorsConfig)
    config.ignore = ignore
    config.packed_modules_mapping = {}
    config.quant_format = "mixed-precision"
    config.target_scheme_map = {
        r"re:.*mlp\..*": {
            "weights": args(symmetric=True),
            "input_activations": args(symmetric=True, dynamic="local"),
            "format": "nvfp4-pack-quantized",
        }
    }
    return config


def test_compressed_tensors_weight_format():
    from vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe import (
        MEGA_MOE_BF16,
        MEGA_MOE_NVFP4,
    )

    mtp = "model.layers.78.mlp"
    config = _ct_config(
        [f"{mtp}.experts.0.{p}_proj" for p in ("gate", "up", "down")],
    )
    select = deepseek_v2.DeepseekV2MoE._mega_moe_weight_format
    assert select(config, "model.layers.3.mlp") is MEGA_MOE_NVFP4
    # Ignored by the recipe: a BF16 MTP layer.
    assert select(config, mtp) is MEGA_MOE_BF16
    # W4A16: the kernel has no unquantized activations.
    for scheme in config.target_scheme_map.values():
        scheme["input_activations"] = None
    assert select(config, "model.layers.3.mlp") is None


def test_load_mega_moe_expert_weight():
    import torch

    moe = _FakeMoE(True)
    loaded = []

    def load_weights(weights):
        loaded.extend(name for name, _ in weights)
        return [] if loaded[-1].endswith("w1.input_global_scale") else ["w2_weight"]

    moe.experts = SimpleNamespace(load_weights=load_weights)
    modules = {"layers.3.mlp": moe, "layers.4.mlp": _FakeMoE(False)}
    load = deepseek_v2.load_mega_moe_expert_weight
    t = torch.zeros(1)
    prefix = "layers.3.mlp.experts.7"
    assert load(modules, f"{prefix}.down_proj.weight_packed", t) == [
        "layers.3.mlp.experts.w2_weight"
    ]
    assert load(modules, f"{prefix}.gate_proj.input_global_scale", t) == []
    assert loaded == ["7.w2.weight_packed", "7.w1.input_global_scale"]
    # Not MegaMoE, not an expert tensor, another pipeline stage's layer.
    assert load(modules, "layers.4.mlp.experts.0.up_proj.weight", t) is None
    assert load(modules, "layers.3.mlp.shared_experts.up_proj.weight", t) is None
    assert load(modules, "layers.9.mlp.experts.0.up_proj.weight", t) is None
    # Block-FP8 experts keep their own loader.
    moe.experts.requantize_block_fp8 = lambda: None
    assert load(modules, f"{prefix}.down_proj.weight", t) is None


def test_online_nvfp4_selects_weight_format():
    from vllm.config.quantization import QuantizationConfigArgs
    from vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe import (
        MEGA_MOE_BF16,
        MEGA_MOE_NVFP4,
    )
    from vllm.model_executor.layers.quantization.online.base import (
        OnlineQuantizationConfig,
    )

    mtp = "model.layers.78.mlp"
    ignore = [
        f"model.layers.{i}.mlp.experts.0.{p}_proj"
        for i in (77, 78)
        for p in ("gate", "up", "down")
    ]
    config = _ct_config(ignore)
    select = deepseek_v2.DeepseekV2MoE._mega_moe_weight_format

    def online(target):
        args = QuantizationConfigArgs(
            targets={r"re:.*layers\.78\.mlp\.experts.*": target}
        )
        config.online_quantization_config = OnlineQuantizationConfig(args)

    online("nvfp4_per_token")
    assert select(config, mtp) is MEGA_MOE_NVFP4
    assert select(config, "model.layers.77.mlp") is MEGA_MOE_BF16
    mixed = _FakeQuantConfig("modelopt_mixed", {"model.layers.77.mlp.experts": "NVFP4"})
    mixed.online_quantization_config = config.online_quantization_config
    assert select(mixed, mtp) is MEGA_MOE_NVFP4
    online("fp8_per_block")
    with pytest.raises(NotImplementedError, match="nvfp4_per_token only"):
        select(config, mtp)


def test_finalize_rejects_half_loaded_online_experts():
    moe = _FakeMoE(True)
    moe.experts = SimpleNamespace(
        prefix="model.layers.78.mlp.experts", _pending_online={3: ("w1", None)}
    )
    with pytest.raises(RuntimeError, match=r"experts \[3\] got only one"):
        finalize_mega_moe_weights([moe])
