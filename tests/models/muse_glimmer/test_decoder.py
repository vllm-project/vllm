# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.models.muse_glimmer import MuseGlimmerForCausalLM
from vllm.platforms import current_platform


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "mapper_name, shard_ids",
    [("_QKVG_MAPPER", (0, 1, 2, 3)), ("_GATE_MAPPER", ("q", "k", "v", "gate"))],
)
def test_glimmer_qkv_gate_mapping_keeps_mlp_and_vision_shards(mapper_name, shard_ids):
    from vllm.models.muse_glimmer.common import model

    mapper = getattr(model, mapper_name) | MuseGlimmerForCausalLM.hf_to_vllm_mapper
    projs = ("q_proj", "k_proj", "v_proj", "gate_proj", "output_gate_proj")
    targets = dict(zip(projs, (*shard_ids, shard_ids[-1])))
    for name, shard in targets.items():
        for suffix in ("weight", "weight_scale", "weight_scale_2"):
            key = f"model.language_model.layers.1.self_attn.{name}.{suffix}"
            [(mapped, weight)] = mapper.apply([(key, torch.empty(0))])
            assert mapped == f"model.layers.1.self_attn.qkv_proj.{suffix}"
            assert weight.shard_id == shard
    mlp = "model.layers.1.mlp.gate_proj.weight"
    vision = "model.vision_tower.layers.2.attn.q_proj.weight"
    [(m, gate), (v, q)] = mapper.apply(
        [(mlp, torch.empty(0)), (vision, torch.empty(0))]
    )
    assert m == "model.layers.1.mlp.gate_up_proj.weight" and gate.shard_id == 0
    assert (
        v == "vision_encoder.transformer.2.attn.qkv_proj.weight" and q.shard_id == "q"
    )


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="requires CUDA or ROCm"
)
@pytest.mark.parametrize("tp_size", [1, 2, 4, 8])
def test_glimmer_qkv_gate_layer_matches_separate_projections(
    tp_size, monkeypatch, dist_init
):
    from vllm.config import LoadConfig
    from vllm.model_executor import parameter
    from vllm.model_executor.layers import linear
    from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
    from vllm.models.muse_glimmer.common.model import MuseGlimmerQKVGateParallelLinear
    from vllm.utils.torch_utils import set_default_torch_dtype

    hidden, head_dim, heads, kv_heads = 64, 16, 32, 2
    # Integer data: a wrong row is off by at least 1, rounding by far less.
    full = {
        name: torch.randint(-1, 2, (n * head_dim, hidden)).bfloat16().cuda()
        for name, n in (("gate", heads), ("q", heads), ("k", kv_heads), ("v", kv_heads))
    }
    x = torch.randint(-2, 3, (16, hidden)).bfloat16().cuda()
    loader = DefaultModelLoader(LoadConfig())

    def load(model, *names):
        for name in names:
            full[name].shard_id = name
        weights = [("weight", full[name]) for name in names]
        loaded = {f"qkv_proj.{name}" for name in model.qkv_proj.load_weights(weights)}
        loader.track_weights_loading(model, loaded)

    q_size = heads // tp_size * head_dim
    kv_size = max(kv_heads // tp_size, 1) * head_dim
    for rank in range(tp_size):
        for module in (linear, parameter):
            monkeypatch.setattr(
                module, "get_tensor_model_parallel_world_size", lambda: tp_size
            )
            monkeypatch.setattr(
                module, "get_tensor_model_parallel_rank", lambda rank=rank: rank
            )
        model = torch.nn.Module()
        with set_default_torch_dtype(torch.bfloat16):
            model.qkv_proj = MuseGlimmerQKVGateParallelLinear(
                hidden, head_dim, heads, kv_heads
            ).cuda()

        with pytest.raises(ValueError, match="qkv_proj.weight.gate"):
            load(model, "q", "k", "v")
        load(model, "gate", "q", "k", "v")

        # With more ranks than KV heads, neighbouring ranks share a KV head.
        kv_start = rank * kv_heads // tp_size * head_dim
        slices = [
            full["gate"][rank * q_size :][:q_size],
            full["q"][rank * q_size :][:q_size],
            full["k"][kv_start:][:kv_size],
            full["v"][kv_start:][:kv_size],
        ]
        assert torch.equal(model.qkv_proj.weight, torch.cat(slices))
        for num_tokens in (1, 16):  # skinny and regular GEMM
            tokens = x[:num_tokens]
            outputs = model.qkv_proj(tokens)[0].split([len(w) for w in slices], dim=-1)
            for output, weight in zip(outputs, slices):
                separate = torch.nn.functional.linear(tokens, weight)
                torch.testing.assert_close(output, separate, atol=1e-3, rtol=0)


def _engine_config(tmp_path, architecture="MuseGlimmerForCausalLM"):
    from transformers import MuseGlimmerConfig

    from vllm.engine.arg_utils import EngineArgs

    MuseGlimmerConfig(
        architectures=[architecture], text_config={"num_hidden_layers": 2}
    ).save_pretrained(tmp_path)
    return EngineArgs(
        model=str(tmp_path),
        skip_tokenizer_init=True,
        max_model_len=4096,
        dtype="bfloat16",
    ).create_engine_config()


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="requires CUDA or ROCm"
)
@pytest.mark.parametrize(
    "architecture", ["MuseGlimmerForCausalLM", "MuseGlimmerForConditionalGeneration"]
)
def test_glimmer_graphs_without_compile(architecture, tmp_path, monkeypatch):
    """Both Glimmer aliases retain graph replay without compiling the model."""
    from vllm.config.compilation import CompilationMode, CUDAGraphMode
    from vllm.model_executor.models import ModelRegistry

    monkeypatch.delenv("VLLM_USE_BREAKABLE_CUDAGRAPH", raising=False)
    config = _engine_config(tmp_path, architecture)
    cls, _ = ModelRegistry.resolve_model_cls(architecture, config.model_config)
    assert cls is MuseGlimmerForCausalLM
    cc = config.compilation_config
    assert cc.mode == CompilationMode.NONE
    assert cc.use_breakable_cudagraph
    assert cc.cudagraph_mode == CUDAGraphMode.FULL_AND_PIECEWISE


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="requires CUDA or ROCm"
)
def test_glimmer_output_gate_requires_matching_precision(tmp_path):
    from vllm.config import LoRAConfig
    from vllm.model_executor.layers.quantization.modelopt import (
        ModelOptMixedPrecisionConfig,
    )
    from vllm.models.muse_glimmer.common.model import _can_pack_output_gate

    config = _engine_config(tmp_path)
    if current_platform.is_rocm():
        from vllm.platforms.rocm import on_gfx950, on_rdna

        if not on_gfx950():
            assert not _can_pack_output_gate(config, "model")
            config.parallel_config.tensor_parallel_size = 2
            assert _can_pack_output_gate(config, "model") == on_rdna()
            return
    assert _can_pack_output_gate(config, "model")
    layers = {
        f"model.language_model.layers.{idx}.self_attn.{name}_proj": {
            "quant_algo": "W4A16_NVFP4",
            "group_size": 16,
        }
        for idx in range(2)
        for name in ("q", "k", "v", "gate")
    }
    quant = ModelOptMixedPrecisionConfig.from_config(
        {
            "quantization": {
                "quant_algo": "MIXED_PRECISION",
                "kv_cache_quant_algo": None,
                "exclude_modules": [],
                "quantized_layers": layers,
            }
        }
    )
    assert isinstance(quant, ModelOptMixedPrecisionConfig)
    quant.apply_vllm_mapper(
        MuseGlimmerForCausalLM.hf_to_vllm_mapper.get_rename_mapper()
    )
    config.quant_config = quant
    assert _can_pack_output_gate(config, "model")
    gate = "model.layers.1.self_attn.output_gate_proj"
    quant.quantized_layers[gate]["quant_algo"] = "NVFP4"
    assert not _can_pack_output_gate(config, "model")
    del quant.quantized_layers[gate]
    assert not _can_pack_output_gate(config, "model")
    config.quant_config = None
    assert _can_pack_output_gate(config, "model")
    config.parallel_config.tensor_parallel_size = 2
    assert not _can_pack_output_gate(config, "model")
    config.parallel_config.tensor_parallel_size = 1
    config.lora_config = LoRAConfig()
    assert not _can_pack_output_gate(config, "model")


@pytest.mark.skipif(not current_platform.is_rocm(), reason="requires ROCm")
def test_glimmer_output_gate_packs_on_rdna_only_with_tp(tmp_path, monkeypatch):
    from vllm.config import LoRAConfig
    from vllm.models.muse_glimmer.common.model import _can_pack_output_gate

    config = _engine_config(tmp_path)
    monkeypatch.setattr("vllm.platforms.rocm.on_rdna", lambda: True)
    assert not _can_pack_output_gate(config, "model")
    config.parallel_config.tensor_parallel_size = 4
    assert _can_pack_output_gate(config, "model")
    for target, name, value in (
        (config, "quant_config", object()),
        (config, "lora_config", LoRAConfig()),
        (config.model_config, "dtype", torch.float16),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(target, name, value)
            assert not _can_pack_output_gate(config, "model")
