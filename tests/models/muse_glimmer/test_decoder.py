# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.models.muse_glimmer import MuseGlimmerForCausalLM
from vllm.platforms import current_platform


@pytest.mark.cpu_test
def test_glimmer_qkv_gate_mapping_keeps_mlp_and_vision_shards():
    from vllm.models.muse_glimmer.common.model import _QKVG_MAPPER

    mapper = _QKVG_MAPPER | MuseGlimmerForCausalLM.hf_to_vllm_mapper
    targets = {
        "q_proj": 0,
        "k_proj": 1,
        "v_proj": 2,
        "gate_proj": 3,
        "output_gate_proj": 3,
    }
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
        from vllm.platforms.rocm import on_gfx950

        if not on_gfx950():
            assert not _can_pack_output_gate(config, "model")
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
def test_glimmer_output_gate_gfx942_online_fp8(tmp_path):
    from vllm.config import LoRAConfig
    from vllm.model_executor.layers.quantization.online.base import (
        OnlineQuantizationConfig,
        QuantizationConfigArgs,
    )
    from vllm.models.muse_glimmer.common.model import _can_pack_output_gate
    from vllm.platforms.rocm import on_gfx942

    if not on_gfx942():
        pytest.skip("requires gfx942")

    config = _engine_config(tmp_path)
    # BF16 (quant_config=None) stays unpacked on gfx942.
    assert not _can_pack_output_gate(config, "model")

    # Standalone online fp8_per_channel W8A8 packs on gfx942 TP1 BF16.
    config.quant_config = OnlineQuantizationConfig(
        QuantizationConfigArgs(linear="fp8_per_channel")
    )
    assert _can_pack_output_gate(config, "model")

    # TP > 1 and LoRA must stay unpacked.
    config.parallel_config.tensor_parallel_size = 2
    assert not _can_pack_output_gate(config, "model")
    config.parallel_config.tensor_parallel_size = 1
    config.lora_config = LoRAConfig()
    assert not _can_pack_output_gate(config, "model")
    config.lora_config = None

    # Weight-only (activation: null) must stay unpacked.
    config.quant_config = OnlineQuantizationConfig(
        QuantizationConfigArgs(
            linear={"weight": "fp8_per_channel_static", "activation": None}
        )
    )
    assert not _can_pack_output_gate(config, "model")

    # Any ignore or targets override (even unrelated or matching both) stays unpacked.
    config.quant_config = OnlineQuantizationConfig(
        QuantizationConfigArgs(
            linear="fp8_per_channel",
            ignore=["*lm_head"],
        )
    )
    assert not _can_pack_output_gate(config, "model")
    config.quant_config = OnlineQuantizationConfig(
        QuantizationConfigArgs(
            targets={
                "re:.*self_attn\\.(qkv_proj|output_gate_proj)$": "fp8_per_channel"
            },
        )
    )
    assert not _can_pack_output_gate(config, "model")


@pytest.mark.skipif(not current_platform.is_rocm(), reason="requires ROCm")
def test_glimmer_packed_qkvg_online_fp8_parity(dist_init):
    """Merged 4-shard online fp8_per_channel QKVG matches separate QKV + gate
    projections with distinct per-row weight scales."""
    from tests.config_utils import create_test_vllm_config
    from vllm.config import set_current_vllm_config
    from vllm.model_executor.layers.linear import (
        ColumnParallelLinear,
        MergedColumnParallelLinear,
        QKVParallelLinear,
    )
    from vllm.model_executor.layers.quantization.online.base import (
        OnlineQuantizationConfig,
        QuantizationConfigArgs,
    )
    from vllm.models.muse_glimmer.common.kernels import apply_packed_gate
    from vllm.platforms.rocm import on_gfx942
    from vllm.utils.torch_utils import set_default_torch_dtype

    if not on_gfx942():
        pytest.skip("requires gfx942")

    hidden, q_size, kv_size = 256, 128, 64
    quant_cfg = OnlineQuantizationConfig(
        QuantizationConfigArgs(linear="fp8_per_channel")
    )
    cfg = create_test_vllm_config(
        model_config_kwargs={"dtype": "bfloat16"},
        quant_config=quant_cfg,
    )
    torch.manual_seed(42)
    wq = torch.randn(q_size, hidden, device="cuda", dtype=torch.bfloat16)
    wk = torch.randn(kv_size, hidden, device="cuda", dtype=torch.bfloat16)
    wv = torch.randn(kv_size, hidden, device="cuda", dtype=torch.bfloat16)
    wg = torch.randn(q_size, hidden, device="cuda", dtype=torch.bfloat16) * 4.0
    x = torch.randn(17, hidden, device="cuda", dtype=torch.bfloat16)

    with (
        set_current_vllm_config(cfg),
        set_default_torch_dtype(torch.bfloat16),
        torch.device("cuda"),
    ):
        qkv_sep = QKVParallelLinear(
            hidden, 64, 2, 1, bias=False, quant_config=quant_cfg, prefix="l0.qkv_proj"
        )
        gate_sep = ColumnParallelLinear(
            hidden,
            q_size,
            bias=False,
            gather_output=False,
            quant_config=quant_cfg,
            prefix="l0.output_gate_proj",
        )
        qkvg = MergedColumnParallelLinear(
            hidden,
            [q_size, kv_size, kv_size, q_size],
            bias=False,
            quant_config=quant_cfg,
            prefix="l0.qkvg_proj",
        )
        qkv_sep.weight.weight_loader(qkv_sep.weight, wq, "q")
        qkv_sep.weight.weight_loader(qkv_sep.weight, wk, "k")
        qkv_sep.weight.weight_loader(qkv_sep.weight, wv, "v")
        gate_sep.weight.weight_loader(gate_sep.weight, wg)
        for shard_id, wt in enumerate((wq, wk, wv, wg)):
            qkvg.weight.weight_loader(qkvg.weight, wt, shard_id)

    qkv_out_sep = qkv_sep(x)[0]
    gate_out_sep = gate_sep(x)[0]
    merged_out = qkvg(x)[0]
    qkv_out_m, gate_out_m = merged_out.split([q_size + 2 * kv_size, q_size], dim=-1)
    assert gate_out_m.stride(0) == q_size + 2 * kv_size + q_size
    assert qkv_out_m.stride(0) == gate_out_m.stride(0)
    torch.testing.assert_close(qkv_out_m, qkv_out_sep, atol=0.05, rtol=0.05)
    torch.testing.assert_close(gate_out_m, gate_out_sep, atol=0.05, rtol=0.05)

    attn_out = torch.randn(17, q_size, device="cuda", dtype=torch.bfloat16)
    got_gated = apply_packed_gate(attn_out, gate_out_m)
    ref_gated = torch.sigmoid(gate_out_sep) * attn_out
    torch.testing.assert_close(got_gated, ref_gated, atol=0.05, rtol=0.05)
