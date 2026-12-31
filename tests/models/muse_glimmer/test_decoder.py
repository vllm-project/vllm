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
    # modelopt_mixed still requires TP=1.
    config.parallel_config.tensor_parallel_size = 2
    assert not _can_pack_output_gate(config, "model")
    config.parallel_config.tensor_parallel_size = 1
    gate = "model.layers.1.self_attn.output_gate_proj"
    quant.quantized_layers[gate]["quant_algo"] = "NVFP4"
    assert not _can_pack_output_gate(config, "model")
    del quant.quantized_layers[gate]
    assert not _can_pack_output_gate(config, "model")
    config.quant_config = None
    assert _can_pack_output_gate(config, "model")
    # Unquantized BF16 packs across TP > 1 via _QKVGParallelLinear.
    config.parallel_config.tensor_parallel_size = 4
    assert _can_pack_output_gate(config, "model")
    config.parallel_config.tensor_parallel_size = 1
    config.lora_config = LoRAConfig()
    assert not _can_pack_output_gate(config, "model")


def _fp8_dynamic_quant_config(
    *,
    ignore: list[str] | None = None,
    weights: dict | None = None,
    input_activations: dict | None = None,
    transform_config: dict | None = None,
):
    from vllm.model_executor.layers.quantization.compressed_tensors import (
        compressed_tensors,
    )

    return compressed_tensors.CompressedTensorsConfig.from_config(
        {
            "config_groups": {
                "FP8_DYNAMIC": {
                    "format": "float-quantized",
                    "targets": ["Linear"],
                    "weights": weights
                    if weights is not None
                    else {
                        "dynamic": False,
                        "group_size": None,
                        "num_bits": 8,
                        "strategy": "channel",
                        "symmetric": True,
                        "type": "float",
                    },
                    "input_activations": input_activations
                    if input_activations is not None
                    else {
                        "dynamic": True,
                        "group_size": None,
                        "num_bits": 8,
                        "strategy": "token",
                        "symmetric": True,
                        "type": "float",
                    },
                    "output_activations": None,
                }
            },
            "format": "float-quantized",
            "ignore": ignore if ignore is not None else ["lm_head", "re:.*vision.*"],
            "quant_method": "compressed-tensors",
            "transform_config": transform_config or {},
        }
    )


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="requires CUDA or ROCm"
)
def test_glimmer_output_gate_compressed_tensors_fp8_dynamic(tmp_path):
    from vllm.config import LoRAConfig
    from vllm.models.muse_glimmer.common.model import _can_pack_output_gate

    config = _engine_config(tmp_path)
    if current_platform.is_rocm():
        from vllm.platforms.rocm import on_gfx950

        if not on_gfx950():
            assert not _can_pack_output_gate(config, "model")
            return

    # Per-channel W8 + dynamic per-token A8 FP8 packs at TP=1, 2, 4.
    config.quant_config = _fp8_dynamic_quant_config()
    for tp_size in (1, 2, 4):
        config.parallel_config.tensor_parallel_size = tp_size
        assert _can_pack_output_gate(config, "model")

    # LoRA stays unpacked.
    config.lora_config = LoRAConfig()
    assert not _can_pack_output_gate(config, "model")
    config.lora_config = None

    # Ignoring the gate projection (under either HF or vLLM name) stays unpacked.
    for ignored in (
        ["re:.*self_attn\\.gate_proj$"],
        ["re:.*self_attn\\.output_gate_proj$"],
        ["re:.*self_attn\\.q_proj$"],
    ):
        config.quant_config = _fp8_dynamic_quant_config(ignore=ignored)
        assert not _can_pack_output_gate(config, "model")

    # Static per-tensor activations must stay unpacked.
    config.quant_config = _fp8_dynamic_quant_config(
        input_activations={
            "dynamic": False,
            "group_size": None,
            "num_bits": 8,
            "strategy": "tensor",
            "symmetric": True,
            "type": "float",
        }
    )
    assert not _can_pack_output_gate(config, "model")

    # Block-quantized and per-tensor weights must stay unpacked.
    for bad_weights in (
        {
            "block_structure": [128, 128],
            "dynamic": False,
            "group_size": None,
            "num_bits": 8,
            "strategy": "block",
            "symmetric": True,
            "type": "float",
        },
        {
            "dynamic": False,
            "group_size": None,
            "num_bits": 8,
            "strategy": "tensor",
            "symmetric": True,
            "type": "float",
        },
    ):
        config.quant_config = _fp8_dynamic_quant_config(weights=bad_weights)
        assert not _can_pack_output_gate(config, "model")


@pytest.mark.cpu_test
def test_glimmer_qkvg_parallel_linear_kv_replication_and_sharding(
    default_vllm_config, monkeypatch
):
    """_QKVGParallelLinear shards Q and Gate across TP ranks while replicating
    K and V when tp_size > total_num_kv_heads."""
    from vllm.model_executor import parameter
    from vllm.model_executor.layers import linear
    from vllm.models.muse_glimmer.common import model as glimmer_model
    from vllm.models.muse_glimmer.common.model import (
        _QKVG_MAPPER,
        _QKVGParallelLinear,
    )
    from vllm.utils.torch_utils import set_default_torch_dtype

    hidden = 32
    head_dim = 8
    total_heads = 8
    total_kv_heads = 2
    tp_size = 4
    q_part = (total_heads // tp_size) * head_dim
    kv_part = 1 * head_dim
    kv_replicas = tp_size // total_kv_heads

    torch.manual_seed(0)
    wq = torch.randn(total_heads * head_dim, hidden, dtype=torch.bfloat16)
    wk = torch.randn(total_kv_heads * head_dim, hidden, dtype=torch.bfloat16)
    wv = torch.randn(total_kv_heads * head_dim, hidden, dtype=torch.bfloat16)
    wg = torch.randn(total_heads * head_dim, hidden, dtype=torch.bfloat16)

    mapper = _QKVG_MAPPER | MuseGlimmerForCausalLM.hf_to_vllm_mapper
    raw_weights = [
        ("model.language_model.layers.0.self_attn.q_proj.weight", wq),
        ("model.language_model.layers.0.self_attn.k_proj.weight", wk),
        ("model.language_model.layers.0.self_attn.v_proj.weight", wv),
        ("model.language_model.layers.0.self_attn.gate_proj.weight", wg),
    ]
    mapped = list(mapper.apply(raw_weights))

    for tp_rank in range(tp_size):
        monkeypatch.setattr(
            glimmer_model, "get_tensor_model_parallel_world_size", lambda: tp_size
        )
        monkeypatch.setattr(
            linear, "get_tensor_model_parallel_world_size", lambda: tp_size
        )
        monkeypatch.setattr(linear, "get_tensor_model_parallel_rank", lambda: tp_rank)
        monkeypatch.setattr(
            parameter, "get_tensor_model_parallel_world_size", lambda: tp_size
        )
        monkeypatch.setattr(
            parameter, "get_tensor_model_parallel_rank", lambda: tp_rank
        )

        with set_default_torch_dtype(torch.bfloat16):
            layer = _QKVGParallelLinear(
                hidden_size=hidden,
                head_size=head_dim,
                total_num_heads=total_heads,
                total_num_kv_heads=total_kv_heads,
                bias=False,
                prefix="model.layers.0.self_attn.qkv_proj",
            )
        loaded = list(
            layer.load_weights([(k.rsplit(".", 1)[-1], w) for k, w in mapped])
        )
        assert len(loaded) == 4
        assert layer.pop_missing_shards() == []

        kv_idx = tp_rank // kv_replicas
        expected = torch.cat(
            [
                wq[tp_rank * q_part : (tp_rank + 1) * q_part],
                wk[kv_idx * kv_part : (kv_idx + 1) * kv_part],
                wv[kv_idx * kv_part : (kv_idx + 1) * kv_part],
                wg[tp_rank * q_part : (tp_rank + 1) * q_part],
            ],
            dim=0,
        )
        assert torch.equal(layer.weight.data, expected)


@pytest.mark.skipif(not current_platform.is_cuda(), reason="requires CUDA")
def test_glimmer_packed_qkvg_fp8_dynamic_parity(dist_init):
    """Packed FP8_DYNAMIC _QKVGParallelLinear + apply_packed_gate matches
    separate QKVParallelLinear + ColumnParallelLinear + torch.sigmoid."""
    from tests.config_utils import create_test_vllm_config
    from vllm.config import set_current_vllm_config
    from vllm.model_executor.layers.linear import (
        ColumnParallelLinear,
        QKVParallelLinear,
    )
    from vllm.models.muse_glimmer.common.kernels import apply_packed_gate
    from vllm.models.muse_glimmer.common.model import _QKVGParallelLinear
    from vllm.utils.torch_utils import set_default_torch_dtype

    if not current_platform.has_device_capability(89):
        pytest.skip("FP8 dynamic CUTLASS requires SM89+")

    device = torch.device("cuda")
    fp8 = current_platform.fp8_dtype()
    hidden, head_dim, num_heads, num_kv_heads = 256, 32, 4, 2
    q_size = num_heads * head_dim
    kv_size = num_kv_heads * head_dim
    quant_config = _fp8_dynamic_quant_config()
    vllm_config = create_test_vllm_config(quant_config=quant_config)

    def make_fp8_weight(out_features: int):
        w = torch.randn(out_features, hidden, device=device, dtype=torch.bfloat16)
        scale = (w.abs().amax(dim=-1, keepdim=True).float() / 448.0).clamp(min=1e-6)
        w_q = (w.float() / scale).clamp(-448.0, 448.0).to(fp8)
        return w_q, scale

    torch.manual_seed(0)
    wq, wsq = make_fp8_weight(q_size)
    wk, wsk = make_fp8_weight(kv_size)
    wv, wsv = make_fp8_weight(kv_size)
    wg, wsg = make_fp8_weight(q_size)

    with set_current_vllm_config(vllm_config), set_default_torch_dtype(torch.bfloat16):
        qkv_sep = QKVParallelLinear(
            hidden,
            head_dim,
            num_heads,
            num_kv_heads,
            bias=False,
            quant_config=quant_config,
            prefix="model.layers.0.self_attn.qkv_proj",
        ).to(device)
        gate_sep = ColumnParallelLinear(
            hidden,
            q_size,
            bias=False,
            gather_output=False,
            quant_config=quant_config,
            prefix="model.layers.0.self_attn.output_gate_proj",
        ).to(device)
        qkvg = _QKVGParallelLinear(
            hidden,
            head_dim,
            num_heads,
            num_kv_heads,
            bias=False,
            quant_config=quant_config,
            prefix="model.layers.0.self_attn.qkv_proj",
        ).to(device)

    for shard_str, shard_int, w, ws in (
        ("q", 0, wq, wsq),
        ("k", 1, wk, wsk),
        ("v", 2, wv, wsv),
    ):
        qkv_sep.weight.weight_loader(qkv_sep.weight, w, shard_str)
        qkv_sep.weight_scale.weight_loader(qkv_sep.weight_scale, ws, shard_str)
        qkvg.weight.weight_loader(qkvg.weight, w, shard_int)
        qkvg.weight_scale.weight_loader(qkvg.weight_scale, ws, shard_int)
    gate_sep.weight.weight_loader(gate_sep.weight, wg)
    gate_sep.weight_scale.weight_loader(gate_sep.weight_scale, wsg)
    qkvg.weight.weight_loader(qkvg.weight, wg, 3)
    qkvg.weight_scale.weight_loader(qkvg.weight_scale, wsg, 3)
    assert qkvg.pop_missing_shards() == []

    for mod in (qkv_sep, gate_sep, qkvg):
        mod.quant_method.process_weights_after_loading(mod)

    x = torch.randn(17, hidden, device=device, dtype=torch.bfloat16)
    attn_out = torch.randn(17, q_size, device=device, dtype=torch.bfloat16)

    out_qkv_ref, _ = qkv_sep(x)
    out_gate_ref, _ = gate_sep(x)
    gated_ref = torch.sigmoid(out_gate_ref) * attn_out

    out_qkvg, _ = qkvg(x)
    out_qkv_pk, out_gate_pk = out_qkvg.split([q_size + 2 * kv_size, q_size], dim=-1)
    gated_pk = apply_packed_gate(attn_out, out_gate_pk)

    assert torch.allclose(out_qkv_pk, out_qkv_ref, atol=1e-2, rtol=1e-2)
    assert torch.allclose(out_gate_pk, out_gate_ref, atol=1e-2, rtol=1e-2)
    assert torch.allclose(gated_pk, gated_ref, atol=1e-2, rtol=1e-2)
