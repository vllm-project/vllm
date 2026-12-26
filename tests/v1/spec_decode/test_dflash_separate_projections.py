# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DFlash draft layers whose fused projections mix quantization formats."""

import pytest
import torch
from torch import nn
from transformers import Qwen3Config

import vllm.model_executor.layers.linear as linear
import vllm.model_executor.parameter as parameter
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    QKVParallelLinear,
)
from vllm.model_executor.layers.quantization.modelopt import (
    ModelOptLinearMethod,
    ModelOptMixedPrecisionConfig,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8StaticChannelSym,
    kFp8StaticTensorSym,
)
from vllm.model_executor.models import qwen3_dflash
from vllm.model_executor.models.qwen3 import Qwen3ForCausalLM, Qwen3MLP
from vllm.model_executor.models.qwen3_dflash import (
    DFlashQwen3DecoderLayer,
    DFlashQwen3Model,
)
from vllm.model_executor.models.utils import AutoWeightsLoader, map_draft_quant_config
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_default_torch_dtype

# The helpers this change adds (_separate_qkv_proj, DFlashSeparateGateUpMLP,
# DFlashSeparateProjections) are imported in the tests that use them, so that
# test_draft_layer_builds_with_mixed_shard_formats also runs on a tree without
# them and fails there with the original error.

HIDDEN, HEAD_DIM, NUM_HEADS, NUM_KV_HEADS, INTERMEDIATE = 64, 128, 8, 2, 96
Q_SIZE, KV_SIZE = NUM_HEADS * HEAD_DIM, NUM_KV_HEADS * HEAD_DIM
# A draft layer's fused projections, their class and their checkpoint shards.
FUSED = {
    "self_attn": ("qkv_proj", QKVParallelLinear, ("q_proj", "k_proj", "v_proj")),
    "mlp": ("gate_up_proj", MergedColumnParallelLinear, ("gate_proj", "up_proj")),
}
FP8_PER_CHANNEL = {"quant_algo": "FP8_PER_CHANNEL_PER_TOKEN"}

requires_fp8 = pytest.mark.skipif(
    not (current_platform.is_cuda() and current_platform.has_device_capability(89)),
    reason="FP8 linear kernels need an SM89+ CUDA GPU",
)


def _mixed_precision_config(per_channel_shard: str | None = None):
    """MIXED_PRECISION for draft layer 0: FP8 per-tensor for every q/k/v and
    gate/up shard, except `per_channel_shard`, which is FP8 per-channel."""
    recipes = {
        f"layers.0.{module}.{shard}": (
            FP8_PER_CHANNEL if shard == per_channel_shard else {"quant_algo": "FP8"}
        )
        for module, (_, _, shards) in FUSED.items()
        for shard in shards
    }
    config = ModelOptMixedPrecisionConfig.from_config(
        {
            "quant_method": "modelopt",
            "quant_algo": "MIXED_PRECISION",
            "quantized_layers": recipes,
        }
    )
    assert isinstance(config, ModelOptMixedPrecisionConfig)
    map_draft_quant_config(config, DFlashQwen3Model.hf_to_vllm_mapper, "model", 0, 1)
    config.packed_modules_mapping = dict(Qwen3ForCausalLM.packed_modules_mapping)
    return config


def _fake_tp(monkeypatch, rank: int = 0, size: int = 1) -> None:
    """Build linears as tensor-parallel rank `rank` of `size`."""
    for module in (qwen3_dflash, linear, parameter):
        monkeypatch.setattr(module, "get_tensor_model_parallel_rank", lambda: rank)
        monkeypatch.setattr(
            module, "get_tensor_model_parallel_world_size", lambda: size
        )


@pytest.fixture
def on_device(default_vllm_config, dist_init):
    with torch.device(current_platform.device_type):
        yield default_vllm_config


@requires_fp8
@pytest.mark.parametrize(
    "per_channel_shard",
    [
        pytest.param(None, id="uniform"),
        pytest.param("v_proj", id="mixed_qkv"),
        pytest.param("up_proj", id="mixed_gate_up"),
    ],
)
def test_draft_layer_builds_with_mixed_shard_formats(on_device, per_channel_shard):
    """A draft layer whose q/k/v or gate/up shards mix FP8 per-tensor and
    per-channel builds (before, one fused linear could not hold both and
    construction raised), with one linear per shard of both fused projections,
    each with its own format. A layer with one format per projection stays
    fused."""
    with set_default_torch_dtype(torch.bfloat16):
        layer = DFlashQwen3DecoderLayer(
            on_device,
            config=Qwen3Config(
                hidden_size=HIDDEN,
                intermediate_size=INTERMEDIATE,
                num_attention_heads=NUM_HEADS,
                num_key_value_heads=NUM_KV_HEADS,
                head_dim=HEAD_DIM,
                num_hidden_layers=1,
                hidden_act="silu",
            ),
            layer_idx=0,
            quant_config=_mixed_precision_config(per_channel_shard),
            prefix="model.layers.0",
        )

    for module, (fused_name, fused_cls, shards) in FUSED.items():
        proj = getattr(getattr(layer, module), fused_name)
        if per_channel_shard is None:
            assert type(proj) is fused_cls
            linears = {fused_name: proj}
        else:
            assert layer.separate_projections
            linears = {shard: getattr(proj, shard) for shard in shards}
        for name, shard_linear in linears.items():
            method = shard_linear.quant_method
            assert isinstance(method, ModelOptLinearMethod), name
            expected = (
                kFp8StaticChannelSym
                if name == per_channel_shard
                else kFp8StaticTensorSym
            )
            assert method.spec.weight == expected, name


@pytest.mark.parametrize("tp_size", [2, 8])
def test_separate_qkv_shards_like_fused(monkeypatch, default_vllm_config, tp_size):
    """On every rank, the separate q/k/v linears hold the rows that
    `QKVParallelLinear` holds: KV heads split across 2 ranks, or replicated
    across 4 ranks each at TP 8."""
    from vllm.model_executor.models.qwen3_dflash import _separate_qkv_proj

    torch.manual_seed(0)
    sizes = {"q": Q_SIZE, "k": KV_SIZE, "v": KV_SIZE}
    checkpoint = {s: torch.randn(size, HIDDEN) for s, size in sizes.items()}
    stacked = []
    for shard_id, tensor in checkpoint.items():
        tensor = tensor.clone()
        tensor.shard_id = shard_id
        stacked.append(("weight", tensor))
    for rank in range(tp_size):
        _fake_tp(monkeypatch, rank, tp_size)
        fused = QKVParallelLinear(
            HIDDEN, HEAD_DIM, NUM_HEADS, NUM_KV_HEADS, bias=False, prefix="qkv_proj"
        )
        split = _separate_qkv_proj(
            HIDDEN,
            HEAD_DIM,
            NUM_HEADS,
            NUM_KV_HEADS,
            bias=False,
            quant_config=None,
            prefix="self_attn",
        )
        for shard_id, tensor in checkpoint.items():
            fused.weight.weight_loader(fused.weight, tensor, shard_id)
        list(split.load_weights(stacked))
        split_weight = torch.cat([p.weight for p in split.shards(("q", "k", "v"))])
        torch.testing.assert_close(split_weight, fused.weight, rtol=0, atol=0)


def _draft_layer(separate: bool) -> nn.Module:
    """The fused or separate projections of draft layer 0, under the module
    names the checkpoint maps to. The attention itself is not under test."""
    from vllm.model_executor.models.qwen3_dflash import (
        DFlashSeparateGateUpMLP,
        _separate_qkv_proj,
    )

    self_attn = nn.Module()
    qkv_args = (HIDDEN, HEAD_DIM, NUM_HEADS, NUM_KV_HEADS)
    if separate:
        self_attn.qkv_proj = _separate_qkv_proj(
            *qkv_args, bias=False, quant_config=None, prefix="layers.0.self_attn"
        )
    else:
        self_attn.qkv_proj = QKVParallelLinear(
            *qkv_args, bias=False, prefix="layers.0.self_attn.qkv_proj"
        )
    mlp_cls = DFlashSeparateGateUpMLP if separate else Qwen3MLP
    layer = nn.Module()
    layer.self_attn = self_attn
    layer.mlp = mlp_cls(HIDDEN, INTERMEDIATE, "silu", prefix="layers.0.mlp")
    model = nn.Module()
    model.layers = nn.ModuleList([layer])
    return model


@torch.inference_mode()
def test_separate_projections_load_and_match_fused(on_device):
    """Checkpoint weights reach the right shard linear through the draft
    model's stacked mapping, and the separate projections compute what the
    fused ones do, including the K/V-only projection of the context K/V path."""
    from vllm.model_executor.models.qwen3_dflash import DFlashSeparateProjections

    torch.manual_seed(0)
    checkpoint = {
        f"layers.0.self_attn.{s}_proj.weight": torch.randn(size, HIDDEN)
        for s, size in (("q", Q_SIZE), ("k", KV_SIZE), ("v", KV_SIZE))
    }
    for shard in ("gate_proj", "up_proj"):
        checkpoint[f"layers.0.mlp.{shard}.weight"] = torch.randn(INTERMEDIATE, HIDDEN)
    checkpoint["layers.0.mlp.down_proj.weight"] = torch.randn(HIDDEN, INTERMEDIATE)
    models = {}
    for separate in (False, True):
        model = _draft_layer(separate)
        loaded = AutoWeightsLoader(model).load_weights(
            checkpoint.items(), mapper=DFlashQwen3Model.hf_to_vllm_mapper
        )
        assert loaded == {name for name, _ in model.named_parameters()}
        models[separate] = model.layers[0]

    fused, split = models[False], models[True]
    qkv, gate_up = split.self_attn.qkv_proj, split.mlp.gate_up_proj
    assert isinstance(qkv, DFlashSeparateProjections)
    assert isinstance(gate_up, DFlashSeparateProjections)
    for proj, (module, (_, _, shards)) in zip((qkv, gate_up), FUSED.items()):
        for shard in shards:
            torch.testing.assert_close(
                getattr(proj, shard).weight,
                checkpoint[f"layers.0.{module}.{shard}.weight"],
                rtol=0,
                atol=0,
            )

    for module in (*fused.modules(), *split.modules()):
        if (method := getattr(module, "quant_method", None)) is not None:
            method.process_weights_after_loading(module)
    x = torch.randn(5, HIDDEN)
    out, bias = qkv(x)
    assert bias is None
    fused_qkv = fused.self_attn.qkv_proj(x)[0]
    # Separate GEMMs may accumulate in another order than the fused one.
    tol = dict(rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(out, fused_qkv, **tol)
    kv = qkv.forward_shards(x, ("k", "v"))
    torch.testing.assert_close(kv, fused_qkv[:, Q_SIZE:], **tol)
    torch.testing.assert_close(split.mlp(x), fused.mlp(x), **tol)


FP8_MAX = torch.finfo(torch.float8_e4m3fn).max


def _to_fp8(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return (weight / scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)


@requires_fp8
@pytest.mark.parametrize("tp_size", [1, 4])
@torch.inference_mode()
def test_separate_qkv_loads_quantized_shards(on_device, monkeypatch, tp_size):
    """FP8 shards with their own scales (q and k per-tensor, with different
    weight and input scales; v per-channel) load into their own linears,
    sharded as the fused layer shards them (KV heads replicated at TP 4), and
    each rank computes its rows of the dequantized projection."""
    from vllm.model_executor.models.qwen3_dflash import _separate_qkv_proj

    torch.manual_seed(0)
    config = _mixed_precision_config("v_proj")
    sizes = {"q": Q_SIZE, "k": KV_SIZE, "v": KV_SIZE}
    checkpoint: list[tuple[str, torch.Tensor]] = []
    scales, dequantized = {}, {}
    for i, (shard, size) in enumerate(sizes.items()):
        weight = torch.randn(size, HIDDEN) * (i + 1)
        if shard == "v":
            scale = weight.abs().amax(dim=1) / FP8_MAX
            fp8 = _to_fp8(weight, scale[:, None])
            dequantized[shard] = fp8.float() * scale[:, None]
        else:
            scale = weight.abs().amax() / FP8_MAX
            fp8 = _to_fp8(weight, scale)
            dequantized[shard] = fp8.float() * scale
            checkpoint.append(("input_scale", torch.tensor(0.01 * (i + 1))))
            checkpoint[-1][1].shard_id = shard
        scales[shard] = scale
        for name, tensor in (("weight", fp8), ("weight_scale", scale)):
            tensor = tensor.clone()
            tensor.shard_id = shard
            checkpoint.append((name, tensor))

    x = torch.randn(5, HIDDEN, dtype=torch.bfloat16)
    q_rows = Q_SIZE // tp_size
    kv_rows = KV_SIZE // min(tp_size, NUM_KV_HEADS)
    for rank in range(tp_size):
        _fake_tp(monkeypatch, rank, tp_size)
        with set_default_torch_dtype(torch.bfloat16):
            qkv = _separate_qkv_proj(
                HIDDEN,
                HEAD_DIM,
                NUM_HEADS,
                NUM_KV_HEADS,
                bias=False,
                quant_config=config,
                prefix="model.layers.0.self_attn",
            )
        list(qkv.load_weights(checkpoint))

        kv_rank = rank // max(1, tp_size // NUM_KV_HEADS)
        rows = {
            "q": slice(rank * q_rows, (rank + 1) * q_rows),
            "k": slice(kv_rank * kv_rows, (kv_rank + 1) * kv_rows),
        }
        rows["v"] = rows["k"]
        # Each shard holds its own scales; v's per-channel ones are sharded.
        for i, shard in enumerate(("q", "k")):
            layer = getattr(qkv, f"{shard}_proj")
            assert layer.weight_scale.item() == scales[shard].item()
            assert layer.input_scale.item() == pytest.approx(0.01 * (i + 1))
        torch.testing.assert_close(
            qkv.v_proj.weight_scale.cpu(), scales["v"][rows["v"]].cpu()
        )

        for shard in qkv.shards(("q", "k", "v")):
            shard.quant_method.process_weights_after_loading(shard)
        expected = torch.cat(
            [x.float() @ dequantized[s][rows[s]].T for s in ("q", "k", "v")], dim=-1
        )
        out, _ = qkv(x)
        error = (out.float() - expected).norm() / expected.norm()
        assert error < 5e-2, (rank, error)
        kv = qkv.forward_shards(x, ("k", "v"))
        torch.testing.assert_close(kv, out[:, q_rows:], rtol=0, atol=0)
