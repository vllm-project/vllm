# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DFlash draft layers whose fused projections mix quantization formats."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn
from transformers import Qwen3Config

import vllm.model_executor.layers.linear as linear
import vllm.model_executor.parameter as parameter
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    QKVParallelLinear,
    UnquantizedLinearMethod,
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
    DFlashSeparateGateUpMLP,
    DFlashSeparateProjections,
    _needs_separate_projections,
    _separate_qkv_proj,
)
from vllm.model_executor.models.utils import AutoWeightsLoader, map_draft_quant_config
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_default_torch_dtype

HIDDEN, HEAD_DIM, NUM_HEADS, NUM_KV_HEADS, INTERMEDIATE = 64, 16, 8, 2, 96
# Checkpoint names of the fused projections' shards.
SHARDS = {
    shard: f"layers.0.{module}.{shard}"
    for module, shards in (
        ("self_attn", ("q_proj", "k_proj", "v_proj")),
        ("mlp", ("gate_proj", "up_proj")),
    )
    for shard in shards
}
Q8_0 = {
    "quant_algo": "Q8_0",
    "group_size": 32,
    "packing": "ggml",
    "block_payload_bytes": 34,
}
FP8_PER_CHANNEL = {"quant_algo": "FP8_PER_CHANNEL_PER_TOKEN"}


def _mixed_precision_config(
    recipes: dict[str, dict], start_layer_id: int = 0
) -> ModelOptMixedPrecisionConfig:
    """A MIXED_PRECISION config for checkpoint layer 0, mapped to runtime layer
    `start_layer_id` as the draft model maps it."""
    config = ModelOptMixedPrecisionConfig.from_config(
        {
            "quant_method": "modelopt",
            "quant_algo": "MIXED_PRECISION",
            "quantized_layers": recipes,
        }
    )
    assert isinstance(config, ModelOptMixedPrecisionConfig)
    map_draft_quant_config(
        config, DFlashQwen3Model.hf_to_vllm_mapper, "model", start_layer_id, 1
    )
    config.packed_modules_mapping = dict(Qwen3ForCausalLM.packed_modules_mapping)
    return config


def _recipes(**overrides: dict) -> dict[str, dict]:
    """FP8 for every q/k/v and gate/up shard of draft layer 0, with per-shard
    overrides."""
    return {
        name: overrides.get(shard, {"quant_algo": "FP8"})
        for shard, name in SHARDS.items()
    }


def _fake_tp(monkeypatch, rank: int = 0, size: int = 1) -> None:
    """Build linears as tensor-parallel rank `rank` of `size`."""
    for module in (qwen3_dflash, linear, parameter):
        monkeypatch.setattr(module, "get_tensor_model_parallel_rank", lambda: rank)
        monkeypatch.setattr(
            module, "get_tensor_model_parallel_world_size", lambda: size
        )


@pytest.mark.parametrize(
    "overrides, separate",
    [
        ({}, False),
        ({"v_proj": Q8_0}, True),
        ({"k_proj": {"quant_algo": "FP8", "group_size": 128}}, True),
        ({"up_proj": {"quant_algo": "NVFP4", "group_size": 16}}, True),
    ],
)
def test_needs_separate_projections_follows_shard_formats(overrides, separate):
    """Shard formats are resolved through the drafter's quant config mapping
    (checkpoint layer 0 is runtime layer 2 behind a two-layer target)."""
    config = _mixed_precision_config(_recipes(**overrides), start_layer_id=2)
    assert _needs_separate_projections(config, "model.layers.2") is separate
    # Other layers have no quantized shards, so nothing to split.
    assert not _needs_separate_projections(config, "model.layers.3")


def test_unquantized_layers_keep_fused_projections():
    assert not _needs_separate_projections(None, "model.layers.0")


def _qwen3_config() -> Qwen3Config:
    return Qwen3Config(
        hidden_size=HIDDEN,
        intermediate_size=INTERMEDIATE,
        num_attention_heads=NUM_HEADS,
        num_key_value_heads=NUM_KV_HEADS,
        head_dim=HEAD_DIM,
        num_hidden_layers=1,
        hidden_act="silu",
    )


@pytest.mark.parametrize("mixed", [False, True])
def test_decoder_layer_splits_mixed_projections(
    monkeypatch, default_vllm_config, mixed
):
    """The decoder layer builds its attention with separate q/k/v and its MLP
    with separate gate/up exactly when a fused projection mixes formats."""
    attention_kwargs = {}

    class RecordingAttention(nn.Module):
        def __init__(self, **kwargs):
            super().__init__()
            attention_kwargs.update(kwargs)

    monkeypatch.setattr(qwen3_dflash, "DFlashQwen3Attention", RecordingAttention)
    _fake_tp(monkeypatch)
    overrides = {"v_proj": FP8_PER_CHANNEL} if mixed else {}
    layer = DFlashQwen3DecoderLayer(
        default_vllm_config,
        config=_qwen3_config(),
        layer_idx=0,
        quant_config=_mixed_precision_config(_recipes(**overrides)),
        prefix="model.layers.0",
    )
    assert attention_kwargs["separate_projections"] is mixed
    assert type(layer.mlp) is (DFlashSeparateGateUpMLP if mixed else Qwen3MLP)
    assert layer.separate_projections is mixed


def test_mixed_shards_get_their_own_quant_method(monkeypatch, default_vllm_config):
    """q/k FP8 per-tensor and v FP8 per-channel cannot share a fused QKV
    linear; as separate linears, each shard gets its own method."""
    _fake_tp(monkeypatch)
    config = _mixed_precision_config(_recipes(v_proj=FP8_PER_CHANNEL))
    with pytest.raises(ValueError, match="Mixed quant_algo within fused layer"):
        QKVParallelLinear(
            HIDDEN,
            HEAD_DIM,
            NUM_HEADS,
            NUM_KV_HEADS,
            bias=False,
            quant_config=config,
            prefix="model.layers.0.self_attn.qkv_proj",
        )

    qkv = _separate_qkv_proj(
        HIDDEN,
        HEAD_DIM,
        NUM_HEADS,
        NUM_KV_HEADS,
        bias=False,
        quant_config=config,
        prefix="model.layers.0.self_attn",
    )
    mlp = DFlashSeparateGateUpMLP(
        HIDDEN, INTERMEDIATE, "silu", quant_config=config, prefix="model.layers.0.mlp"
    )
    expected = {
        qkv.q_proj: kFp8StaticTensorSym,
        qkv.k_proj: kFp8StaticTensorSym,
        qkv.v_proj: kFp8StaticChannelSym,
        mlp.gate_up_proj.gate_proj: kFp8StaticTensorSym,
        mlp.gate_up_proj.up_proj: kFp8StaticTensorSym,
    }
    for shard, weight_key in expected.items():
        assert isinstance(shard.quant_method, ModelOptLinearMethod), shard.prefix
        assert shard.quant_method.spec.weight == weight_key, shard.prefix
    # down_proj has no recipe.
    assert isinstance(mlp.down_proj.quant_method, UnquantizedLinearMethod)


def _with_shard_ids(
    tensors: dict[str | int, torch.Tensor],
) -> list[tuple[str, torch.Tensor]]:
    """Weights as the stacked mapping hands them to a fused projection."""
    weights = []
    for shard_id, tensor in tensors.items():
        tensor = tensor.clone()
        tensor.shard_id = shard_id
        weights.append(("weight", tensor))
    return weights


@pytest.mark.parametrize("tp_size", [1, 2, 4, 8])
def test_separate_qkv_shards_like_fused(monkeypatch, default_vllm_config, tp_size):
    """On every rank, the separate q/k/v linears hold the rows that
    `QKVParallelLinear` holds, including KV heads replicated across ranks."""
    torch.manual_seed(0)
    sizes = {"q": NUM_HEADS * HEAD_DIM, "k": NUM_KV_HEADS * HEAD_DIM}
    sizes["v"] = sizes["k"]
    checkpoint = {s: torch.randn(size, HIDDEN) for s, size in sizes.items()}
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
        list(split.load_weights(_with_shard_ids(checkpoint)))
        split_weight = torch.cat([p.weight for p in split.shards(("q", "k", "v"))])
        torch.testing.assert_close(split_weight, fused.weight, rtol=0, atol=0)


@pytest.mark.parametrize("tp_size", [1, 2, 4, 8])
def test_separate_gate_up_shards_like_fused(monkeypatch, default_vllm_config, tp_size):
    """On every rank, the separate gate/up linears hold the rows that
    `MergedColumnParallelLinear` holds."""
    torch.manual_seed(0)
    checkpoint = {i: torch.randn(INTERMEDIATE, HIDDEN) for i in range(2)}
    for rank in range(tp_size):
        _fake_tp(monkeypatch, rank, tp_size)
        fused = MergedColumnParallelLinear(
            HIDDEN, [INTERMEDIATE] * 2, bias=False, prefix="gate_up_proj"
        )
        split = DFlashSeparateGateUpMLP(HIDDEN, INTERMEDIATE, "silu", prefix="mlp")
        for shard_id, tensor in checkpoint.items():
            fused.weight.weight_loader(fused.weight, tensor, shard_id)
        list(split.gate_up_proj.load_weights(_with_shard_ids(checkpoint)))
        split_weight = torch.cat([p.weight for p in split.gate_up_proj.shards((0, 1))])
        torch.testing.assert_close(split_weight, fused.weight, rtol=0, atol=0)


def test_separate_projections_report_missing_tensors(monkeypatch, default_vllm_config):
    _fake_tp(monkeypatch)
    proj = _separate_qkv_proj(
        HIDDEN,
        HEAD_DIM,
        NUM_HEADS,
        NUM_KV_HEADS,
        bias=False,
        quant_config=None,
        prefix="model.layers.0.self_attn",
    )
    with pytest.raises(ValueError, match="shard id None"):
        list(proj.load_weights([("weight", torch.empty(0))]))
    # As the fused layer does, a checkpoint bias is skipped without one.
    ((_, bias),) = _with_shard_ids({"q": torch.ones(NUM_HEADS * HEAD_DIM)})
    assert list(proj.load_weights([("bias", bias)])) == []
    ((_, scale),) = _with_shard_ids({"k": torch.ones(())})
    with pytest.raises(
        ValueError, match=r"'input_scale' in 'model\.layers\.0\.self_attn\.k_proj'"
    ):
        list(proj.load_weights([("input_scale", scale)]))


@pytest.fixture
def on_device(default_vllm_config, dist_init):
    with torch.device(current_platform.device_type):
        yield


def _checkpoint() -> dict[str, torch.Tensor]:
    """A draft layer's checkpoint tensors, under their DFlash checkpoint names."""
    q_size, kv_size = NUM_HEADS * HEAD_DIM, NUM_KV_HEADS * HEAD_DIM
    sizes = {"q": q_size, "k": kv_size, "v": kv_size}
    tensors = {
        f"layers.0.self_attn.{s}_proj.weight": torch.randn(size, HIDDEN)
        for s, size in sizes.items()
    }
    for shard in ("gate_proj", "up_proj"):
        tensors[f"layers.0.mlp.{shard}.weight"] = torch.randn(INTERMEDIATE, HIDDEN)
    tensors["layers.0.mlp.down_proj.weight"] = torch.randn(HIDDEN, INTERMEDIATE)
    return tensors


def _draft_layer(separate: bool) -> nn.Module:
    # Only the projections: the attention itself is not under test.
    self_attn = nn.Module()
    if separate:
        self_attn.qkv_proj = _separate_qkv_proj(
            HIDDEN,
            HEAD_DIM,
            NUM_HEADS,
            NUM_KV_HEADS,
            bias=False,
            quant_config=None,
            prefix="layers.0.self_attn",
        )
    else:
        self_attn.qkv_proj = QKVParallelLinear(
            HIDDEN,
            HEAD_DIM,
            NUM_HEADS,
            NUM_KV_HEADS,
            bias=False,
            prefix="layers.0.self_attn.qkv_proj",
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
    """Stacked checkpoint weights reach the right shard linear, and the
    separate projections compute what the fused ones do, including the
    context K/V path's K/V-only projection."""
    torch.manual_seed(0)
    checkpoint = _checkpoint()
    models = {}
    for separate in (False, True):
        model = _draft_layer(separate)
        loaded = AutoWeightsLoader(model).load_weights(
            checkpoint.items(), mapper=DFlashQwen3Model.hf_to_vllm_mapper
        )
        assert loaded == {name for name, _ in model.named_parameters()}
        models[separate] = model

    fused, split = (models[s].layers[0] for s in (False, True))
    qkv = split.self_attn.qkv_proj
    assert isinstance(qkv, DFlashSeparateProjections)
    assert isinstance(split.mlp.gate_up_proj, DFlashSeparateProjections)
    for shard in ("q", "k", "v"):
        torch.testing.assert_close(
            getattr(qkv, f"{shard}_proj").weight,
            checkpoint[f"layers.0.self_attn.{shard}_proj.weight"],
            rtol=0,
            atol=0,
        )
    for shard in ("gate_proj", "up_proj"):
        torch.testing.assert_close(
            getattr(split.mlp.gate_up_proj, shard).weight,
            checkpoint[f"layers.0.mlp.{shard}.weight"],
            rtol=0,
            atol=0,
        )

    for module in (*models[False].modules(), *models[True].modules()):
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
    torch.testing.assert_close(kv, fused_qkv[:, NUM_HEADS * HEAD_DIM :], **tol)
    torch.testing.assert_close(split.mlp(x), fused.mlp(x), **tol)


def _context_kv_path(model: nn.Module) -> SimpleNamespace:
    """The state `DFlashQwen3Model`'s per-projection context K/V path reads,
    for a one-layer draft model whose projections have no fused K/V copy."""
    attn = model.layers[0].self_attn
    return SimpleNamespace(
        hidden_norm=nn.Identity(),
        _attn_layers=[],
        use_aux_hidden_state=False,
        _fused_kv_weight=None,
        _context_kv_proj=None,
        _context_qkv_projs=[attn.qkv_proj],
        _context_q_sizes=[NUM_HEADS * HEAD_DIM],
        _normalize_context_states=lambda states: states,
    )


@torch.inference_mode()
def test_context_kv_path_reads_only_kv_shards(on_device):
    """In a split layer the context K/V path lists, and runs, only the k and v
    linears, and its K/V match the fused layer's."""
    torch.manual_seed(0)
    checkpoint = _checkpoint()
    paths = {}
    for separate in (False, True):
        model = _draft_layer(separate)
        AutoWeightsLoader(model).load_weights(
            checkpoint.items(), mapper=DFlashQwen3Model.hf_to_vllm_mapper
        )
        for module in model.modules():
            if (method := getattr(module, "quant_method", None)) is not None:
                method.process_weights_after_loading(module)
        paths[separate] = _context_kv_path(model)

    fused, split = paths[False], paths[True]
    (qkv,) = split._context_qkv_projs
    modules = DFlashQwen3Model.context_kv_modules(split)
    assert modules[1:] == [qkv.k_proj, qkv.v_proj]
    assert DFlashQwen3Model.context_kv_modules(fused)[1:] == fused._context_qkv_projs

    num_ctx = 7
    states = torch.randn(num_ctx, HIDDEN)
    fused_kv, split_kv = (
        DFlashQwen3Model._project_context_kv_token_major(
            path, states, num_ctx, 1, NUM_KV_HEADS, HEAD_DIM
        )
        for path in (fused, split)
    )
    assert split_kv.shape == (num_ctx, 1, 2, NUM_KV_HEADS, HEAD_DIM)
    torch.testing.assert_close(split_kv, fused_kv, rtol=1e-3, atol=1e-3)


FP8_MAX = torch.finfo(torch.float8_e4m3fn).max


def _to_fp8(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return (weight / scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)


@pytest.mark.skipif(
    not (current_platform.is_cuda() and current_platform.has_device_capability(89)),
    reason="FP8 GEMMs need an SM89+ GPU",
)
@pytest.mark.parametrize("tp_size", [1, 2, 4])
@torch.inference_mode()
def test_separate_qkv_loads_quantized_shards(on_device, monkeypatch, tp_size):
    """FP8 shards with their own scales (q and k per-tensor, with different
    weight and input scales; v per-channel) load through the stacked mapping
    into their own linears, sharded as the fused layer shards them, and each
    rank computes its rows of the dequantized projection."""
    torch.manual_seed(0)
    config = _mixed_precision_config(_recipes(v_proj=FP8_PER_CHANNEL))
    sizes = {"q": NUM_HEADS * HEAD_DIM, "k": NUM_KV_HEADS * HEAD_DIM}
    sizes["v"] = sizes["k"]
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
    q_rows = sizes["q"] // tp_size
    kv_rows = sizes["k"] // min(tp_size, NUM_KV_HEADS)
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
