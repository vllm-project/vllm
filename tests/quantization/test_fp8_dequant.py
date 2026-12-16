# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Checkpoint weights that are stored in FP8 but run in BF16.

- `DequantLinearMethod` (GLM5-next MLA projections): the checkpoint's own
  FP8 `weight` and its block (2-D, or ModelOpt's 4-D) or per-tensor scale,
  dequantized after loading.
- The sparse-attention indexer: `wk` in the checkpoint's layout (block,
  per-channel or MX scales), `weights_proj` in BF16, fused into one BF16
  weight after loading.

Each checkpoint tensor loads on its own (any order, one per `load_weights`
call), and an update may send the weight whole in BF16 instead, without its
scale. Direct and layerwise reloads end with the bytes of a cold start, at the
cold-start addresses."""

import pytest
import torch

from tests.single_rank_group import SingleRankGroup, override_parallel_groups
from vllm.distributed.weight_transfer.base import ParamMeta
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.quantization.dequant_linear import (
    DequantLinearMethod,
)
from vllm.model_executor.layers.quantization.fp8 import Fp8Config
from vllm.model_executor.model_loader.reload import load_planned, plan_loads
from vllm.model_executor.model_loader.reload.layerwise import (
    record_metadata_for_reloading,
)
from vllm.model_executor.model_loader.reload.lifecycle import (
    finish_reload,
    maybe_rewrap_lora,
    maybe_unwrap_lora,
    start_reload,
)
from vllm.model_executor.model_loader.utils import process_weights_after_loading
from vllm.model_executor.utils import get_live_param
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import set_default_torch_dtype

pytestmark = [
    pytest.mark.skipif(
        not torch.cuda.is_available(), reason="FP8 linear kernels need a GPU"
    ),
    pytest.mark.skip_global_cleanup,
]

_DEVICE = torch.device("cuda")
# q_a / kv_a-like shards of unequal sizes; the last ends in a partial block
_OUT = [1280, 192]
# MLA checkpoint schemes and their scale's name: one scale per 128x128 block,
# per tensor (one per merged shard), or ModelOpt FP8_PB_WO's 128x128 blocks
# stored 4-D as [out_blocks, 1, in_blocks, 1]
_SCALE = {
    "block": "weight_scale_inv",
    "tensor": "weight_scale",
    "modelopt_block": "weight_scale",
}


@pytest.fixture
@override_parallel_groups(SingleRankGroup())
def model_config():
    from vllm.config import ModelConfig, VllmConfig, set_current_vllm_config

    config = ModelConfig(
        "facebook/opt-125m", dtype="bfloat16", skip_tokenizer_init=True
    )
    with set_current_vllm_config(VllmConfig(model_config=config)):
        yield config


def _block_fp8(rows: int, cols: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    weight = torch.randn(rows, cols, generator=gen).to(torch.float8_e4m3fn)
    scale = torch.rand(cdiv(rows, 128), cdiv(cols, 128), generator=gen) + 0.5
    return weight.to(_DEVICE), scale.to(_DEVICE)


def _dequant(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    rows, cols = weight.shape
    if scale.ndim == 4:  # ModelOpt's per-block layout
        scale = scale[:, 0, :, 0]
    if scale.ndim == 2:  # per block
        scale = scale.repeat_interleave(128, 0)[:rows]
        scale = scale.repeat_interleave(128, 1)[:, :cols]
    return (weight.float() * scale).to(torch.bfloat16)


def _ptrs(model: torch.nn.Module) -> dict[str, int]:
    return {n: p.data_ptr() for n, p in model.named_parameters()}


def _reload(model, ckpt, mode, model_config, monkeypatch, reverse=False):
    """Send every tensor in its own `load_weights` call, as RL updates do
    (`reverse`: weights before their scales)."""
    monkeypatch.setenv("VLLM_RELOAD_MODE", mode)
    start_reload(model)
    items = list(ckpt.items())
    for item in reversed(items) if reverse else items:
        model.load_weights([item])
    finish_reload(model, model_config, _DEVICE)


def _mla_quant_config(scheme: str):
    if scheme == "modelopt_block":  # e.g. nvidia/GLM-5.3-Flash-FP4-Local's MLA
        from vllm.model_executor.layers.quantization.modelopt import (
            ModelOptFp8Config,
        )

        return ModelOptFp8Config(
            quant_method="FP8_PB_WO",
            is_checkpoint_fp8_serialized=True,
            kv_cache_quant_method=None,
            exclude_modules=[],
        )
    return Fp8Config(weight_block_size=[128, 128] if scheme == "block" else None)


class _MlaModel(torch.nn.Module):
    """A fused (q_a / kv_a-like) and a row-parallel projection that an FP8
    checkpoint stores in FP8 and the model runs in BF16."""

    def __init__(self, scheme: str):
        super().__init__()
        config = _mla_quant_config(scheme)
        with _DEVICE:
            self.qkv_a = MergedColumnParallelLinear(
                256, _OUT, bias=False, params_dtype=torch.bfloat16, quant_config=config
            )
            self.o = RowParallelLinear(
                256, 128, bias=False, params_dtype=torch.bfloat16, quant_config=config
            )
        assert DequantLinearMethod.wrap(self.qkv_a)
        assert DequantLinearMethod.wrap(self.o)

    def load_weights(self, weights) -> None:
        for name, tensor in weights:
            layer, shard, param_name = name.split(".")
            param = getattr(getattr(self, layer), param_name)
            shard_ids = () if shard == "-" else (int(shard),)
            param.weight_loader(param, tensor, *shard_ids)


def _mla_checkpoint(seed: int, scheme: str) -> dict[str, torch.Tensor]:
    """`layer.shard.param` -> tensor, scales first."""
    ckpt = {}
    shards = [(f"qkv_a.{i}", rows) for i, rows in enumerate(_OUT)] + [("o.-", 128)]
    for i, (prefix, rows) in enumerate(shards):
        weight, scale = _block_fp8(rows, 256, seed * 10 + i)
        if scheme == "tensor":
            scale = scale[0, :1]
        elif scheme == "modelopt_block":
            scale = scale[:, None, :, None]
        ckpt[f"{prefix}.{_SCALE[scheme]}"] = scale
        ckpt[f"{prefix}.weight"] = weight
    return ckpt


def _scale_of(ckpt: dict[str, torch.Tensor], weight_name: str) -> torch.Tensor:
    prefix = weight_name.removesuffix(".weight")
    return next(
        ckpt[f"{prefix}.{s}"] for s in _SCALE.values() if f"{prefix}.{s}" in ckpt
    )


def _mla_expected(ckpt: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    def dq(prefix: str) -> torch.Tensor:
        name = f"{prefix}.weight"
        return _dequant(ckpt[name], _scale_of(ckpt, name))

    qkv_a = torch.cat([dq(f"qkv_a.{shard}") for shard in range(len(_OUT))])
    return {"qkv_a": qkv_a, "o": dq("o.-")}


def _as_bf16(ckpt: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """What an RL trainer sends instead: each weight dequantized, no scales."""
    return {
        name: _dequant(tensor, _scale_of(ckpt, name))
        for name, tensor in ckpt.items()
        if name.endswith(".weight")
    }


def _mla_cold_start(ckpt, scheme, model_config, scales_first=True) -> _MlaModel:
    model = _MlaModel(scheme)
    ptrs = _ptrs(model)
    record_metadata_for_reloading(model)
    items = list(ckpt.items())
    for item in items if scales_first else reversed(items):
        model.load_weights([item])
    process_weights_after_loading(model, model_config, _DEVICE)
    # dequantized in the loaded (BF16-sized) storage: no second allocation
    assert _ptrs(model) == ptrs
    return model


def _assert_mla(model: _MlaModel, expected: dict[str, torch.Tensor]) -> None:
    for name, weight in expected.items():
        layer = getattr(model, name)
        assert layer.weight.dtype == torch.bfloat16
        torch.testing.assert_close(layer.weight, weight, rtol=0, atol=0)
        for scale in _SCALE.values():
            assert get_live_param(layer, scale) is None  # retired
    x = torch.randn(3, 256, dtype=torch.bfloat16, device=_DEVICE)
    torch.testing.assert_close(model.o(x)[0], x @ expected["o"].t())


@pytest.mark.parametrize("scheme", list(_SCALE))
@pytest.mark.parametrize("scales_first", [True, False])
def test_mla_cold_start_separate_calls(model_config, scheme, scales_first):
    ckpt = _mla_checkpoint(0, scheme)
    model = _mla_cold_start(ckpt, scheme, model_config, scales_first)
    _assert_mla(model, _mla_expected(ckpt))


@pytest.mark.parametrize("scheme", list(_SCALE))
@pytest.mark.parametrize("mode", ["direct", "layerwise"])
def test_mla_reload_equals_cold_start(monkeypatch, model_config, scheme, mode):
    """Direct reload views the BF16 storage back to the FP8 checkpoint layout
    (a dtype and size change); layerwise reload restages the FP8 layer. Both
    dequantize the new tensors at the cold-start addresses. An update may
    send the weights in BF16 instead, without scales."""
    monkeypatch.setenv("VLLM_RELOAD_MODE", mode)
    model = _mla_cold_start(_mla_checkpoint(1, scheme), scheme, model_config)
    ptrs = _ptrs(model)
    for seed, bf16 in ((2, False), (3, True), (4, False)):
        new = _mla_checkpoint(seed, scheme)
        expected = _mla_expected(new)
        _reload(model, _as_bf16(new) if bf16 else new, mode, model_config, monkeypatch)
        _assert_mla(model, expected)
        assert _ptrs(model) == ptrs


@pytest.mark.parametrize("cold_bf16", [False, True])
def test_mla_planned_updates_in_another_dtype_fall_back(
    monkeypatch, model_config, cold_bf16
):
    """Updates in the other dtype than the cold start (BF16 to FP8 or back):
    the loader re-views the weight, which a reused plan cannot replay, so
    every weight falls back."""
    monkeypatch.setenv("VLLM_RELOAD_MODE", "direct")
    cold = _mla_checkpoint(1, "block")
    model = _mla_cold_start(
        _as_bf16(cold) if cold_bf16 else cold, "block", model_config
    )
    plan = None
    for seed in (2, 3):
        fp8 = _mla_checkpoint(seed, "block")
        new = fp8 if cold_bf16 else _as_bf16(fp8)
        start_reload(model)
        if plan is None:
            metas = [ParamMeta(n, t.dtype, tuple(t.shape)) for n, t in new.items()]
            plan = plan_loads(model, metas)
            for n in (n for n in new if n.endswith("weight")):
                assert plan.get_dest(n) is None, n
                if cold_bf16:  # an FP8 write fits in BF16 bytes: only the dtype rule
                    assert "a plan cannot replay" in plan.entries[n].reason, n
        load_planned(model, plan, list(new.items()))
        finish_reload(model, model_config, _DEVICE)
        _assert_mla(model, _mla_expected(fp8))


# Sparse-attention indexer: `wk` (128 rows) and `weights_proj` (64 rows).
_WK, _WP, _HIDDEN = 128, 64, 512
# `wk` layouts of published checkpoints
_LAYOUTS = ["bf16", "block", "block_e8m0", "channel", "mxfp8"]


def _quant_config(layout: str):
    if layout.startswith("block"):  # DeepSeek-V3.2, GLM-5.x FP8; e8m0: Hy4 MTP
        config = Fp8Config(weight_block_size=[128, 128])
        config.is_scale_e8m0 = layout == "block_e8m0"  # type: ignore[attr-defined]
        return config
    if layout == "channel":  # amd/GLM-5.2-Quark-MXFP4-AttnFP8
        from vllm.model_executor.layers.quantization.quark.quark import QuarkConfig

        fp8 = {"dtype": "fp8_e4m3", "qscheme": "per_channel"}
        tensors = {"weight": fp8 | {"is_dynamic": False}}
        tensors["input_tensors"] = fp8 | {"is_dynamic": True}
        return QuarkConfig(
            {
                "global_quant_config": tensors,
                "layer_type_quant_config": {},
                "exclude": [],
            }
        )
    if layout == "mxfp8":  # tencent/Hy4-preview-FP8 (ModelOpt MXFP8)
        from vllm.model_executor.layers.quantization.modelopt import (
            ModelOptMxFp8Config,
        )

        return ModelOptMxFp8Config(True, None, [])
    if layout == "online":  # a BF16 checkpoint quantized on load
        from vllm.config.quantization import QuantizationConfigArgs
        from vllm.model_executor.layers.quantization.online.base import (
            OnlineQuantizationConfig,
        )

        return OnlineQuantizationConfig(QuantizationConfigArgs(linear="fp8_per_tensor"))
    return None


class _IndexerModel(torch.nn.Module):
    def __init__(self, layout: str):
        super().__init__()
        from vllm.model_executor.layers.sparse_attn_indexer import (
            fuse_indexer_wk_weights_proj,
            init_indexer_wk_weights_proj,
        )

        self.indexer = torch.nn.Module()
        self.indexer.head_dim, self.indexer.n_head = _WK, _WP
        self.indexer.process_weights_after_loading = lambda: (
            fuse_indexer_wk_weights_proj(self.indexer)
        )
        # the model's dtype, as model construction sets it
        with set_default_torch_dtype(torch.bfloat16), _DEVICE:
            init_indexer_wk_weights_proj(
                self.indexer, _HIDDEN, _quant_config(layout), "layers.0.indexer"
            )

    def load_weights(self, weights) -> None:
        params = dict(self.named_parameters())
        for name, tensor in weights:
            param = params[f"indexer.{name}"]
            param.weight_loader(param, tensor)


def _wk_checkpoint(layout: str, gen: torch.Generator):
    """`wk` checkpoint tensors (scale first) and their dequantization."""
    if layout == "block":
        weight, scale = _block_fp8(_WK, _HIDDEN, int(gen.initial_seed()))
        return {"wk.weight_scale_inv": scale, "wk.weight": weight}, _dequant(
            weight, scale
        )
    weight = torch.randn(_WK, _HIDDEN, generator=gen)
    if layout == "bf16":
        weight = weight.to(torch.bfloat16).to(_DEVICE)
        return {"wk.weight": weight}, weight
    weight = weight.to(torch.float8_e4m3fn).to(_DEVICE)
    name = "wk.weight_scale_inv" if layout == "block_e8m0" else "wk.weight_scale"
    if layout == "channel":
        scale = torch.rand(_WK, generator=gen) + 0.5
        full = scale[:, None]
    else:  # E8M0 exponents 2^-2 .. 2^1, per 128x128 block or per 1x32 group
        rows, cols = (
            (1, _HIDDEN // 128) if layout == "block_e8m0" else (_WK, _HIDDEN // 32)
        )
        scale = torch.randint(125, 129, (rows, cols), generator=gen).to(torch.uint8)
        full = scale.view(torch.float8_e8m0fnu).float()
        full = full.repeat_interleave(_WK // rows, 0)
        full = full.repeat_interleave(_HIDDEN // cols, 1)
        if layout == "block_e8m0":  # the scale parameter's dtype
            scale = scale.view(torch.float8_e8m0fnu)
    expected = (weight.float() * full.to(_DEVICE)).to(torch.bfloat16)
    return {name: scale.to(_DEVICE), "wk.weight": weight}, expected


def _indexer_checkpoint(seed: int, layout: str):
    """Checkpoint tensors (scales first) and the fused BF16 weight."""
    gen = torch.Generator().manual_seed(seed)
    ckpt, wk = _wk_checkpoint(layout, gen)
    wp = torch.randn(_WP, _HIDDEN, generator=gen).to(torch.bfloat16).to(_DEVICE)
    ckpt["weights_proj.weight"] = wp
    return ckpt, torch.cat([wk, wp])


def _assert_parts_in_fused(indexer: torch.nn.Module) -> None:
    """Wk and weights_proj are views of the fused weight's rows, so filling
    it copies nothing."""
    from vllm.model_executor.layers.sparse_attn_indexer import (
        fuse_indexer_wk_weights_proj,
    )
    from vllm.model_executor.model_loader.reload.meta import CopyCounter

    fused = indexer.wk_weights_proj.weight
    assert indexer.wk.weight.data_ptr() == fused.data_ptr()
    assert indexer.weights_proj.weight.data_ptr() == fused[_WK:].data_ptr()
    with CopyCounter() as counter:
        fuse_indexer_wk_weights_proj(indexer)
    assert counter.copied_numel == 0


def _indexer_cold_start(ckpt, layout, model_config, scales_first=True):
    model = _IndexerModel(layout)
    record_metadata_for_reloading(model)
    items = list(ckpt.items())
    for item in items if scales_first else reversed(items):
        model.load_weights([item])
    process_weights_after_loading(model, model_config, _DEVICE)
    return model


@pytest.mark.parametrize("layout", _LAYOUTS)
@pytest.mark.parametrize("scales_first", [True, False])
def test_indexer_fused_weight(model_config, layout, scales_first):
    """Wk loads in each checkpoint layout with its scale in a separate call,
    and the fused weight equals the exact dequantization of the checkpoint."""
    ckpt, expected = _indexer_checkpoint(10, layout)
    model = _indexer_cold_start(ckpt, layout, model_config, scales_first)
    fused = model.indexer.wk_weights_proj
    torch.testing.assert_close(fused.weight, expected, rtol=0, atol=0)
    assert "weight" not in fused._parameters  # derived, not loaded
    _assert_parts_in_fused(model.indexer)
    x = torch.randn(3, _HIDDEN, dtype=torch.bfloat16, device=_DEVICE)
    torch.testing.assert_close(fused(x)[0], x @ expected.t())


@pytest.mark.parametrize(
    "layout,cold",
    [
        (lay, cold)
        for lay in _LAYOUTS
        for cold in ("fp8", "bf16")
        if lay != "bf16" or cold == "fp8"
    ],
)
@pytest.mark.parametrize("mode", ["direct", "layerwise"])
def test_indexer_reload_fp8_or_bf16(monkeypatch, model_config, layout, cold, mode):
    """Each load sends `wk` whole, either in the checkpoint's FP8 layout or
    in BF16 without a scale (as RL trainers do). Every reload ends with the
    dequantized weight in the fused rows, at the cold-start addresses."""
    monkeypatch.setenv("VLLM_RELOAD_MODE", mode)
    sent = [layout, "bf16", layout] if cold == "fp8" else ["bf16", layout, "bf16"]
    old, _ = _indexer_checkpoint(11, sent[0])
    model = _indexer_cold_start(old, layout, model_config)
    fused_ptr = model.indexer.wk_weights_proj.weight.data_ptr()
    ptrs = _ptrs(model)
    for seed, fmt in enumerate(sent[1:] * 2, start=12):
        new, expected = _indexer_checkpoint(seed, fmt)
        _reload(model, new, mode, model_config, monkeypatch, reverse=seed % 2 == 1)
        fused = model.indexer.wk_weights_proj.weight
        torch.testing.assert_close(fused, expected, rtol=0, atol=0)
        assert fused.data_ptr() == fused_ptr
        assert _ptrs(model) == ptrs
        _assert_parts_in_fused(model.indexer)


def _glm5_mla_params() -> dict:
    """Params of a GLM5-next MLA layer whose projections load a block-FP8
    checkpoint (see `bf16_linear`): only the names matter here."""
    prefix = "layers.3.self_attn"
    return {
        f"{prefix}.{target}.weight_scale_inv": None
        for target in ("fused_qkv_a_proj", "q_b_proj", "o_proj")
    }


@pytest.mark.parametrize("lora_wrapped", [False, True])
def test_glm5next_attn_loader_renames_weight_scale(model_config, lora_wrapped):
    """Quark-named scales reach the FP8 projection through LoRA and model prefixes."""
    from transformers import Glm5NextTextConfig

    from vllm.config.lora import LoRAConfig
    from vllm.lora.layers import MergedColumnParallelLinearWithLoRA
    from vllm.lora.utils import from_layer
    from vllm.models.glm5next.common.model import _mla_proj_checkpoint_tensor

    model = _MlaModel("block")
    if lora_wrapped:
        model.qkv_a = wrapper = from_layer(
            model.qkv_a,
            2,
            LoRAConfig(max_loras=2, max_lora_rank=8, lora_dtype=torch.bfloat16),
            ["q_a_proj", "kv_a_proj_with_mqa"],
        )
        assert isinstance(model.qkv_a, MergedColumnParallelLinearWithLoRA)
        maybe_unwrap_lora(model)
    projection = model.qkv_a
    prefix = "layers.3.self_attn"
    params = {
        f"language_model.model.{prefix}.fused_qkv_a_proj.{name}": param
        for name, param in projection.named_parameters()
    }
    config = Glm5NextTextConfig(kv_lora_rank=_OUT[1])
    checkpoint = _mla_checkpoint(53, "block")
    data_ptr = projection.weight.data_ptr()
    for shard, part in enumerate(("q_a_proj", "kv_a_proj_with_mqa")):
        for leaf in ("weight_scale_inv", "weight"):
            tensor = checkpoint[f"qkv_a.{shard}.{leaf}"]
            name, loaded = _mla_proj_checkpoint_tensor(
                f"{prefix}.{part}.{leaf.removesuffix('_inv')}",
                tensor,
                params,
                config,
                0,
            )
            assert name == f"{prefix}.{part}.{leaf}"
            assert loaded is tensor
            param = getattr(projection, leaf)
            param.weight_loader(param, loaded, shard)
    process_weights_after_loading(projection, model_config, _DEVICE)
    if lora_wrapped:
        maybe_rewrap_lora(model)
        assert model.qkv_a is wrapper
    torch.testing.assert_close(
        projection.weight, _mla_expected(checkpoint)["qkv_a"], rtol=0, atol=0
    )
    assert projection.weight.data_ptr() == data_ptr
    # a projection the model does not load from block-FP8 keeps its name
    scale = checkpoint["qkv_a.0.weight_scale_inv"]
    name, _ = _mla_proj_checkpoint_tensor(
        "layers.0.self_attn.o_proj.weight_scale", scale, {}, config, 0
    )
    assert name == "layers.0.self_attn.o_proj.weight_scale"


def test_glm5next_nope_kv_a_padding_block_scale():
    # NoPE checkpoints omit kv_a's RoPE rows: the weight gets zero rows and the
    # scale its extra blocks, each on its own (no weight/scale pairing).
    from transformers import Glm5NextTextConfig

    from vllm.models.glm5next.common.model import _mla_proj_checkpoint_tensor

    config = Glm5NextTextConfig(kv_lora_rank=512)
    prefix = "layers.3.self_attn.kv_a_proj_with_mqa"
    weight = torch.randn(512, 256).to(torch.float8_e4m3fn)
    _, padded = _mla_proj_checkpoint_tensor(
        f"{prefix}.weight", weight, _glm5_mla_params(), config, 64
    )
    assert padded.shape == (576, 256) and padded.dtype == torch.float8_e4m3fn
    assert torch.equal(padded[:512].view(torch.uint8), weight.view(torch.uint8))
    assert not padded[512:].float().any()
    scale = torch.rand(4, 2)
    # Fp8Config's `weight_scale_inv`, and Quark's `weight_scale` for a layer
    # built by QuarkConfig (its scale parameter keeps that name)
    for scale_name, params in (
        ("weight_scale_inv", _glm5_mla_params()),
        ("weight_scale", {}),
    ):
        name, padded = _mla_proj_checkpoint_tensor(
            f"{prefix}.{scale_name}", scale, params, config, 64
        )
        assert name == f"{prefix}.{scale_name}"
        assert padded.shape == (5, 2)  # ceil(576 / 128) blocks
        assert torch.equal(padded[:4], scale)


def test_indexer_wk_stays_bf16_under_online_quantization(model_config):
    """The fused GEMM runs in BF16, so online quantization must not round wk."""
    ckpt, expected = _indexer_checkpoint(10, "bf16")
    model = _indexer_cold_start(ckpt, "online", model_config)
    fused = model.indexer.wk_weights_proj.weight
    torch.testing.assert_close(fused, expected, rtol=0, atol=0)


def test_wrap_skips_online_quantized_layer(model_config):
    """An online-quantized FP8 weight quantizes the BF16 tensors it loads
    (`quantizes_on_load`): viewing it in the sent dtype would skip that."""
    with set_default_torch_dtype(torch.bfloat16), _DEVICE:
        layer = ReplicatedLinear(256, 128, bias=False, quant_config=Fp8Config())
    layer.quantizes_on_load = True
    assert not DequantLinearMethod.wrap(layer)


def test_layerwise_metadata_does_not_keep_layers_alive(model_config):
    """`wk`'s weight loader must not pin the layer through the layerwise
    reload metadata (a WeakKeyDictionary keyed by the layer)."""
    import gc
    import weakref

    model = _IndexerModel("block")
    record_metadata_for_reloading(model)
    wk = weakref.ref(model.indexer.wk)
    del model
    gc.collect()
    assert wk() is None


def test_indexer_fuse_allocates_weight_left_on_meta(model_config):
    """The weight cache IPC loader builds the model on the meta device and
    hands over parameters only: the fill allocates the fused weight."""
    ckpt, expected = _indexer_checkpoint(10, "block")
    model = _indexer_cold_start(ckpt, "block", model_config)
    indexer = model.indexer
    indexer.wk_weights_proj.weight = indexer.wk_weights_proj.weight.to("meta")
    indexer.process_weights_after_loading()
    fused = indexer.wk_weights_proj.weight
    assert fused.is_cuda
    torch.testing.assert_close(fused, expected, rtol=0, atol=0)
