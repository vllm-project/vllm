# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import gc
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from functools import partial
from typing import Any

import torch

import vllm.envs as envs
from vllm import _custom_ops as ops
from vllm.logger import init_logger
from vllm.model_executor.layers.quantization.online import fp8 as online_fp8
from vllm.model_executor.layers.quantization.online.nvfp4 import (
    _quantize_moe_weight_to_nvfp4,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import weight_amax
from vllm.model_executor.model_loader.weight_utils import default_weight_loader

logger = init_logger(__name__)


def _rename(arg: Any, old: str, new: str) -> Any:
    return arg.replace(old, new) if isinstance(arg, str) else arg


def _load_quantized(layer: torch.nn.Module, name: str, *scale_names: str):
    """Load `(values, *scales)` as a checkpoint of that layout is loaded."""
    load = getattr(getattr(layer, name), "weight_loader", default_weight_loader)
    layer.quantizes_on_load = True
    # which of these ran: cold start checks no load bypassed them
    loaded = layer.__dict__.setdefault("_quantized_on_load", {})
    loaded[name] = False

    def load_quantized(param, quantized, *args, **kwargs):
        loaded[name] = True
        values, *scales = quantized
        for scale_name, scale in zip(scale_names, scales):
            scale_param = getattr(layer, scale_name)
            # the MoE loader picks how to load a scale by its parameter name
            getattr(scale_param, "weight_loader", default_weight_loader)(
                scale_param,
                scale,
                *(_rename(a, name, scale_name) for a in args),
                **{k: _rename(v, name, scale_name) for k, v in kwargs.items()},
            )
        return load(param, values, *args, **kwargs)

    return load_quantized


def quantize_on_load(
    layer: torch.nn.Module, name: str, quantize: Callable, *scale_names: str
) -> None:
    """Make quantized `layer.<name>` load high-precision tensors via `quantize`."""
    load = _load_quantized(layer, name, *scale_names)

    def loader(param, loaded_weight, *args, **kwargs):
        weight = loaded_weight.to(param.device, layer.params_dtype).contiguous()
        return load(param, quantize(weight), *args, **kwargs)

    _install(layer, name, loader)


def _install(layer: torch.nn.Module, name: str, loader: Callable) -> None:
    getattr(layer, name).weight_loader = loader
    # a build that replaces it cannot quantize on load (`_unloadable_reason`)
    layer.__dict__.setdefault("_quantizing_loaders", {})[name] = loader


def _quantize_fp8_per_channel(weight: torch.Tensor) -> tuple:
    scale = online_fp8._fp8_channel_scale(weight_amax(weight, dim=-1, keepdim=True))
    return online_fp8._fp8_quant_per_channel(weight, scale), scale


def _nvfp4_on_load(layer: torch.nn.Module, method: Any) -> None:
    """w1 and w3 of an expert share one global scale: the first waits."""
    pending: dict[int, tuple[str, torch.Tensor, torch.Event]] = {}

    def loader(load, param, loaded_weight, weight_name, shard_id, expert_id, **kw):
        if layer._map_global_expert_id_to_local_expert_id(expert_id) == -1:
            return False
        weight = loaded_weight.to(param.device, layer.params_dtype, copy=True)
        shards = [(shard_id, weight)]
        if shard_id in ("w1", "w3") and layer.moe_config.is_act_and_mul:
            first = pending.pop(expert_id, None)
            if first is None or first[0] == shard_id:
                copied = torch.Event()
                copied.record()
                pending[expert_id] = (shard_id, weight, copied)
                return True
            first_id, first_weight, copied = first
            # held from another load, which may have run on another stream
            copied.wait()
            first_weight.record_stream(torch.accelerator.current_stream())
            shards.insert(0, (first_id, first_weight))
        stacked = torch.cat([w for _, w in shards])[None]
        values, scales, scale_2 = _quantize_moe_weight_to_nvfp4(stacked)
        n = len(shards)
        for (shard, _), v, s in zip(shards, values[0].chunk(n), scales[0].chunk(n)):
            ret = load(param, (v, s, scale_2), weight_name, shard, expert_id, **kw)
        return ret

    for p in ("w13_", "w2_"):
        names = (f"{p}weight", f"{p}weight_scale", f"{p}weight_scale_2")
        load = _load_quantized(layer, *names)
        _install(layer, names[0], partial(loader, load))

    process = method.process_weights_after_loading

    def process_weights_after_loading(layer: torch.nn.Module) -> None:
        if pending:
            experts = sorted(pending)
            pending.clear()
            raise RuntimeError(
                f"{layer.layer_name}: NVFP4 experts {experts} got only one of "
                "w1/w3; both must be loaded in the same update"
            )
        process(layer)

    method.process_weights_after_loading = process_weights_after_loading


_keep_online_methods: ContextVar[bool] = ContextVar(
    "keep_online_methods", default=False
)
_building: ContextVar[bool] = ContextVar("building_online_model", default=False)


@contextmanager
def keep_online_methods() -> Iterator[None]:
    """Build models with the online methods (layerwise reload), as on cold
    start without direct reload; the weight cache stores their layout."""
    token = _keep_online_methods.set(True)
    try:
        yield
    finally:
        _keep_online_methods.reset(token)


def keeps_online_methods() -> bool:
    return _keep_online_methods.get()


def building_model() -> bool:
    return _building.get()


class OnlineFallback(Exception):
    """A layer cannot quantize on load: the model keeps the online methods."""


def tries_checkpoint_methods(vllm_config: Any) -> bool:
    """Under `VLLM_RELOAD_MODE=auto`, whether this model's online layers try
    the pre-quantized methods that quantize on load (direct reload)."""
    from vllm.model_executor.layers.quantization.online.base import (
        OnlineQuantizationConfig,
    )
    from vllm.model_executor.model_loader.reload.direct import direct_reload_enabled

    return (
        envs.VLLM_RELOAD_MODE == "auto"
        # not a checkpoint's config that requantizes some layers online
        and isinstance(vllm_config.quant_config, OnlineQuantizationConfig)
        and not keeps_online_methods()
        and direct_reload_enabled()
        # EPLB's expert reload is layerwise
        and not vllm_config.parallel_config.enable_eplb
    )


def _unloadable_reason(model: torch.nn.Module) -> str | None:
    """Why a model with layers that quantize on load cannot reload directly:
    layerwise reload cannot run their loaders either."""
    from vllm.model_executor.model_loader.reload.direct import _module_refusal

    quantizing = [
        (name, module)
        for name, module in model.named_modules()
        if "_quantizing_loaders" in module.__dict__
    ]
    if not quantizing:
        return None
    for name, module in quantizing:
        for param, loader in module._quantizing_loaders.items():
            if getattr(getattr(module, param), "weight_loader", None) is not loader:
                return f"{name}.{param} replaces its quantizing loader"
    return _module_refusal(model)


def build_quantized_on_load(
    build: Callable[[], torch.nn.Module],
    vllm_config: Any,
    load: Callable[[torch.nn.Module], None] | None = None,
) -> torch.nn.Module:
    """Build and `load` a model. If a layer cannot quantize on load, or a load
    went around or failed in a quantizing loader, start again with the online
    methods everywhere (layerwise reload, as without direct reload)."""
    if _building.get() or not tries_checkpoint_methods(vllm_config):
        model = build()
        if load is not None:
            load(model)
        return model
    compilation = vllm_config.compilation_config
    layers = dict(compilation.static_forward_context)
    moe_layers = list(compilation.static_all_moe_layers)
    token = _building.set(True)
    try:
        model = build()
        if (reason := _unloadable_reason(model)) is None and load is not None:
            if not any("_quantizing_loaders" in m.__dict__ for m in model.modules()):
                load(model)  # nothing quantizes on load
            else:
                try:
                    load(model)
                    reason = _bypass_reason(model)
                except Exception as e:
                    reason = f"{type(e).__name__}: {e}"
    except OnlineFallback as e:
        reason = str(e)
    finally:
        _building.reset(token)
    if reason is None:
        return model
    # free the first build (reference cycles) before allocating the second
    model = None
    gc.collect()
    torch.accelerator.empty_cache()
    # the first build registered its layers
    compilation.static_forward_context.clear()
    compilation.static_forward_context.update(layers)
    compilation.static_all_moe_layers[:] = moe_layers
    logger.info_once(
        "Online quantization cannot quantize on load (%s): weight updates "
        "reload layerwise.",
        reason,
    )
    with keep_online_methods():
        model = build()
        if load is not None:
            load(model)
    return model


def _bypass_reason(model: torch.nn.Module) -> str | None:
    """Which quantizing loaders a real load (not a dummy start) did not run."""
    from vllm.model_executor.model_loader.reload.direct import bypassed_loaders

    if model.__dict__.get("_loaded_params", set()) == set():
        return None
    bypassed = bypassed_loaders(model)
    return f"{bypassed[:3]} loaded around their loaders" if bypassed else None


def checkpoint_method(layer: torch.nn.Module, spec: Any, default: Any) -> Any:
    """The pre-quantized checkpoint method that `spec` stands for, if any."""
    from compressed_tensors.quantization import QuantizationArgs

    import vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w8a8_fp8 as ct_fp8  # noqa: E501
    import vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w8a8_mxfp8 as ct_mxfp8  # noqa: E501
    from vllm.config.quantization import QuantSpec
    from vllm.model_executor.layers.fused_moe import RoutedExperts
    from vllm.model_executor.layers.linear import LinearBase
    from vllm.model_executor.layers.quantization import fp8, modelopt, mxfp4
    from vllm.model_executor.layers.quantization.utils import mxfp4_utils, mxfp8_utils
    from vllm.model_executor.layers.quantization.utils import quant_utils as qu
    from vllm.utils.deep_gemm import per_block_cast_to_fp8

    is_moe = isinstance(layer, RoutedExperts)
    moe: Any = getattr(layer, "moe_config", None)
    method: Any  # the checkpoint method of the matching pre-quantized scheme
    quantize: Callable[..., Any]
    if spec.activation != default or spec.hadamard_size is not None:
        return None
    if not (is_moe or isinstance(layer, LinearBase)):
        return None
    weight, ckpt = spec.weight, modelopt.CkptCtx()
    block = weight == qu.kFp8Static128BlockSym
    if weight in (qu.kFp8StaticTensorSym, qu.kFp8Static128BlockSym):
        cfg = fp8.Fp8Config(weight_block_size=[128, 128] if block else None)
        method = fp8.Fp8MoEMethod(cfg, layer) if is_moe else fp8.Fp8LinearMethod(cfg)
        quantize = per_block_cast_to_fp8 if block else ops.scaled_fp8_quant
    elif weight == qu.kFp8StaticChannelSym and is_moe:
        channel = QuantizationArgs(type="float", strategy="channel")
        token = QuantizationArgs(type="float", strategy="token", dynamic=True)
        method = ct_fp8.CompressedTensorsW8A8Fp8MoEMethod(channel, token, moe)
        quantize = _quantize_fp8_per_channel
    elif weight == qu.kFp8StaticChannelSym:
        token_spec = QuantSpec(weight=qu.kFp8StaticTokenSym, activation=spec.activation)
        method = modelopt.ModelOptLinearMethod(token_spec, ckpt)

        def quantize(w):  # its channel scales are 1-D
            values, scales = _quantize_fp8_per_channel(w)
            return values, scales.flatten()

    elif weight == qu.kMxfp8Static and is_moe:
        method = ct_mxfp8.CompressedTensorsW8A8Mxfp8MoEMethod(moe)
        quantize = mxfp8_utils.mxfp8_e4m3_quantize
    elif weight == qu.kMxfp8Static:
        mx_spec = QuantSpec(weight=qu.kMxfp8Static, activation=qu.kMxfp8Dynamic)
        method = modelopt.ModelOptLinearMethod(mx_spec, ckpt)
        quantize = mxfp8_utils.mxfp8_e4m3_quantize
    elif weight == qu.kMxfp4Static and is_moe:
        method = mxfp4.Mxfp4MoEMethod(moe, spec.activation)
        quantize = mxfp4_utils.mxfp4_quantize
    elif weight == qu.kNvfp4Static and is_moe:
        config = modelopt.ModelOptNvFp4Config(is_checkpoint_nvfp4_serialized=True)
        config.moe_activation_override = spec.activation
        method = modelopt.ModelOptNvFp4FusedMoE(config, moe)
    else:
        return None
    scale = "weight_scale_inv" if block else "weight_scale"
    create_weights = method.create_weights

    def create_weights_quantized_on_load(layer, *args, **kwargs):
        try:
            create_weights(layer, *args, **kwargs)
        except Exception as e:  # e.g. block FP8 shards, which the online method pads
            if not _building.get():
                raise
            raise OnlineFallback(str(e)) from e
        if weight == qu.kNvfp4Static:
            return _nvfp4_on_load(layer, method)
        for p in ("w13_", "w2_") if is_moe else ("",):
            quantize_on_load(layer, f"{p}weight", quantize, f"{p}{scale}")

    method.create_weights = create_weights_quantized_on_load  # type: ignore[method-assign]
    return method
