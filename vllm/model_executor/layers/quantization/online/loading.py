# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import copy
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from functools import partial
from typing import Any

import torch

from vllm import _custom_ops as ops
from vllm.model_executor.layers.quantization.online import fp8 as online_fp8
from vllm.model_executor.layers.quantization.online.nvfp4 import (
    _quantize_moe_weight_to_nvfp4,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import weight_amax
from vllm.model_executor.model_loader.weight_utils import default_weight_loader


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

    getattr(layer, name).weight_loader = loader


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
        getattr(layer, names[0]).weight_loader = partial(loader, load)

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


@contextmanager
def keep_online_methods() -> Iterator[None]:
    """Build with the online methods (layerwise reload): for model classes
    that load around their weight loaders, and the weight cache's layout."""
    token = _keep_online_methods.set(True)
    try:
        yield
    finally:
        _keep_online_methods.reset(token)


def keeps_online_methods() -> bool:
    return _keep_online_methods.get()


def has_checkpoint_counterpart(weight: Any, is_moe: bool) -> bool:
    """Whether `checkpoint_method` has a method for this weight key (shapes,
    activation and Hadamard aside); keep in sync with it."""
    from vllm.model_executor.layers.quantization.utils import quant_utils as qu

    both = (
        qu.kFp8StaticTensorSym,
        qu.kFp8Static128BlockSym,
        qu.kFp8StaticChannelSym,
        qu.kMxfp8Static,
    )
    return weight in both or (is_moe and weight in (qu.kMxfp4Static, qu.kNvfp4Static))


# configs with layers one head count wide (mamba heads, per-head attention gates)
_PER_HEAD_KEYS = (
    "mamba_num_heads",
    "mamba_n_heads",
    "n_mamba_heads",
    "mamba_d_state",
    "ssm_state_size",
    "use_head_wise_attn_gate",
    "gating",
)


def block_dims_fit(hf_config: Any, tp_size: int) -> bool:
    """Whether every `*intermediate_size`, the attention and GDN widths split into
    whole 128 blocks per TP shard, which the block FP8 checkpoint methods need.
    Absent widths are skipped; unreadable ones (not ints or int lists) do not fit."""
    get = partial(getattr, hf_config)
    try:
        heads, kv_heads = get("num_attention_heads", 0), get("num_key_value_heads", 0)
        head_dim = get("head_dim", None) or (heads and get("hidden_size") // heads)
        mlp = [v for k, v in vars(hf_config).items() if k.endswith("intermediate_size")]
        mlp.append(get("intermediate_size", 0))  # may be an attribute_map alias
        # GDN merges per-head b/a projections (linear_num_value_heads wide)
        gdn = get("linear_num_value_heads", 0)
        widths = [*mlp, heads * head_dim, kv_heads * head_dim, gdn]
        if tp_size > 1 and any(hasattr(hf_config, k) for k in _PER_HEAD_KEYS):
            return False  # mamba in_proj and per-head gates shard to heads / tp
        if (get("q_lora_rank", None) or 0) % 128:  # MLA's fused q/kv-a, not split
            return False
        flat = [x for w in widths for x in (w if isinstance(w, list) else [w])]
        return all(w % (128 * tp_size) == 0 for w in flat if w)
    except (AttributeError, TypeError, ValueError):
        return False


def _block_shapes_fit(layer: torch.nn.Module) -> bool:
    """Whether the block FP8 checkpoint linear method accepts this layer's shards."""
    from vllm.model_executor.layers.quantization.utils.fp8_utils import (
        validate_fp8_block_shape,
    )

    try:
        validate_fp8_block_shape(
            layer,
            layer.input_size,
            layer.output_size,
            # a replicated layer has not set its input partition yet
            getattr(layer, "input_size_per_partition", layer.input_size),
            layer.output_partition_sizes,
            [128, 128],
        )
    except ValueError:
        return False
    return True


def _moe_block_shapes_fit(moe: Any) -> bool:
    """Whether the block FP8 checkpoint MoE method accepts these experts' shards,
    refining or padding its blocks as it would."""
    from vllm.model_executor.layers.fused_moe.oracle.fp8 import (
        resolve_fp8_moe_weight_block_shape,
    )
    from vllm.model_executor.layers.quantization.utils.fp8_utils import (
        validate_fp8_block_shape_moe,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kFp8Dynamic128Sym,
    )

    trial = copy.copy(moe)  # padding the shards resizes the config
    try:
        _, refine = resolve_fp8_moe_weight_block_shape(
            trial, [128, 128], kFp8Dynamic128Sym, True
        )
        if refine is None:
            validate_fp8_block_shape_moe(
                trial.intermediate_size_per_partition, [128, 128]
            )
    except ValueError:
        return False
    return True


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
    if block and not (
        _moe_block_shapes_fit(moe) if is_moe else _block_shapes_fit(layer)
    ):
        return None  # the online method pads partial blocks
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
        method = modelopt.ModelOptLinearMethod(spec, ckpt)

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
        create_weights(layer, *args, **kwargs)
        if weight == qu.kNvfp4Static:
            return _nvfp4_on_load(layer, method)
        for p in ("w13_", "w2_") if is_moe else ("",):
            quantize_on_load(layer, f"{p}weight", quantize, f"{p}{scale}")

    method.create_weights = create_weights_quantized_on_load  # type: ignore[method-assign]
    return method
