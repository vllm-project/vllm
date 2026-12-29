# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import logging
from collections.abc import Callable
from typing import Any

import regex as re
import torch
from pydantic import TypeAdapter

from vllm.config import (
    CompilationConfig,
    CompilationMode,
    ModelConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.config.quantization import (
    QuantizationConfigArgs,
    QuantSpec,
    resolve_quantization_config,
)
from vllm.model_executor.layers.fused_moe import FusedMoEFactory, RoutedExperts
from vllm.model_executor.layers.quantization import get_quantization_config
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (  # noqa: E501
    CompressedTensorsConfig,
)
from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
from vllm.model_executor.model_loader.reload.meta import materialize_meta_tensor
from vllm.model_executor.model_loader.utils import process_weights_after_loading
from vllm.platforms import current_platform


def quant_spec(**kwargs: Any) -> QuantSpec:
    """Build a `QuantSpec` from user-facing names such as `"mxfp8"`."""
    return TypeAdapter(QuantSpec).validate_python(kwargs)


def quant_config_args(**kwargs: Any) -> QuantizationConfigArgs:
    """Build `QuantizationConfigArgs` from user-facing shorthand values."""
    return TypeAdapter(QuantizationConfigArgs).validate_python(kwargs)


def _limit_num_hidden_layers(
    model: torch.nn.Module, num_hidden_layers: int | None
) -> None:
    if num_hidden_layers is None:
        return

    original_load_weights = model.load_weights

    def should_load_weight(name: str) -> bool:
        layers_prefix = "layers."
        if name.startswith(layers_prefix):
            layer_name = name.removeprefix(layers_prefix)
        elif ".layers." in name:
            layer_name = name.split(".layers.", maxsplit=1)[1]
        else:
            return True

        layer_idx_str = layer_name.split(".", maxsplit=1)[0]
        if layer_idx_str.isdigit():
            return int(layer_idx_str) < num_hidden_layers
        return True

    def load_weights(weights):
        weights = (
            (name, weight) for name, weight in weights if should_load_weight(name)
        )
        return original_load_weights(weights)

    model.load_weights = load_weights


def load_model_without_vllm_runner(
    model_path: str,
    *,
    dtype: str | torch.dtype = "bfloat16",
    quantization: str | None = None,
    model_config_kwargs: dict[str, Any] | None = None,
    vllm_config_kwargs: dict[str, Any] | None = None,
    model_loader_cls: type = DefaultModelLoader,
) -> tuple[torch.nn.Module, VllmConfig]:
    """Instantiate a model, load weights, and process them for inference."""
    model_config = ModelConfig(
        model=model_path,
        dtype=dtype,
        quantization=quantization,
        **(model_config_kwargs or {}),
    )
    model_config.quantization_config = resolve_quantization_config(
        model_config.quantization, model_config.quantization_config
    )
    vllm_config_args = dict(vllm_config_kwargs or {})
    vllm_config_args.setdefault(
        "compilation_config", CompilationConfig(mode=CompilationMode.NONE)
    )
    vllm_config = VllmConfig(model_config=model_config, **vllm_config_args)
    hf_overrides = (model_config_kwargs or {}).get("hf_overrides") or {}
    text_config_overrides = hf_overrides.get("text_config") or {}
    num_hidden_layers = text_config_overrides.get(
        "num_hidden_layers", hf_overrides.get("num_hidden_layers")
    )

    with set_current_vllm_config(vllm_config):
        model_loader = model_loader_cls(vllm_config.load_config)
        if num_hidden_layers is not None:
            original_load_weights = model_loader.load_weights

            def load_weights(model, model_config):
                _limit_num_hidden_layers(model, num_hidden_layers)
                original_load_weights(model, model_config)

            model_loader.load_weights = load_weights
        model = model_loader.load_model(vllm_config, model_config)

    return model, vllm_config


def is_quant_method_supported(quant_method: str) -> bool:
    # Currently, quantization tests only run GPUs
    if current_platform.is_cpu():
        return False
    try:
        current_platform.verify_quantization(quant_method)
    except ValueError:
        return False
    if current_platform.is_xpu():
        return True
    capability = current_platform.get_device_capability()
    assert capability is not None

    min_capability = get_quantization_config(quant_method).get_min_capability()

    return capability.to_int() >= min_capability


def _test_online_quant_peak_mem_impl(
    quantization_kwargs,
    model_name,
    expected_model_memory_gib,
    vllm_runner,
    caplog_mp_spawn,
    monkeypatch,
) -> None:
    # Force spawn to ensure caplog_mp_spawn works consistently
    # (it relies on VLLM_LOGGING_CONFIG_PATH which spawn reads but fork ignores)
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

    with (
        caplog_mp_spawn(logging.DEBUG) as log_holder,
        vllm_runner(
            model_name,
            **quantization_kwargs,
            enforce_eager=True,
        ) as llm,
    ):
        outputs = llm.generate_greedy(["The future of AI is"], max_tokens=4)
        print(outputs[0][1])

    log_text = log_holder.text

    # Parse memory usage from captured logs
    model_memory_gib = None
    peak_memory_gib = None
    for line in log_text.splitlines():
        if model_memory_gib is None:
            match = re.search(r"Model loading took ([\d.]+) GiB memory", line)
            if match:
                model_memory_gib = float(match.group(1))
        if peak_memory_gib is None:
            match = re.search(
                r"Peak GPU memory after loading weights: ([\d.]+) GiB", line
            )
            if match:
                peak_memory_gib = float(match.group(1))

    assert model_memory_gib is not None, "Could not find model loading memory log"
    assert peak_memory_gib is not None, "Could not find peak memory log"
    print(f"GPU memory used after loading weights: {model_memory_gib} GiB")
    print(f"Peak GPU memory usage while loading weights: {peak_memory_gib} GiB")

    # Streaming quantization keeps each weight alive in both its original and
    # quantized form (bf16 or serialized weights, and fp8), one layer at a time, so
    # peak memory is slightly above the final model memory
    expected_peak_memory_gib = expected_model_memory_gib * 1.4

    assert model_memory_gib < expected_model_memory_gib, (
        f"{model_memory_gib=} higher than {expected_model_memory_gib}"
    )
    assert peak_memory_gib < expected_peak_memory_gib, (
        f"{peak_memory_gib=} higher than {expected_peak_memory_gib}"
    )


SIZE = 512  # of the layers below


def fill_weights(layer: torch.nn.Module, names: list[str] | None = None) -> None:
    """Stand in for the weight loader: materialize and fill with finite values."""
    for name, param in list(layer.named_parameters(recurse=False)):
        if names is not None and name not in names:
            continue
        if param.is_meta:
            param = materialize_meta_tensor(param)
            setattr(layer, name, param)
        if param.dtype == torch.uint8:  # packed FP4 values or E8M0 scales
            param.data.copy_(torch.randint(120, 130, param.shape))
        elif param.dtype.is_floating_point:
            param.data.copy_(torch.rand(param.shape) + 0.5)
        elif param.dtype in (torch.int8, torch.int32):  # INT8 or packed INT4
            param.data.copy_(torch.randint(-8, 8, param.shape))


def build_moe_layer(quant_config: QuantizationConfig | None, **kwargs):
    """A small MoE layer and its quant method, as a model builds them."""
    layer = FusedMoEFactory(
        num_experts=8,
        top_k=2,
        hidden_size=SIZE,
        intermediate_size=SIZE,
        params_dtype=torch.bfloat16,
        quant_config=quant_config,
        prefix="model.layers.0.mlp.experts",
        **kwargs,
    ).routed_experts
    return layer, layer.quant_method


def ct_config(fmt: str, group: str, group_size: int, input_activations: bool):
    """A compressed-tensors config for 4-bit float weights, and inputs if asked."""
    args = dict(num_bits=4, type="float", strategy=group, group_size=group_size)
    args |= dict(symmetric=True, dynamic=False)
    acts = args | dict(dynamic="local") if input_activations else None
    group_0 = dict(targets=["Linear"], weights=args, input_activations=acts)
    return CompressedTensorsConfig.from_config(
        dict(format=fmt, config_groups=dict(group_0=group_0), ignore=[])
    )


MODELOPT_NVFP4 = dict(is_checkpoint_nvfp4_serialized=True, kv_cache_quant_algo=None)
CT_NVFP4 = ("nvfp4-pack-quantized", "tensor_group", 16, True)
CT_MXFP4 = ("mxfp4-pack-quantized", "group", 32, False)


def kernel_tensors(layer: torch.nn.Module, method) -> dict[str, torch.Tensor]:
    """The tensors the kernel reads: the layer's and, for MoE, the experts
    object's and the quant config's."""
    holders: dict[str, object] = {"layer": layer}
    if isinstance(layer, RoutedExperts):
        config = method.moe_quant_config
        holders["experts"] = method.moe_kernel.fused_experts
        holders |= {
            f"config.{q}": getattr(config, q) for q in ("_a1", "_a2", "_w1", "_w2")
        }
    tensors = {f"layer.{n}": p for n, p in layer.named_parameters()}
    for holder_name, holder in holders.items():
        for attr, value in vars(holder).items():
            if isinstance(value, torch.Tensor) and value.numel():
                tensors[f"{holder_name}.{attr}"] = value
    return tensors


def same_bytes(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.shape == b.shape and torch.equal(
        a.reshape(-1).contiguous().view(torch.uint8),
        b.reshape(-1).contiguous().view(torch.uint8),
    )


def cold_start(build: Callable, vllm_config, seed: int):
    """Build, fill and post-process a layer, as a server start does."""
    # a second layer under the same name replaces the first one's registration
    vllm_config.compilation_config.static_forward_context.clear()
    with torch.device("cuda"):
        layer, method = build()
    names = [n for n, _ in layer.named_parameters(recurse=False)]
    torch.manual_seed(seed)
    fill_weights(layer)
    process_weights_after_loading(layer, vllm_config.model_config, torch.device("cuda"))
    return layer, method, names
