# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import logging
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
from vllm.model_executor.layers.quantization import get_quantization_config
from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
from vllm.model_executor.model_loader.reload.layerwise import (
    _get_original_loader,
    get_layerwise_info,
)
from vllm.model_executor.model_loader.reload.meta import materialize_meta_tensor
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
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


def materialize_requantization_source(layer: torch.nn.Module) -> None:
    """Materialize the serialized (meta) weights of an online MoE layer and drop its
    layerwise tracking, as the layerwise loader does once a layer is fully loaded,
    for tests that load or process the layer by hand."""
    for name, parameter in list(layer.named_parameters(recurse=False)):
        if parameter.is_meta:
            setattr(layer, name, materialize_meta_tensor(parameter))
            # Parameters created without a loader were wrapped around the default.
            original_loader = _get_original_loader(parameter)
            if original_loader is default_weight_loader:
                del layer._parameters[name].weight_loader
            else:
                layer._parameters[name].weight_loader = original_loader
    get_layerwise_info(layer).reset()
