# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Utilities for selecting and loading models."""

import inspect
import time
import warnings
from contextlib import contextmanager, nullcontext
from typing import Any, assert_never

import torch
from torch import nn

import vllm.envs as envs
from vllm.config import (
    LoadConfig,
    ModelConfig,
    VllmConfig,
    replace,
    set_current_vllm_config,
)
from vllm.logger import init_logger
from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from vllm.model_executor.model_loader.reload import record_metadata_for_reloading
from vllm.model_executor.model_loader.weight_tying import maybe_retie_word_embeddings
from vllm.model_executor.model_loader.weight_utils import finalize_model_weights
from vllm.model_executor.models.interfaces import SupportsQuant
from vllm.model_executor.utils import (
    is_weights_pre_processed,
    weights_already_processed,
)
from vllm.platforms import current_platform
from vllm.preload.protocol import check_ipc_quant_support
from vllm.preload.utils import is_draft_model_cacheable
from vllm.tracing import instrument
from vllm.utils.mem_utils import format_gib, release_device_memory_under_pressure
from vllm.utils.platform_utils import is_pin_memory_available
from vllm.utils.torch_utils import (
    set_default_torch_dtype,
)

logger = init_logger(__name__)


def get_draft_load_config(vllm_config: VllmConfig) -> LoadConfig:
    """Get load config for the speculative draft model."""
    speculative_config = vllm_config.speculative_config
    if (
        speculative_config is not None
        and speculative_config.draft_load_config is not None
    ):
        return speculative_config.draft_load_config
    load_config = vllm_config.load_config
    if load_config is None or load_config.load_format not in (
        "ipc_cache",
        "model_share",
    ):
        return load_config
    kwargs = (
        # Route the draft to the daemon's draft group.
        {
            "model_loader_extra_config": {
                **load_config.model_loader_extra_config,
                "is_draft": True,
            }
        }
        if load_config.load_format == "ipc_cache"
        and is_draft_model_cacheable(speculative_config)
        # No daemon draft group for this method; load from disk instead of
        # hitting the target daemon with a mismatching fingerprint.
        else {"load_format": "auto", "model_loader_extra_config": {}}
    )
    return replace(load_config, **kwargs)


@instrument(span_name="Initialize model")
def initialize_model(
    vllm_config: VllmConfig,
    *,
    prefix: str = "",
    model_class: type[nn.Module] | None = None,
    model_config: ModelConfig | None = None,
) -> nn.Module:
    """Initialize a model with the given configurations."""
    if model_config is None:
        model_config = vllm_config.model_config
    if model_class is None:
        model_class, _ = get_model_architecture(model_config)

    from vllm.model_executor.models.expert_substitution import (
        as_expert_substitution_model,
    )
    from vllm.model_executor.models.utils import build_target_embed_for_drafter

    model_class = as_expert_substitution_model(model_class, model_config)

    if vllm_config.quant_config is not None:
        configure_quant_config(vllm_config.quant_config, model_class)

    signatures = inspect.signature(model_class.__init__)
    all_params = [param.name for param in signatures.parameters.values()]
    if "vllm_config" in all_params and "prefix" in all_params:
        # new-style model class
        with set_current_vllm_config(vllm_config, check_compile=True, prefix=prefix):
            model = model_class(vllm_config=vllm_config, prefix=prefix)
            build_target_embed_for_drafter(model, vllm_config, prefix)
            maybe_offload_embeddings(model, prefix)
            record_metadata_for_reloading(model)
            return model

    msg = (
        "vLLM model class should accept `vllm_config` and `prefix` as "
        "input arguments. Possibly you have an old-style model class"
        " registered from out of tree and it is used for new vLLM version. "
        "Check https://docs.vllm.ai/en/latest/design/arch_overview.html "
        "for the design and update the model class accordingly."
    )
    warnings.warn(msg, DeprecationWarning, stacklevel=2)

    logger.warning(
        "Trying to guess the arguments for old-style model class %s",
        model_class,
    )
    # try to be compatible with old-style model class
    kwargs: dict[str, Any] = {}
    if "prefix" in all_params:
        kwargs["prefix"] = prefix
    if "config" in all_params:
        kwargs["config"] = model_config.hf_config
    if "cache_config" in all_params:
        kwargs["cache_config"] = vllm_config.cache_config
    if "quant_config" in all_params:
        kwargs["quant_config"] = vllm_config.quant_config
    if "lora_config" in all_params:
        kwargs["lora_config"] = vllm_config.lora_config
    if "scheduler_config" in all_params:
        kwargs["scheduler_config"] = vllm_config.scheduler_config
    with set_current_vllm_config(vllm_config, check_compile=True, prefix=prefix):
        model = model_class(**kwargs)
        maybe_offload_embeddings(model, prefix)
        record_metadata_for_reloading(model)

    return model


def maybe_offload_embeddings(model: nn.Module, prefix: str) -> None:
    """Offload the input embeddings `cpu_offload_params` selects through UVA.

    Models build their embeddings directly, so `make_layers` never routes them
    through the offloader. Output heads are never offloaded; a selected table
    a registered head also reads (tied embeddings) is offloaded with a warning.
    """
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        ParallelLMHead,
        VocabParallelEmbedding,
    )
    from vllm.model_executor.offloader import UVAOffloader, get_offloader

    offloader = get_offloader()
    # The non-UVA fallback only onloads inside the module's own forward, which
    # a tied head bypasses.
    if not (
        isinstance(offloader, UVAOffloader)
        and offloader.uva_offloading
        and offloader.cpu_offload_params
    ):
        return

    def is_head(name: str, module: nn.Module) -> bool:
        return (
            isinstance(module, ParallelLMHead) or name.rpartition(".")[2] == "lm_head"
        )

    # Keep aliases: some models assign `lm_head = embed_tokens`.
    modules = list(model.named_modules(prefix=prefix, remove_duplicate=False))
    head_params = {p for n, m in modules if is_head(n, m) for p in m.parameters()}
    for name, module in modules:
        if not isinstance(module, VocabParallelEmbedding) or is_head(name, module):
            continue
        params = [
            p
            for n, p in module.named_parameters()
            if offloader.targets(f"{name}.{n}")
            and p.device.type not in ("cpu", "meta")
            and not getattr(p, "_vllm_is_uva_offloaded", False)
        ]
        if not params:
            continue
        size = sum(p.nbytes for p in params)
        remaining = offloader.cpu_offload_max_bytes - offloader.cpu_offload_bytes
        if size > remaining:
            # A table can be several GiB: never overshoot the budget with it.
            logger.warning(
                "Not offloading %s (%s): %s left in the CPU offload budget.",
                name,
                format_gib(size),
                format_gib(max(remaining, 0)),
            )
            continue
        offloader.wrap_modules((m for m in [module]), prefix=name)
        if any(
            p in head_params and getattr(p, "_vllm_is_uva_offloaded", False)
            for p in params
        ):
            logger.warning(
                "Offloaded %s is shared with the output head, which now reads "
                "it from CPU memory on every decode step.",
                name,
            )


def process_weights_after_loading(
    model: nn.Module, model_config: ModelConfig, target_device: torch.device
) -> None:
    """Post-process loaded weights into runtime format.

    Under `weights_already_processed` (weight cache IPC loader), quant
    methods skip tensor transforms and must declare
    `supports_pre_processed_weights`, otherwise this raises `RuntimeError`.
    """
    # Reclaim memory when an explicit lm_head has been
    # loaded, but it is identical to the input embeddings.
    from vllm.model_executor.layers.quantization.online.fp8 import OnlineLinearBase
    from vllm.model_executor.layers.quantization.online.moe_base import (
        OnlineMoEMethodBase,
    )
    from vllm.model_executor.model_loader.reload.direct import (
        direct_reload_enabled,
        record_checkpoint_layout,
    )

    maybe_retie_word_embeddings(model, model_config)

    if direct_reload_enabled():
        record_checkpoint_layout(model)  # cold start only; reloads reuse it

    ckpt_modules = model.__dict__.get("_ckpt_modules")
    for name, module in ckpt_modules.items() if ckpt_modules else model.named_modules():
        quant_method = getattr(module, "quant_method", None)
        if isinstance(quant_method, QuantizeMethodBase):
            if (
                is_weights_pre_processed()
                and not quant_method.supports_pre_processed_weights
            ):
                raise RuntimeError(
                    f"layer {name or '<root>'}: {type(quant_method).__name__} "
                    "does not support pre-processed weights"
                )
            # When quant methods need to process weights after loading
            # (for repacking, quantizing, etc), they typically expect parameters
            # to be on the global target device. This scope is for the
            # case where cpu offloading is used, where we will move the
            # parameters onto device for processing and back off after.
            # Methods that can process weights in place (e.g. PLE scale
            # validation) set requires_device_loading=False to skip this move.
            loading_context = (
                device_loading_context(module, target_device)
                if quant_method.requires_device_loading
                else nullcontext()
            )
            timing_context = (
                online_quantization_timing_context(module, quant_method)
                if isinstance(quant_method, (OnlineLinearBase, OnlineMoEMethodBase))
                else nullcontext()
            )
            with loading_context, timing_context:
                # Quantize the staged fused shared experts into their slots.
                shared_expert_loader = getattr(
                    module, "shared_expert_online_loader", None
                )
                if shared_expert_loader is not None:
                    shared_expert_loader.finalize(module)
                quant_method.process_weights_after_loading(module)
            # process_weights_after_loading may swap in freshly-created
            # Parameters (e.g. FP8 requantization), which are stamped with the
            # global rank in BasevLLMParameter.__init__. Re-reconcile their TP
            # state to the layer so a later weight reload / RL weight-refit
            # narrows replicated (disable_tp) weights at the correct offset.
            if hasattr(module, "update_param_tp_status"):
                module.update_param_tp_status()
            # Repacking transients above can leave large amounts of memory in
            # the caching allocator, which starves the OS on UMA devices.
            release_device_memory_under_pressure(target_device)

    finalize_model_weights(model, target_device)


@contextmanager
def device_loading_context(module: torch.nn.Module, target_device: torch.device | None):
    if target_device is None or target_device.type == "cpu":
        # If target is CPU, no need to move anything
        yield module
        return

    cpu_params: set[str] = set()
    uva_offloaded_parameters: list[str] = []

    # Store which parameters are on CPU and move them to the GPU
    for name, p in module.named_parameters():
        if p.device.type == "cpu":
            cpu_params.add(name)
            p.data = p.data.to(target_device)
        if getattr(p, "_vllm_is_uva_offloaded", False):
            uva_offloaded_parameters.append(name)
        # Parameters already on target device are not touched

    try:
        yield module

    finally:
        use_pin_memory = (
            is_pin_memory_available()
            and not envs.VLLM_WEIGHT_OFFLOADING_DISABLE_PIN_MEMORY
        )
        # Restore the CPU-resident parameters, ignoring new parameters.
        for name, p in module.named_parameters():
            if name in cpu_params:
                p.data = torch.empty_like(
                    p.data, device="cpu", pin_memory=use_pin_memory
                ).copy_(p.data)

            # parameter is UVA offloaded, but was replaced with a new device tensor
            # re-offload it to CPU using UVA
            if name in uva_offloaded_parameters and not getattr(
                p, "_vllm_is_uva_offloaded", False
            ):
                cpu_data = torch.empty_like(
                    p.data, device="cpu", pin_memory=use_pin_memory
                ).copy_(p.data)
                p.data = current_platform.get_accelerator_view_from_cpu_tensor(cpu_data)
                p._vllm_is_uva_offloaded = True


@contextmanager
def online_quantization_timing_context(
    layer: nn.Module, quant_method: QuantizeMethodBase
):
    """Accumulate online quantization processing time for `quant_method`."""
    from vllm.model_executor.layers.quantization.online.base import (
        OnlineQuantizationConfig,
    )
    from vllm.model_executor.layers.quantization.online.fp8 import OnlineLinearBase
    from vllm.model_executor.layers.quantization.online.moe_base import (
        OnlineMoEMethodBase,
    )

    assert isinstance(quant_method, (OnlineLinearBase, OnlineMoEMethodBase))
    quant_config = layer.quant_config
    online_quantization_config = (
        quant_config
        if quant_config is None or isinstance(quant_config, OnlineQuantizationConfig)
        else quant_config.online_quantization_config
    )
    # reload/layerwise.py's _layerwise_process calls this for experts_int8,
    # whose online MoE method has no OnlineQuantizationConfig, and for layers
    # built with an online method but no quant config (a drafter's own
    # quantized lm_head).
    if online_quantization_config is None:
        yield
        return
    assert isinstance(online_quantization_config, OnlineQuantizationConfig)

    start_time = time.perf_counter()
    try:
        yield
    finally:
        online_quantization_config.online_quantization_time += (
            time.perf_counter() - start_time
        )


_MODEL_ARCH_BY_HASH = dict[int, tuple[type[nn.Module], str]]()
"""Caches the outputs of `_get_model_architecture`."""


def _get_model_architecture(model_config: ModelConfig) -> tuple[type[nn.Module], str]:
    architectures = getattr(model_config.hf_config, "architectures", None) or []

    model_cls, arch = model_config.registry.resolve_model_cls(
        architectures,
        model_config=model_config,
    )

    if arch == model_config._get_transformers_backend_cls():
        assert model_config.model_impl != "vllm"
        if model_config.model_impl == "auto":
            logger.warning_once(
                "%s has no vLLM implementation, falling back to Transformers "
                "implementation. Some features may not be supported and "
                "performance may not be optimal.",
                arch,
            )

    return convert_model_cls(model_cls, model_config), arch


def convert_model_cls(
    model_cls: type[nn.Module], model_config: ModelConfig
) -> type[nn.Module]:
    from vllm.model_executor.models.adapters import as_embedding_model, as_seq_cls_model

    convert_type = model_config.convert_type
    if convert_type == "none":
        pass
    elif convert_type == "embed":
        logger.debug_once("Converting to embedding model.")
        model_cls = as_embedding_model(model_cls)
    elif convert_type == "classify":
        logger.debug_once("Converting to sequence classification model.")
        model_cls = as_seq_cls_model(model_cls)
    else:
        assert_never(convert_type)

    return model_cls


def get_model_architecture(model_config: ModelConfig) -> tuple[type[nn.Module], str]:
    key = hash(
        (
            model_config.model,
            model_config.convert_type,
            model_config.runner_type,
            model_config.trust_remote_code,
            model_config.model_impl,
            tuple(getattr(model_config.hf_config, "architectures", None) or []),
        )
    )
    if key in _MODEL_ARCH_BY_HASH:
        return _MODEL_ARCH_BY_HASH[key]

    model_cls_and_arch = _get_model_architecture(model_config)
    _MODEL_ARCH_BY_HASH[key] = model_cls_and_arch
    return model_cls_and_arch


def get_model_cls(model_config: ModelConfig) -> type[nn.Module]:
    return get_model_architecture(model_config)[0]


def get_architecture_class_name(model_config: ModelConfig) -> str:
    return get_model_architecture(model_config)[1]


def configure_quant_config(
    quant_config: QuantizationConfig, model_class: type[nn.Module]
):
    """Pass packed_modules_mapping by reference to quant_config so that
    quant_config can properly match fused modules

    Note that model attributes are passed by reference to quant_config,
    enabling them to be updated by model_class.__new__ (ex. chatglm, qwen)

    Once the `SupportsQuant` mixin has been added to all models, this
    function can be removed
    """
    if not issubclass(model_class, SupportsQuant):
        hf_to_vllm_mapper = getattr(model_class, "hf_to_vllm_mapper", None)
        packed_mapping = getattr(model_class, "packed_modules_mapping", None)

        # pass mappings by reference to quant_config
        if hf_to_vllm_mapper is not None:
            quant_config.apply_vllm_mapper(hf_to_vllm_mapper.get_rename_mapper())
        if packed_mapping is not None:
            quant_config.packed_modules_mapping = packed_mapping


def log_layer_backends(
    model: nn.Module, model_config: ModelConfig, load_failed: bool = False
) -> None:
    """Log the backends the layers of `model` selected. The individual
    selections are logged at DEBUG where they are made.

    The model runner calls this for each model it loads; the base loader only
    when loading fails, as the runner never receives that model."""
    from vllm.model_inspection import collect_layer_backends, format_layer_backends

    # Only a log: nothing here may fail the load, or mask a load error.
    try:
        backends = collect_layer_backends(model)
        if not backends:
            return
        # A draft model can share its class with the target: name the model.
        logger.info_once(
            "Backends selected for %s (%s)%s:\n%s",
            type(model).__name__,
            model_config.model,
            " before loading failed" if load_failed else "",
            format_layer_backends(backends),
            scope="global",
        )
    except Exception as e:
        logger.warning_once(
            "Could not summarize the backends selected for %s (%r). Set "
            "VLLM_LOGGING_LEVEL=DEBUG to log each selection.",
            type(model).__name__,
            e,
        )


def build_model_from_processed_weights(
    vllm_config: VllmConfig,
    model_config: ModelConfig,
    prefix: str,
    tensors: dict[str, torch.Tensor],
    manifest: dict[str, Any],
    aliases: dict[str, str],
    attrs: dict[str, Any],
    load_config: LoadConfig,
) -> nn.Module:
    """Build a model on meta and install already post-processed weights."""
    target_device, device_index = _load_device(load_config, vllm_config)
    with set_default_torch_dtype(model_config.dtype):
        with torch.device("meta"):
            model = initialize_model(
                vllm_config=vllm_config,
                model_config=model_config,
                prefix=prefix,
            )
        check_ipc_quant_support(model)
        _register_processed_tensors(model, tensors, manifest, aliases)
        # Flags that load_weights would have set (e.g. EAGLE ownership of
        # embed_tokens / lm_head); the source ran it, this process did not.
        for name, value in attrs.items():
            setattr(model, name, value)
        with weights_already_processed():
            _materialize_remaining_meta_tensors(
                model, torch.device(target_device.type, device_index)
            )
            process_weights_after_loading(model, model_config, target_device)
    return model.eval()


def _load_device(
    load_config: LoadConfig, vllm_config: VllmConfig
) -> tuple[torch.device, int]:
    device_config = vllm_config.device_config
    load_device = (
        device_config.device if load_config.device is None else load_config.device
    )
    target_device = torch.device(load_device)
    device_index = (
        target_device.index
        if target_device.index is not None
        else torch.accelerator.current_device_index()
    )
    return target_device, device_index


def _register_processed_tensors(
    model: nn.Module,
    tensors: dict[str, torch.Tensor],
    manifest: dict[str, Any],
    aliases: dict[str, str],
) -> None:
    """Replace the meta model's parameters and buffers, keeping ties."""
    # remove_duplicate=False keeps tied module aliases reachable by name:
    # a tied lm_head *is* the embedding module, so the deduplicated view
    # would not contain "lm_head" at all.
    modules = dict(model.named_modules(remove_duplicate=False))
    registered: dict[str, torch.Tensor] = {}

    def _register(name: str, tensor: torch.Tensor, is_param: bool) -> None:
        module_name, _, leaf = name.rpartition(".")
        module = modules.get(module_name)
        if module is None:
            raise RuntimeError(f"Cached tensor {name} has no matching module")
        module._parameters.pop(leaf, None)
        module._buffers.pop(leaf, None)
        if is_param:
            obj: torch.Tensor = (
                tensor
                if isinstance(tensor, nn.Parameter)
                else nn.Parameter(tensor, requires_grad=False)
            )
            module.register_parameter(leaf, obj)
        else:
            obj = tensor
            module.register_buffer(leaf, obj)
        registered[name] = obj

    for name, tensor in tensors.items():
        meta = manifest["tensors"][name]
        _register(name, tensor, meta["is_param"])
        if meta.get("retired"):
            registered[name].retired = True

    for alias_name, canonical_name in aliases.items():
        obj = registered.get(canonical_name)
        if obj is None:
            logger.warning(
                "Cached alias %s references missing canonical tensor %s",
                alias_name,
                canonical_name,
            )
            continue
        _register(alias_name, obj, isinstance(obj, nn.Parameter))


_MODULE_INTERNAL_DICT_KEYS = frozenset(
    {
        "_parameters",
        "_buffers",
        "_non_persistent_buffers_set",
        "_backward_pre_hooks",
        "_backward_hooks",
        "_is_full_backward_hook",
        "_forward_hooks",
        "_forward_hooks_with_kwargs",
        "_forward_hooks_always_called",
        "_forward_pre_hooks",
        "_forward_pre_hooks_with_kwargs",
        "_state_dict_hooks",
        "_state_dict_pre_hooks",
        "_load_state_dict_pre_hooks",
        "_load_state_dict_post_hooks",
        "_modules",
    }
)


def _materialize_meta_tensor(
    tensor: torch.Tensor,
    device: torch.device,
    memo: dict[int, torch.Tensor],
    keep_alive: list[object],
) -> torch.Tensor:
    key = id(tensor)
    materialized = memo.get(key)
    if materialized is None:
        keep_alive.append(tensor)
        materialized = torch.empty_like(tensor, device=device)
        memo[key] = materialized
    return materialized


def _materialize_attr_meta_tensors(
    value: Any,
    device: torch.device,
    memo: dict[int, torch.Tensor],
    keep_alive: list[object],
    visited_objs: set[int],
    depth: int = 0,
) -> tuple[Any, bool]:
    if isinstance(value, torch.Tensor):
        if not isinstance(value, nn.Parameter) and value.device.type == "meta":
            return _materialize_meta_tensor(value, device, memo, keep_alive), True
        return value, False
    if isinstance(value, (nn.Module, type, str, bytes, bytearray, int, float, bool)):
        return value, False
    if depth >= 3:
        return value, False
    if isinstance(value, list):
        obj_id = id(value)
        if obj_id in visited_objs:
            return value, False
        visited_objs.add(obj_id)
        keep_alive.append(value)
        changed = False
        for idx, item in enumerate(value):
            new_item, item_changed = _materialize_attr_meta_tensors(
                item, device, memo, keep_alive, visited_objs, depth + 1
            )
            if item_changed:
                value[idx] = new_item
                changed = True
        return value, changed
    if isinstance(value, tuple):
        items = []
        changed = False
        for item in value:
            new_item, item_changed = _materialize_attr_meta_tensors(
                item, device, memo, keep_alive, visited_objs, depth + 1
            )
            items.append(new_item)
            changed = changed or item_changed
        return (tuple(items) if changed else value), changed
    if hasattr(value, "__dict__"):
        obj_id = id(value)
        if obj_id in visited_objs:
            return value, False
        visited_objs.add(obj_id)
        keep_alive.append(value)
        for attr, sub_val in list(vars(value).items()):
            new_sub, sub_changed = _materialize_attr_meta_tensors(
                sub_val, device, memo, keep_alive, visited_objs, depth + 1
            )
            if sub_changed:
                setattr(value, attr, new_sub)
    return value, False


def _materialize_remaining_meta_tensors(model: nn.Module, device: torch.device) -> None:
    """Allocate tensors the daemon did not provide (left uninitialized),
    including non-registered module/helper workspace tensors created while
    initializing the model under `torch.device("meta")`."""
    memo: dict[int, torch.Tensor] = {}
    keep_alive: list[object] = []
    visited_objs: set[int] = set()
    for module_name, module in model.named_modules():
        for leaf, param in list(module._parameters.items()):
            if param is not None and param.device.type == "meta":
                logger.warning(
                    "Materializing empty parameter %s.%s missing from the weight cache",
                    module_name,
                    leaf,
                )
                module._parameters[leaf] = nn.Parameter(
                    _materialize_meta_tensor(param.data, device, memo, keep_alive),
                    requires_grad=False,
                )
        for leaf, buffer in list(module._buffers.items()):
            if buffer is not None and buffer.device.type == "meta":
                module._buffers[leaf] = _materialize_meta_tensor(
                    buffer, device, memo, keep_alive
                )
        for attr, val in list(module.__dict__.items()):
            if attr in _MODULE_INTERNAL_DICT_KEYS:
                continue
            new_val, changed = _materialize_attr_meta_tensors(
                val, device, memo, keep_alive, visited_objs
            )
            if changed:
                module.__dict__[attr] = new_val
