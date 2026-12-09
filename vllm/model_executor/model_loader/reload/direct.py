# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Direct weight reload (`VLLM_RELOAD_MODE=direct`, or `auto` where it applies).

Cold start records each tensor's checkpoint layout before post-load processing
(PWAL). `begin` views re-laid-out tensors back to that layout on their
storage, the loaders write the checkpoint in place, and `finish` reruns PWAL,
which must keep addresses (captured CUDA graphs) and refill derived tensors.
Between `begin` and a successful `finish` the model must not run; there is
no rollback, the next full update repairs it.

Delivery contract: an update loads every parameter cold start loaded (as
`model.load_weights` reports it; after a dummy start, the first update sets
the record and is not checked itself), except tensors owned by another model
and those preserved by level 2 sleep (`--sleep-preserve-parameter-names`).
`finish` checks it before rerunning PWAL, which would otherwise reprocess the
kept runtime bytes of a parameter the update left out.
A parameter flagged `fill_on_reload` must also be delivered whole: `begin`
zero-fills each such tensor this model owns whole, as its checkpoint-layout
view (padding the loaders skip or fill, and a load plan skips loader fills);
a tensor shared with another model (draft and target) is zeroed only by its
owner's `begin`.
"""

import weakref
from collections.abc import Iterator
from fnmatch import fnmatchcase

import torch

import vllm.envs as envs
from vllm.config import ModelConfig, VllmConfig, get_current_vllm_config_or_none
from vllm.logger import init_logger
from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
from vllm.model_executor.utils import (
    is_weights_pre_processed,
    storage_view,
)

logger = init_logger(__name__)

__all__ = [
    "begin_direct_reload",
    "direct_reload_active",
    "direct_reload_enabled",
    "direct_reload_refusal",
    "finish_direct_reload",
    "loadable_tensors",
    "mark_loaded",
    "record_checkpoint_layout",
    "reloads_directly",
    "track_loaded_params",
]


# Loader metadata post-load processing may retag on a kept parameter (AWQ
# repacks along another dim); the checkpoint loaders shard with it.
_LOADER_ATTRS = (
    "_input_dim",
    "_output_dim",
    "_packed_dim",
    "_packed_factor",
    "_marlin_tile_size",
    "input_dim",
    "output_dim",
    "packed_dim",
    "packed_factor",
    "pack_factor",
)


def direct_reload_refusal(config: VllmConfig) -> str | None:
    """Why direct weight reload cannot update `config`'s model, if it cannot."""
    offload = config.offload_config
    if (
        offload.offload_backend != "auto"
        or offload.prefetch.offload_group_size > 0
        or offload.uva.cpu_offload_gb > 0
    ):
        # CPU/UVA offload gives parameters new storage on every post-load
        # processing; prefetch offload shares one buffer between layers
        return "weight offloading"
    model_config = config.model_config
    if model_config is not None and model_config.quantization == "torchao":
        # post-load processing swaps the weight for a tensor subclass parameter
        return "torchao quantization"
    spec = config.speculative_config
    if spec is not None and spec.draft_lm_head_quantization is not None:
        # after `begin` the draft's quantized lm_head is a view of the target
        # lm_head's storage: post-load processing would write it there
        return "draft_lm_head_quantization"
    return None


def direct_reload_enabled() -> bool:
    """Whether a model loaded now records its checkpoint layout to reload directly."""
    if envs.VLLM_RELOAD_MODE == "layerwise":
        return False
    if envs.VLLM_RELOAD_MODE == "auto":
        config = get_current_vllm_config_or_none()
        if config is None:
            return False
        reason: str | None
        if config.lora_config is not None:
            # a LoRA model's lm_head is not loaded again by every update
            reason = "LoRA"
        else:
            reason = direct_reload_refusal(config)
        if reason:
            _log_layerwise(reason)
            return False
    return True


def _log_layerwise(reason: str) -> None:
    logger.info_once(
        "Direct reload does not support %s: weight updates reload layerwise.",
        reason,
        scope="process",
    )


def reloads_directly(model: torch.nn.Module) -> bool:
    """Whether `model`'s updates reload directly: its cold start recorded a layout."""
    return hasattr(model, "_ckpt_param_names")


def direct_reload_active(model: torch.nn.Module) -> bool:
    """Whether `model` is between `begin_direct_reload` and its finish."""
    return getattr(model, "_direct_reload_begun", False)


def _layout(t: torch.Tensor) -> tuple:
    return tuple(t.shape), t.stride(), t.dtype, t.storage_offset()


def loadable_tensors(model: torch.nn.Module) -> Iterator[tuple[str, torch.Tensor]]:
    """Parameters and persistent buffers, each object once."""
    seen: set[int] = set()
    for module_name, module in model.named_modules():
        persistent = (
            (n, b)
            for n, b in module._buffers.items()
            if n not in module._non_persistent_buffers_set
        )
        for name, tensor in [*module._parameters.items(), *persistent]:
            if tensor is None or id(tensor) in seen:
                continue
            seen.add(id(tensor))
            yield (f"{module_name}.{name}" if module_name else name), tensor


def track_loaded_params(model: torch.nn.Module) -> None:
    """Collect the parameter names `model.load_weights` returns until the
    cold-start record or the reload's finish; `None` once a call returns
    `None` (the model does not report them: nothing is checked)."""
    load_weights = getattr(model, "load_weights", None)
    if load_weights is None:  # a bare module: nothing to check
        return
    if not getattr(load_weights, "_tracks_loads", False):

        def tracked(*args, **kwargs):
            loaded = load_weights(*args, **kwargs)
            names = model.__dict__.get("_loaded_params")
            if names is not None:
                if loaded is None:
                    model._loaded_params = None
                else:
                    names.update(loaded)
            return loaded

        tracked._tracks_loads = True  # type: ignore[attr-defined]
        model.load_weights = tracked
    model._loaded_params = set()


def mark_loaded(model: torch.nn.Module, name: str) -> None:
    """Report parameter `name` loaded without `load_weights` (written in
    place by a weight transfer engine)."""
    names = model.__dict__.get("_loaded_params")
    if names is not None:
        names.add(name)


def _check_update_complete(model: torch.nn.Module, model_config: ModelConfig) -> None:
    """Raise unless the update loaded every parameter cold start loaded, except
    tensors owned by another model and those level 2 sleep preserves.
    `load_weights` reports parameter names, whatever checkpoint names fed
    them (fused or per-expert); a tied parameter counts under either name."""
    loaded = model.__dict__.pop("_loaded_params", None)
    required = model.__dict__.get("_required_params")
    if loaded is None or required is None:  # the model does not report loads
        return
    if not required:  # dummy start: the first update sets what is required
        model._required_params = loaded
        return
    preserved = getattr(model_config, "sleep_preserve_parameter_names", ())
    params = dict(model.named_parameters(remove_duplicate=False))
    covered = {params.get(n, n) for n in loaded}
    # A drafter can adopt the target's embeddings and head after cold start.
    # Only a checkpoint tensor with a known, different owner is exempt.
    covered.update(
        p
        for p in params.values()
        if (ckpt := getattr(p, "_ckpt", None)) is not None
        and ckpt[0] is not model._ckpt_owner
    )
    missing = sorted(
        n
        for n in required
        if params.get(n, n) not in covered
        and not any(fnmatchcase(n, p) for p in preserved)
    )
    if missing:
        raise RuntimeError(
            f"direct reload: the update did not load {len(missing)} parameters "
            f"cold start loaded (e.g. {missing[:8]}); every update must resend "
            "them, start a new full update"
        )


def _module_refusal(model: torch.nn.Module) -> str | None:
    """Why the model's modules cannot reload directly, if they cannot."""
    from vllm.model_executor.layers.quantization.humming import (
        HummingLinearMethod,
        HummingMoEMethod,
    )
    from vllm.model_executor.layers.quantization.online.fp8 import OnlineLinearBase
    from vllm.model_executor.layers.quantization.online.moe_base import (
        OnlineMoEMethodBase,
    )

    for name, module in model.named_modules():
        method = getattr(module, "quant_method", None)
        # wrappers (input Hadamard) hold the real method as `quant_method`
        while isinstance(
            inner := getattr(method, "quant_method", None), QuantizeMethodBase
        ):
            method = inner
        # also without an online config (experts_int8); fused shared experts
        # quantize staging parameters that post-load processing deletes
        if isinstance(method, (OnlineLinearBase, OnlineMoEMethodBase)) or (
            getattr(module, "shared_expert_online_loader", None) is not None
        ):
            return f"online quantization ({name}: {type(method).__name__})"
        if isinstance(method, (HummingLinearMethod, HummingMoEMethod)):
            # its post-load processing runs once per quant method (a guard on
            # the method, not the module): a reload would keep checkpoint bytes
            return f"humming ({name})"
    return None


def _quantizing_loaders(model: torch.nn.Module) -> Iterator[tuple[str, dict]]:
    for name, module in model.named_modules():
        if ran := module.__dict__.get("_quantized_on_load"):
            yield name, ran


def bypassed_loaders(model: torch.nn.Module, preserved=()) -> list[str]:
    """Weights that quantize on load whose loader the last load did not run."""
    return [
        f"{name}.{param}"
        for name, ran in _quantizing_loaders(model)
        for param, done in ran.items()
        if not done and not any(fnmatchcase(f"{name}.{param}", p) for p in preserved)
    ]


_LAYERWISE_HINT = "; start the engine with VLLM_RELOAD_MODE=layerwise"


def _bypass_message(bypassed: list[str]) -> str:
    return (
        f"{bypassed[:3]} were not loaded through the weight loaders that "
        "quantize them online, so they hold no quantized values" + _LAYERWISE_HINT
    )


def check_reloadable(model: torch.nn.Module) -> None:
    """Raise if cold start found the model can reload neither directly nor
    layerwise (it still started, as without direct reload)."""
    if reason := model.__dict__.get("_unreloadable"):
        raise RuntimeError(f"weight update: {reason}")


def record_checkpoint_layout(model: torch.nn.Module) -> None:
    """Cold start, before post-load processing: remember each tensor's
    checkpoint layout and loader metadata, which tensors this model owns (those
    no other model recorded first), and which parameter names hold checkpoint
    tensors.
    Runs once; reloads reuse the cold-start record."""
    if hasattr(model, "_ckpt_param_names"):
        return
    from vllm.model_executor.layers.quantization.online.loading import (
        keeps_online_methods,
    )

    reason: str | None
    loaded = model.__dict__.get("_loaded_params", set())
    if is_weights_pre_processed():
        reason = "pre-processed weights"  # already in runtime layout
    elif keeps_online_methods():
        reason = "the weight cache"  # its daemon never reloads
    elif loaded != set() and (bypassed := bypassed_loaders(model)):  # not dummy
        # it would serve those values: known wrong, unlike a model that merely
        # cannot reload (it starts, its first update fails)
        raise RuntimeError(f"direct reload: {_bypass_message(bypassed)}")
    elif (reason := _module_refusal(model)) and envs.VLLM_RELOAD_MODE == "direct":
        raise RuntimeError(f"direct reload: {reason} is not supported")
    if reason and any(getattr(m, "quantizes_on_load", False) for m in model.modules()):
        # layerwise reload cannot run these loaders (they quantize on meta)
        model._unreloadable = (
            f"direct reload does not support {reason}, and layerwise reload "
            "cannot run the loaders that quantize other layers" + _LAYERWISE_HINT
        )
    if unreloadable := model.__dict__.get("_unreloadable"):
        logger.warning("%s", unreloadable)  # it serves, but cannot update
        return
    if reason:
        _log_layerwise(reason)
        return
    # what cold start loaded, every update must load again; after a dummy
    # start (nothing loaded) the first update sets it
    model._required_params = model.__dict__.pop("_loaded_params", None)
    # a model owns the tensors it records first; `begin` refuses a shared one
    # (a target lm_head in a draft) whose post-load processing re-laid it out
    model._ckpt_owner = object()  # tags owned tensors (ids of freed ones recur)
    for _, t in loadable_tensors(model):
        if not t.is_meta and not hasattr(t, "_ckpt"):
            attrs = {k: t.__dict__[k] for k in _LOADER_ATTRS if k in t.__dict__}
            storage = t.untyped_storage().data_ptr()
            t._ckpt = (model._ckpt_owner, _layout(t), attrs, storage)
    # every name, aliases included: post-load processing may replace either
    model._ckpt_param_names = frozenset(
        name
        for name, p in model.named_parameters(remove_duplicate=False)
        if hasattr(p, "_ckpt")
    )
    # reruns skip modules added after cold start (LoRA wrappers); weak, so
    # those dropped since (a drafter's own embed_tokens) are freed
    model._ckpt_modules = weakref.WeakValueDictionary(model.named_modules())


def _check_params_kept(model: torch.nn.Module) -> None:
    """Raise if post-load processing registered a new parameter under a
    checkpoint name: `begin` cannot view it back, and the loader would write
    checkpoint bytes into its runtime layout."""
    replaced = [
        name
        for name, p in model.named_parameters(remove_duplicate=False)
        if name in model._ckpt_param_names and not hasattr(p, "_ckpt")
    ]
    if replaced:
        raise RuntimeError(
            f"direct reload: post-load processing replaced the parameter object "
            f"of {len(replaced)} checkpoint tensors (e.g. {replaced[:3]}); keep "
            "it with `replace_parameter` / `retire_parameter` instead"
        )


def _owned(model: torch.nn.Module, t: torch.Tensor) -> bool:
    ckpt = getattr(t, "_ckpt", None)
    return ckpt is not None and ckpt[0] is model._ckpt_owner


def _checkpoint_views(
    model: torch.nn.Module,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """(tensor, view of its storage in its checkpoint layout) for every
    tensor post-load processing re-laid out; raises if a storage cannot
    hold its checkpoint layout."""
    views: list[tuple[torch.Tensor, torch.Tensor]] = []
    for name, t in loadable_tensors(model):
        ckpt = getattr(t, "_ckpt", None)
        if ckpt is None:
            continue  # no layout: created by post-load processing, derived
        if _layout(t) == ckpt[1]:
            continue
        if ckpt[0] is not model._ckpt_owner:
            # shared from another model (a target lm_head in a draft): this
            # finish would reprocess bytes a draft update does not resend
            raise RuntimeError(
                f"direct reload: {name} is shared from another model and its "
                "post-load processing changed its layout"
            )
        shape, stride, dtype, offset = ckpt[1]
        storage = t.untyped_storage()
        if storage.data_ptr() != ckpt[3]:  # moved, e.g. `set_` into a fused buffer
            offset = t.storage_offset()
        span = 0 if 0 in shape else 1 + sum((n - 1) * s for n, s in zip(shape, stride))
        need = (offset + span) * dtype.itemsize
        if need > storage.nbytes():
            raise RuntimeError(
                f"direct reload: {name} storage has {storage.nbytes()} bytes, "
                f"its checkpoint layout needs {need}"
            )
        views.append((t, storage_view(storage, offset, shape, stride, dtype)))
    return views


@torch.no_grad()
def begin_direct_reload(model: torch.nn.Module) -> None:
    """Make every tensor writable by its checkpoint weight loader.

    Everything that can refuse the reload is checked first and raises with
    the model untouched. Once this returns, the model holds checkpoint-layout
    bytes until a finish succeeds."""
    if not hasattr(model, "_ckpt_param_names"):
        raise RuntimeError("direct reload: no checkpoint layout was recorded")
    _check_params_kept(model)
    views = _checkpoint_views(model)

    # nothing above modified the model
    model._direct_reload_begun = True  # one finish per begin
    track_loaded_params(model)
    for _, ran in _quantizing_loaders(model):
        ran.update(dict.fromkeys(ran, False))
    for t, view in views:
        t.data = view  # no zeroing: the full sync rewrites the checkpoint region
    for _, t in loadable_tensors(model):
        if not _owned(model, t):
            continue
        for k in _LOADER_ATTRS:
            t.__dict__.pop(k, None)
        t.__dict__.update(t._ckpt[2])
        if getattr(t, "fill_on_reload", False):
            # Reset padding: loaders skip it or fill it, and a load plan skips
            # loader fills. Erases the checkpoint region too.
            t.data.zero_()
    logger.info(
        "direct reload: %d tensors viewed back to checkpoint layout", len(views)
    )


@torch.no_grad()
def finish_direct_reload(
    model: torch.nn.Module, model_config: ModelConfig, device: torch.device
) -> None:
    """Rerun cold-start post-load processing."""
    from vllm.model_executor.model_loader.utils import process_weights_after_loading

    if not model.__dict__.pop("_direct_reload_begun", False):
        # e.g. a retry after a failed finish, which may have processed some
        # modules already: only a new full update repairs the model
        raise RuntimeError(
            "direct reload: finish without a begin; start a new full update"
        )
    _check_update_complete(model, model_config)
    preserved = getattr(model_config, "sleep_preserve_parameter_names", ())
    if bypassed := bypassed_loaders(model, preserved):
        raise RuntimeError(f"direct reload: {_bypass_message(bypassed)}")
    if device.type != "cpu":
        torch.accelerator.synchronize()  # engines may write on other streams

    # One-shot "already processed" guards would make the rerun below a no-op
    # and leave the freshly written checkpoint layout in place. Only quant
    # methods' guards: other modules set it for other reasons.
    for module in model.modules():
        if isinstance(getattr(module, "quant_method", None), QuantizeMethodBase):
            module.__dict__.pop("_already_called_process_weights_after_loading", None)

    process_weights_after_loading(model, model_config, device)
