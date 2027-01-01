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
`allow_partial_updates` (weight transfer config) checks only `fill_on_reload` ones,
and a linear or MoE layer the update left out whole keeps its runtime bytes
and skips PWAL; one left out in part raises.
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
from torch.nn.parameter import UninitializedParameter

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


def _check_update_complete(
    model: torch.nn.Module, model_config: ModelConfig, allow_partial: bool
) -> tuple[set[int], set[int]]:
    """Raise unless the update loaded every parameter cold start loaded, except
    tensors owned by another model and those level 2 sleep preserves.
    `load_weights` reports parameter names, whatever checkpoint names fed
    them (fused or per-expert); a tied parameter counts under either name.
    Returns the ids of the parameters a partial update sent and left out."""
    loaded = model.__dict__.pop("_loaded_params", None)
    required = model.__dict__.get("_required_params")
    if loaded is None or required is None:  # the model does not report loads
        return set(), set()
    if not required:  # dummy start: the first update sets what is required
        model._required_params = loaded
        return set(), set()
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
    left_out: set[int] = set()
    if allow_partial:
        # `begin` zero-filled these, so even a partial update must resend them
        left_out = {id(params[n]) for n in missing if n in params}
        missing = [n for n in missing if getattr(params.get(n), "fill_on_reload", 0)]
    if missing:
        raise RuntimeError(
            f"direct reload: the update did not load {len(missing)} parameters "
            f"cold start loaded (e.g. {missing[:8]}); every update must resend "
            "them, start a new full update"
        )
    return {id(p) for p in covered if isinstance(p, torch.Tensor)}, left_out


def _keep_left_out(
    model: torch.nn.Module, sent: set[int], left_out: set[int]
) -> set[int]:
    """Return the linear and MoE layers a partial update left out whole, with
    their tensors back in runtime layout, so that PWAL skips them."""
    from vllm.model_executor.layers.fused_moe.fused_moe_method_base import (
        FusedMoEMethodBase,
    )
    from vllm.model_executor.layers.linear import LinearMethodBase

    skip: set[int] = set()
    for name, module in model.named_modules():
        method = getattr(module, "quant_method", None)
        if not isinstance(method, (LinearMethodBase, FusedMoEMethodBase)):
            continue
        own = [p for p in module.parameters(recurse=False) if hasattr(p, "_ckpt")]
        if not any(id(p) in left_out for p in own):
            continue
        if any(id(p) in sent for p in own):
            raise NotImplementedError(
                f"direct reload: {name} got only some of its parameters; a "
                "partial update must send all of a layer's parameters or none"
            )
        for p in own:
            if (layout := p.__dict__.pop("_runtime_layout", None)) is not None:
                shape, stride, dtype, offset = layout
                p.data = storage_view(p.untyped_storage(), offset, shape, stride, dtype)
        skip.add(id(module))
    return skip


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


def record_checkpoint_layout(
    model: torch.nn.Module, *, from_meta: bool = False
) -> None:
    """Cold start, before post-load processing: remember each tensor's
    checkpoint layout and loader metadata, which tensors this model owns (those
    no other model recorded first), and which parameter names hold checkpoint
    tensors.

    With `from_meta=True`, records the pre-PWAL layout from a meta-initialized
    model before pre-processed peer weights are installed.
    Runs once; reloads reuse the cold-start record."""
    if hasattr(model, "_ckpt_param_names"):
        return
    reason: str | None = None
    if not from_meta and is_weights_pre_processed():
        reason = "pre-processed weights"  # already in runtime layout
    elif (reason := _module_refusal(model)) and envs.VLLM_RELOAD_MODE == "direct":
        raise RuntimeError(f"direct reload: {reason} is not supported")
    if reason:
        _log_layerwise(reason)
        return
    # what cold start loaded, every update must load again; after a dummy or
    # pre-processed start (load_weights did not run) the first update sets it
    model._required_params = (
        set() if from_meta else model.__dict__.pop("_loaded_params", None)
    )
    # a model owns the tensors it records first; `begin` refuses a shared one
    # (a target lm_head in a draft) whose post-load processing re-laid it out
    model._ckpt_owner = object()  # tags owned tensors (ids of freed ones recur)
    for _, t in loadable_tensors(model):
        if (
            not hasattr(t, "_ckpt")
            and not isinstance(t, UninitializedParameter)
            and (from_meta or not t.is_meta)
        ):
            attrs = _loader_attrs(t)
            storage = 0 if t.is_meta else t.untyped_storage().data_ptr()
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


def _loader_attrs(t: torch.Tensor) -> dict:
    return {k: t.__dict__[k] for k in _LOADER_ATTRS if k in t.__dict__}


def check_layerwise_layout_kept(model: torch.nn.Module) -> None:
    """Check the cold-start metadata without entering layerwise reload."""
    from .layerwise import LAYERWISE_INFO
    from .meta import SKIP_TENSORS
    from .types import WeightReloadValidator

    if reason := _module_refusal(model):
        raise RuntimeError(f"sparse load plan: unsupported {reason}")
    for prefix, layer in model.named_modules():
        if isinstance(layer, WeightReloadValidator):
            layer.validate_weight_reload()
        info = LAYERWISE_INFO.get(layer)
        if info is None:
            if layer is model or next(loadable_tensors(layer), None) is not None:
                raise RuntimeError(
                    f"sparse plan: missing layerwise reload metadata for {prefix!r}"
                )
            continue
        params, buffers = info.restore_metadata
        for registry, recorded, skipped in (
            (layer._parameters, params, SKIP_TENSORS),
            (layer._buffers, buffers, SKIP_TENSORS | layer._non_persistent_buffers_set),
        ):
            for name, tensor in registry.items():
                if tensor is not None and name not in recorded and name not in skipped:
                    raise RuntimeError(
                        "sparse plan: missing layerwise reload metadata "
                        f"for {prefix}.{name}"
                    )
            for name, before in recorded.items():
                live = registry.get(name)
                if (
                    not isinstance(live, torch.Tensor)
                    or _layout(live) != _layout(before)
                    or _loader_attrs(live) != _loader_attrs(before)
                ):
                    raise RuntimeError(
                        "sparse load plan: post-load processing changed the layout "
                        f"or loader attributes of {prefix}.{name}"
                    )


def check_checkpoint_layout_kept(model: torch.nn.Module) -> None:
    """Raise unless post-load processing kept every checkpoint tensor's
    parameter object, layout and loader attributes."""
    _check_params_kept(model)
    if views := _checkpoint_views(model):
        raise RuntimeError(
            f"sparse load plan: post-load processing changed the layout of "
            f"{len(views)} checkpoint tensors (e.g. their shape or strides)"
        )
    for name, t in loadable_tensors(model):
        if _owned(model, t) and _loader_attrs(t) != t._ckpt[2]:
            raise RuntimeError(
                f"sparse load plan: post-load processing changed the loader "
                f"attributes of {name!r}"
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
    for _, t in loadable_tensors(model):
        t.__dict__.pop("_runtime_layout", None)
    for t, view in views:
        t._runtime_layout = _layout(t)  # kept if the update leaves t out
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
    model: torch.nn.Module,
    model_config: ModelConfig,
    device: torch.device,
    allow_partial: bool = False,
) -> None:
    """Rerun cold-start post-load processing."""
    from vllm.model_executor.model_loader.utils import process_weights_after_loading

    if not model.__dict__.pop("_direct_reload_begun", False):
        # e.g. a retry after a failed finish, which may have processed some
        # modules already: only a new full update repairs the model
        raise RuntimeError(
            "direct reload: finish without a begin; start a new full update"
        )
    sent, left_out = _check_update_complete(model, model_config, allow_partial)
    if device.type != "cpu":
        torch.accelerator.synchronize()  # engines may write on other streams
    skip = _keep_left_out(model, sent, left_out)

    # One-shot "already processed" guards would make the rerun below a no-op
    # and leave the freshly written checkpoint layout in place. Only quant
    # methods' guards: other modules set it for other reasons.
    for module in model.modules():
        if isinstance(getattr(module, "quant_method", None), QuantizeMethodBase):
            module.__dict__.pop("_already_called_process_weights_after_loading", None)

    process_weights_after_loading(model, model_config, device, skip=skip)
