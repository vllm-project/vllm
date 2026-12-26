# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FlashInfer kernel packages at vLLM functions marked `kernel_site`."""

import functools
import inspect
import os
import sys
from collections.abc import Callable
from types import FunctionType
from typing import TYPE_CHECKING, Any

from torch._subclasses.fake_tensor import is_fake
from torch.compiler import is_dynamo_compiling

from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)

_sites: set[str] = set()
# site -> (Definition, Solution, package digest) in the order selected
_routes: dict[str, list[tuple[dict[str, Any], Callable[..., Any], str]]] = {}


def kernel_site(fn: FunctionType) -> Callable[..., Any]:
    site = f"{fn.__module__}.{fn.__qualname__}"
    signature = inspect.signature(fn)
    _sites.add(site)

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        # Dynamo inlines this call where IR ops are not wrapped: it keeps `fn`.
        if (routes := _routes.get(site)) and not is_dynamo_compiling():
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            arguments = bound.arguments
            traced = any(map(is_fake, arguments.values()))
            if traced and not sys.modules["vllm.ir.op"]._ENABLE_TORCH_WRAP:
                return fn(*args, **kwargs)  # a fusion pass is tracing its pattern
            # If traced, the lowering pass compiles the choice made here into its graph.
            for definition, run, digest in routes:
                if not (reason := _misfit(definition, arguments)):
                    if traced and hasattr(run, "setup_inputs"):  # it keeps state
                        raise ValueError(
                            f"FlashInfer kernel package {digest[:12]} has a setup step "
                            f"and cannot be compiled into {site}."
                        )
                    result = run(**{n: arguments[n] for n in definition["inputs"]})
                    _count(site, "hit", traced)
                    return result
            _count(site, f"fallback_{reason}", traced)
        return fn(*args, **kwargs)

    return wrapper


def compile_factors() -> dict[str, list[str]]:
    """The routed package digests by site, for every compile cache key."""
    return {site: [digest for *_, digest in routes] for site, routes in _routes.items()}


def refuse_weight_rewrites(*features: str) -> None:
    packages = sys.modules.get("flashinfer.trace_apply.packages")
    if features and packages and (prepared := packages.setup_stats()):
        raise ValueError(
            f"FlashInfer kernel packages for {', '.join(sorted(prepared))} keep state "
            f"prepared from the weights, which {', '.join(features)} would rewrite."
        )


def activate(vllm_config: "VllmConfig") -> None:
    installed: list = []
    if os.environ.get("FLASHINFER_KERNEL_PACKAGES", "").strip():
        try:
            from flashinfer.trace_apply import installed_packages
        except ImportError:
            logger.warning(
                "Kernel packages at vLLM call sites need FlashInfer 0.7.7+; skipped."
            )
        else:
            # Listing binds each package in this process, so the refusal below
            # also sees the packages of a forked worker.
            installed = installed_packages()
        offload = vllm_config.offload_config
        features = {
            "sleep mode": vllm_config.model_config.enable_sleep_mode,
            "EPLB": vllm_config.parallel_config.enable_eplb,
            "weight transfer": vllm_config.weight_transfer_config is not None,
            "model share": vllm_config.load_config.load_format == "model_share",
            "CPU offload": offload.uva.cpu_offload_gb > 0
            or offload.prefetch.offload_group_size > 0,
        }
        refuse_weight_rewrites(*(name for name, on in features.items() if on))

    _routes.clear()
    for package, run in installed:
        definition = package.definition or {}
        tags = definition.get("tags")
        tags = map(str, tags if isinstance(tags, list) else ())
        site = next((t[7:] for t in tags if t.startswith("fi_api:")), "")
        if site in _sites and isinstance(definition.get("inputs"), dict):
            _routes.setdefault(site, []).append((definition, run, package.digest))
        elif site.startswith("vllm."):
            logger.warning(
                "FlashInfer kernel package %s not served at %s: no site or no inputs.",
                package.digest[:12],
                site,
            )
            continue
        logger.info_once(
            "FlashInfer kernel package %s: %s.",
            package.digest[:12],
            site or package.operation,
        )


def _misfit(definition: dict[str, Any], arguments: dict[str, Any]) -> str:
    inputs = definition["inputs"]
    axes = {
        name: axis.get("value")
        for name, axis in (definition.get("axes") or {}).items()
        if axis.get("type") == "const"
    }
    if definition.get("constraints") or axes.keys() & arguments.keys():
        return "constraints"  # not checked here, so never assumed to hold
    for name, spec in inputs.items():
        if (value := arguments.get(name)) is None:
            if spec.get("optional") and name in arguments:
                continue
            return f"missing_{name}"
        dtype = getattr(value, "dtype", None)  # a Python scalar has none
        if dtype and spec.get("dtype") not in (None, str(dtype).removeprefix("torch.")):
            return f"dtype_{name}"
        if not (shape := spec.get("shape")):
            continue
        if getattr(value, "ndim", None) != len(shape):
            return f"rank_{name}"
        for axis, size in zip(shape, value.shape):
            bound = axes.setdefault(axis, int(axis) if str(axis).isdigit() else size)
            # A pinned size is never compared with a symbolic one: a compiled
            # graph would keep that one answer for every shape it serves.
            if isinstance(bound, int) != isinstance(size, int) or bound != size:
                return f"axis_{axis}"
    extra = [
        n
        for n, v in arguments.items()
        if n not in inputs and n != "self" and v is not None
    ]
    return f"extra_{extra[0]}" if extra else ""


def _count(site: str, status: str, traced: bool) -> None:
    if traced:
        status = f"compiled_{status}"
    else:
        from flashinfer.trace_apply.apply import bump_stat

        bump_stat(site, status)
    logger.info_once("%s: FlashInfer kernel package %s.", site, status)
