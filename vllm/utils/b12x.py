# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Accessors for the `b12x` package shipped with flashinfer-python."""

import importlib
import importlib.util
from collections.abc import Callable, Hashable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, fields, is_dataclass
from types import ModuleType
from typing import TYPE_CHECKING, Any

import torch

from vllm.platforms import current_platform

if TYPE_CHECKING:
    from vllm.config import VllmConfig

# Logical elements and encoded bytes per block.
B12X_BLOCK_CODECS = {"iq2_xs": (256, 74), "iq2_xxs": (256, 66), "q8_0": (32, 34)}
# PRQ dense recipe -> routed seed codec of `PackedSource(format="prq2")`.
B12X_PRQ_CODECS = {"prq1": "p1", "prq2": "p2", "prq3": "p3"}


@dataclass(frozen=True, slots=True)
class B12xWarmupUnit:
    name: str
    key: Hashable
    compile: Callable[[], None]


_HAS_B12X = importlib.util.find_spec("b12x") is not None


def _import_submodule(module_name: str) -> ModuleType | None:
    if not _HAS_B12X:
        return None
    try:
        return importlib.import_module(module_name)
    except (ImportError, ModuleNotFoundError):
        return None


_B12X_SUBMODULES = {
    module_name: _import_submodule(module_name)
    for module_name in (
        "b12x.attention.paged",
        "b12x.gemm.blockscaled",
        # TODO: Remove once B12X exposes the scale-swizzle API publicly.
        "b12x._lib.intrinsics",
        # TODO: Remove once B12X exposes program retention publicly.
        "b12x._lib.compile_plan",
        "b12x.gemm.mxfp8_linear",
        "b12x.gemm.tensor_fp8_linear",
        "b12x.moe.fused_moe",
        "b12x.preparation",
    )
}


def has_b12x() -> bool:
    """Return whether the b12x package is available."""
    return _HAS_B12X


def _get_submodule(module_name: str) -> ModuleType | None:
    return _B12X_SUBMODULES.get(module_name)


def get_b12x_blockscaled() -> ModuleType | None:
    return _get_submodule("b12x.gemm.blockscaled")


def get_b12x_intrinsics() -> ModuleType | None:
    return _get_submodule("b12x._lib.intrinsics")


def get_b12x_mxfp8_linear() -> ModuleType | None:
    return _get_submodule("b12x.gemm.mxfp8_linear")


def get_b12x_tensor_fp8_linear() -> ModuleType | None:
    return _get_submodule("b12x.gemm.tensor_fp8_linear")


def get_b12x_fused_moe() -> ModuleType | None:
    return _get_submodule("b12x.moe.fused_moe")


def get_b12x_preparation() -> ModuleType | None:
    return _get_submodule("b12x.preparation")


def get_b12x_paged_attention() -> ModuleType | None:
    return _get_submodule("b12x.attention.paged")


# Retention scopes of the B12X programs launched during CUDA graph capture.
_CUDAGRAPH_PROGRAMS: list[object] = []


@contextmanager
def retain_b12x_programs_for_cudagraphs() -> Iterator[None]:
    """Keep the B12X programs launched in this scope loaded for the process.

    B12X holds compiled programs weakly and their CUDA libraries are unloaded
    once a program is garbage collected, while captured CUDA graphs keep
    launching the kernels.
    """
    compile_plan = _get_submodule("b12x._lib.compile_plan")
    # FlashInfer ships B12X on every CUDA install and the retention scope hooks
    # Triton launches, so it is limited to SM12x, where B12X kernels run.
    if (
        compile_plan is None
        or not current_platform.is_cuda()
        or not current_platform.is_device_capability_family(120)
    ):
        yield
        return
    with compile_plan.retain_compiled_programs() as retained:
        yield
    _CUDAGRAPH_PROGRAMS.append(retained)


def b12x_warmup_token_counts(
    *,
    max_tokens: int,
    cudagraph_capture_sizes: Iterable[int] = (),
) -> tuple[int, ...]:
    # B12X deduplicates shapes that select the same internal kernel policy.
    # Keep the complete serving shape set here rather than duplicating its
    # policy-selection heuristics in vLLM.
    counts = {1}
    counts.update(int(size) for size in cudagraph_capture_sizes if int(size) > 0)
    if int(max_tokens) > 0:
        counts.add(int(max_tokens))
    return tuple(sorted(counts))


def b12x_plan_capacity(vllm_config: "VllmConfig") -> tuple[int, tuple[int, ...]]:
    """Return the largest row count the scheduler can send to a linear and the
    CUDA graph capture sizes below it. Planning these at load time keeps b12x
    from preparing an undeclared row count on first use after CUDA graph
    capture. On GB10 that crashed NVFP4 W4A16 Nemotron-3.5-Bolt; it does not
    reproduce with b12x alone yet, so there is no upstream issue to link."""
    scheduler = vllm_config.scheduler_config
    capture_sizes = vllm_config.compilation_config.cudagraph_capture_sizes or []
    capacity = max(
        scheduler.max_num_batched_tokens,
        scheduler.max_num_scheduled_tokens or 0,
        *capture_sizes,
    )
    return capacity, tuple(sorted({m for m in capture_sizes if 0 < m < capacity}))


def plan_b12x_blockscaled(
    api: ModuleType,
    vllm_config: "VllmConfig",
    query_fields: dict[str, Any],
    **plan_kwargs: Any,
) -> tuple[Any, Any]:
    """Plan a b12x blockscaled linear for every row count it can be called with.

    `query_fields` are the `BlockscaledQuery` fields other than `num_tokens`;
    `plan_kwargs` are passed to `plan_regimes`. Returns the query and its plan.
    """
    capacity, exact_m = b12x_plan_capacity(vllm_config)
    query = api.BlockscaledQuery(num_tokens=capacity, **query_fields)
    return query, api.plan_regimes(query, exact_m=exact_m, **plan_kwargs)


def _same_packed_layout(current: Any, replacement: Any) -> bool:
    if type(current) is not type(replacement):
        return False
    if isinstance(current, torch.Tensor):
        return (
            current.shape == replacement.shape
            and current.stride() == replacement.stride()
            and current.dtype == replacement.dtype
            and current.device == replacement.device
        )
    if is_dataclass(current):
        return all(
            _same_packed_layout(
                getattr(current, field.name),
                getattr(replacement, field.name),
            )
            for field in fields(current)
        )
    return bool(current == replacement)


def _copy_packed_tensors(current: Any, replacement: Any) -> None:
    if isinstance(current, torch.Tensor):
        current.copy_(replacement)
    elif is_dataclass(current):
        for field in fields(current):
            _copy_packed_tensors(
                getattr(current, field.name),
                getattr(replacement, field.name),
            )


@torch.no_grad()
def reuse_packed_weight_storage(current: Any, replacement: Any) -> Any:
    """Reuse packed tensor addresses when a compatible weight is reloaded."""
    if current is None or not _same_packed_layout(current, replacement):
        return replacement
    _copy_packed_tensors(current, replacement)
    return current
