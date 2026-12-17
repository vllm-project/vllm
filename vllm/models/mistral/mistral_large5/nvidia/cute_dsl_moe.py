# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tactics and warm-up shared by ML5's CuTe-DSL routed experts (MXFP8 and W4A8).

Calls `flashinfer.fused_moe.cute_dsl_fused_moe`, whose tactic is picked per
token count in one of three ways:

- `--kernel-config.enable_flashinfer_autotune` on: FlashInfer's autotuner
  (`tactic=None`). The warm-up tunes every bucket a path serves, or loads this
  rank's picks from a file under the FlashInfer autotune cache.
- Off (ML5's default): the checked-in table in `cute_dsl_moe_configs/` for the
  problem shape and GPU. A call takes the smallest bucket holding its token
  count, or the largest.
- Off, with no table for the shape: FlashInfer's default tactic (`-1`).

Under `override_clc(True)` (routed MoE overlap while experts share the GPU
with the main stream), a table's tactic runs with the CLC scheduler on.
"""

import contextlib
import contextvars
import functools
import json
import os
import time
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Any

import torch

from vllm.config import get_current_vllm_config_or_none
from vllm.logger import init_logger
from vllm.model_executor.warmup.flashinfer_autotune_cache import (
    flashinfer_autotune_root,
)
from vllm.utils.flashinfer import autotune
from vllm.utils.platform_utils import get_device_name_as_file_name

logger = init_logger(__name__)

CONFIGS_DIR = Path(__file__).with_name("cute_dsl_moe_configs")

# FlashInfer's default swap-AB tactic, which its autotuner runs on a cache miss.
DEFAULT_TACTIC = -1

# Warmed-up problems: CuTe-DSL kernels are cached per process.
_WARMED: set[tuple] = set()

_FORCE_CLC: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "cute_dsl_moe_force_clc", default=False
)
_CLC_OVERRIDE: contextvars.ContextVar[bool | None] = contextvars.ContextVar(
    "cute_dsl_moe_clc_override", default=None
)


def autotune_enabled() -> bool:
    """Whether `kernel_config.enable_flashinfer_autotune` is on."""
    config = get_current_vllm_config_or_none()
    return config is not None and bool(config.kernel_config.enable_flashinfer_autotune)


def tactics_file_name(
    quant_mode: str, num_experts: int, top_k: int, hidden: int, intermediate: int
) -> str:
    device_name = get_device_name_as_file_name()
    return (
        f"E={num_experts},top_k={top_k},H={hidden},N={intermediate},"
        f"device_name={device_name},dtype={quant_mode}.json"
    )


def _as_tuple(value: Any) -> Any:
    if isinstance(value, list):
        return tuple(_as_tuple(item) for item in value)
    return value


@functools.cache
def load_tactics(file_name: str) -> dict[int, tuple] | None:
    """The tactic per token bucket in `cute_dsl_moe_configs/<file_name>`."""
    path = CONFIGS_DIR / file_name
    if not path.is_file():
        return None
    with path.open() as f:
        return {
            int(bucket): _as_tuple(tactic) for bucket, tactic in json.load(f).items()
        }


def select_tactics(
    quant_mode: str, num_experts: int, top_k: int, hidden: int, intermediate: int
) -> dict[int, tuple] | None:
    """None when FlashInfer's autotuner picks; otherwise the checked-in table,
    empty when there is none for this shape and GPU (default tactic)."""
    if autotune_enabled():
        return None
    file_name = tactics_file_name(quant_mode, num_experts, top_k, hidden, intermediate)
    tactics = load_tactics(file_name)
    if tactics is None:
        return {}
    logger.info_once(
        "CuTe-DSL %s MoE uses the tactics in %s.", quant_mode.upper(), file_name
    )
    return tactics


@contextlib.contextmanager
def override_clc(mode: bool | None) -> Iterator[None]:
    """Override the table's CLC scheduler flag: `True` forces CLC on, `False`
    forces CLC off, and `None` keeps the table's own pick."""
    tok_override = _CLC_OVERRIDE.set(mode)
    tok_force = _FORCE_CLC.set(mode is True)
    try:
        yield
    finally:
        _CLC_OVERRIDE.reset(tok_override)
        _FORCE_CLC.reset(tok_force)


@contextlib.contextmanager
def force_clc(on: bool) -> Iterator[None]:
    """Run the table's tactics with the CLC scheduler on, if `on`."""
    with override_clc(True if on else None):
        yield


def pick_tactic(tactics: dict[int, tuple] | None, num_tokens: int) -> Any:
    """The tactic for `num_tokens` (None: the autotuner picks)."""
    if tactics is None:
        return None
    if not tactics:
        return DEFAULT_TACTIC
    bucket = min((b for b in tactics if b >= num_tokens), default=max(tactics))
    tactic = tactics[bucket]
    clc = _CLC_OVERRIDE.get()
    if clc is not None:
        # (tile, gemm1, gemm2, cluster, use_clc)
        return (*tactic[:-1], clc)
    return tactic


def warm_up_cute_moe(
    quant_mode: str,
    key: tuple,
    run: Callable[[int], object],
    max_tokens: int,
    tactics: dict[int, tuple] | None,
    min_tokens: int = 1,
    boundaries: Iterable[int] = (),
    clc_off_max_tokens: int = 0,
) -> None:
    """Compile every kernel served in [min, max] tokens, tuning first (or
    loading the picks) when `tactics` is None."""
    warmed = (quant_mode, *key, min_tokens, max_tokens, tactics is None)
    if warmed in _WARMED:
        return
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            f"CuTe-DSL {quant_mode} MoE would compile for {key} during CUDA graph "
            "capture: no eager call (profile run) came first"
        )
    start = time.perf_counter()
    if tactics is None:
        from flashinfer.fused_moe.utils import get_hybrid_num_tokens_buckets

        buckets = list(get_hybrid_num_tokens_buckets(max_tokens))
        loaded = _tune(quant_mode, key, run, buckets, min_tokens)
        source = "loaded" if loaded else "tuned"
    else:
        buckets = sorted({*tactics, *boundaries, max_tokens})
        source = "pinned" if tactics else "default-tactic"
    buckets = [bucket for bucket in buckets if min_tokens <= bucket <= max_tokens]
    warm_all_clc_off = bool(
        os.environ.get("VLLM_MISTRAL_ROUTED_MOE_OVERLAP_CONFIG_DIR")
    )
    previous = min_tokens - 1
    for bucket in buckets:
        for num_tokens in (previous + 1, bucket):
            with override_clc(None):
                run(num_tokens)
                tactic = pick_tactic(tactics, num_tokens)
            if isinstance(tactic, tuple) and (
                not tactic[-1] or warm_all_clc_off or num_tokens <= clc_off_max_tokens
            ):
                with override_clc(not tactic[-1]):
                    run(num_tokens)
        previous = bucket
    torch.accelerator.synchronize()
    logger.info(
        "CuTe-DSL %s MoE warm-up: %s %d buckets in %.1f s",
        quant_mode.upper(),
        source,
        len(buckets),
        time.perf_counter() - start,
    )
    _WARMED.add(warmed)


def _tune(
    quant_mode: str,
    key: tuple,
    run: Callable[[int], object],
    buckets: list[int],
    min_tokens: int,
) -> bool:
    """Tune each bucket from `min_tokens` up, or load this rank's picks."""
    from flashinfer.version import __version__ as flashinfer_version

    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    cache = (
        flashinfer_autotune_root()
        / f"mistral_cute_moe_{quant_mode}_{flashinfer_version}"
        / "_".join(map(str, key))
        / f"rank{rank}.json"
    )
    loaded = cache.is_file()
    cache.parent.mkdir(parents=True, exist_ok=True)
    with autotune(True, cache=str(cache)):
        for bucket in buckets:
            if bucket >= min_tokens:
                with autotune(True, tuning_buckets=(bucket,)):
                    run(bucket)
    return loaded
