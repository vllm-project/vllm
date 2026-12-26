# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tactics and warm-up of FlashInfer's CuTe-DSL MoE experts.

Calls `flashinfer.fused_moe.cute_dsl_fused_moe`, whose tactic is picked per
token count in one of three ways:

- `--kernel-config.enable_flashinfer_autotune` on: FlashInfer's autotuner
  (`tactic=None`). The warm-up tunes every bucket a path serves, or loads this
  rank's picks from a file under the FlashInfer autotune cache.
- Off: the checked-in table in `flashinfer_cutedsl_configs/` for the problem
  shape and GPU. A call takes the smallest bucket holding its token
  count, or the largest.
- Off, with no table for the shape: FlashInfer's default tactic (`-1`).
"""

import contextlib
import contextvars
import functools
import json
import sys
import time
from collections.abc import Callable, Generator, Iterable
from pathlib import Path
from typing import Any

import regex as re
import torch

from vllm.config import get_current_vllm_config_or_none
from vllm.logger import init_logger
from vllm.model_executor.warmup.flashinfer_autotune_cache import (
    flashinfer_autotune_root,
)
from vllm.utils.flashinfer import autotune
from vllm.utils.platform_utils import get_device_name_as_file_name

logger = init_logger(__name__)

CONFIGS_DIR = Path(__file__).with_name("flashinfer_cutedsl_configs")

# FlashInfer's default swap-AB tactic, which its autotuner runs on a cache miss.
DEFAULT_TACTIC = -1

# Warmed-up problems: CuTe-DSL kernels are cached per process.
_WARMED: set[tuple] = set()

_CLC_OVERRIDE: contextvars.ContextVar[bool | None] = contextvars.ContextVar(
    "cute_dsl_moe_clc_override", default=None
)

_SM_COUNT: contextvars.ContextVar[int | None] = contextvars.ContextVar(
    "cute_dsl_moe_sm_count", default=None
)

# (sm_count, min_tokens, clc_min_tokens) of each green side stream the routed
# MoE overlap runs experts on, from `min_tokens` up, with the scheduler forced
# on from `clc_min_tokens` up (sys.maxsize for a None policy: never).
_GREEN_STREAMS: set[tuple[int, int, int]] = set()

# `clc_min_tokens` of each routed MoE overlap: below it, the overlap runs the
# experts with the scheduler forced off, on all SMs outside a green side stream
# (sys.maxsize for a None policy: at every size).
_OVERLAP_CLC_MIN_TOKENS: set[int] = set()


def register_green_stream(
    sm_count: int, min_tokens: int, clc_min_tokens: int | None
) -> None:
    """Make the warm-up also compile the kernels of a green side stream."""
    clc_min = sys.maxsize if clc_min_tokens is None else clc_min_tokens
    _GREEN_STREAMS.add((sm_count, min_tokens, clc_min))


def register_overlap(clc_min_tokens: int | None) -> None:
    """Make the warm-up also compile the dynamic-scheduler-off variants an
    overlap forces."""
    _OVERLAP_CLC_MIN_TOKENS.add(
        sys.maxsize if clc_min_tokens is None else clc_min_tokens
    )


@contextlib.contextmanager
def override_clc(mode: bool | None) -> Generator[None]:
    """Override the table's dynamic scheduler flag: `True` requests FlashInfer's
    dynamic scheduler, `False` forces the static one, and `None` keeps the
    table's own pick."""
    tok = _CLC_OVERRIDE.set(mode)
    try:
        yield
    finally:
        _CLC_OVERRIDE.reset(tok)


@contextlib.contextmanager
def override_sm_count(sm_count: int | None) -> Generator[None]:
    """Run the experts on `sm_count` SMs (a green context), or on all of them
    (`None`)."""
    tok = _SM_COUNT.set(sm_count)
    try:
        yield
    finally:
        _SM_COUNT.reset(tok)


def sm_count_kwargs() -> dict[str, int]:
    """`cute_dsl_fused_moe`'s `sm_count` under `override_sm_count`."""
    sm_count = _SM_COUNT.get()
    return {} if sm_count is None else {"sm_count": sm_count}


def autotune_enabled() -> bool:
    """Whether `kernel_config.enable_flashinfer_autotune` is on."""
    config = get_current_vllm_config_or_none()
    return config is not None and bool(config.kernel_config.enable_flashinfer_autotune)


def tuned_device_name() -> str:
    """The GPU name in tuned config files, which Grace and board variants share:
    `NVIDIA_B300` for `NVIDIA_GB300` and `NVIDIA_B300_SXM6_AC`."""
    name = get_device_name_as_file_name()
    return re.sub(r"^NVIDIA_G?(B[23]00)(_.*)?$", r"NVIDIA_\1", name)


def tactics_file_name(
    quant_mode: str, num_experts: int, top_k: int, hidden: int, intermediate: int
) -> str:
    return (
        f"E={num_experts},top_k={top_k},H={hidden},N={intermediate},"
        f"device_name={tuned_device_name()},dtype={quant_mode}.json"
    )


def _as_tuple(value: Any) -> Any:
    if isinstance(value, list):
        return tuple(_as_tuple(item) for item in value)
    return value


@functools.cache
def load_tactics(file_name: str) -> dict[int, tuple] | None:
    """The tactic per token bucket in `flashinfer_cutedsl_configs/<file_name>`."""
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
    supports_sm_count: bool = True,
) -> None:
    """Compile every kernel served in [min, max] tokens, tuning first (or
    loading the picks) when `tactics` is None."""
    green_streams = sorted(_GREEN_STREAMS) if supports_sm_count else []
    clc_off_max_tokens = max(
        [clc_off_max_tokens, *(m - 1 for m in _OVERLAP_CLC_MIN_TOKENS)]
    )
    warmed = (
        quant_mode,
        *key,
        min_tokens,
        max_tokens,
        tactics is None,
        clc_off_max_tokens,
        *green_streams,
    )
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
    previous = min_tokens - 1
    for bucket in buckets:
        for num_tokens in (previous + 1, bucket):
            with override_clc(None), override_sm_count(None):
                run(num_tokens)
                tactic = pick_tactic(tactics, num_tokens)
            if isinstance(tactic, tuple) and (
                not tactic[-1] or num_tokens <= clc_off_max_tokens
            ):
                with override_clc(not tactic[-1]), override_sm_count(None):
                    run(num_tokens)
        previous = bucket
    for sm_count, green_min, clc_min in green_streams:
        previous = min_tokens - 1
        for cut in sorted({*buckets, clc_min - 1}):
            if cut > max_tokens:
                break
            lo = max(previous + 1, green_min)
            for num_tokens in (lo, cut) if lo <= cut else ():
                with override_sm_count(sm_count), override_clc(num_tokens >= clc_min):
                    run(num_tokens)
            previous = max(previous, cut)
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
        / f"cutedsl_moe_{quant_mode}_{flashinfer_version}"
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
