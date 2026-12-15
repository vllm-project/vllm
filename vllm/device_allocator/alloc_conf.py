# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Helpers for reading and editing PyTorch's allocator configuration.

Torch's allocator config is parsed as a whole: `parseArgs` resets several
options that are not explicitly present in the string it is handed. Writing a
single field therefore silently drops the rest of the user's configuration,
for the remainder of the process:

    >>> # PYTORCH_ALLOC_CONF=expandable_segments:True,max_split_size_mb:512
    >>> torch._C._accelerator_setAllocatorSettings("expandable_segments:False")
    >>> # max_split_size is now SIZE_MAX, not 512 MiB -- and writing
    >>> # "expandable_segments:True" back does not bring it home either.

So anything that wants to toggle one option has to read the current config,
flip just that field, and write the whole string back.
"""

import os
from collections.abc import Generator
from contextlib import contextmanager

import torch

# Checked in torch's own precedence order: the accelerator-agnostic variable
# wins, then the CUDA one, then the HIP one (which is what ROCm users set).
ALLOC_CONF_ENV_VARS = (
    "PYTORCH_ALLOC_CONF",
    "PYTORCH_CUDA_ALLOC_CONF",
    "PYTORCH_HIP_ALLOC_CONF",
)

EXPANDABLE_SEGMENTS = "expandable_segments"
LARGE_SEGMENT_SIZE = "large_segment_size_mb"


def alloc_conf_from_env(
    environ: "os._Environ[str] | dict[str, str] | None" = None,
) -> str:
    """The allocator config string the process was started with, if any."""
    env = os.environ if environ is None else environ
    for name in ALLOC_CONF_ENV_VARS:
        conf = env.get(name)
        if conf:
            return conf
    return ""


def live_alloc_conf() -> str | None:
    """The allocator config string currently in effect, or `None`.

    Read from the live allocator rather than the environment, so that a
    *runtime* write by another component is visible.
    """
    try:
        settings = torch.cuda.memory._snapshot().get("allocator_settings")
        if settings is not None:
            for name in ALLOC_CONF_ENV_VARS:
                conf = settings.get(name)
                if conf is not None:
                    return conf
    except Exception:  # noqa: BLE001
        pass
    return None


def current_alloc_conf() -> str:
    """The live allocator config, falling back to the environment."""
    live = live_alloc_conf()
    return live if live is not None else alloc_conf_from_env()


def conf_flag_enabled(conf: str, key: str) -> bool:
    """Parse `<key>:<bool>` out of an allocator config string."""
    for field in conf.split(","):
        name, _, value = field.partition(":")
        if name.strip() == key:
            return value.strip().lower() in ("true", "1")
    return False


def with_conf_flag(conf: str, key: str, enabled: bool) -> str:
    """Return `conf` with only `key` flipped, every other field verbatim."""
    want = f"{key}:{'True' if enabled else 'False'}"
    fields = [f for f in (f.strip() for f in conf.split(",")) if f]
    for i, field in enumerate(fields):
        if field.partition(":")[0].strip() == key:
            fields[i] = want
            return ",".join(fields)
    fields.append(want)
    return ",".join(fields)


def _large_segment_size(conf: str) -> int | None:
    from vllm import envs

    value = envs.VLLM_ROCM_LARGE_SEGMENT_SIZE_MB
    protected = (LARGE_SEGMENT_SIZE, "max_split_size_mb", "max_non_split_rounding_mb")
    if (
        value is None
        or torch.cuda.memory.get_allocator_backend() != "native"
        or any(key in conf for key in protected)
    ):
        return None
    try:
        size = int(value)
    except ValueError:
        raise ValueError("VLLM_ROCM_LARGE_SEGMENT_SIZE_MB must be an integer") from None
    if size <= 10:
        raise ValueError("VLLM_ROCM_LARGE_SEGMENT_SIZE_MB must exceed 10")
    return size


def _write_segment_settings(conf: str, *, enabled: bool, reset_size: bool) -> None:
    # PyTorch retains both settings when omitted. Restore their live values
    # before restoring the original settings string.
    explicit = conf
    if EXPANDABLE_SEGMENTS not in conf:
        explicit = with_conf_flag(conf, EXPANDABLE_SEGMENTS, enabled)
    if reset_size:
        explicit = f"{explicit},{LARGE_SEGMENT_SIZE}:20"
    if explicit != conf:
        set_alloc_conf(explicit)
    set_alloc_conf(conf)


@contextmanager
def rocm_segment_settings(
    enabled: bool, overridden: bool
) -> Generator[bool, None, None]:
    """Apply segment settings with the memory cap and roll back on failure."""
    restoring = not enabled and overridden
    if not restoring and (
        EXPANDABLE_SEGMENTS in alloc_conf_from_env()
        or expandable_segments_enabled() in (None, enabled)
    ):
        yield overridden
        return

    original = current_alloc_conf()
    conf = with_conf_flag(original, EXPANDABLE_SEGMENTS, enabled)
    size = _large_segment_size(conf) if enabled else None
    if size is not None:
        conf = f"{conf},{LARGE_SEGMENT_SIZE}:{size}"
    if not enabled:
        # Torch does not reuse cached expandable blocks once it is off.
        torch.accelerator.empty_cache()
    if restoring:
        conf = ",".join(
            field
            for field in conf.split(",")
            if field.partition(":")[0].strip() != LARGE_SEGMENT_SIZE
        )
    try:
        _write_segment_settings(conf, enabled=enabled, reset_size=restoring)
        yield size is not None
    except Exception:
        _write_segment_settings(
            original, enabled=not enabled, reset_size=size is not None
        )
        raise


def expandable_segments_enabled_from_env(
    environ: "os._Environ[str] | dict[str, str] | None" = None,
) -> bool:
    return conf_flag_enabled(alloc_conf_from_env(environ), EXPANDABLE_SEGMENTS)


def expandable_segments_enabled() -> bool | None:
    """Live `expandable_segments` state, or `None` if it cannot be read.

    `None` is deliberately distinct from `False`: the environment can never
    reflect a runtime write, so a caller verifying a write it just issued must
    not read "cannot tell" as "the write did not take".
    """
    try:
        settings = torch.cuda.memory._snapshot().get("allocator_settings")
        if settings is not None and EXPANDABLE_SEGMENTS in settings:
            return bool(settings[EXPANDABLE_SEGMENTS])
    except Exception:  # noqa: BLE001
        pass
    return None


def set_alloc_conf(conf: str) -> None:
    """Write a complete allocator config string."""
    setter = getattr(torch._C, "_accelerator_setAllocatorSettings", None)
    if setter is not None:
        setter(conf)
        return
    torch.cuda.memory._set_allocator_settings(conf)


@contextmanager
def non_expandable_allocations() -> Generator[None, None, None]:
    """Run the body with `expandable_segments` off, then restore the config."""
    conf = current_alloc_conf()
    if not conf_flag_enabled(conf, EXPANDABLE_SEGMENTS):
        yield
        return
    set_alloc_conf(with_conf_flag(conf, EXPANDABLE_SEGMENTS, False))
    try:
        yield
    finally:
        set_alloc_conf(conf)
