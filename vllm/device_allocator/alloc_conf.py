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


def _write_segment_settings(
    conf: str, *, enabled: bool, size_if_missing: int | None
) -> None:
    # PyTorch retains both settings when omitted. Restore their live values
    # before restoring the original settings string.
    explicit = conf
    if EXPANDABLE_SEGMENTS not in conf:
        explicit = with_conf_flag(conf, EXPANDABLE_SEGMENTS, enabled)
    if size_if_missing is not None and LARGE_SEGMENT_SIZE not in conf:
        explicit = f"{explicit},{LARGE_SEGMENT_SIZE}:{size_if_missing}"
    if explicit != conf:
        set_alloc_conf(explicit)
    set_alloc_conf(conf)


def set_rocm_memory_fraction(
    device: torch.device, fraction: float, *, capped: bool, owned_size_mb: int | None
) -> int | None:
    """Apply the cap and return the segment size still owned by this cache."""
    restoring = not capped and owned_size_mb is not None
    previous = expandable_segments_enabled()
    if not restoring and (
        EXPANDABLE_SEGMENTS in alloc_conf_from_env() or previous in (None, capped)
    ):
        torch.cuda.set_per_process_memory_fraction(fraction, device)
        return owned_size_mb

    original = current_alloc_conf()
    conf = with_conf_flag(original, EXPANDABLE_SEGMENTS, capped)
    size = _large_segment_size(conf) if capped else None
    if size is not None:
        conf = f"{conf},{LARGE_SEGMENT_SIZE}:{size}"
    if not capped:
        # Torch does not reuse cached expandable blocks once it is off.
        torch.accelerator.empty_cache()
    if restoring:
        # Another component may have replaced our process-wide setting.
        owned = f"{LARGE_SEGMENT_SIZE}:{owned_size_mb}"
        conf = ",".join(
            field for field in conf.split(",") if field.replace(" ", "") != owned
        )
    previous_fraction = (
        torch.cuda.memory.get_per_process_memory_fraction(device.index)
        if restoring or size is not None
        else None
    )
    try:
        _write_segment_settings(
            conf, enabled=capped, size_if_missing=20 if restoring else None
        )
        torch.cuda.set_per_process_memory_fraction(fraction, device)
    except BaseException:
        _write_segment_settings(
            original,
            enabled=previous if previous is not None else not capped,
            size_if_missing=20 if size is not None else owned_size_mb,
        )
        if (
            previous_fraction is not None
            and torch.cuda.memory.get_per_process_memory_fraction(device.index)
            != previous_fraction
        ):
            torch.cuda.set_per_process_memory_fraction(previous_fraction, device)
        raise
    return size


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
