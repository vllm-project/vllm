# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Model-owned steps of the FlashInfer autotune warmup.

`kernel_warmup.flashinfer_autotune` runs every registered hook with the loaded
model inside its autotune context (tuning mode, the shared tuning process
group), after the dummy runs, so a model can tune GEMMs that the dummy runs do
not reach (e.g. a projection only CUDA-graph replays use). A model module
registers its hook when it is imported; generic warmup code never imports model
packages. With no hook registered nothing runs.
"""

from __future__ import annotations

import threading
from collections.abc import Callable

import torch

AutotuneHook = Callable[[torch.nn.Module], None]

_LOCK = threading.Lock()
_HOOKS: list[AutotuneHook] = []


def register_autotune_hook(hook: AutotuneHook) -> None:
    """Run `hook(model)` in every FlashInfer autotune warmup of this process
    (once per hook, in registration order)."""
    with _LOCK:
        if hook not in _HOOKS:
            _HOOKS.append(hook)


def registered_autotune_hooks() -> tuple[AutotuneHook, ...]:
    with _LOCK:
        return tuple(_HOOKS)


def run_autotune_hooks(model: torch.nn.Module) -> None:
    """Every registered hook, with the loaded model."""
    for hook in registered_autotune_hooks():
        hook(model)
