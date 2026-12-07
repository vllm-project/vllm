# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Elastic EP scale-up: new ranks load their non-expert weights from disk.

With `--elastic-ep-load-weights-from-disk`, a new rank runs the normal
checkpoint load instead of a dummy load, skipping expert tensors. Experts keep
dummy values until the EPLB rearrangement at commit moves them in. Existing
ranks no longer send their non-expert weights.
"""

from collections.abc import Generator
from contextlib import contextmanager

import torch.nn as nn

_active = False


def active() -> bool:
    """Whether a scale-up worker is loading its non-expert weights from disk."""
    return _active


@contextmanager
def scale_up_disk_load(on: bool) -> Generator[None]:
    global _active
    _active = on
    try:
        yield
    finally:
        _active = False


def fill_dummy(model: nn.Module) -> None:
    """Give the expert tensors the disk load skips finite dummy values."""
    from vllm.model_executor.model_loader.reload.utils import get_layer_tensors
    from vllm.model_executor.model_loader.weight_utils import (
        initialize_single_dummy_weight,
    )
    from vllm.utils import is_moe_layer

    for name, moe in model.named_modules():
        if not (is_moe_layer(moe) or name.rsplit(".", 1)[-1] == "experts"):
            continue
        for layer in moe.modules():
            for tensor_name, tensor in get_layer_tensors(layer).items():
                if tensor_name not in layer._non_persistent_buffers_set:
                    initialize_single_dummy_weight(tensor, name=tensor_name)
