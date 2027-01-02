# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import torch


def flush_zentorch_weight_caches() -> None:
    """Drop zentorch's weight-pack caches, as zentorch's own tests do before each
    case; a no-op without zentorch.

    The caches are keyed by data pointer, so a test weight landing on an earlier
    test's freed address would read that test's stale pack.
    """
    for name in ("zentorch_flush_moe_weight_cache", "zentorch_clear_weight_cache"):
        if hasattr(torch.ops.zentorch, name):
            getattr(torch.ops.zentorch, name)()
