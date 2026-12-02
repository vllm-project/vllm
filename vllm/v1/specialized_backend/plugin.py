# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The process-level hooks a selected specialized backend may install in core.

Per-step model hooks live on the model's `ModelState` (see
`vllm/v1/worker/gpu/model_states/interface.py`); attention, MLA and indexer
implementations register into the slots of `slots.py`. What remains runs once
per worker; a backend provides it through this plugin, which
`selection.load_plugins` imports only when the backend is selected.

Every method's default leaves stock behaviour unchanged.
"""

from __future__ import annotations

from typing import Any


class SpecializedBackendPlugin:
    """Base class of a specialized backend's core hooks (all no-ops)."""

    name: str = ""

    def register_attention_impls(self, vllm_config: Any) -> None:
        """Fill the attention / MLA / indexer registration slots (`slots.py`).
        Called once per worker process before the model is built."""
        return None

    def on_worker_startup_complete(self, vllm_config: Any) -> None:
        """Called on every worker when start-up (compile, warmup, graph capture)
        is over, whether it succeeded or not; see `startup.py`."""
        return None
