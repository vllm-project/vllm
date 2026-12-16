# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""LoRA utilities for the Model Runner V2 and cudagraph."""

import itertools
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np

from vllm.lora.utils import get_captured_lora_counts
from vllm.v1.worker.utils import NO_LORA_ID as NO_LORA_ID
from vllm.v1.worker.utils import LoraState as LoraState

if TYPE_CHECKING:
    from vllm.config.compilation import CompilationConfig
    from vllm.config.lora import LoRAConfig


def get_lora_capture_cases(
    lora_config: "LoRAConfig | None",
    compilation_config: "CompilationConfig",
) -> list[int]:
    """Return num_active_loras values for cudagraph capture.

    When cudagraph_specialize_lora=True: powers of 2 up to max_loras, plus
    max_loras+1. When False: [0, max_loras+1]. When LoRA disabled: [0].
    """
    if lora_config is None:
        return [0]
    if compilation_config.cudagraph_specialize_lora:
        specialize = getattr(lora_config, "specialize_active_lora", False)
        captured = get_captured_lora_counts(lora_config.max_loras, specialize)
        return [0] + [c for c in captured if c > 0]
    return [0, lora_config.max_loras + 1]


def get_num_active_loras_for_dispatch(
    lora_config: "LoRAConfig | None",
    lora_state: "LoraState",
    req_ids: list[str],
    dummy_run: bool,
) -> int:
    """Compute num_active_loras for cudagraph dispatch.

    Counts no-LoRA requests as one more active LoRA when they share the batch
    with adapters, as the LoRA kernels do.
    """
    if lora_config and not dummy_run:
        num_active_loras = len(lora_state.get_activate_loras(req_ids))
        if num_active_loras and any(
            req_id not in lora_state.lora_requests for req_id in req_ids
        ):
            num_active_loras += 1
        return num_active_loras
    if dummy_run and lora_config:
        return lora_config.max_loras + 1
    return 0


def create_lora_capture_hook(
    lora_config: "LoRAConfig | None",
    runner: Any,
    use_gpu_slots: bool = False,
) -> Callable[[int, int, int], None] | None:
    """Create a hook to set up LoRA state before each cudagraph capture.

    With `use_gpu_slots` (runtime capture), requests map to the adapters in GPU
    slots; empty slots are zero and get placeholder ids for the capture only.
    """
    if lora_config is None:
        return None

    def hook(num_active_loras: int, num_reqs: int, num_tokens: int) -> None:
        # Match InputBatch.make_dummy: distribute the remainder evenly so no
        # dummy request exceeds ceil(num_tokens / num_reqs) tokens.
        num_scheduled = np.full(num_reqs, num_tokens // num_reqs, dtype=np.int32)
        num_extra = num_tokens % num_reqs
        if num_extra > 0:
            num_scheduled[-num_extra:] += 1
        slots = runner.lora_manager._adapter_manager.lora_index_to_id
        empty = [i for i, x in enumerate(slots) if x is None] if use_gpu_slots else []
        for i in empty:
            slots[i] = next(n for n in itertools.count(1) if n not in slots)
        try:
            with runner.maybe_select_dummy_loras(
                lora_config,
                num_scheduled,
                num_active_loras=num_active_loras,
                lora_ids=list(slots) if use_gpu_slots else None,
            ):
                pass
        finally:
            for i in empty:
                slots[i] = None

    return hook
