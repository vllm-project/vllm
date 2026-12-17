# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""LoRA utilities for the Model Runner V2 and cudagraph."""

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np

from vllm.lora.request import LoRARequest
from vllm.lora.utils import get_captured_lora_counts
from vllm.lora.variant_graph_capture import variant_for_modules

if TYPE_CHECKING:
    from vllm.config.compilation import CompilationConfig
    from vllm.config.lora import LoRAConfig

NO_LORA_ID = 0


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


def set_lora_variant_for_dispatch(
    runner: Any, req_ids: list[str], dummy_run: bool
) -> None:
    """With `--lora-variants`, pick the batch's variant for CUDA graph dispatch
    and set the layer flags for it. Fails closed to `ALL_VARIANT` for an adapter
    that is not resident yet or is reloaded this step."""
    mgr = runner.lora_manager._adapter_manager
    if mgr.lora_variants is None or dummy_run:
        return
    linear = mgr.lora_variants.linear_modules
    modules = []
    for r in runner.lora_state.get_activate_loras(req_ids):
        adapter = None if r.load_inplace else mgr.get_adapter(r.lora_int_id)
        mods = adapter.active_modules if adapter is not None else None
        modules.append(mods & linear if mods is not None else None)
    variant = variant_for_modules(mgr.lora_variants.variants, modules)
    if modules:  # A batch without adapters runs no LoRA kernel.
        mgr.lora_variants.set_flags(variant)
    if runner.cudagraph_manager is not None:
        runner.cudagraph_manager.lora_variant = variant


def create_lora_capture_hook(
    lora_config: "LoRAConfig | None",
    runner: Any,
) -> Callable[[int, int, int, str], None] | None:
    """Create a hook to set up LoRA state before each cudagraph capture."""
    if lora_config is None:
        return None

    def hook(
        num_active_loras: int, num_reqs: int, num_tokens: int, lora_variant: str
    ) -> None:
        # Match InputBatch.make_dummy: distribute the remainder evenly so no
        # dummy request exceeds ceil(num_tokens / num_reqs) tokens.
        num_scheduled = np.full(num_reqs, num_tokens // num_reqs, dtype=np.int32)
        num_extra = num_tokens % num_reqs
        if num_extra > 0:
            num_scheduled[-num_extra:] += 1
        with runner.maybe_select_dummy_loras(
            lora_config, num_scheduled, num_active_loras=num_active_loras
        ):
            variants = runner.lora_manager._adapter_manager.lora_variants
            if variants is not None:
                variants.set_flags(lora_variant)

    return hook


class LoraState:
    def __init__(self, max_num_reqs: int):
        self.lora_ids = np.zeros(max_num_reqs, dtype=np.int32)
        self.lora_ids.fill(NO_LORA_ID)
        # req_id -> lora_request
        self.lora_requests: dict[str, LoRARequest] = {}

    def add_request(
        self, req_id: str, req_index: int, lora_request: LoRARequest | None
    ) -> None:
        if lora_request is not None:
            self.lora_requests[req_id] = lora_request
            self.lora_ids[req_index] = lora_request.lora_int_id
        else:
            self.lora_ids[req_index] = NO_LORA_ID

    def remove_request(self, req_id: str) -> None:
        self.lora_requests.pop(req_id, None)

    def make_lora_inputs(
        self,
        req_ids: list[str],
        idx_mapping: np.ndarray,
        num_scheduled_tokens: np.ndarray,
        num_logits: np.ndarray,
    ) -> tuple[tuple[int, ...], tuple[int, ...], set[LoRARequest]]:
        lora_ids = self.lora_ids[idx_mapping]
        # One lm_head id per logits row: 1 + num_drafts rows per request
        # under spec decode.
        prompt_lora_mapping = tuple(lora_ids.repeat(num_logits))
        token_lora_mapping = tuple(lora_ids.repeat(num_scheduled_tokens))
        active_lora_requests: set[LoRARequest] = self.get_activate_loras(req_ids)
        return prompt_lora_mapping, token_lora_mapping, active_lora_requests

    def get_activate_loras(self, req_ids: list[str]) -> set[LoRARequest]:
        active_lora_requests: set[LoRARequest] = set()
        for req_id in req_ids:
            lora_request = self.lora_requests.get(req_id)
            if lora_request is not None:
                active_lora_requests.add(lora_request)
        return active_lora_requests
