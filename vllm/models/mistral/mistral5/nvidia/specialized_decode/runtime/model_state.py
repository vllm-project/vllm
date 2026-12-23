# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Builds the executors once the target and draft weights are loaded, before memory
profiling."""

import time

import torch
from torch import nn

from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache
from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState

from ..policy import Stages
from .decode import SpecializedDecode, target_modules
from .draft import SpecializedDraft, draft_modules

logger = init_logger(__name__)


class SpecializedDecodeModelState(MambaHybridModelState):
    def __init__(
        self,
        vllm_config: VllmConfig,
        model: nn.Module,
        encoder_cache: EncoderCache | None,
        device: torch.device,
    ) -> None:
        super().__init__(vllm_config, model, encoder_cache, device)
        target = getattr(model, "language_model", model)
        draft = target.mtp_draft
        config = target.specialized_decode_config
        modules = target_modules(target)
        for name, extra in draft_modules(draft).items():
            modules[name] = [*modules.get(name, ()), *extra]

        stages = Stages(config, modules)
        target.specialized_decode = SpecializedDecode(target, config, stages)
        draft.specialized_decode = SpecializedDraft(draft, config, stages)
        rows: dict[str, set[int]] = {name: set() for name in modules}
        for executor in (target.specialized_decode, draft.specialized_decode):
            for name in executor.stage_names:
                rows[name] |= executor.rows

        start = time.perf_counter()
        with torch.no_grad():
            stages.prepare(rows)
        prepared = {name for name, _ in stages.prepared}
        entries = config.policy.entries.items()
        logger.info_once(
            "Specialized decode (%s, TP%d) for CUDA graphs of %s requests prepared in "
            "%.1f s. Rows and stages, the others are stock: %s.",
            config.model,
            config.tp_size,
            config.requests,
            time.perf_counter() - start,
            ", ".join(f"{name} {rows}" for name, rows in entries if name in prepared)
            or "none",
        )
