# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The specialized decode's hooks on ``KimiLinearForCausalLM``, kept here so the
model only calls them: ``init_specialized_decode`` in ``__init__`` (after the config
check, which runs before any module allocates weights), ``plan_specialized_decode``
in ``forward`` and ``after_specialized_decode_step`` in ``compute_logits``. The
model state (``model_state.KimiK3ModelState``) builds the executor after load."""

from typing import TYPE_CHECKING

import torch

from vllm.logger import init_logger
from vllm.models.kimi_k3.amd.specialized_decode.runtime import DecodeConfig

if TYPE_CHECKING:
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.decode import (
        SpecializedDecode,
        Step,
    )
    from vllm.v1.worker.gpu.model_states.interface import ModelState


logger = init_logger(__name__)


class SpecializedDecodeMixin:
    """``self.model`` is the ``KimiLinearModel`` the executor runs over."""

    model: torch.nn.Module
    specialized_decode_config: DecodeConfig | None
    specialized_decode: "SpecializedDecode | None"

    def init_specialized_decode(self, config: DecodeConfig | None) -> None:
        """``config``: ``specialized_decode_config(vllm_config)``, None for the
        stock decode. The levers' gate (``levers``) follows it: on when set, off
        when None (a stock model built after a specialized one in-process). The
        measured conc 1 deployment (one request a step, ``levers.CONC1_ROWS``
        rows) takes that stack's switch defaults (``levers.CONC1_SWITCHES``)."""
        from vllm.models.kimi_k3.amd.specialized_decode import levers

        self.specialized_decode_config = config
        self.specialized_decode = None
        if config is not None:
            levers.activate(
                conc1=levers.conc1_deployment(
                    config.max_num_seqs, config.q, config.wide
                )
            )
            logger.info(
                "Kimi-K3 specialized decode: %s (max_num_seqs %d, %d rows a request)",
                levers.switch_line(),
                config.max_num_seqs,
                config.q,
            )
        else:
            levers.deactivate()
            from vllm.config import get_current_vllm_config_or_none

            vllm_config = get_current_vllm_config_or_none()
            enable = (
                vllm_config.additional_config.get("k31_pd_preparation", False)
                if vllm_config is not None
                and isinstance(vllm_config.additional_config, dict)
                else False
            )
            if type(enable) is not bool:
                raise ValueError("k31_pd_preparation must be a boolean")
            if enable:
                if vllm_config is None or vllm_config.kv_transfer_config is None:
                    raise ValueError("k31_pd_preparation requires a PD connector")
                levers.activate_preparation()

    def build_specialized_decode(self) -> None:
        from vllm.models.kimi_k3.amd.specialized_decode.runtime.decode import (
            SpecializedDecode,
        )

        assert self.specialized_decode_config is not None
        self.specialized_decode = SpecializedDecode(
            self.model, self.specialized_decode_config
        )

    def get_model_state_cls(self) -> "type[ModelState]":
        from vllm.models.kimi_k3.amd.specialized_decode.model_state import (
            KimiK3ModelState,
        )

        return KimiK3ModelState

    def plan_specialized_decode(
        self, positions: torch.Tensor, intermediate_tensors
    ) -> "Step | None":
        """This step's plan (``Step.layer(i)`` per decoder layer), None for the
        stock forward."""
        decode = self.specialized_decode
        return None if decode is None else decode.plan(positions, intermediate_tensors)

    def after_specialized_decode_step(self) -> None:
        if self.specialized_decode is not None:
            self.specialized_decode.after_step()
