# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen3 specialized-decode hooks kept separate from the model file."""

from collections.abc import Callable
from typing import TYPE_CHECKING

from .runtime import DecodeConfig

if TYPE_CHECKING:
    import torch

    from vllm.v1.worker.gpu.model_states.interface import ModelState

    from .runtime.decode import SpecializedDecode


class SpecializedDecodeMixin:
    model: torch.nn.Module
    specialized_decode_config: DecodeConfig | None
    specialized_decode: "SpecializedDecode | None"
    get_model_state_cls: "Callable[[], type[ModelState]]"

    def init_specialized_decode(self, config: DecodeConfig | None) -> None:
        self.specialized_decode_config = config
        self.specialized_decode = None
        # The runner uses attribute presence to select a custom model state.
        if config is not None:
            self.get_model_state_cls = self._get_specialized_model_state_cls

    def build_specialized_decode(self) -> None:
        from .runtime.decode import SpecializedDecode

        assert self.specialized_decode_config is not None
        self.specialized_decode = SpecializedDecode(
            self, self.specialized_decode_config
        )

    @staticmethod
    def _get_specialized_model_state_cls() -> "type[ModelState]":
        from .model_state import Qwen3SpecializedDecodeModelState

        return Qwen3SpecializedDecodeModelState
