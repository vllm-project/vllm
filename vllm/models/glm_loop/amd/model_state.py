# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-5.4 model-runner state: builds the specialized decode after load."""

import weakref
from typing import Any

from vllm.v1.worker.gpu.model_states.default import DefaultModelState

from .specialized_decode.spec import capture_step_widths


class GlmLoopModelState(DefaultModelState):
    def __init__(self, vllm_config, model, encoder_cache, device):
        super().__init__(vllm_config, model, encoder_cache, device)
        self._decode_finalizer: Any = None
        backbone = getattr(model, "language_model", model).model
        if backbone.specialized_decode_config is not None:
            # Before memory profiling, so the KV cache is sized with its buffers.
            decode = backbone.build_specialized_decode()
            self._decode_finalizer = weakref.finalize(self, decode.close)
            self._decode_finalizer.atexit = False
            capture_step_widths(backbone.specialized_decode_config, vllm_config)

    def close(self) -> None:
        if self._decode_finalizer is not None:
            self._decode_finalizer()
