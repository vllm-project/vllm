# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen3 model-runner state and specialized-decode KV lifecycle."""

import weakref
from typing import Any

from vllm.v1.worker.gpu.model_states.default import DefaultModelState


class Qwen3SpecializedDecodeModelState(DefaultModelState):
    def __init__(self, vllm_config, model, encoder_cache, device):
        super().__init__(vllm_config, model, encoder_cache, device)
        self.language_model = model
        self._decode_finalizer = None
        if model.specialized_decode_config is not None:
            model.build_specialized_decode()
            decode = model.specialized_decode
            assert decode is not None
            self._decode_finalizer = weakref.finalize(self, decode.close)
            finalizer: Any = self._decode_finalizer
            finalizer.atexit = False

    def initialize_kv_cache(self, kv_cache_config, block_tables):
        super().initialize_kv_cache(kv_cache_config, block_tables)
        decode = self.language_model.specialized_decode
        if decode is not None:
            decode.bind_caches()

    def close(self) -> None:
        if self._decode_finalizer is not None:
            self._decode_finalizer()
