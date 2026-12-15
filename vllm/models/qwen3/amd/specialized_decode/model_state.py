# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen3 model-runner state and specialized-decode KV lifecycle."""

import weakref
from typing import TYPE_CHECKING, Any

from vllm.v1.worker.gpu.model_states.default import DefaultModelState

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.model_runner import BatchReqState


class Qwen3SpecializedDecodeModelState(DefaultModelState):
    def __init__(self, vllm_config, model, encoder_cache, device):
        super().__init__(vllm_config, model, encoder_cache, device)
        self.language_model = model
        self._decode_finalizer = None
        if model.specialized_decode_config is not None:
            self.requires_padding_mask = (
                model.specialized_decode_config.full_decode_graph
            )
            model.build_specialized_decode()
            decode = model.specialized_decode
            assert decode is not None
            self._decode_finalizer = weakref.finalize(self, decode.close)
            finalizer: Any = self._decode_finalizer
            finalizer.atexit = False

    def allow_full_decode_cudagraph(self, batch: "BatchReqState") -> bool:
        config = self.language_model.specialized_decode_config
        if config is None or not config.full_decode_graph:
            return True
        # Keep a request that starts below the qualified sequence length on stock.
        return (
            len(batch.req_ids) == 1
            and batch.num_tokens == 1
            and not batch.has_prefill
            and int(batch.prefill_len_np[0]) + 1 >= config.min_seq_len
        )

    def initialize_kv_cache(self, kv_cache_config, block_tables):
        super().initialize_kv_cache(kv_cache_config, block_tables)
        decode = self.language_model.specialized_decode
        if decode is not None:
            decode.bind_caches()

    def release_profiling_kv_cache(self) -> None:
        decode = self.language_model.specialized_decode
        if decode is not None:
            decode.release_cache_binding()

    def close(self) -> None:
        if self._decode_finalizer is not None:
            self._decode_finalizer()
