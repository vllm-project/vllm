# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo's model runner state: the default state, plus building the specialized
decode once the weights are loaded when `decode_backend=latency_specialized`
selects it."""

from vllm.v1.worker.gpu.model_states.default import DefaultModelState


class ErgoModelState(DefaultModelState):
    def __init__(self, vllm_config, model, encoder_cache, device):
        super().__init__(vllm_config, model, encoder_cache, device)
        self.language_model = model
        if model.specialized_decode_config is not None:
            model.build_specialized_decode()

    def initialize_kv_cache(self, kv_cache_config, block_tables):
        super().initialize_kv_cache(kv_cache_config, block_tables)
        decode = self.language_model.specialized_decode
        if decode is not None:
            decode.prepare_kv(max_model_len=self.vllm_config.model_config.max_model_len)
