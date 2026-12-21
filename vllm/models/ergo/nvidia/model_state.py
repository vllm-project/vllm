# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo's model runner state: the default state, plus building the specialized
decode once the weights are loaded when `decode_backend=latency_specialized`
selects it."""

import os

from vllm.v1.worker.gpu.model_states.default import DefaultModelState


class ErgoModelState(DefaultModelState):
    def __init__(self, vllm_config, model, encoder_cache, device):
        super().__init__(vllm_config, model, encoder_cache, device)
        if model.specialized_decode_config is not None:
            model.build_specialized_decode()

    def initialize_kv_cache(self, kv_cache_config, block_tables):
        super().initialize_kv_cache(kv_cache_config, block_tables)
        if os.getenv("ERGO_SM90_SWA_ATTN") == "1":
            from .ops.sm90.swa_attention import prepare_sm90_swa_attn

            prepare_sm90_swa_attn(self.model)
        if (
            os.getenv("ERGO_TP8_MCAST_FINALIZE") == "1"
            or os.getenv("ERGO_TP8_SYM_FUSED_TAIL") == "1"
        ):
            from .ops.sm90.tp8_mcast_finalize import prepare_sm90_tp8_mcast_finalize

            prepare_sm90_tp8_mcast_finalize(self.model)
        decode = self.model.specialized_decode
        if decode is not None:
            decode.prepare_kv()
