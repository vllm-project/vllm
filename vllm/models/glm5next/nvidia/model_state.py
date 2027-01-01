# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-5.3-Flash's model runner state: the hybrid (KDA + MLA) state, plus the
lifecycle of the specialized decode when `decode_backend=latency_specialized`
selects it."""

from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState


class Glm5NextModelState(MambaHybridModelState):
    """Builds the specialized decode once the weights are loaded, and prepares it
    for every bound KV cache (the profiling cache, then the real one)."""

    def __init__(self, vllm_config, model, encoder_cache, device):
        super().__init__(vllm_config, model, encoder_cache, device)
        if hasattr(model, "get_language_model"):
            model = model.get_language_model()
        self.language_model = model
        from vllm.distributed.request_parallel import request_parallel_mode

        self.request_parallel = request_parallel_mode(
            vllm_config.additional_config, supports_mla=False
        )
        if self.request_parallel:
            from vllm.distributed.request_parallel import validate_config

            if not vllm_config.model_config.hf_text_config.mhc:
                raise ValueError("Request parallelism requires mHC on GLM-5-Next")
            validate_config(vllm_config, model)
        if model.specialized_decode_config is not None:
            model.build_specialized_decode()

    def initialize_kv_cache(self, kv_cache_config, block_tables):
        super().initialize_kv_cache(kv_cache_config, block_tables)
        decode = self.language_model.specialized_decode
        if decode is not None:
            decode.prepare_kv()

    def prepare_inputs(self, input_batch, req_states):
        inputs = super().prepare_inputs(input_batch, req_states)
        if self.request_parallel:
            from vllm.distributed.request_parallel import plan_batch

            plan = plan_batch(input_batch)
            if plan is not None:
                return {**inputs, "request_plan": plan}
        return inputs
