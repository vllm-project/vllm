# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from vllm.config import ModelConfig, SpeculativeConfig
from vllm.transformers_utils.configs.eagle import EAGLEConfig
from vllm.transformers_utils.configs.speculators import SpeculatorsConfig
from vllm.v1.worker.gpu.spec_decode.speculator_config import (
    DraftModelSpeculatorConfig,
)


def wrap_eagle_hf_config(spec: SpeculativeConfig, method: str) -> None:
    """Wrap the draft hf_config in an EAGLEConfig for the built-in `method`,
    unless it is one already."""
    draft = spec.draft_model_config
    if isinstance(draft.hf_config, (EAGLEConfig, SpeculatorsConfig)):
        return
    draft.hf_config = EAGLEConfig(draft.hf_config, method=method, model_type="eagle")
    spec.update_arch_()


def check_draft_lm_head_quantization(spec: SpeculativeConfig) -> None:
    draft = spec.draft_model_config
    if (
        spec.draft_lm_head_quantization is not None
        and draft is not None
        and draft.head_dtype != draft.dtype
    ):
        raise ValueError(
            "draft_lm_head_quantization needs the lm_head to run in the "
            f"model dtype, got head_dtype={draft.head_dtype}."
        )


class EagleSpeculatorConfig(DraftModelSpeculatorConfig):
    base_method = "eagle"
    speculator_class = "vllm.v1.worker.gpu.spec_decode.eagle.speculator.EagleSpeculator"
    supported_options = DraftModelSpeculatorConfig.supported_options | {
        "draft_early_exit",
        "draft_lm_head_quantization",
    }
    uses_target_hidden_states = True
    one_token_draft_decodes = True
    supports_watermarking = True
    # Draft KV depends on the tokens the drafter reads ahead.
    draft_kv_depends_on_lookahead = True

    @classmethod
    def matches(cls, spec: SpeculativeConfig) -> bool:
        # e.g. yuhuili/EAGLE-LLaMA3-Instruct-8B
        return "eagle-" in spec.draft_model_config.model.lower()

    @classmethod
    def adapt_draft_model_config(cls, spec: SpeculativeConfig) -> None:
        assert cls.base_method is not None
        wrap_eagle_hf_config(spec, cls.base_method)
        # The draft's rotary embedding comes from the draft config only;
        # surface the resolved base so a silent default can't go unnoticed
        # (#61231).
        SpeculativeConfig._log_draft_rope_resolution(
            spec.draft_model_config.hf_config,
            spec.target_model_config.hf_config,
        )

    @classmethod
    def apply_options(cls, spec: SpeculativeConfig) -> None:
        check_draft_lm_head_quantization(spec)

    @classmethod
    def supports_draft_eplb(cls, draft_model_config: ModelConfig) -> bool:
        return draft_model_config.is_moe

    @property
    def num_lookahead_tokens(self) -> int:
        return self.num_speculative_tokens


class Eagle3SpeculatorConfig(EagleSpeculatorConfig):
    base_method = "eagle3"

    @classmethod
    def matches(cls, spec: SpeculativeConfig) -> bool:
        # e.g. yuhuili/EAGLE3-LLaMA3.1-Instruct-8B, AngelSlim/Qwen3-8B_eagle3
        return "eagle3" in spec.draft_model_config.model.lower()

    @property
    def uses_aux_hidden_states(self) -> bool:
        hf_config = self.spec_config.draft_model_config.hf_config
        eagle_config = getattr(hf_config, "eagle_config", None) or {}
        return eagle_config.get("use_aux_hidden_state", True)
