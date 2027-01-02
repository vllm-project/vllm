# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import copy

import torch
import torch.nn as nn

from vllm.config import VllmConfig, replace
from vllm.v1.worker.gpu.spec_decode.eagle.config import (
    Eagle3SpeculatorConfig,
    EagleSpeculatorConfig,
)
from vllm.v1.worker.gpu.spec_decode.eagle.utils import load_eagle_model
from vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator import (
    TargetDependentARSpeculator,
)


class EagleSpeculator(TargetDependentARSpeculator):
    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        parallel_config = vllm_config.parallel_config
        speculative_config = vllm_config.speculative_config
        assert speculative_config is not None
        speculator_config = speculative_config.speculator_config
        replicated_pcp_draft = (
            parallel_config.prefill_context_parallel_size > 1
            and type(speculator_config)
            in (EagleSpeculatorConfig, Eagle3SpeculatorConfig)
            and speculator_config.pcp_unsupported_reason(parallel_config) is None
        )
        if replicated_pcp_draft:
            if (
                parallel_config.enable_eplb
                and parallel_config.tensor_parallel_size == 1
                and parallel_config.data_parallel_size == 1
                and (
                    not speculative_config.draft_enable_eplb
                    or not speculator_config.supports_draft_eplb(
                        speculative_config.draft_model_config
                    )
                )
            ):
                # Resolve draft EPLB before collapsing PCP to one rank.
                parallel_config = replace(
                    parallel_config,
                    enable_eplb=False,
                    enable_elastic_ep=False,
                    eplb_config=replace(
                        parallel_config.eplb_config, num_redundant_experts=0
                    ),
                )
            vllm_config = copy.copy(vllm_config)
            vllm_config.parallel_config = replace(
                parallel_config,
                prefill_context_parallel_size=1,
            )
        super().__init__(vllm_config, device)
        self.replicated_pcp_draft = replicated_pcp_draft
        if self.replicated_pcp_draft:
            self.can_reuse_target_attn_metadata = False

    def load_draft_model(
        self,
        target_model: nn.Module,
        target_attn_layer_names: set[str],
    ) -> nn.Module:
        return load_eagle_model(target_model, self.vllm_config)
