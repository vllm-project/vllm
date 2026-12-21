# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The Ergo specialized decode's GQA DSpark drafter: K3's
(`kimi_k3...drafter.gqa`) on this package's collectives and Markov sampling."""


def register() -> None:
    """Serve GQA DSpark drafts with `gqa.ErgoQwen3DSparkForCausalLM` in this
    process, dropping a draft class resolved earlier (as K3's `register`)."""
    from vllm.model_executor.model_loader import utils as loader_utils
    from vllm.model_executor.models.qwen3_dspark import Qwen3DSparkForCausalLM
    from vllm.model_executor.models.registry import ModelRegistry

    from .gqa import DRAFT_ARCH, ErgoQwen3DSparkForCausalLM

    ModelRegistry.register_model(DRAFT_ARCH, ErgoQwen3DSparkForCausalLM)
    cached = loader_utils._MODEL_ARCH_BY_HASH
    for key, (cls, _) in list(cached.items()):
        if cls is Qwen3DSparkForCausalLM:
            del cached[key]
