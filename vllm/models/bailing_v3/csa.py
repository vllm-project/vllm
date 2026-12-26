# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Platform dispatch for Ling CSA sparse attention implementations."""

from torch import nn


def get_ling_csa_indexer_cls() -> type[nn.Module]:
    from vllm.platforms import current_platform

    if current_platform.is_cuda():
        from vllm.models.bailing_v3.nvidia.ops.csa import LingCSAIndexer

        return LingCSAIndexer

    raise NotImplementedError(
        "Ling CSA currently supports NVIDIA CUDA only. "
        f"Got {type(current_platform).__name__}."
    )
