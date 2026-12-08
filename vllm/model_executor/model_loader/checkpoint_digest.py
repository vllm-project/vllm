# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Digest of the checkpoint a model was loaded from."""

from vllm.config import LoadConfig, ModelConfig
from vllm.config.utils import hash_factors
from vllm.model_executor.model_loader.tensorizer_loader import get_tensorizer_config


def path_checkpoint_digest(
    model_config: ModelConfig, load_config: LoadConfig
) -> dict[str, str]:
    factors: dict[str, object] = {
        "model": model_config.model,
        "model_weights": model_config.model_weights_for_cache,
        # The commit a branch such as `main` resolved to.
        "revision": getattr(model_config.revision, "resolved", model_config.revision),
        "load_format": str(load_config.load_format),
    }
    if load_config.load_format == "tensorizer":
        factors["tensorizer_uri"] = get_tensorizer_config(load_config).tensorizer_uri
    return {"weights": hash_factors(factors), "weights_source": "path"}
