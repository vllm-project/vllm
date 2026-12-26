# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Digest of the checkpoint a model was loaded from."""

from pathlib import Path

from vllm.config import LoadConfig, ModelConfig
from vllm.config.utils import hash_factors
from vllm.model_executor.model_loader.tensorizer_loader import get_tensorizer_config


def _launch_path(path: str) -> str:
    # A relative local path names a different checkpoint in each launch directory.
    local = Path(path)
    return str(local.absolute()) if path and local.exists() else path


def path_checkpoint_digest(
    model_config: ModelConfig, load_config: LoadConfig
) -> dict[str, str]:
    factors: dict[str, object] = {
        "model": _launch_path(model_config.model),
        "model_weights": _launch_path(model_config.model_weights),
        # The commit a branch such as `main` resolved to.
        "revision": getattr(model_config.revision, "resolved", model_config.revision),
        "load_format": str(load_config.load_format),
    }
    if load_config.load_format == "tensorizer":
        uri = get_tensorizer_config(load_config).tensorizer_uri
        # Without a scheme the URI is a local file, or a pattern for sharded files.
        if uri is not None and "://" not in uri:
            uri = str(Path(uri).absolute())
        factors["tensorizer_uri"] = uri
    return {"weights": hash_factors(factors), "weights_source": "path"}
