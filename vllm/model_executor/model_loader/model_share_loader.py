# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Load an engine's weights from a live peer (`--load-format model_share`)."""

import torch

from vllm.config import ModelConfig, VllmConfig
from vllm.logger import init_logger
from vllm.model_executor.model_loader.base_loader import BaseModelLoader
from vllm.preload.model_share import ModelShareEngine

logger = init_logger(__name__)


class ModelShareLoader(BaseModelLoader):
    """Copy a live peer's post-processed weights via `ModelShareEngine`."""

    def download_model(self, model_config: ModelConfig) -> None:
        return None

    def load_weights(self, model: torch.nn.Module, model_config: ModelConfig) -> None:
        raise NotImplementedError("model_share does not support weight reload")

    def load_model(  # type: ignore[override]
        self,
        vllm_config: VllmConfig,
        model_config: ModelConfig,
        prefix: str = "",
    ) -> torch.nn.Module | None:
        cfg = vllm_config.model_share_config
        if self.load_config.load_format != "model_share" and (
            cfg is None or not cfg.peers or model_config is not vllm_config.model_config
        ):
            return None
        try:
            return ModelShareEngine.from_config(vllm_config, model_config).load_model(
                prefix=prefix
            )
        except (OSError, RuntimeError, ValueError) as e:
            if cfg is None or not cfg.fallback:
                raise
            logger.warning("Peer model load failed (%s); falling back", e)
            return None
