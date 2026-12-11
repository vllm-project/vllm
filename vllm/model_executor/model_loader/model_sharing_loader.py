# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Load an engine's weights from a live peer (`--load-format model_sharing`)."""

from dataclasses import replace

import torch

from vllm.config import ModelConfig, VllmConfig
from vllm.config.model_sharing import ModelSharingConfig
from vllm.logger import init_logger
from vllm.model_executor.model_loader.base_loader import BaseModelLoader
from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
from vllm.preload.model_share import ModelShareEngine

logger = init_logger(__name__)


class ModelSharingLoader(BaseModelLoader):
    """Copy a live peer's post-processed weights via `ModelShareEngine`."""

    def download_model(self, model_config: ModelConfig) -> None:
        return None

    def load_weights(self, model: torch.nn.Module, model_config: ModelConfig) -> None:
        raise NotImplementedError("model_sharing does not support weight reload")

    def load_model(
        self,
        vllm_config: VllmConfig,
        model_config: ModelConfig,
        prefix: str = "",
    ) -> torch.nn.Module:
        config = vllm_config.model_sharing_config or ModelSharingConfig()
        try:
            share_engine = ModelShareEngine.from_config(vllm_config, model_config)
            if share_engine is None:
                raise ValueError("model_sharing is not configured for peer loading")
            return share_engine.load_model(prefix)
        except Exception as e:
            if not config.fallback:
                raise
            logger.warning("Peer weight copy failed (%s); loading from disk", e)
        fallback_load_config = replace(
            self.load_config,
            load_format="auto",
            model_loader_extra_config={},
        )
        return DefaultModelLoader(fallback_load_config).load_model(
            vllm_config, model_config, prefix
        )
