# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Load an engine's weights from a live peer (`--load-format model_share`)."""

import torch

from vllm.config import ModelConfig, VllmConfig, replace
from vllm.logger import init_logger
from vllm.model_executor.model_loader.base_loader import BaseModelLoader
from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
from vllm.preload.model_share import (
    ModelShareEngine,
    get_current_model_share_engine,
)

logger = init_logger(__name__)


class ModelShareLoader(BaseModelLoader):
    """Copy a live peer's post-processed weights via `ModelShareEngine`."""

    def download_model(self, model_config: ModelConfig) -> None:
        return None

    def load_weights(self, model: torch.nn.Module, model_config: ModelConfig) -> None:
        raise NotImplementedError("model_share does not support weight reload")

    def load_model(
        self,
        vllm_config: VllmConfig,
        model_config: ModelConfig,
        prefix: str = "",
    ) -> torch.nn.Module:
        engine = get_current_model_share_engine()
        if engine is None or engine.model_config is not model_config:
            engine = ModelShareEngine.from_config(vllm_config, model_config)
        assert vllm_config.model_share_config is not None
        try:
            return engine.load_model(prefix=prefix)
        except (OSError, RuntimeError, ValueError) as e:
            if not vllm_config.model_share_config.fallback:
                raise
            logger.warning("Peer model load failed (%s); loading from disk", e)
        fallback_load_config = replace(self.load_config, load_format="auto")
        return DefaultModelLoader(fallback_load_config).load_model(
            vllm_config, model_config, prefix
        )
