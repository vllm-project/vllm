# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Load an engine's weights from a live peer (`--load-format model_share`)."""

import torch

from vllm.config import ModelConfig, VllmConfig, replace
from vllm.logger import init_logger
from vllm.model_executor.model_loader.base_loader import BaseModelLoader
from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
from vllm.preload.daemon import VaultTarget, schedule_vault_deposit
from vllm.preload.model_share import ModelShareEngine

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
        *,
        vault_target: VaultTarget | None = None,
    ) -> torch.nn.Module:
        engine = ModelShareEngine.from_config(vllm_config, model_config)
        assert vllm_config.model_share_config is not None
        try:
            return engine.load_model(prefix=prefix, vault_target=vault_target)
        except (OSError, RuntimeError, ValueError) as e:
            if not vllm_config.model_share_config.fallback:
                raise
            logger.warning("Peer model load failed (%s); loading from disk", e)
        fallback_load_config = replace(self.load_config, load_format="auto")
        model = DefaultModelLoader(fallback_load_config).load_model(
            vllm_config, model_config, prefix
        )
        if vault_target is not None:
            schedule_vault_deposit(model, vault_target)
        return model
