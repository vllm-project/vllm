# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Load an engine's weights from a live peer (`--load-format model_share`)."""

import torch

from vllm.config import LoadConfig, ModelConfig, VllmConfig, replace
from vllm.logger import init_logger
from vllm.model_executor.model_loader.base_loader import (
    BaseModelLoader,
    bind_model_loader,
)
from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
from vllm.preload.fingerprint import WeightCacheKey
from vllm.preload.model_share import ModelShareEngine
from vllm.preload.protocol import UnsupportedQuantForIPCError

logger = init_logger(__name__)


class ModelShareLoader(BaseModelLoader):
    """Copy a live peer's post-processed weights via `ModelShareEngine`."""

    def __init__(self, load_config: LoadConfig):
        super().__init__(load_config)
        # Freeze the pre-load WeightCacheKey across post-load config mutations
        # (e.g. cache_config or hf_config.quantization_config).
        self._cache_key: WeightCacheKey | None = None
        self._cache_model_id: tuple[str, str | None, str] | None = None

    @staticmethod
    def _model_id(model_config: ModelConfig) -> tuple[str, str | None, str]:
        return (model_config.model, model_config.revision, model_config.model_weights)

    def download_model(self, model_config: ModelConfig) -> None:
        return None

    def load_weights(self, model: torch.nn.Module, model_config: ModelConfig) -> None:
        raise NotImplementedError(
            "Standalone load_weights is not supported for load format 'model_share'"
        )

    def reload_model(
        self,
        vllm_config: VllmConfig,
        model_config: ModelConfig,
        model: torch.nn.Module,
        *,
        is_checkpoint_format: bool = True,
    ) -> None:
        del is_checkpoint_format
        config = vllm_config.model_share_config
        if config is None:
            raise ValueError("model_share reload requires `model_share_config`")
        if config.export:
            raise ValueError("Cannot reload weights on an exporting model_share engine")
        cache_key = (
            self._cache_key
            if self._cache_model_id == self._model_id(model_config)
            else None
        )
        engine = ModelShareEngine.from_config(
            vllm_config, model_config, cache_key=cache_key
        )
        try:
            engine.reload_weights(model)
            return
        except (OSError, RuntimeError, ValueError, UnsupportedQuantForIPCError) as e:
            if not config.fallback:
                raise
            logger.warning("Peer model reload failed (%s); reloading from disk", str(e))
        fallback_load_config = replace(vllm_config.load_config, load_format="auto")
        DefaultModelLoader(fallback_load_config).reload_model(
            vllm_config, model_config, model, is_checkpoint_format=True
        )

    def load_model(
        self,
        vllm_config: VllmConfig,
        model_config: ModelConfig,
        prefix: str = "",
    ) -> torch.nn.Module:
        engine = ModelShareEngine.from_config(vllm_config, model_config)
        self._cache_key = engine.cache_key
        self._cache_model_id = self._model_id(model_config)
        assert vllm_config.model_share_config is not None
        model: torch.nn.Module | None = None
        try:
            model = engine.load_model(prefix=prefix)
        except (OSError, RuntimeError, ValueError) as e:
            if not vllm_config.model_share_config.fallback:
                raise
            logger.warning("Peer model load failed (%s); loading from disk", str(e))
        if model is None:
            fallback_load_config = replace(self.load_config, load_format="auto")
            model = DefaultModelLoader(fallback_load_config).load_model(
                vllm_config, model_config, prefix
            )
        bind_model_loader(model, self)
        return model
