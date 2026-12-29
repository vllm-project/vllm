# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import field
from typing import Any

from vllm.config.utils import config
from vllm.utils.import_utils import resolve_obj_by_qualname


@config
class EncoderCacheManagerConfig:
    encoder_cache_manager_cls: str | None = None
    """Fully qualified class name of the custom encoder cache manager."""

    manager_config: dict[str, Any] = field(default_factory=dict)
    """Opaque configuration interpreted by the custom cache manager."""

    encoder_weight_version: str | None = None
    """Immutable ID of the frozen encoder and projector. Preserve encoder
    outputs across LLM-only updates, including when no connector is configured.
    Restart with a new ID before changing the embedding path."""

    def __post_init__(self) -> None:
        if (
            self.encoder_weight_version is not None
            and not self.encoder_weight_version.strip()
        ):
            raise ValueError("encoder_weight_version must be a non-empty string")
        if self.encoder_cache_manager_cls is None and self.manager_config:
            raise ValueError(
                "manager_config requires encoder_cache_manager_cls to be set."
            )

    def get_encoder_cache_manager_obj(self):
        cls_path = self.encoder_cache_manager_cls
        if cls_path is None:
            return None
        return resolve_obj_by_qualname(cls_path)
