# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Iterable

import torch

from vllm.distributed.weight_transfer.base import (
    WeightTransferInitRequest,
    WeightTransferUpdateRequest,
)
from vllm.entrypoints.common.offline import OfflineInferenceMixin


class RLOfflineMixin(OfflineInferenceMixin):
    def init_weight_transfer_engine(
        self, request: WeightTransferInitRequest | dict
    ) -> None:
        """Initialize weight transfer for RL training.

        Args:
            request: Weight transfer initialization request with backend-specific info

        """
        init_info_dict = (
            request["init_info"] if isinstance(request, dict) else request.init_info
        )

        self.llm_engine.collective_rpc(
            "init_weight_transfer_engine", kwargs={"init_info": init_info_dict}
        )

    def shutdown_weight_transfer_engine(self) -> None:
        """Release the trainer connection without shutting down inference."""
        self.llm_engine.collective_rpc("shutdown_weight_transfer_engine")

    def reload_weights(
        self,
        weights_iterator: Iterable[tuple[str, torch.Tensor]] | None = None,
        weights_path: str | None = None,
        is_checkpoint_format: bool = True,
    ) -> None:
        """Reload the model weights in place, between generate calls, and reset
        the caches computed with the old weights: the prefix (KV) cache, the
        KV connector's cache and the encoder cache. The multi-modal processor
        cache is cleared too, as `reset_mm_cache()` does.

        The errors listed below leave the weights unchanged. An error raised
        during the reload itself leaves them incomplete until a reload
        succeeds.

        Args:
            weights_iterator: `(name, tensor)` pairs named as in the
                checkpoint, for example a trainer's `named_parameters()`, for
                one full update. It is consumed once and in order, and each
                tensor is copied or written into its parameter before the next
                one is pulled, so the caller may then reuse it. The
                worker must run in this process: set
                `VLLM_ENABLE_V1_MULTIPROCESSING=0` and use the `uni` or
                `external_launcher` executor backend. With `external_launcher`,
                every rank passes the full tensors.
            weights_path: A checkpoint to load instead, of the same
                architecture. Works with every executor backend. With neither
                argument, the last `weights_path` is reloaded, or the startup
                checkpoint if there was none.
            is_checkpoint_format: Set to False if the tensors are already in
                the kernel format (processed and sharded).

        Raises:
            ValueError: Both sources are given, or `weights_iterator` cannot
                reach the workers.
            RuntimeError: A request is unfinished, the weights are asleep, a
                weight update begun with `start_weight_update` is unfinished,
                or `data_parallel_size` is above 1.

        """
        self.llm_engine.reload_weights(
            weights_iterator, weights_path, is_checkpoint_format
        )

    def start_weight_update(self) -> None:
        """Start a new weight update."""
        self.llm_engine.collective_rpc("start_weight_update")

    def start_draft_weight_update(self) -> None:
        """Start a new weight update targeting the speculative draft model."""
        self.llm_engine.collective_rpc("start_draft_weight_update")

    def update_weights(self, request: WeightTransferUpdateRequest | dict) -> None:
        """Update the weights of the model.

        Args:
            request: Weight update request with backend-specific update info

        """
        update_info_dict = (
            request["update_info"] if isinstance(request, dict) else request.update_info
        )

        self.llm_engine.collective_rpc(
            "update_weights", kwargs={"update_info": update_info_dict}
        )

    def finish_weight_update(self, weight_version: str | None = None) -> None:
        """Finish the weight update and set its version if provided."""
        self.llm_engine.collective_rpc("finish_weight_update")
        if weight_version is not None:
            self.llm_engine.set_weight_version(weight_version)

    def update_weight_version(self, new_version: str) -> None:
        """Set the weight version without updating weights."""
        self.llm_engine.set_weight_version(new_version)

    def get_weight_version(self) -> str:
        """Return the latest committed weight version."""
        return self.llm_engine.get_weight_version()
