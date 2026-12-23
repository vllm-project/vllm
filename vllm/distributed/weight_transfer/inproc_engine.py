# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""In-process weight transfer: the trainer and the vLLM worker share a process
(e.g. `external_launcher`), so weights are passed by reference."""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, Self

import torch

from vllm import envs
from vllm.config.weight_transfer import WeightTransferConfig
from vllm.distributed.weight_transfer.base import (
    TrainerInitInfo,
    TrainerWeightTransferEngine,
    VLLMWeightSyncClient,
    WeightSource,
    WeightTransferEngine,
    WeightTransferInitInfo,
    WeightTransferUpdateInfo,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig


@dataclass
class InprocWeightTransferInitInfo(WeightTransferInitInfo):
    pass


@dataclass
class InprocTrainerInitInfo(TrainerInitInfo):
    """Each trainer rank updates its own in-process `LLM`, so every rank sends."""

    backend: ClassVar[str] = "inproc"

    @property
    def is_sender(self) -> bool:
        return True


@dataclass
class InprocWeightTransferUpdateInfo(WeightTransferUpdateInfo):
    weights: Iterable[tuple[str, torch.Tensor]]
    """Checkpoint-format `(name, tensor)` pairs, consumed once in order. Each tensor
    only needs to remain valid until the next item is pulled: direct reload writes
    in place immediately, and the layerwise fallback clones each tensor on pull."""


class InprocWeightTransferEngine(
    WeightTransferEngine[InprocWeightTransferInitInfo, InprocWeightTransferUpdateInfo]
):
    """Loads tensors handed over by reference from a trainer in this process."""

    init_info_cls = InprocWeightTransferInitInfo
    update_info_cls = InprocWeightTransferUpdateInfo

    def __init__(
        self,
        config: WeightTransferConfig,
        vllm_config: "VllmConfig",
        device: torch.device,
        model: torch.nn.Module,
    ) -> None:
        backend = vllm_config.parallel_config.distributed_executor_backend
        if envs.VLLM_ENABLE_V1_MULTIPROCESSING or backend not in (
            "uni",
            "external_launcher",
        ):
            raise ValueError(
                "The 'inproc' weight transfer backend needs the worker in the "
                "trainer's process: use distributed_executor_backend "
                "'external_launcher' or 'uni' with "
                f"VLLM_ENABLE_V1_MULTIPROCESSING=0 (got {backend!r}, "
                "VLLM_ENABLE_V1_MULTIPROCESSING="
                f"{int(envs.VLLM_ENABLE_V1_MULTIPROCESSING)}). For a worker in "
                "another process, use 'ipc' or 'nccl'."
            )
        super().__init__(config, vllm_config, device, model)

    def init_transfer_engine(self, init_info: InprocWeightTransferInitInfo) -> None:
        pass

    def start_weight_update(self) -> None:
        from vllm.model_executor.model_loader.reload import start_reload

        start_reload(self.model)

    def finish_weight_update(self) -> None:
        from vllm.model_executor.model_loader.reload import finish_reload

        finish_reload(
            self.model,
            self.model_config,
            self.device,
            allow_partial=self.config.allow_partial_updates,
        )

    @torch.no_grad()
    def receive_weights(self, update_info: InprocWeightTransferUpdateInfo) -> None:
        from vllm.model_executor.model_loader.reload.direct import reloads_directly

        weights = update_info.weights
        if not reloads_directly(self.model):
            # Layerwise reload buffers a layer's tensors until the layer is
            # complete, while a trainer iterator (e.g. ZeRO-3 gather or LoRA
            # merge) may reuse or free a tensor on the next pull.
            weights = ((name, tensor.detach().clone()) for name, tensor in weights)
        self.model.load_weights(weights)

    def shutdown(self) -> None:
        pass


class InprocTrainerWeightTransferEngine(  # unref: ignore[unused-class]
    TrainerWeightTransferEngine[InprocTrainerInitInfo]
):
    """Trainer side of `inproc`: every rank streams its source's full tensors
    into its own `LLM` through a client in this process, such as
    `LLMWeightSyncClient`."""

    init_info_cls = InprocTrainerInitInfo

    @classmethod
    def trainer_init(
        cls,
        init_info: InprocTrainerInitInfo,
        *,
        client: VLLMWeightSyncClient,
        source: WeightSource | None = None,
    ) -> Self:
        from vllm.distributed.weight_transfer.clients import (
            HTTPVLLMWeightSyncClient,
            RayVLLMWeightSyncClient,
        )

        if isinstance(client, (HTTPVLLMWeightSyncClient, RayVLLMWeightSyncClient)):
            raise TypeError(
                "The 'inproc' backend passes tensors by reference, which cannot "
                f"cross {type(client).__name__}; use LLMWeightSyncClient."
            )
        if source is None:
            raise ValueError("Inproc trainer weight transfer requires a WeightSource.")
        if not source.implements_iter_full():
            raise TypeError(
                f"'inproc' loads full tensors, but {type(source).__name__} does not "
                "implement iter_full()."
            )
        if len(source.owned_names(init_info.rank)) != len(source.metadata):
            raise ValueError(
                f"rank {init_info.rank} does not own every parameter, but 'inproc' "
                "needs every trainer rank to send every parameter to its own LLM."
            )
        client.init_weight_transfer_engine({})
        return cls(
            client=client,
            source=source,
            is_sender=init_info.is_sender,
            rank=init_info.rank,
        )

    def send_weights(self) -> None:
        assert self.source is not None
        self.client.start_weight_update()
        self.client.update_weights({"weights": self.source.iter_full()})
        self.client.finish_weight_update()
