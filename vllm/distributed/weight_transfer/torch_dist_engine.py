# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`torch_dist` weight transfer backend: the NCCL backend's protocol over
`torch.distributed`.

Same init info, wire format and engines as `nccl`; only the communicator
differs. It runs on any platform with a `torch.distributed` collective backend,
including accelerators that have no NCCL (XPU uses `xccl`).
"""

from dataclasses import dataclass
from typing import ClassVar

import torch

from vllm.distributed.weight_transfer.nccl_common import (
    NCCLRendezvous,
    NCCLWeightTransferInitInfo,
    _worker_group_rank,
)
from vllm.distributed.weight_transfer.nccl_engine import (
    NCCLTrainerInitInfo,
    NCCLTrainerWeightTransferEngine,
    NCCLWeightTransferEngine,
)
from vllm.distributed.weight_transfer.torch_dist_transport import TorchDistTransport


@dataclass(kw_only=True)
class TorchDistWeightTransferInitInfo(NCCLWeightTransferInitInfo):
    """Worker-side init info for `torch_dist`: the NCCL fields, TCP rendezvous
    only (an `ncclUniqueId` means nothing to `torch.distributed`)."""

    def __post_init__(self) -> None:
        if self.nccl_unique_id_b64:
            raise ValueError(
                "torch_dist weight transfer joins over master_address/master_port; "
                "nccl_unique_id_b64 is only for the nccl backend."
            )
        super().__post_init__()


@dataclass
class TorchDistTrainerInitInfo(NCCLTrainerInitInfo):
    """Trainer-side init info for `torch_dist`; fields as `NCCLTrainerInitInfo`."""

    backend: ClassVar[str] = "torch_dist"


def trainer_init(init_info: NCCLRendezvous | dict, rank: int = 0) -> TorchDistTransport:
    """Join the transfer group from the trainer, on the current device.

    The `torch_dist` counterpart of `nccl_common.trainer_init`, for trainers
    that drive the rendezvous themselves.
    """
    if isinstance(init_info, dict):
        address = init_info["master_address"]
        port = init_info["master_port"]
        world_size = init_info["world_size"]
    else:
        address = init_info.master_address
        port = init_info.master_port
        world_size = init_info.world_size
    return TorchDistTransport.create(
        address, port, rank, world_size, torch.accelerator.current_device_index()
    )


class TorchDistWeightTransferEngine(NCCLWeightTransferEngine):
    """Worker side of `torch_dist`: the NCCL engine over `TorchDistTransport`."""

    init_info_cls = TorchDistWeightTransferInitInfo

    def _open_worker_group(
        self, init_info: NCCLWeightTransferInitInfo
    ) -> TorchDistTransport:
        assert init_info.master_address is not None
        assert init_info.master_port is not None
        return TorchDistTransport.create(
            init_info.master_address,
            init_info.master_port,
            _worker_group_rank(init_info.rank_offset, self.parallel_config),
            init_info.world_size,
            torch.accelerator.current_device_index(),
        )


class TorchDistTrainerWeightTransferEngine(NCCLTrainerWeightTransferEngine):
    """Trainer side of `torch_dist`: the NCCL trainer engine over
    `TorchDistTransport`."""

    init_info_cls = TorchDistTrainerInitInfo

    def _open_trainer_endpoint(self, init_info: NCCLTrainerInitInfo) -> None:
        self.model_update_group = trainer_init(init_info, self._group_rank)
