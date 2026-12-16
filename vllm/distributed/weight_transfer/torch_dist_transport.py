# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`torch.distributed` transport for the `torch_dist` weight-transfer backend.

Runs the NCCL engines' broadcasts over the platform's own collective backend
(`xccl` on XPU, `nccl` on CUDA), so it works where `libnccl` is missing.
"""

import atexit
import contextlib
import threading
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist

from vllm.logger import init_logger
from vllm.platforms import current_platform

if TYPE_CHECKING:
    from torch.distributed import ProcessGroup

logger = init_logger(__name__)


def _reap_process_group(pending: list["ProcessGroup"]) -> threading.Thread:
    """Free the group in `pending` on a background thread nobody waits for.

    Freeing an `xccl` group blocks until the other side leaves it too. The
    trainer usually finishes while the vLLM server keeps running, so freeing the
    group on the caller's thread would keep the trainer alive as long as the
    server. `abort()` and `shutdown()` don't help: the wait happens in the
    group's destructor. A daemon thread can wait there; Python exits without it.

    The group comes in a one-element list and the caller must keep no reference
    of its own: whoever drops the last reference runs the destructor, so it has
    to be this thread.
    """

    def reap() -> None:
        # `abort()` rather than `shutdown()`: abort drops the local state, while
        # shutdown asks the transport to finalize, which means waiting on a peer
        # that may never arrive (and on oneCCL, failing hard enough to take the
        # process down if it has already died). A transfer group has nothing in
        # flight to lose -- every round ends synchronized.
        with contextlib.suppress(Exception):
            pending[0].abort()
        while pending:
            pending.pop()  # the destructor lands here, on nobody's critical path

    thread = threading.Thread(
        target=reap, name="weight-transfer-pg-reaper", daemon=True
    )
    thread.start()
    return thread


class TorchDistTransport:
    """Broadcast over a `torch.distributed` group, shaped like `PyNcclCommunicator`.

    The group joins the trainer and the vLLM workers, outside vLLM's own world,
    so it is a separate stateless group and the sender is addressed by its rank
    in this group (`group_src`), not by a global rank. Not a
    `DeviceCommunicatorBase`: those wrap vLLM's own groups, and their
    `broadcast` takes no stream.
    """

    def __init__(
        self,
        process_group: "ProcessGroup",
        device: torch.device,
        rank: int,
    ) -> None:
        self.process_group = process_group
        self.device = device
        self.rank = rank
        self._reaper: threading.Thread | None = None
        self.disabled = False
        # Leave the group before the interpreter tears torch down. Nothing in
        # the weight-transfer control plane is required to close a communicator
        # (TRL only drops its reference), and a process that exits still holding
        # a live oneCCL group can block in the transport's own teardown.
        atexit.register(self.destroy)

    @classmethod
    def create(
        cls,
        master_address: str,
        master_port: int,
        rank: int,
        world_size: int,
    ) -> "TorchDistTransport":
        """Join the trainer<->worker transfer group on the current device.

        The caller must already have selected this process's accelerator: the
        backend binds its communicator to the current device on first use.
        """
        from vllm.distributed.utils import (
            stateless_init_torch_distributed_process_group,
        )

        device = torch.device(
            current_platform.device_type, torch.accelerator.current_device_index()
        )
        backend = current_platform.dist_backend
        logger.info(
            "Joining weight transfer group %s:%s as rank %d/%d over %s",
            master_address,
            master_port,
            rank,
            world_size,
            backend,
        )
        process_group = stateless_init_torch_distributed_process_group(
            host=master_address,
            port=master_port,
            rank=rank,
            world_size=world_size,
            backend=backend,
        )
        assert not isinstance(process_group, tuple)  # return_store=False
        return cls(process_group, device, rank)

    def broadcast(
        self,
        tensor: torch.Tensor,
        src: int = 0,
        stream: torch.Stream | None = None,
    ) -> None:
        """Broadcast one tensor from `src`'s rank *within the transfer group*.

        `stream` is the stream the caller wants the collective ordered against,
        matching `PyNcclCommunicator.broadcast`; `torch.distributed` uses the
        current stream, so honor it by entering it.
        """
        if self.disabled:
            # A destroyed transport has no group, and `group=None` would mean
            # torch's default (world) group.
            raise RuntimeError("weight transfer group is already destroyed")
        ctx = stream if stream is not None else contextlib.nullcontext()
        with ctx:
            dist.broadcast(tensor, group_src=src, group=self.process_group)
        # `broadcast` returns before the peer has the data, so the sender can run
        # ahead, and oneCCL deadlocks once the two ends are more than a few
        # broadcasts apart. Waiting for the peer after each one keeps them in
        # step. Cost on 2x B60: ~0.2% of a packed transfer (a few broadcasts),
        # 3-14% unpacked (one per tensor, 1-8 GB of weights).
        dist.barrier(group=self.process_group)

    def destroy(self) -> None:
        """Leave the transfer group without waiting for the other end.

        Whichever side finishes first faces a peer that is still in the group, so
        nothing here may depend on that peer -- and leaving the group is exactly
        what can block on one, so `_reap_process_group` takes it from here. The
        communicator itself is unusable the moment this returns.
        """
        if self.process_group is None:
            return
        # Drop the exit hook with the group: it holds a strong reference to this
        # communicator, and a long-lived process that builds one per update round
        # would otherwise accumulate a registration for each.
        atexit.unregister(self.destroy)
        # Hand the group over by list, holding no reference to it here, so the
        # reaper thread drops the last one (see its docstring).
        pending = [self.process_group]
        self.process_group = None  # type: ignore[assignment]
        self.disabled = True
        self._reaper = _reap_process_group(pending)
