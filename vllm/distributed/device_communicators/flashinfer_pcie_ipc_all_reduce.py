# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FlashInfer PCIe CUDA-IPC all-reduce integration.

This backend targets small tensor-parallel all-reduces on a single PCIe-only
node.  Its workspace has a stricter lifetime and stream contract than the
existing FlashInfer MNNVL/TRT-LLM all-reduce implementation, so it intentionally
lives behind a separate wrapper. ``VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC``
selects auto (unset), forced (``1``) or disabled (``0``) mode.
"""

from collections.abc import Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from vllm.distributed.device_communicators.all_reduce_utils import (
    FLASHINFER_PCIE_IPC_ALL_REDUCE_MAX_SIZES,
)
from vllm.distributed.device_communicators.custom_all_reduce import (
    _all_ranks_true,
    _can_p2p,
    _is_fully_connected,
)
from vllm.distributed.parallel_state import in_the_same_node_as
from vllm.logger import init_logger
from vllm.platforms import current_platform

if TYPE_CHECKING:
    from vllm.v1.worker.gpu_worker import Worker

logger = init_logger(__name__)

_SUPPORTED_WORLD_SIZES = (2, 4, 8)
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16)

try:
    import flashinfer.comm as flashinfer_comm

    _pcie_ipc_available = hasattr(flashinfer_comm, "PcieIpcAllReduceWorkspace")
except ImportError:
    flashinfer_comm = None  # type: ignore[assignment]
    _pcie_ipc_available = False


def _pcie_ipc_kernels_load() -> bool:
    """Whether FlashInfer's PCIe IPC kernels load: from its kernel cache, or
    JIT-built here, which needs a CUDA toolkit."""
    try:
        from flashinfer.comm.pcie_ipc_ar import get_pcie_ipc_comm_module

        get_pcie_ipc_comm_module()
    except Exception as e:
        logger.debug("FlashInfer PCIe IPC kernels failed to load: %s", e)
        return False
    return True


class FlashInferPcieIpcAllReduce:
    """vLLM lifecycle wrapper for FlashInfer's PCIe IPC all-reduce.

    ``force=False`` is auto mode (see ``VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC``):
    every unmet condition declines silently and dispatch falls through. Every
    check is rank-invariant or agreed across ranks, before any IPC allocation.
    """

    def __init__(
        self,
        group: ProcessGroup,
        tune_group: ProcessGroup,
        device: int | str | torch.device,
        force: bool = False,
    ) -> None:
        self.disabled = True
        self.force = force
        self.group = group
        self.tune_group = tune_group
        self.device = torch.device(device)
        self.world_size = dist.get_world_size(group)
        self.rank = dist.get_rank(group)
        self.workspace: Any | None = None
        self.hidden_dim = 0
        self.dtype: torch.dtype | None = None
        self.max_size: int | None = None

        if not _pcie_ipc_available:
            self._decline(
                "FlashInfer PCIe IPC all-reduce is unavailable: this FlashInfer "
                "build does not provide PcieIpcAllReduceWorkspace; falling back "
                "to another all-reduce backend."
            )
            return
        if not current_platform.is_cuda():
            self._decline("FlashInfer PCIe IPC all-reduce requires the CUDA platform.")
            return
        if self.world_size not in _SUPPORTED_WORLD_SIZES:
            self._decline(
                "FlashInfer PCIe IPC all-reduce does not support world_size=%d; "
                "supported sizes are %s.",
                self.world_size,
                _SUPPORTED_WORLD_SIZES,
            )
            return
        if not force:
            capability = current_platform.get_device_capability()
            capability_str = capability.as_version_str() if capability else "unknown"
            limits = FLASHINFER_PCIE_IPC_ALL_REDUCE_MAX_SIZES.get(capability_str, {})
            self.max_size = limits.get(self.world_size)
            if self.max_size is None:
                self._decline(
                    "FlashInfer PCIe IPC all-reduce is not auto-enabled on compute "
                    "capability %s at world_size=%d; set "
                    "VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=1 to force it.",
                    capability_str,
                    self.world_size,
                )
                return
        from vllm.distributed.parallel_state import _ENABLE_CUSTOM_ALL_REDUCE

        if not force and not _ENABLE_CUSTOM_ALL_REDUCE:
            self._decline(
                "FlashInfer PCIe IPC all-reduce is not auto-enabled because "
                "custom all-reduce is disabled."
            )
            return
        if not all(in_the_same_node_as(tune_group, source_rank=0)):
            self._decline(
                "FlashInfer PCIe IPC all-reduce requires every rank in the TP "
                "group to be on one node."
            )
            return
        # The IPC workspace maps every peer's buffer, so all ranks need P2P.
        # Agreed across ranks so every rank takes the same branch, rather than
        # some ranks failing later inside the workspace with a CUDART error.
        # Auto mode always runs the functional check: drivers can report P2P
        # that drops peer writes.
        can_p2p = _can_p2p(self.rank, self.world_size, functional=not force)
        if not _all_ranks_true(tune_group, can_p2p):
            if force:
                raise ValueError(
                    "VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=1 requires CUDA peer "
                    f"access between all {self.world_size} TP ranks, which this "
                    "platform does not provide. Unset "
                    "VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC to use another "
                    "all-reduce backend."
                )
            self._decline(
                "FlashInfer PCIe IPC all-reduce is disabled: the TP ranks lack "
                "full CUDA peer access."
            )
            return
        # Auto mode leaves fully NVLink-connected GPUs to custom all-reduce. The
        # vote is defensive: every rank queries the same gathered devices.
        if not force and not _all_ranks_true(
            tune_group,
            not _is_fully_connected(tune_group, self.device, self.world_size),
        ):
            self._decline(
                "FlashInfer PCIe IPC all-reduce is disabled: the TP GPUs are "
                "fully NVLink-connected."
            )
            return
        if not force and not _all_ranks_true(tune_group, _pcie_ipc_kernels_load()):
            self._decline(
                "FlashInfer PCIe IPC all-reduce is disabled: its kernels are not "
                "precompiled for this install and could not be built."
            )
            return

        # Setup is deferred until kernel_warmup, where the model hidden size and
        # exact CUDA Graph buckets are known. Until then dispatch falls through.
        self.disabled = False

    def _decline(self, msg: str, *args: Any, late: bool = False) -> None:
        """Stay disabled. Warn if forced on; in auto mode log at info if the
        backend was already reported as selected (``late``), else at debug."""
        self.disabled = True
        if self.force:
            logger.warning_once(msg, *args)
        elif late:
            logger.info_once(msg, *args)
        else:
            logger.debug_once(msg, *args)

    @property
    def initialized(self) -> bool:
        return not self.disabled and self.workspace is not None

    def setup(
        self,
        *,
        hidden_dim: int,
        dtype: torch.dtype,
        capture_sizes: Sequence[int],
        tune_cache: Path,
    ) -> None:
        """Allocate, tune, and prepare the exact graph-capture shapes."""
        if self.disabled or self.workspace is not None:
            return
        if dtype not in _SUPPORTED_DTYPES:
            self._decline(
                "FlashInfer PCIe IPC all-reduce does not support dtype=%s; "
                "falling back to another all-reduce backend.",
                dtype,
                late=True,
            )
            return

        sizes = {int(size) for size in capture_sizes if size > 0}
        # Auto mode sizes the workspace, and so the tuned set, to the batches
        # under its limit; supports() rejects larger inputs, which fall through.
        if self.max_size is not None:
            max_tokens = self.max_size // (hidden_dim * dtype.itemsize)
            sizes = {size for size in sizes if size <= max_tokens}
        batches = tuple(sorted(sizes))
        if not batches:
            self._decline(
                "FlashInfer PCIe IPC all-reduce has no CUDA Graph capture sizes "
                "to prepare within its size limit; falling back to another "
                "all-reduce backend.",
                late=True,
            )
            return
        max_numel = batches[-1] * int(hidden_dim)
        # FlashInfer rejects a capacity that is not whole 16-byte packs.
        if self.max_size is not None and max_numel * dtype.itemsize % 16:
            self._decline(
                "FlashInfer PCIe IPC all-reduce does not support hidden_dim=%d "
                "with %d tokens in %s; falling back to another all-reduce backend.",
                hidden_dim,
                batches[-1],
                dtype,
                late=True,
            )
            return

        self.hidden_dim = int(hidden_dim)
        self.dtype = dtype
        workspace = flashinfer_comm.PcieIpcAllReduceWorkspace(
            group=self.group,
            max_numel=max_numel,
            dtype=dtype,
            tune_batches=batches,
            tune_cache=str(tune_cache),
        )
        self.workspace = workspace

        # tune() reuses a complete persisted cache and profiles only cache
        # misses. It is deliberately mandatory: FlashInfer's seed policy was
        # substantially slower than NCCL for the target TP4 decode workload.
        if not tune_cache.exists():
            logger.info_once(
                "Tuning FlashInfer PCIe IPC all-reduce for this machine. This "
                "runs once; results are cached in %s. Set "
                "VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=0 to skip this backend.",
                tune_cache,
            )
        torch.accelerator.synchronize(self.device)
        workspace.rebind_stream()
        workspace.tune(
            [self.hidden_dim],
            dtype=dtype,
            tune_group=self.tune_group,
        )
        workspace.prepare([(batch, self.hidden_dim) for batch in batches], dtype=dtype)
        torch.accelerator.synchronize(self.device)
        workspace.rebind_stream()
        logger.info_once(
            "Initialized FlashInfer PCIe IPC all-reduce for TP%d, hidden_dim=%d, "
            "dtype=%s, max_tokens=%d.",
            self.world_size,
            self.hidden_dim,
            dtype,
            batches[-1],
        )

    def should_use(self, inp: torch.Tensor) -> bool:
        workspace = self.workspace
        return bool(
            not self.disabled
            and workspace is not None
            and inp.is_cuda
            and inp.is_contiguous()
            and inp.dim() == 2
            and inp.shape[1] == self.hidden_dim
            and inp.dtype == self.dtype
            and workspace.supports(inp)
        )

    def all_reduce(self, inp: torch.Tensor) -> torch.Tensor:
        assert self.workspace is not None
        return self.workspace.all_reduce(inp)

    @contextmanager
    def capture(self):
        """Move the single-stream workspace to and from the capture stream."""
        workspace = self.workspace
        if workspace is None:
            yield
            return

        # The caller orders graph capture against normal execution. A device
        # sync makes that assertion explicit before relaxing FlashInfer's
        # single-stream guard. Captured launches themselves are exempt from the
        # guard, while capture warmups execute and bind to the capture stream.
        torch.accelerator.synchronize(self.device)
        workspace.rebind_stream()
        try:
            yield
        finally:
            torch.accelerator.synchronize(self.device)
            workspace.rebind_stream()

    def destroy(self) -> None:
        workspace = self.workspace
        if workspace is not None:
            workspace.destroy()
            self.workspace = None


def warmup_flashinfer_pcie_ipc_allreduce(worker: "Worker") -> None:
    """Initialize the TP PCIe IPC backend immediately before graph capture."""
    from vllm.distributed.device_communicators.cuda_communicator import (
        CudaCommunicator,
    )
    from vllm.distributed.parallel_state import get_tp_group
    from vllm.model_executor.warmup.flashinfer_autotune_cache import (
        resolve_flashinfer_autotune_file,
    )

    tp_group = get_tp_group()
    communicator = tp_group.device_communicator
    if not isinstance(communicator, CudaCommunicator):
        return
    pcie_comm = communicator.fi_pcie_ipc_ar_comm
    if pcie_comm is None or pcie_comm.disabled:
        return
    if worker.vllm_config.parallel_config.use_ubatching:
        pcie_comm._decline(
            "FlashInfer PCIe IPC all-reduce does not yet support DBO or "
            "multi-ubatch execution; falling back to another backend.",
            late=True,
        )
        return

    capture_sizes = worker.vllm_config.compilation_config.cudagraph_capture_sizes
    if not capture_sizes:
        pcie_comm._decline(
            "FlashInfer PCIe IPC all-reduce needs CUDA Graph capture sizes; "
            "falling back to another all-reduce backend.",
            late=True,
        )
        return

    base_cache = resolve_flashinfer_autotune_file(worker.model_runner)
    ranks = "-".join(str(rank) for rank in tp_group.ranks)
    tune_cache = base_cache.with_name(f"pcie_ipc_allreduce_tp_{ranks}.json")
    pcie_comm.setup(
        hidden_dim=worker.model_config.get_hidden_size(),
        dtype=worker.model_config.dtype,
        capture_sizes=capture_sizes,
        tune_cache=tune_cache,
    )
