# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FlashInfer PCIe CUDA-IPC all-reduce integration.

This backend targets small tensor-parallel all-reduces on a single PCIe-only
node.  Its workspace has a stricter lifetime and stream contract than the
existing FlashInfer MNNVL/TRT-LLM all-reduce implementation, so it intentionally
lives behind a separate wrapper.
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
    gpu_p2p_access_check,
)
from vllm.distributed.device_communicators.custom_all_reduce import _all_ranks_true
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

    Enabled only where supported: every unmet condition declines and dispatch
    falls through. Eligibility is agreed across the world group and P2P across
    the TP group before any IPC allocation, so every rank takes the same branch.
    """

    max_size: int | None = None

    def __init__(
        self,
        group: ProcessGroup,
        tune_group: ProcessGroup,
        device: int | str | torch.device,
    ) -> None:
        self.disabled = True
        self.group = group
        self.tune_group = tune_group
        self.device = torch.device(device)
        self.world_size = dist.get_world_size(group)
        self.rank = dist.get_rank(group)
        self.workspace: Any | None = None
        self.hidden_dim = 0
        self.dtype: torch.dtype | None = None

        from vllm.distributed.parallel_state import (
            _ENABLE_CUSTOM_ALL_REDUCE,
            get_world_group,
        )

        if self.world_size not in _SUPPORTED_WORLD_SIZES:
            self._decline(
                "FlashInfer PCIe IPC all-reduce does not support world_size=%d; "
                "supported sizes are %s.",
                self.world_size,
                _SUPPORTED_WORLD_SIZES,
            )
            return
        capability = current_platform.get_device_capability()
        capability_str = capability.as_version_str() if capability else "unknown"
        limits = FLASHINFER_PCIE_IPC_ALL_REDUCE_MAX_SIZES.get(capability_str, {})
        self.max_size = limits.get(self.world_size)
        # in_the_same_node_as is a TP-group collective; call it unconditionally
        # (never inside the short-circuiting `and` below).
        same_node = all(in_the_same_node_as(tune_group, source_rank=0))
        # gpu_p2p_access_check barriers on the world group the first time it
        # runs, so every world rank must agree to reach it or the eligible ranks
        # hang there. These preconditions are rank-local and can differ across
        # the world (heterogeneous GPUs or FlashInfer builds across PP stages, a
        # TP group split across nodes in only some groups), so vote on them over
        # the world group first. env=0 never builds this backend, so never votes.
        eligible = (
            _pcie_ipc_available
            and current_platform.is_cuda()
            and self.max_size is not None
            and _ENABLE_CUSTOM_ALL_REDUCE
            and same_node
        )
        if not _all_ranks_true(get_world_group().cpu_group, eligible):
            self._decline(
                "FlashInfer PCIe IPC all-reduce is disabled: not all ranks meet "
                "its preconditions (single-node PCIe, custom all-reduce, compute "
                "capability %s at world_size=%d).",
                capability_str,
                self.world_size,
            )
            return

        # The IPC workspace maps every peer's buffer, so all ranks need P2P.
        # Probe the TP group's own local devices, not TP ranks: the P2P cache
        # keys on logical local device indices, which differ from TP ranks when
        # a node holds more than one TP group (e.g. PP>1). The functional check
        # runs even under VLLM_SKIP_P2P_CHECK: drivers can report P2P that drops
        # peer writes. Agreed across ranks so every rank takes the same branch.
        devices = [0] * self.world_size
        dist.all_gather_object(devices, self.device.index, group=tune_group)
        logger.debug(
            "FlashInfer PCIe IPC all-reduce (TP%d) probing P2P among devices %s.",
            self.world_size,
            devices,
        )
        can_p2p = all(
            gpu_p2p_access_check(devices[self.rank], devices[peer])
            for peer in range(self.world_size)
            if peer != self.rank
        )
        if not _all_ranks_true(tune_group, can_p2p):
            self._decline(
                "FlashInfer PCIe IPC all-reduce is disabled: the TP ranks lack "
                "full CUDA peer access."
            )
            return
        if not _all_ranks_true(tune_group, _pcie_ipc_kernels_load()):
            self._decline(
                "FlashInfer PCIe IPC all-reduce is disabled: its kernels are not "
                "precompiled for this install and could not be built."
            )
            return

        # Setup is deferred until kernel_warmup, where the model hidden size and
        # exact CUDA Graph buckets are known. Until then dispatch falls through.
        self.disabled = False

    def _decline(self, msg: str, *args: Any, late: bool = False) -> None:
        """Stay disabled. Log at info if the backend was already reported as
        selected (`late`), else at debug."""
        self.disabled = True
        (logger.info_once if late else logger.debug_once)(msg, *args)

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
        # Size the workspace, and so the tuned set, to the batches under the
        # limit; supports() rejects larger inputs, which fall through.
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
        if max_numel * dtype.itemsize % 16:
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
