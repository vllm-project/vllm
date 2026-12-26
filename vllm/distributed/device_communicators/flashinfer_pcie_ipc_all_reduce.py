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

from vllm.config import get_current_vllm_config_or_none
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


class FlashInferPcieIpcAllReduce:
    """vLLM lifecycle wrapper for FlashInfer's PCIe IPC all-reduce."""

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
        self.hidden_dims: tuple[int, ...] = ()
        self.dtype: torch.dtype | None = None

        from vllm.distributed.parallel_state import (
            _ENABLE_CUSTOM_ALL_REDUCE,
            get_world_group,
        )

        if not current_platform.is_cuda():
            logger.debug_once(
                "FlashInfer PCIe IPC all-reduce requires the CUDA platform."
            )
            return
        # Under elastic EP, scale-up builds TP communicators only on joining
        # workers, so the world-group collectives below would be asymmetric.
        vllm_config = get_current_vllm_config_or_none()
        if vllm_config is not None and vllm_config.parallel_config.enable_elastic_ep:
            logger.debug_once(
                "FlashInfer PCIe IPC all-reduce is disabled with elastic EP."
            )
            return
        if self.world_size not in _SUPPORTED_WORLD_SIZES:
            logger.debug_once(
                "FlashInfer PCIe IPC all-reduce does not support world_size=%d; "
                "supported sizes are %s.",
                self.world_size,
                _SUPPORTED_WORLD_SIZES,
            )
            return
        device_index = 0 if self.device.index is None else self.device.index
        capability = current_platform.get_device_capability(device_index)
        self.max_size = (
            FLASHINFER_PCIE_IPC_ALL_REDUCE_MAX_SIZES.get(
                (capability.to_int(), self.world_size)
            )
            if capability is not None
            else None
        )
        # gpu_p2p_access_check barriers on the world group on first use, so all
        # world ranks must agree on eligibility first. Vote on local
        # preconditions before in_the_same_node_as so non-SM120 hosts skip it.
        world_cpu_group = get_world_group().cpu_group
        local_eligible = (
            _pcie_ipc_available
            and self.max_size is not None
            and _ENABLE_CUSTOM_ALL_REDUCE
        )
        if not _all_ranks_true(world_cpu_group, local_eligible):
            logger.debug_once(
                "FlashInfer PCIe IPC all-reduce is disabled: not all ranks meet "
                "its preconditions (flashinfer=%s, custom_all_reduce=%s, "
                "compute capability %s at world_size=%d).",
                _pcie_ipc_available,
                _ENABLE_CUSTOM_ALL_REDUCE,
                capability.as_version_str() if capability is not None else "unknown",
                self.world_size,
            )
            return
        same_node = all(in_the_same_node_as(tune_group, source_rank=0))
        if not _all_ranks_true(world_cpu_group, same_node):
            logger.debug_once(
                "FlashInfer PCIe IPC all-reduce is disabled: not all TP groups "
                "are within a single node."
            )
            return

        # gpu_p2p_access_check is keyed by logical local device indices
        # (0..num_dev-1), not TP ranks or visible ordinals. Always run the
        # functional probe even under VLLM_SKIP_P2P_CHECK since drivers can
        # report P2P that silently drops writes.
        local_rank = get_world_group().local_rank
        devices = [0] * self.world_size
        dist.all_gather_object(devices, local_rank, group=tune_group)
        logger.debug(
            "FlashInfer PCIe IPC all-reduce (TP%d) probing P2P among devices %s.",
            self.world_size,
            devices,
        )
        tune_rank = dist.get_rank(tune_group)
        can_p2p = all(
            gpu_p2p_access_check(local_rank, device)
            for peer, device in enumerate(devices)
            if peer != tune_rank
        )
        if not _all_ranks_true(tune_group, can_p2p):
            logger.debug_once(
                "FlashInfer PCIe IPC all-reduce is disabled: the TP ranks lack "
                "full CUDA peer access."
            )
            return

        # Setup is deferred until kernel_warmup, where the model hidden size and
        # exact CUDA Graph buckets are known. Until then dispatch falls through.
        self.disabled = False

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
        extra_hidden_dims: Sequence[int] = (),
    ) -> None:
        """Allocate, tune, and prepare the exact graph-capture shapes.

        `extra_hidden_dims` are narrower row widths the model also all-reduces
        (e.g. a latent MoE output); they share the workspace sized for
        `hidden_dim`."""
        if self.disabled or self.workspace is not None:
            return
        if dtype not in _SUPPORTED_DTYPES:
            self.disabled = True
            logger.info_once(
                "FlashInfer PCIe IPC all-reduce does not support dtype=%s; "
                "falling back to another all-reduce backend.",
                dtype,
            )
            return

        # FlashInfer requires whole 16-byte packs; filter capture sizes to those
        # that are aligned and within the per-capability size limit.
        sizes = {
            int(size)
            for size in capture_sizes
            if size > 0 and int(size) * int(hidden_dim) * dtype.itemsize % 16 == 0
        }
        if self.max_size is not None:
            max_tokens = self.max_size // (hidden_dim * dtype.itemsize)
            sizes = {size for size in sizes if size <= max_tokens}
        batches = tuple(sorted(sizes))
        if not batches:
            self.disabled = True
            logger.info_once(
                "FlashInfer PCIe IPC all-reduce has no supported CUDA Graph "
                "capture sizes within its size limit; falling back to another "
                "all-reduce backend."
            )
            return
        max_numel = batches[-1] * int(hidden_dim)

        self.hidden_dim = int(hidden_dim)
        self.hidden_dims = tuple(
            dict.fromkeys(
                [self.hidden_dim]
                + [int(h) for h in extra_hidden_dims if 0 < h <= self.hidden_dim]
            )
        )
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
            list(self.hidden_dims),
            dtype=dtype,
            tune_group=self.tune_group,
        )
        workspace.prepare(
            [(batch, hidden) for hidden in self.hidden_dims for batch in batches],
            dtype=dtype,
        )
        torch.accelerator.synchronize(self.device)
        workspace.rebind_stream()
        logger.info_once(
            "Initialized FlashInfer PCIe IPC all-reduce for TP%d, hidden_dims=%s, "
            "dtype=%s, max_tokens=%d.",
            self.world_size,
            ", ".join(map(str, self.hidden_dims)),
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
            and inp.shape[1] in self.hidden_dims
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
        pcie_comm.disabled = True
        logger.info_once(
            "FlashInfer PCIe IPC all-reduce does not yet support DBO or "
            "multi-ubatch execution; falling back to another backend."
        )
        return

    capture_sizes = worker.vllm_config.compilation_config.cudagraph_capture_sizes
    if not capture_sizes:
        pcie_comm.disabled = True
        logger.info_once(
            "FlashInfer PCIe IPC all-reduce needs CUDA Graph capture sizes; "
            "falling back to another all-reduce backend."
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
        extra_hidden_dims=_extra_all_reduce_widths(worker.model_config),
    )


def _extra_all_reduce_widths(model_config) -> tuple[int, ...]:
    """Row widths besides the hidden size that decode graphs all-reduce over
    TP: a latent MoE reduces its routed output at `moe_latent_size`."""
    latent = getattr(model_config.hf_text_config, "moe_latent_size", None)
    return (int(latent),) if latent else ()
