# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

import vllm.envs as envs
from vllm.distributed.device_communicators.all_reduce_utils import (
    SYMM_MEM_ALL_REDUCE_MAX_SIZES,
)
from vllm.distributed.device_communicators.nvlink_fabric import (
    SymmetricMemoryTopology,
    get_symmetric_memory_topology,
)
from vllm.logger import init_logger
from vllm.platforms import current_platform

try:
    import torch.distributed._symmetric_memory as torch_symm_mem

    symm_mem_available = True
except ImportError:
    symm_mem_available = False

logger = init_logger(__name__)


def uses_nccl_symm_mem_backend(device: torch.device) -> bool:
    """Whether this process selected PyTorch's NCCL symmetric-memory backend.

    That backend rendezvouses through a group's NCCL communicator, so callers
    must name an NCCL process group rather than a Gloo one.
    """
    if not symm_mem_available or device.type != "cuda":
        return False
    get_backend = getattr(torch_symm_mem, "get_backend", None)
    return get_backend is not None and get_backend(device) == "NCCL"


def select_nccl_symm_mem_backend() -> None:
    """Select PyTorch's NCCL symmetric-memory backend for this process.

    The backend is process-wide, so this must run before any symmetric memory
    is allocated. vLLM's symmetric-memory users then rendezvous on the NCCL
    device group (see `uses_nccl_symm_mem_backend`).
    """
    if not symm_mem_available:
        raise RuntimeError("PyTorch symmetric memory is not available.")
    try:
        torch_symm_mem.set_backend("NCCL")
    except RuntimeError as error:
        raise RuntimeError(
            "Cannot select PyTorch's NCCL symmetric-memory backend: another "
            "backend is already in use in this process."
        ) from error
    logger.info_once("Using PyTorch's NCCL symmetric-memory backend.")


class SymmMemCommunicator:
    _WORLD_SIZES_MULTIMEM = {
        "9.0": [4, 6, 8],
        "10.0": [6, 8],
        "10.3": [6, 8],
        "10.7": [6, 8],  # sm_107 (Rubin): reuse 10.3 thresholds
    }

    def __init__(
        self,
        group: ProcessGroup,
        device: int | str | torch.device,
        # add options for testing
        force_multimem: bool | None = None,
        max_size_override: int | None = None,
        symm_mem_group: ProcessGroup | None = None,
    ):
        """`group` is the CPU group; `symm_mem_group`, when given, is the
        group to rendezvous on (the NCCL group under the NCCL backend)."""
        self.disabled = True

        if not symm_mem_available:
            return

        if not current_platform.is_cuda():
            logger.warning("SymmMemCommunicator: symmetric memory is not available.")
            return
        if isinstance(device, int):
            device = torch.device(f"cuda:{device}")
        elif isinstance(device, str):
            device = torch.device(device)
        torch.accelerator.set_device_index(device)
        self.dtype = torch.bfloat16
        self.device = device
        self.group = group
        self.symm_mem_group = symm_mem_group or group
        self.world_size = dist.get_world_size(self.group)
        capability = current_platform.get_device_capability()
        if capability is None:
            logger.warning(
                "SymmMemCommunicator: device capability is unknown, "
                "communicator is not available."
            )
            return
        self.device_capability = capability.as_version_str()
        if self.device_capability not in SYMM_MEM_ALL_REDUCE_MAX_SIZES:
            logger.warning(
                "SymmMemCommunicator: Device capability %s not supported, "
                "communicator is not available.",
                self.device_capability,
            )
            return
        if self.world_size not in SYMM_MEM_ALL_REDUCE_MAX_SIZES[self.device_capability]:
            logger.warning(
                "SymmMemCommunicator: World size %d not supported, "
                "communicator is not available.",
                self.world_size,
            )
            return
        if (
            get_symmetric_memory_topology(self.group)
            is SymmetricMemoryTopology.UNSUPPORTED
        ):
            logger.warning(
                "SymmMemCommunicator: the multi-node group does not share an "
                "NVLink fabric. Communicator is not available."
            )
            return
        # Use override max_size if provided, otherwise use default
        if max_size_override is not None:
            self.max_size = max_size_override
            logger.info(
                "SymmMemCommunicator: Using override max_size: %s bytes",
                self.max_size,
            )
        else:
            self.max_size = SYMM_MEM_ALL_REDUCE_MAX_SIZES[self.device_capability][
                self.world_size
            ]
        try:
            self.buffer = torch_symm_mem.empty(
                self.max_size // self.dtype.itemsize,
                device=self.device,
                dtype=self.dtype,
            )
            handle = torch_symm_mem.rendezvous(
                self.buffer, self.symm_mem_group.group_name
            )
        except RuntimeError as e:
            logger.warning_once(
                "SymmMemCommunicator: symmetric memory initialization failed: %s "
                "Communicator is not available. To suppress this warning set "
                "VLLM_ALLREDUCE_USE_SYMM_MEM=0",
                str(e),
            )
            return
        if handle.multicast_ptr == 0:
            logger.warning(
                "SymmMemCommunicator: symmetric memory "
                "multicast operations are not supported."
            )
            return
        self.force_multimem = force_multimem
        self.disabled = False
        if envs.VLLM_BATCH_INVARIANT:
            self.disabled = True

    def should_use_symm_mem(self, inp: torch.Tensor):
        if self.disabled:
            return False
        if inp.dtype != self.dtype:
            return False
        inp_size = inp.numel() * inp.element_size()
        if inp_size % 4 != 0:
            return False
        return inp_size <= self.max_size

    def all_reduce(
        self, inp: torch.Tensor, *, out: torch.Tensor | None = None
    ) -> torch.Tensor | None:
        if not self.should_use_symm_mem(inp):
            return None
        if out is None:
            out = torch.empty_like(inp)
        self.buffer[: inp.numel()].copy_(inp.view(-1))

        # Determine which algorithm to use
        use_multimem = False
        if self.force_multimem is not None:
            # Test override: use forced setting
            use_multimem = self.force_multimem
        else:
            # Normal logic: use multimem for supported world sizes
            use_multimem = (
                self.world_size in self._WORLD_SIZES_MULTIMEM[self.device_capability]
            )

        if use_multimem:
            torch.ops.symm_mem.multimem_all_reduce_(
                self.buffer[: inp.numel()], "sum", self.symm_mem_group.group_name
            )
        else:
            torch.ops.symm_mem.two_shot_all_reduce_(
                self.buffer[: inp.numel()], "sum", self.symm_mem_group.group_name
            )
        out.copy_(self.buffer[: inp.numel()].view(out.shape))
        return out


class SymmMemAllGather:
    """All-gather through a symmetric memory buffer with PyTorch's multimem kernel.

    The collective is a single kernel that synchronizes the ranks on the buffer's
    signal pads, so it can be captured where NCCL cannot: NCCL's default graph
    mixing adds event record and wait nodes, which the body of a CUDA graph
    conditional node may not hold. Creating one is collective over `group` and
    needs multicast support.
    """

    def __init__(self, group: ProcessGroup, device: torch.device, max_bytes: int):
        if not symm_mem_available:
            raise RuntimeError("SymmMemAllGather needs PyTorch symmetric memory.")
        self.group_name = group.group_name
        self.world_size = dist.get_world_size(group)
        self.max_bytes = max_bytes
        self.buffer = torch_symm_mem.empty(max_bytes, dtype=torch.uint8, device=device)
        handle = torch_symm_mem.rendezvous(self.buffer, self.group_name)
        if handle.multicast_ptr == 0:
            raise RuntimeError(
                "SymmMemAllGather needs symmetric memory multicast, which this "
                "platform does not support."
            )

    def all_gather(self, inp: torch.Tensor, dim: int = -1) -> torch.Tensor:
        """Every rank's `inp`, concatenated along `dim` in rank order."""
        if dim < 0:
            dim += inp.dim()
        inp = inp.contiguous()
        # The kernel's vector width (up to 16 bytes) follows the output's
        # alignment, not the input's.
        if inp.data_ptr() % 16 or inp.nbytes % 16:
            raise RuntimeError(
                "SymmMemAllGather: the input's address and size must be multiples "
                "of 16 bytes."
            )
        nbytes = inp.nbytes * self.world_size
        if nbytes > self.max_bytes:
            raise RuntimeError(
                f"SymmMemAllGather: gathering {nbytes} bytes exceeds its "
                f"{self.max_bytes}-byte buffer."
            )
        gathered = (
            self.buffer[:nbytes]
            .view(inp.dtype)
            .view(self.world_size * inp.shape[0], *inp.shape[1:])
        )
        torch.ops.symm_mem.multimem_all_gather_out(inp, self.group_name, gathered)
        # Copy out of the buffer, which the next all-gather overwrites.
        by_rank = gathered.view(self.world_size, *inp.shape).movedim(0, dim)
        out = torch.empty(by_rank.shape, dtype=inp.dtype, device=inp.device)
        out.copy_(by_rank)
        return out.view(
            *inp.shape[:dim], self.world_size * inp.shape[dim], *inp.shape[dim + 1 :]
        )
