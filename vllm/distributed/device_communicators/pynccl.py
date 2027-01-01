# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


# ===================== import region =====================
import contextlib
import threading
from typing import Any

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup, ReduceOp

import vllm.envs as envs
from vllm.distributed.device_communicators.pynccl_wrapper import (
    NCCL_UNIQUE_ID_BYTES,
    NCCLLibrary,
    buffer_type,
    cudaStream_t,
    ncclComm_t,
    ncclDataTypeEnum,
    ncclRedOpTypeEnum,
    ncclUniqueId,
)
from vllm.distributed.utils import StatelessProcessGroup
from vllm.logger import init_logger
from vllm.utils.torch_utils import current_stream

logger = init_logger(__name__)

_warmup_tls = threading.local()


def _warmup_deferred() -> bool:
    return getattr(_warmup_tls, "deferred", False)


@contextlib.contextmanager
def defer_comm_warmup_on_rocm():
    """Build communicators on this thread without their warm-up on ROCm, where
    the warm-up can deadlock if built next to a live engine whose existing
    communicators still have collectives in flight; instead the warm-up is
    deferred to when the engine is quiet (during commit).
    """
    from vllm.platforms import current_platform

    if not current_platform.is_rocm():
        yield
        return
    prev = _warmup_deferred()
    _warmup_tls.deferred = True
    try:
        yield
    finally:
        _warmup_tls.deferred = prev


_NCCL_SYMM_OPS_REGISTERED = False

_NCCL_SUSPEND_MEM = 0x01


def register_nccl_symmetric_ops(pynccl_comm):
    from vllm.distributed.device_communicators.pynccl_allocator import (
        nccl_symm_mem_context,
    )
    from vllm.utils.torch_utils import direct_register_custom_op

    global _NCCL_SYMM_OPS_REGISTERED
    if _NCCL_SYMM_OPS_REGISTERED:
        return
    _NCCL_SYMM_OPS_REGISTERED = True

    def all_reduce_symmetric_with_copy_impl(input_tensor: torch.Tensor) -> torch.Tensor:
        with nccl_symm_mem_context(pynccl_comm):
            symm_input = torch.empty_like(input_tensor)
            symm_output = torch.empty_like(input_tensor)
        symm_input.copy_(input_tensor)
        symm_output = pynccl_comm.all_reduce(symm_input, symm_output)
        return symm_output

    def all_reduce_symmetric_with_copy_fake(input_tensor: torch.Tensor) -> torch.Tensor:
        return torch.empty_like(input_tensor)

    direct_register_custom_op(
        op_name="all_reduce_symmetric_with_copy",
        op_func=all_reduce_symmetric_with_copy_impl,
        fake_impl=all_reduce_symmetric_with_copy_fake,
    )


# `.active`: the breakable capture (vllm.compilation.breakable_cudagraph) on
# this thread that runs NCCL collectives as eager steps, if any.
eager_collectives_capture = threading.local()


def _group_name(comm: "PyNcclCommunicator") -> str:
    """The unique name of the group coordinator that owns `comm`."""
    from vllm.distributed import parallel_state

    for name, ref in parallel_state._groups.items():
        group = ref()
        device_comm = None if group is None else group.device_communicator
        if getattr(device_comm, "pynccl_comm", None) is comm:
            return name
    raise RuntimeError("This PyNccl communicator belongs to no vLLM group.")


def _group_comm(group_name: str) -> "PyNcclCommunicator":
    """The PyNccl communicator of the vLLM group `group_name`."""
    from vllm.distributed import parallel_state

    group = parallel_state._groups[group_name]()
    comm = getattr(getattr(group, "device_communicator", None), "pynccl_comm", None)
    assert comm is not None, f"vLLM group {group_name} has no PyNccl communicator"
    return comm


def pynccl_all_reduce_into(
    in_tensor: torch.Tensor, out_tensor: torch.Tensor, group_name: str
) -> None:
    """Sum-all-reduce `in_tensor` into `out_tensor` (an eager step)."""
    _group_comm(group_name).all_reduce(in_tensor, out_tensor)


def pynccl_gather_scatter_into(
    collective: str,
    out_tensor: torch.Tensor,
    in_tensor: torch.Tensor,
    group_name: str,
    *sizes: list[int],
) -> None:
    """Run `collective` (all_gather, all_gatherv, reduce_scatter or
    reduce_scatterv, summing) from `in_tensor` into `out_tensor` (an eager
    step)."""
    getattr(_group_comm(group_name), collective)(out_tensor, in_tensor, *sizes)


class PyNcclCommunicator:
    # None for communicators built via `from_unique_id_bytes` (no process group).
    group: ProcessGroup | StatelessProcessGroup | None

    def __init__(
        self,
        group: ProcessGroup | StatelessProcessGroup,
        device: int | str | torch.device,
        library_path: str | None = None,
    ):
        """Args:
            group: the process group to work on. If None, it will use the
                default process group.
            device: the device to bind the PyNcclCommunicator to. If None,
                it will be bound to f"cuda:{local_rank}".
            library_path: the path to the NCCL library. If None, it will
                use the default library path.
        It is the caller's responsibility to make sure each communicator
        is bind to a unique device.

        """
        if not isinstance(group, StatelessProcessGroup):
            assert dist.is_initialized()
            assert dist.get_backend(group) != dist.Backend.NCCL, (
                "PyNcclCommunicator should be attached to a non-NCCL group."
            )
            # note: this rank is the rank in the group
            self.rank = dist.get_rank(group)
            self.world_size = dist.get_world_size(group)
        else:
            self.rank = group.rank
            self.world_size = group.world_size

        self.group = group

        # if world_size == 1, no need to create communicator
        if self.world_size == 1 or envs.VLLM_DISABLE_PYNCCL:
            self.available = False
            self.disabled = True
            return
        try:
            self.nccl = NCCLLibrary(library_path)
        except Exception:
            # disable because of missing NCCL library
            # e.g. in a non-GPU environment
            self.available = False
            self.disabled = True
            return

        self.available = True
        self.disabled = False
        self._suspended = False

        self.nccl_version = self.nccl.ncclGetRawVersion()
        if self.rank == 0:
            # get the unique id from NCCL
            self.unique_id = self.nccl.ncclGetUniqueId()
            logger.info_once("vLLM is using nccl==%s", self.nccl.ncclGetVersion())
        else:
            # construct an empty unique id
            self.unique_id = ncclUniqueId()

        if not isinstance(group, StatelessProcessGroup):
            tensor = torch.ByteTensor(list(self.unique_id.internal))
            ranks = dist.get_process_group_ranks(group)
            # arg `src` in `broadcast` is the global rank
            dist.broadcast(tensor, src=ranks[0], group=group)
            byte_list = tensor.tolist()
            for i, byte in enumerate(byte_list):
                self.unique_id.internal[i] = byte
        else:
            self.unique_id = group.broadcast_obj(self.unique_id, src=0)
        self._init_comm(device)

    def _init_comm(self, device: int | str | torch.device) -> None:
        """Create the communicator on `device` from the already-resolved
        `self.unique_id` / `self.rank` / `self.world_size`, then run the
        one-element warm-up all_reduce. Shared by `__init__` and
        `from_unique_id_bytes` so the init handshake stays identical on both.
        """
        if isinstance(device, int):
            device = torch.device(f"cuda:{device}")
        elif isinstance(device, str):
            device = torch.device(device)
        # now `device` is a `torch.device` object
        assert isinstance(device, torch.device)
        self.device = device
        # nccl communicator and stream will use this device
        # Streams with their own communicator; the others use self.comm.
        self._stream_comms: dict[int, PyNcclCommunicator] = {}
        with torch.accelerator.device_index(device.index):
            self.comm: ncclComm_t = self.nccl.ncclCommInitRank(
                self.world_size, self.unique_id, self.rank
            )

            if _warmup_deferred():
                return

            stream = current_stream()
            # A small all_reduce for warmup.
            data = torch.zeros(1, device=device)
            self.all_reduce(data)
            stream.synchronize()
            del data

    @classmethod
    def from_unique_id_bytes(
        cls,
        unique_id_bytes: bytes,
        rank: int,
        world_size: int,
        device: int | str | torch.device,
        library_path: str | None = None,
    ) -> "PyNcclCommunicator":
        """Build a communicator from pre-shared `ncclUniqueId` bytes.

        For peers that cannot join a `StatelessProcessGroup` / TCPStore (e.g. a
        torch-free JAX trainer): every rank passes the same id, minted once via
        `ncclGetUniqueId` and shared out of band. There is no barrier, so all
        ranks must enter init concurrently or `ncclCommInitRank` hangs.

        Warm-up handshake: immediately after `ncclCommInitRank` this issues a
        one-element `all_reduce` (mirroring `__init__`). It is a collective,
        so every peer -- including a foreign, non-vLLM rank -- must issue a
        matching one-element `all_reduce` before any other collective, or all
        ranks deadlock.
        """
        if len(unique_id_bytes) != NCCL_UNIQUE_ID_BYTES:
            raise ValueError(
                f"expected a {NCCL_UNIQUE_ID_BYTES}-byte NCCL unique id, "
                f"got {len(unique_id_bytes)} bytes"
            )
        if not 0 <= rank < world_size:
            raise ValueError(f"rank {rank} out of range for world_size {world_size}")

        self = cls.__new__(cls)
        self.rank = rank
        self.world_size = world_size
        self.group = None

        if self.world_size == 1 or envs.VLLM_DISABLE_PYNCCL:
            self.available = False
            self.disabled = True
            return self
        try:
            self.nccl = NCCLLibrary(library_path)
        except Exception as e:
            # Unlike the TCPStore path, silently disabling here leaves the peer
            # blocked in ncclCommInitRank until timeout. The caller explicitly
            # asked to join from a unique id, so fail loudly instead.
            raise RuntimeError(
                "failed to load the NCCL library for unique-id rendezvous"
            ) from e

        self.available = True
        self.disabled = False
        self.nccl_version = self.nccl.ncclGetRawVersion()
        self.unique_id = self.nccl.unique_id_from_bytes(unique_id_bytes)
        self._init_comm(device)
        return self

    def destroy(self):
        if self.available and not self.disabled:
            for stream_comm in self._stream_comms.values():
                stream_comm.destroy()
            # ncclCommAbort can block until all CUDA graphs that
            # captured NCCL ops on this comm are destroyed — and
            # those graphs are released later in this same main-
            # thread teardown, so a direct call here self-deadlocks.
            # Run it in a daemon thread with a timeout: the main
            # thread proceeds, the graphs drop, and the abort returns.
            # The thread must not reference self: if it outlives the join
            # and finishes during interpreter shutdown, freeing self.group
            # there releases the GIL in a C++ destructor and aborts.
            nccl, comm, device_index = self.nccl, self.comm, self.device.index

            def _abort():
                with torch.accelerator.device_index(device_index):
                    nccl.ncclCommAbort(comm)

            abort_thread = threading.Thread(target=_abort, daemon=True)
            abort_thread.start()
            abort_thread.join(timeout=5.0)
            self.available = False
            self.disabled = True

    def _stream_handle(self, stream: torch.Stream) -> int:
        if not isinstance(stream, torch.Stream):
            raise TypeError(
                f"Unsupported stream type: {type(stream)}. "
                "Expected torch.cuda.Stream or torch.Stream."
            )
        stream_device = stream.device
        if stream_device != self.device:
            raise ValueError(
                f"Stream device {stream_device} does not match "
                f"communicator device {self.device}"
            )
        return stream.native_handle

    def bind_stream(self, stream: torch.Stream) -> None:
        """Give the collectives issued on `stream` their own communicator, so
        they never share one with collectives on a concurrent stream. Collective."""
        if self.disabled:
            return
        stream_handle = self._stream_handle(stream)
        if stream_handle in self._stream_comms:
            return
        assert self.group is not None
        self._stream_comms[stream_handle] = PyNcclCommunicator(self.group, self.device)

    def _resolve_stream(
        self, stream: torch.Stream | None
    ) -> tuple[ncclComm_t, cudaStream_t]:
        handle = self._stream_handle(current_stream() if stream is None else stream)
        stream_comm = self._stream_comms.get(handle) if self._stream_comms else None
        comm = self.comm if stream_comm is None else stream_comm.comm
        return comm, cudaStream_t(handle)

    def all_reduce(
        self,
        in_tensor: torch.Tensor,
        out_tensor: torch.Tensor = None,
        op: ReduceOp = ReduceOp.SUM,
        stream: torch.Stream | None = None,
    ) -> torch.Tensor:
        if self.disabled:
            return None
        # nccl communicator created on a specific device
        # will only work on tensors on the same device
        # otherwise it will cause "illegal memory access"
        assert in_tensor.device == self.device, (
            f"this nccl communicator is created to work on {self.device}, "
            f"but the input tensor is on {in_tensor.device}"
        )

        capture = getattr(eager_collectives_capture, "active", None)
        if capture is not None and capture._capturing:
            return self._all_reduce_eager_step(
                capture, in_tensor, out_tensor, op, stream
            )

        comm, nccl_stream = self._resolve_stream(stream)
        if out_tensor is None:
            out_tensor = torch.empty_like(in_tensor)

        self.nccl.ncclAllReduce(
            buffer_type(in_tensor.data_ptr()),
            buffer_type(out_tensor.data_ptr()),
            in_tensor.numel(),
            ncclDataTypeEnum.from_torch(in_tensor.dtype),
            ncclRedOpTypeEnum.from_torch(op),
            comm,
            nccl_stream,
        )
        return out_tensor

    def _all_reduce_eager_step(
        self,
        capture: Any,
        in_tensor: torch.Tensor,
        out_tensor: torch.Tensor | None,
        op: ReduceOp,
        stream: torch.Stream | None,
    ) -> torch.Tensor:
        """Inside a breakable capture that asks for eager collectives (CUDA
        graph persistence): run the all-reduce as an eager step instead of
        capturing it, since a restored graph cannot hold an NCCL kernel."""
        from vllm.compilation.breakable_cudagraph import EagerStep
        from vllm.utils.torch_utils import weak_ref_tensor

        if op != ReduceOp.SUM or stream is not None:
            raise RuntimeError(
                "An NCCL all-reduce with a non-default op or stream cannot run "
                "as an eager step of a breakable CUDA graph capture."
            )
        if out_tensor is None:
            out_tensor = torch.empty_like(in_tensor)
        capture.add_eager(
            EagerStep(
                pynccl_all_reduce_into,
                (
                    weak_ref_tensor(in_tensor),
                    weak_ref_tensor(out_tensor),
                    _group_name(self),
                ),
                {},
            )
        )
        return out_tensor

    def _gather_scatter_eager_step(
        self,
        collective: str,
        output_tensor: torch.Tensor,
        input_tensor: torch.Tensor,
        *sizes: list[int],
        op: ReduceOp = ReduceOp.SUM,
        stream: torch.Stream | None = None,
    ) -> bool:
        """Like `_all_reduce_eager_step`, for the collectives that write into
        a given tensor. False outside a capture that asks for it."""
        capture = getattr(eager_collectives_capture, "active", None)
        if capture is None or not capture._capturing:
            return False
        from vllm.compilation.breakable_cudagraph import EagerStep
        from vllm.utils.torch_utils import weak_ref_tensor

        if op != ReduceOp.SUM or stream is not None:
            raise RuntimeError(
                f"An NCCL {collective} with a non-default op or stream cannot run "
                "as an eager step of a breakable CUDA graph capture."
            )
        capture.add_eager(
            EagerStep(
                pynccl_gather_scatter_into,
                (
                    collective,
                    weak_ref_tensor(output_tensor),
                    weak_ref_tensor(input_tensor),
                    _group_name(self),
                    *sizes,
                ),
                {},
            )
        )
        return True

    def all_gather(
        self,
        output_tensor: torch.Tensor,
        input_tensor: torch.Tensor,
        stream: torch.Stream | None = None,
    ):
        if self.disabled:
            return
        # nccl communicator created on a specific device
        # will only work on tensors on the same device
        # otherwise it will cause "illegal memory access"
        assert input_tensor.device == self.device, (
            f"this nccl communicator is created to work on {self.device}, "
            f"but the input tensor is on {input_tensor.device}"
        )
        if self._gather_scatter_eager_step(
            "all_gather", output_tensor, input_tensor, stream=stream
        ):
            return
        comm, nccl_stream = self._resolve_stream(stream)
        self.nccl.ncclAllGather(
            buffer_type(input_tensor.data_ptr()),
            buffer_type(output_tensor.data_ptr()),
            input_tensor.numel(),
            ncclDataTypeEnum.from_torch(input_tensor.dtype),
            comm,
            nccl_stream,
        )

    def all_gatherv(
        self,
        output_tensor: torch.Tensor,
        input_tensor: torch.Tensor,
        sizes: list[int],
        stream: torch.Stream | None = None,
    ):
        if self.disabled:
            return
        # nccl communicator created on a specific device
        # will only work on tensors on the same device
        # otherwise it will cause "illegal memory access"
        assert input_tensor.device == self.device, (
            f"this nccl communicator is created to work on {self.device}, "
            f"but the input tensor is on {input_tensor.device}"
        )
        assert output_tensor.shape[0] == sum(sizes)
        if self._gather_scatter_eager_step(
            "all_gatherv", output_tensor, input_tensor, sizes, stream=stream
        ):
            return
        comm, nccl_stream = self._resolve_stream(stream)
        split_offset = 0
        self.nccl.ncclGroupStart()
        for root, split_size in enumerate(sizes):
            dst_slice = output_tensor[split_offset : split_offset + split_size]
            self.nccl.ncclBroadcast(
                buffer_type(input_tensor.data_ptr()),
                buffer_type(dst_slice.data_ptr()),
                dst_slice.numel(),
                ncclDataTypeEnum.from_torch(input_tensor.dtype),
                root,
                comm,
                nccl_stream,
            )
            split_offset += split_size
        self.nccl.ncclGroupEnd()

    def reduce_scatter(
        self,
        output_tensor: torch.Tensor,
        input_tensor: torch.Tensor,
        op: ReduceOp = ReduceOp.SUM,
        stream: torch.Stream | None = None,
    ):
        if self.disabled:
            return
        # nccl communicator created on a specific device
        # will only work on tensors on the same device
        # otherwise it will cause "illegal memory access"
        assert input_tensor.device == self.device, (
            f"this nccl communicator is created to work on {self.device}, "
            f"but the input tensor is on {input_tensor.device}"
        )
        if self._gather_scatter_eager_step(
            "reduce_scatter", output_tensor, input_tensor, op=op, stream=stream
        ):
            return
        comm, nccl_stream = self._resolve_stream(stream)
        self.nccl.ncclReduceScatter(
            buffer_type(input_tensor.data_ptr()),
            buffer_type(output_tensor.data_ptr()),
            output_tensor.numel(),
            ncclDataTypeEnum.from_torch(input_tensor.dtype),
            ncclRedOpTypeEnum.from_torch(op),
            comm,
            nccl_stream,
        )

    def reduce_scatterv(
        self,
        output_tensor: torch.Tensor,
        input_tensor: torch.Tensor,
        sizes: list[int],
        op: ReduceOp = ReduceOp.SUM,
        stream: torch.Stream | None = None,
    ):
        if self.disabled:
            return
        # nccl communicator created on a specific device
        # will only work on tensors on the same device
        # otherwise it will cause "illegal memory access"
        assert input_tensor.device == self.device, (
            f"this nccl communicator is created to work on {self.device}, "
            f"but the input tensor is on {input_tensor.device}"
        )
        if self._gather_scatter_eager_step(
            "reduce_scatterv", output_tensor, input_tensor, sizes, op=op, stream=stream
        ):
            return
        comm, nccl_stream = self._resolve_stream(stream)
        split_offset = 0
        self.nccl.ncclGroupStart()
        for root, split_size in enumerate(sizes):
            chunk = input_tensor[split_offset : split_offset + split_size, ...]
            self.nccl.ncclReduce(
                buffer_type(chunk.data_ptr()),
                buffer_type(output_tensor.data_ptr()),
                chunk.numel(),
                ncclDataTypeEnum.from_torch(input_tensor.dtype),
                ncclRedOpTypeEnum.from_torch(op),
                root,
                comm,
                nccl_stream,
            )
            split_offset += split_size
        self.nccl.ncclGroupEnd()

    def reduce(
        self,
        output_tensor: torch.Tensor,
        input_tensor: torch.Tensor,
        root: int,
        op: ReduceOp = ReduceOp.SUM,
        stream: torch.Stream | None = None,
    ):
        if self.disabled:
            return
        assert input_tensor.device == self.device, (
            f"this nccl communicator is created to work on {self.device}, "
            f"but the input tensor is on {input_tensor.device}"
        )
        comm, nccl_stream = self._resolve_stream(stream)
        self.nccl.ncclReduce(
            buffer_type(input_tensor.data_ptr()),
            buffer_type(output_tensor.data_ptr()),
            input_tensor.numel(),
            ncclDataTypeEnum.from_torch(input_tensor.dtype),
            ncclRedOpTypeEnum.from_torch(op),
            root,
            comm,
            nccl_stream,
        )

    def scatter(
        self,
        output_tensor: torch.Tensor,
        input_tensor: torch.Tensor,
        sizes: list[int],
        root: int = 0,
        stream: torch.Stream | None = None,
    ):
        if self.disabled:
            return
        assert output_tensor.device == self.device, (
            f"this nccl communicator is created to work on {self.device}, "
            f"but the output tensor is on {output_tensor.device}"
        )
        comm, nccl_stream = self._resolve_stream(stream)
        self.nccl.ncclGroupStart()
        if self.rank == root:
            split_offset = 0
            for dst, split_size in enumerate(sizes):
                if split_size == 0:
                    continue

                chunk = input_tensor[split_offset : split_offset + split_size, ...]
                if dst == root:
                    output_tensor.copy_(chunk)
                else:
                    self._send(chunk, dst, comm, nccl_stream)
                split_offset += split_size
        elif sizes[self.rank] > 0:
            self._recv(output_tensor, root, comm, nccl_stream)
        self.nccl.ncclGroupEnd()

    def all_to_all_single(
        self,
        output_tensor: torch.Tensor,
        input_tensor: torch.Tensor,
        output_split_sizes: list[int],
        input_split_sizes: list[int],
        stream: torch.Stream | None = None,
    ):
        """All-to-all along dim 0, like `torch.distributed.all_to_all_single`:
        the next `input_split_sizes[i]` rows of `input_tensor` go to rank i, and
        the next `output_split_sizes[i]` rows of `output_tensor` come from it.
        CUDA graph capturable for split sizes fixed at capture.
        """
        if self.disabled:
            return
        assert input_tensor.device == self.device, (
            f"this nccl communicator is created to work on {self.device}, "
            f"but the input tensor is on {input_tensor.device}"
        )
        assert input_tensor.is_contiguous() and output_tensor.is_contiguous()
        comm, nccl_stream = self._resolve_stream(stream)
        nccl_dtype = ncclDataTypeEnum.from_torch(input_tensor.dtype)
        row_numel = input_tensor[0].numel() if input_tensor.dim() > 1 else 1
        row_bytes = row_numel * input_tensor.element_size()
        send_ptr = input_tensor.data_ptr()
        recv_ptr = output_tensor.data_ptr()
        self.nccl.ncclGroupStart()
        for peer in range(self.world_size):
            send_rows = input_split_sizes[peer]
            recv_rows = output_split_sizes[peer]
            if send_rows > 0:
                self.nccl.ncclSend(
                    buffer_type(send_ptr),
                    send_rows * row_numel,
                    nccl_dtype,
                    peer,
                    comm,
                    nccl_stream,
                )
            if recv_rows > 0:
                self.nccl.ncclRecv(
                    buffer_type(recv_ptr),
                    recv_rows * row_numel,
                    nccl_dtype,
                    peer,
                    comm,
                    nccl_stream,
                )
            send_ptr += send_rows * row_bytes
            recv_ptr += recv_rows * row_bytes
        self.nccl.ncclGroupEnd()

    def _send(
        self,
        tensor: torch.Tensor,
        dst: int,
        comm: ncclComm_t,
        nccl_stream: cudaStream_t,
    ):
        assert tensor.device == self.device, (
            f"this nccl communicator is created to work on {self.device}, "
            f"but the input tensor is on {tensor.device}"
        )
        if tensor.dtype in [
            torch.float8_e5m2,
            torch.float8_e4m3fn,
            torch.float8_e4m3fnuz,
            torch.float8_e5m2fnuz,
        ]:
            nccl_dtype = ncclDataTypeEnum.from_torch(torch.uint8)
        else:
            nccl_dtype = ncclDataTypeEnum.from_torch(tensor.dtype)
        self.nccl.ncclSend(
            buffer_type(tensor.data_ptr()),
            tensor.numel(),
            nccl_dtype,
            dst,
            comm,
            nccl_stream,
        )

    def send(self, tensor: torch.Tensor, dst: int, stream: torch.Stream | None = None):
        if self.disabled:
            return
        comm, nccl_stream = self._resolve_stream(stream)
        self._send(tensor, dst, comm, nccl_stream)

    def _recv(
        self,
        tensor: torch.Tensor,
        src: int,
        comm: ncclComm_t,
        nccl_stream: cudaStream_t,
    ):
        assert tensor.device == self.device, (
            f"this nccl communicator is created to work on {self.device}, "
            f"but the input tensor is on {tensor.device}"
        )
        if tensor.dtype in [
            torch.float8_e5m2,
            torch.float8_e4m3fn,
            torch.float8_e4m3fnuz,
            torch.float8_e5m2fnuz,
        ]:
            nccl_dtype = ncclDataTypeEnum.from_torch(torch.uint8)
        else:
            nccl_dtype = ncclDataTypeEnum.from_torch(tensor.dtype)
        self.nccl.ncclRecv(
            buffer_type(tensor.data_ptr()),
            tensor.numel(),
            nccl_dtype,
            src,
            comm,
            nccl_stream,
        )

    def recv(self, tensor: torch.Tensor, src: int, stream: torch.Stream | None = None):
        if self.disabled:
            return
        comm, nccl_stream = self._resolve_stream(stream)
        self._recv(tensor, src, comm, nccl_stream)

    def broadcast(
        self, tensor: torch.Tensor, src: int, stream: torch.Stream | None = None
    ):
        if self.disabled:
            return
        assert tensor.device == self.device, (
            f"this nccl communicator is created to work on {self.device}, "
            f"but the input tensor is on {tensor.device}"
        )
        if src == self.rank:
            sendbuff = buffer_type(tensor.data_ptr())
            # NCCL requires the sender also to have a receive buffer
            recvbuff = buffer_type(tensor.data_ptr())
        else:
            sendbuff = buffer_type()
            recvbuff = buffer_type(tensor.data_ptr())
        comm, nccl_stream = self._resolve_stream(stream)
        self.nccl.ncclBroadcast(
            sendbuff,
            recvbuff,
            tensor.numel(),
            ncclDataTypeEnum.from_torch(tensor.dtype),
            src,
            comm,
            nccl_stream,
        )

    def group_start(self):
        self.nccl.ncclGroupStart()

    def group_end(self):
        self.nccl.ncclGroupEnd()

    def register_comm_window(self, tensor: torch.Tensor):
        return self.nccl.ncclCommWindowRegister(
            self.comm,
            buffer_type(tensor.data_ptr()),
            tensor.numel() * tensor.element_size(),
            1,
        )

    def register_comm_window_raw(self, ptr: int, size: int):
        return self.nccl.ncclCommWindowRegister(self.comm, buffer_type(ptr), size, 1)

    def deregister_comm_window(self, window):
        return self.nccl.ncclCommWindowDeregister(self.comm, window)

    def suspend(self):
        """Release comm GPU memory (collective, idempotent); keeps topology."""
        if self.disabled or self._suspended:
            return
        if not self.nccl.has_symbol("ncclCommSuspend"):
            logger.warning_once(
                "ncclCommSuspend is not available in the loaded NCCL/RCCL "
                "library (requires NCCL >= 2.29.7); skipping communicator "
                "memory suspension."
            )
            return
        for stream_comm in self._stream_comms.values():
            stream_comm.suspend()
        self.nccl.ncclCommSuspend(self.comm, _NCCL_SUSPEND_MEM)
        self._suspended = True

    def resume(self):
        """Restore a suspended comm (collective); no-op unless suspended."""
        if self.disabled or not self._suspended:
            return
        for stream_comm in self._stream_comms.values():
            stream_comm.resume()
        self.nccl.ncclCommResume(self.comm)
        self._suspended = False

    def batch_isend_irecv(self, p2p_ops: list, stream: torch.Stream | None = None):
        if self.disabled:
            return
        comm, nccl_stream = self._resolve_stream(stream)
        self.group_start()
        for op in p2p_ops:
            if op.op is torch.distributed.isend:
                self._send(op.tensor, op.group_peer, comm, nccl_stream)
            elif op.op is torch.distributed.irecv:
                self._recv(op.tensor, op.group_peer, comm, nccl_stream)

        self.group_end()
