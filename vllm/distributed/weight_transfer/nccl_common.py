# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared NCCL initialization helpers for weight transfer engines.

The dense (`NCCLWeightTransferEngine`) and sparse
(`SparseNCCLWeightTransferEngine`) backends are independent engines that share
*only* their process-group initialization. That common logic lives here so the
sparse engine does not have to subclass the dense one.
"""

import socket
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

import pybase64 as base64
import torch

if TYPE_CHECKING:
    from vllm.config.parallel import ParallelConfig
    from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator
    from vllm.distributed.utils import StatelessProcessGroup

from vllm.distributed.device_communicators.pynccl_wrapper import (
    NCCL_UNIQUE_ID_BYTES,
)
from vllm.distributed.weight_transfer.base import ParamMeta, WeightTransferInitInfo
from vllm.distributed.weight_transfer.packed_tensor import (
    DEFAULT_PACKED_BUFFER_SIZE_BYTES,
    DEFAULT_PACKED_NUM_BUFFERS,
    dtype_name,
)
from vllm.platforms import current_platform
from vllm.utils.nccl import unpinned_nccl_env


def decode_nccl_unique_id(
    *,
    master_address: str | None,
    master_port: int | None,
    nccl_unique_id_b64: str | None,
    ctx: str,
) -> bytes | None:
    """Validate the rendezvous mode and decode a pre-shared unique id."""
    has_uid = bool(nccl_unique_id_b64)
    has_addr = master_address is not None
    has_port = master_port is not None

    if has_uid and (has_addr or has_port):
        raise ValueError(
            f"{ctx}: pass nccl_unique_id_b64 OR master_address/master_port, not both"
        )
    if not has_uid:
        if not (has_addr and has_port):
            raise ValueError(
                f"{ctx}: need nccl_unique_id_b64, or both master_address and "
                f"master_port (got master_address={master_address!r}, "
                f"master_port={master_port!r})"
            )
        return None
    try:
        decoded = base64.b64decode(nccl_unique_id_b64, validate=True)
    except (ValueError, TypeError) as e:
        raise ValueError(
            f"{ctx}: nccl_unique_id_b64 is not valid standard base64 "
            f"(URL-safe base64 is not accepted)"
        ) from e
    if len(decoded) != NCCL_UNIQUE_ID_BYTES:
        raise ValueError(
            f"{ctx}: nccl_unique_id_b64 must decode to {NCCL_UNIQUE_ID_BYTES} "
            f"bytes, got {len(decoded)}"
        )
    return decoded


@dataclass(kw_only=True)
class NCCLWeightTransferInitInfo(WeightTransferInitInfo):
    """Worker-side initialization info for NCCL-based weight transfer backends.

    Keyword-only (`kw_only`): adding the optional `nccl_unique_id_b64` field
    means the rendezvous fields can no longer keep a fixed positional slot, so a
    stale positional call fails loudly instead of silently swapping arguments.

    Provide exactly one rendezvous mode:

    * `master_address` + `master_port` -- TCPStore / `StatelessProcessGroup`
      rendezvous (requires torch on every rank, including the trainer), or
    * `nccl_unique_id_b64` -- standard (RFC 4648, *not* URL-safe) base64 of the
      128 raw bytes from `ncclGetUniqueId`, for torch-free trainers (e.g. JAX)
      that mint the unique id out of band and share it (over HTTP, etc.). Note a
      JAX peer must use `base64.b64encode`, not `urlsafe_b64encode`.

    On the unique-id path all ranks must enter init concurrently (there is no
    store barrier), and every peer must honor the warm-up handshake: the
    worker's communicator issues a one-element `all_reduce` immediately after
    `ncclCommInitRank` (see `PyNcclCommunicator.from_unique_id_bytes`), so a
    foreign peer must issue a matching one-element `all_reduce` before any
    other collective or all ranks deadlock.
    """

    master_address: str | None = None
    master_port: int | None = None
    rank_offset: int
    world_size: int
    nccl_unique_id_b64: str | None = field(default=None, repr=False)
    packed: bool = False
    packed_buffer_size_bytes: int = DEFAULT_PACKED_BUFFER_SIZE_BYTES
    packed_num_buffers: int = DEFAULT_PACKED_NUM_BUFFERS
    use_load_plan: bool = False
    """Write received tensors or sparse patches of the target model through a
    load plan built from `metadata` at the first weight update (see
    `NCCLTrainerInitInfo.use_load_plan` and
    `SparseNCCLTrainerInitInfo.use_load_plan`). The server must reload directly
    (the default with weight updates) and run without EPLB; init refuses
    otherwise."""
    metadata: list[tuple[str, str, list[int]]] | None = None
    """(name, dtype name, shape) of every tensor the trainer sends; required
    with `use_load_plan`."""

    def __post_init__(self) -> None:
        _ = self.nccl_unique_id_bytes

    @property
    def nccl_unique_id_bytes(self) -> bytes | None:
        return decode_nccl_unique_id(
            master_address=self.master_address,
            master_port=self.master_port,
            nccl_unique_id_b64=self.nccl_unique_id_b64,
            ctx="NCCLWeightTransferInitInfo",
        )


# name -> (dtype, shape) of the tensors a load plan is built for
Manifest = Mapping[str, tuple[torch.dtype, tuple[int, ...]]]


def build_manifest(metadata: Iterable[ParamMeta]) -> Manifest:
    return {m.name: (m.dtype, tuple(m.shape)) for m in metadata}


def check_manifest(
    manifest: Manifest, sent: Iterable[tuple[str, torch.dtype, Sequence[int]]]
) -> None:
    """Every sent (name, dtype, shape) must be in the manifest sent at init; a
    subset is fine. The trainer checks before an update; the worker checks
    again for trainers that drive it out of band."""
    for name, dtype, shape in sent:
        declared = manifest.get(name)
        if declared == (dtype, tuple(shape)):
            continue
        if declared is None:
            problem = "was not declared in the metadata sent at init"
        else:
            problem = f"was declared at init as ({declared[0]}, {list(declared[1])})"
        raise ValueError(
            f"NCCL weight transfer: {name!r} sent as ({dtype}, {list(shape)}) "
            f"{problem}; with use_load_plan, re-init the engine to re-plan"
        )


def metadata_payload(
    metadata: Iterable[ParamMeta],
) -> list[tuple[str, str, list[int]]]:
    return [(m.name, dtype_name(m.dtype), list(m.shape)) for m in metadata]


def parse_metadata(payload: Iterable[Sequence[Any]]) -> list[ParamMeta]:
    """Inverse of `metadata_payload`.

    Validate at init: a dtype name that resolves to a non-dtype attribute
    (e.g. ``"add"`` -> ``torch.add``) or a negative/non-integer dimension
    would otherwise be cached in the manifest and only fail at the first
    weight update, after reload has begun.
    """
    metadata = []
    for name, dtype, shape in payload:
        resolved = getattr(torch, dtype, None) if isinstance(dtype, str) else None
        if not isinstance(resolved, torch.dtype):
            raise ValueError(
                f"NCCL weight transfer: {name!r} has invalid dtype {dtype!r} "
                f"in the metadata sent at init; expected a torch dtype name"
            )
        dims = tuple(shape)
        for dim in dims:
            if isinstance(dim, bool) or not isinstance(dim, int) or dim < 0:
                raise ValueError(
                    f"NCCL weight transfer: {name!r} has invalid shape "
                    f"{list(dims)} in the metadata sent at init; dimensions "
                    f"must be non-negative integers"
                )
        metadata.append(ParamMeta(name, resolved, dims))
    return metadata


def worker_init_payload(init_info: NCCLWeightTransferInitInfo) -> dict:
    """Serialize a worker init info for `init_weight_transfer_engine`, dropping
    the unset rendezvous field (the UID in TCP mode) so the wire payload carries
    only the mode actually in use. Shared by the dense and sparse trainer
    engines so the two cannot drift."""
    return {key: value for key, value in asdict(init_info).items() if value is not None}


def build_worker_init_payload(
    init_info: "NCCLRendezvous",
    *,
    packed: bool = False,
    packed_buffer_size_bytes: int = DEFAULT_PACKED_BUFFER_SIZE_BYTES,
    packed_num_buffers: int = DEFAULT_PACKED_NUM_BUFFERS,
    use_load_plan: bool = False,
    metadata: list[tuple[str, str, list[int]]] | None = None,
) -> dict:
    # Workers sit at rank_offset 1, after the single trainer sender rank 0.
    worker_init_info = NCCLWeightTransferInitInfo(
        master_address=init_info.master_address,
        master_port=init_info.master_port,
        rank_offset=1,
        world_size=init_info.world_size,
        packed=packed,
        packed_buffer_size_bytes=packed_buffer_size_bytes,
        packed_num_buffers=packed_num_buffers,
        use_load_plan=use_load_plan,
        metadata=metadata,
    )
    return worker_init_payload(worker_init_info)


def run_trainer_rendezvous(
    *, init_worker: Callable[[], None], init_trainer: Callable[[], None]
) -> None:
    # Workers and trainer must enter the rendezvous concurrently, so run the
    # worker initialization RPC in a thread while opening the trainer endpoint.
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(init_worker)
        init_trainer()
        future.result()


class NCCLRendezvous(Protocol):
    """The TCP rendezvous fields used by trainer initialization helpers.

    Structural so each backend can keep its own trainer init info next to its
    engine (dense `NCCLTrainerInitInfo`, `SparseNCCLTrainerInitInfo`) without
    this shared module importing either.
    """

    master_address: str
    master_port: int
    world_size: int


def _require_usable_communicator(comm: "PyNcclCommunicator") -> "PyNcclCommunicator":
    """A disabled communicator makes every broadcast a no-op (stale weights)."""
    if comm.disabled:
        raise RuntimeError(
            f"PyNccl communicator is disabled on {current_platform.device_type}; "
            "NCCL weight transfer would be a no-op."
        )
    return comm


def stateless_init_metadata_group(
    master_address: str,
    master_port: int,
    rank: int,
    world_size: int,
    *,
    listen_socket: socket.socket | None = None,
) -> "StatelessProcessGroup":
    """Create only the TCPStore group used for metadata agreement."""
    from vllm.distributed.utils import StatelessProcessGroup

    return StatelessProcessGroup.create(
        host=master_address,
        port=master_port,
        rank=rank,
        world_size=world_size,
        listen_socket=listen_socket,
    )


def stateless_init_process_group(
    master_address: str,
    master_port: int,
    rank: int,
    world_size: int,
    device,
) -> "PyNcclCommunicator":
    """VLLM provides `StatelessProcessGroup` to create a process group
    without considering the global process group in torch.distributed.
    It is recommended to create `StatelessProcessGroup`, and then initialize
    the data-plane communication (NCCL) between external (train processes)
    and vLLM workers.
    """
    from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator
    from vllm.distributed.utils import StatelessProcessGroup

    pg = StatelessProcessGroup.create(
        host=master_address, port=master_port, rank=rank, world_size=world_size
    )
    with unpinned_nccl_env():
        return _require_usable_communicator(PyNcclCommunicator(pg, device=device))


def uid_init_process_group(
    nccl_unique_id_bytes: bytes,
    rank: int,
    world_size: int,
    device,
) -> "PyNcclCommunicator":
    """Join the NCCL group from pre-shared `ncclUniqueId` bytes.

    The torch-free rendezvous alternative to `stateless_init_process_group`: no
    TCPStore, and therefore no barrier -- every rank must enter concurrently.
    """
    from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator

    with unpinned_nccl_env():
        return _require_usable_communicator(
            PyNcclCommunicator.from_unique_id_bytes(
                nccl_unique_id_bytes,
                rank=rank,
                world_size=world_size,
                device=device,
            )
        )


def _worker_group_rank(rank_offset: int, parallel_config: "ParallelConfig") -> int:
    """Return this worker's rank in a trainer-to-worker process group."""
    dp_rank = parallel_config.data_parallel_index
    world_size_per_dp = parallel_config.world_size  # TP * PP
    rank_within_dp = parallel_config.rank
    return rank_offset + dp_rank * world_size_per_dp + rank_within_dp


def worker_init_metadata_group(
    init_info: NCCLWeightTransferInitInfo,
    parallel_config: "ParallelConfig",
) -> "StatelessProcessGroup":
    """Join the trainer-to-worker TCP metadata group without constructing NCCL."""
    assert init_info.master_address is not None
    assert init_info.master_port is not None
    return stateless_init_metadata_group(
        init_info.master_address,
        init_info.master_port,
        _worker_group_rank(init_info.rank_offset, parallel_config),
        init_info.world_size,
    )


def worker_init_process_group(
    init_info: NCCLWeightTransferInitInfo,
    parallel_config: "ParallelConfig",
) -> "PyNcclCommunicator":
    """Create the trainer<->worker NCCL group on an inference worker.

    Computes a unique rank for this worker across all data-parallel groups and
    joins the trainer via whichever rendezvous mode `init_info` carries.
    """
    rank = _worker_group_rank(init_info.rank_offset, parallel_config)

    device = torch.accelerator.current_device_index()
    unique_id_bytes = init_info.nccl_unique_id_bytes
    if unique_id_bytes is not None:
        return uid_init_process_group(
            unique_id_bytes,
            rank,
            init_info.world_size,
            device,
        )
    # __post_init__ guarantees the TCP pair when there is no unique id.
    assert init_info.master_address is not None
    assert init_info.master_port is not None
    return stateless_init_process_group(
        init_info.master_address,
        init_info.master_port,
        rank,
        init_info.world_size,
        device=device,
    )


def trainer_init(
    init_info: NCCLRendezvous | dict,
    rank: int = 0,
) -> "PyNcclCommunicator":
    """Initialize NCCL process group for trainer-side weight transfer.

    Uses the current CUDA device (torch.accelerator.current_device_index()).

    Args:
        init_info: Any object carrying the `NCCLRendezvous` fields (a trainer or
            worker NCCL init info), or a dict with keys:
            - master_address: str
            - master_port: int
            - world_size: int
        rank: This trainer process's rank in the group. Trainer ranks occupy
            `[0, num_trainer_ranks)` and the workers start after them.

    Returns:
        PyNcclCommunicator for weight transfer.

    """
    if isinstance(init_info, dict):
        master_address = init_info["master_address"]
        master_port = init_info["master_port"]
        world_size = init_info["world_size"]
    else:
        master_address = init_info.master_address
        master_port = init_info.master_port
        world_size = init_info.world_size

    device = torch.accelerator.current_device_index()
    return stateless_init_process_group(
        master_address,
        master_port,
        rank,
        world_size,
        device,
    )
