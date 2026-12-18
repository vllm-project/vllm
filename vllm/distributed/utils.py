# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# Copyright 2023 The vLLM team.
# Adapted from
# https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/tensor_parallel/utils.py
# Copyright (c) 2022, NVIDIA CORPORATION. All rights reserved.
import dataclasses
import functools
import os
import pickle
import random
import socket
import struct
import sys
import time
import uuid
import weakref
from collections import deque
from collections.abc import Sequence
from datetime import timedelta
from typing import Any
from urllib.parse import urlparse

import torch
from torch.distributed import ProcessGroup, ReduceOp, Store, TCPStore
from torch.distributed.distributed_c10d import (
    Backend,
    PrefixStore,
    _get_default_timeout,
    _unregister_process_group,
)
from torch.distributed.rendezvous import rendezvous

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.utils.network_utils import get_tcp_uri
from vllm.utils.system_utils import suppress_stdout

logger = init_logger(__name__)

# We prefer to use os.sched_yield as it results in tighter polling loops,
# measured to be around 3e-7 seconds. However on earlier versions of Python
# os.sched_yield() does not release the GIL, so we fall back to time.sleep(0)
USE_SCHED_YIELD = sys.version_info[:3] >= (3, 11, 1)


def sched_yield():
    if USE_SCHED_YIELD:
        os.sched_yield()
    else:
        time.sleep(0)


def ensure_divisibility(numerator, denominator):
    """Ensure that numerator is divisible by the denominator."""
    assert numerator % denominator == 0, (
        f"{numerator} is not divisible by {denominator}"
    )


# P2P tags [base, base + log2(group size) + 1] are reserved for cpu_all_reduce_.
_CPU_ALL_REDUCE_TAG_BASE = 27100


def all_reduce_int(
    group: ProcessGroup | None, value: int, op: ReduceOp = ReduceOp.MIN
) -> int:
    """All-reduce one integer over a CPU process group, e.g. for ranks to agree
    on a size or a decision; `value` itself without a group or with one rank."""
    if group is None or group.size() == 1:
        return value
    tensor = torch.tensor([value], dtype=torch.int64, device="cpu")
    torch.distributed.all_reduce(tensor, op=op, group=group)
    return int(tensor.item())


def _gloo_cpu_all_reduce_(
    tensor: torch.Tensor,
    group: ProcessGroup,
    timeout: timedelta | None = None,
    ranks: Sequence[int] | None = None,
) -> torch.Tensor:
    """In-place SUM all-reduce of a small CPU tensor via Gloo P2P exchanges.

    Recursive doubling within power-of-two blocks, then one concurrent exchange
    between blocks. Results are bitwise identical across ranks. `ranks`, if
    given, are the group ranks taking part (default: all).
    """
    ranks = ranks or range(group.size())
    world_size = len(ranks)
    if world_size == 1:
        return tensor
    block_size = world_size & -world_size
    num_blocks = world_size // block_size
    if tensor.device.type != "cpu" or not tensor.is_contiguous():
        torch.distributed.all_reduce(tensor, group=group)
        return tensor

    timeout = timeout or timedelta(0)

    rank = ranks.index(group.rank())
    tag = _CPU_ALL_REDUCE_TAG_BASE

    # Recursive doubling within the block (peers stay in the aligned block).
    if block_size > 1:
        # This branch applies only to even world sizes.
        scratch = torch.empty_like(tensor)
        mask = 1
        while mask < block_size:
            peer = ranks[rank ^ mask]
            # Wait for both ops before touching either buffer.
            recv_work = group.recv([scratch], peer, tag)
            send_work = group.send([tensor], peer, tag)
            recv_work.wait(timeout)
            send_work.wait(timeout)
            tensor.add_(scratch)
            mask <<= 1
            tag += 1

    # Exchange block sums with the same lane in every other block at once.
    if num_blocks > 1:
        # This branch applies only when world_size is not a power of two.
        lane, my_block = rank % block_size, rank // block_size
        block_sums = [
            tensor if b == my_block else torch.empty_like(tensor)
            for b in range(num_blocks)
        ]
        works = []
        for b, buf in enumerate(block_sums):
            if b != my_block:
                works.append(group.recv([buf], ranks[b * block_size + lane], tag))
        for b in range(num_blocks):
            if b != my_block:
                works.append(group.send([tensor], ranks[b * block_size + lane], tag))
        for work in works:
            work.wait(timeout)
        # Sum in block order so every rank computes the identical result.
        total = block_sums[0]
        for buf in block_sums[1:]:
            total.add_(buf)
        tensor.copy_(total)
    return tensor


_shm_cpu_all_reduces: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def cpu_all_reduce_(
    tensor: torch.Tensor,
    group: ProcessGroup,
    timeout: timedelta | None = None,
) -> torch.Tensor:
    """Low-latency in-place SUM all-reduce of a small CPU tensor over a gloo group.

    Ranks sharing a node exchange through shared memory and node leaders over
    Gloo P2P (see `ShmCpuAllReduce`); other tensors use Gloo P2P directly.
    Results are bitwise identical across ranks. Works with stateless
    (unregistered) process groups; the first call per group is a collective
    setup. `timeout` bounds each wait; None means no timeout.
    """
    if group.size() == 1:
        return tensor
    try:
        shm = _shm_cpu_all_reduces[group]
    except KeyError:
        from vllm.distributed.device_communicators.shm_cpu_all_reduce import (
            ShmCpuAllReduce,
        )

        shm = _shm_cpu_all_reduces[group] = ShmCpuAllReduce.create(group, timeout)
    if shm is not None and shm.supports(tensor):
        return shm.all_reduce_(tensor, group, timeout)
    return _gloo_cpu_all_reduce_(tensor, group, timeout)


def divide(numerator, denominator):
    """Ensure that numerator is divisible by the denominator and return
    the division value."""
    ensure_divisibility(numerator, denominator)
    return numerator // denominator


def verify_group_size_divides_partition(
    input_size_per_partition: int,
    group_size: int,
    layer_name: str | None = None,
    extra_suggestion: str = "",
) -> None:
    """Validate that a TP-sharded layer holds a whole number of quant groups."""
    if input_size_per_partition % group_size == 0:
        return
    location = f" for layer '{layer_name}'" if layer_name else ""
    raise ValueError(
        f"Weight {input_size_per_partition=}{location} is not divisible by "
        f"{group_size=}. This happens when tensor_parallel_size splits the layer input "
        "into shards that are not a whole number of quant groups. Consider reducing "
        f"tensor_parallel_size{extra_suggestion}."
    )


def is_weak_contiguous(inp: torch.Tensor) -> bool:
    """Check that *inp* occupies a single contiguous block of memory.

    Unlike `torch.Tensor.is_contiguous()`, this also accepts tensors
    whose strides are not strictly C-contiguous (e.g. column-major) as
    long as the underlying storage from the tensor's offset onward is
    exactly `numel * element_size` bytes.
    """
    return inp.is_contiguous() or (
        inp.storage().nbytes() - inp.storage_offset() * inp.element_size()
        == inp.numel() * inp.element_size()
    )


def split_tensor_along_last_dim(
    tensor: torch.Tensor,
    num_partitions: int,
    contiguous_split_chunks: bool = False,
) -> Sequence[torch.Tensor]:
    """Split a tensor along its last dimension.

    Arguments:
        tensor: input tensor.
        num_partitions: number of partitions to split the tensor
        contiguous_split_chunks: If True, make each chunk contiguous
                                 in memory.

    Returns:
        A list of Tensors

    """
    # Get the size and dimension.
    last_dim = tensor.dim() - 1
    last_dim_size = divide(tensor.size()[last_dim], num_partitions)
    # Split.
    tensor_list = torch.split(tensor, last_dim_size, dim=last_dim)
    # NOTE: torch.split does not create contiguous tensors by default.
    if contiguous_split_chunks:
        return tuple(chunk.contiguous() for chunk in tensor_list)

    return tensor_list


def get_default_pp_partition(num_hidden_layers: int, pp_size: int) -> list[int]:
    """Layers per PP stage when `VLLM_PP_LAYER_PARTITION` is unset, as
    distributed by `get_pp_indices`."""
    partitions = [num_hidden_layers // pp_size] * pp_size
    for i in range(2, num_hidden_layers % pp_size + 2):
        partitions[-i] += 1
    return partitions


def get_pp_indices(
    num_hidden_layers: int, pp_rank: int, pp_size: int
) -> tuple[int, int]:
    """Try to evenly distribute layers across partitions.

    If the number of layers is not divisible by the number of partitions,
    the remaining layers are evenly distributed across all but the last
    partition. The last partition is excluded because it often contains an
    additional norm layer and we are attempting to balance compute.

    If `pp_size > 2` and the number of remaining layers is
    `0 < x <= pp_size - 2` then the remaining layers are evenly distributed
    across the middle partitions. The first and last partitions are excluded
    because they contain the input and output embeddings respectively and we
    are attempting to reduce maximum memory consumption across partitions.
    """
    if pp_size == 1:
        # VLLM_PP_LAYER_PARTITION partitions the pipeline; a single-stage
        # model, such as a draft model under PP, holds every layer.
        return 0, num_hidden_layers
    partition_list_str = envs.VLLM_PP_LAYER_PARTITION
    if partition_list_str is not None:
        try:
            partitions = [int(layer) for layer in partition_list_str.split(",")]
        except ValueError as err:
            raise ValueError(f"Invalid partition string: {partition_list_str}") from err
        if len(partitions) != pp_size:
            raise ValueError(f"{len(partitions)=} does not match {pp_size=}.")
        if sum(partitions) != num_hidden_layers:
            raise ValueError(f"{sum(partitions)=} does not match {num_hidden_layers=}.")
        if any(p < 0 for p in partitions):
            raise ValueError(f"Negative layer count in {partition_list_str=}.")
    else:
        partitions = get_default_pp_partition(num_hidden_layers, pp_size)
        if num_hidden_layers % pp_size:
            logger.info(
                "Hidden layers were unevenly partitioned: [%s]. "
                "This can be manually overridden using the "
                "VLLM_PP_LAYER_PARTITION environment variable",
                ",".join(str(p) for p in partitions),
            )

    start_layer = sum(partitions[:pp_rank])
    end_layer = start_layer + partitions[pp_rank]

    return (start_layer, end_layer)


def wait_for_tcp_store(uri: str, backend: str, timeout: timedelta | None) -> None:
    """Wait for DNS and the listener before entering TCPStore's exponential backoff."""
    endpoint = urlparse(uri)
    host, port = endpoint.hostname, endpoint.port
    if host is None or port is None:
        return  # Let c10d report incomplete rendezvous URLs.

    if timeout is None:
        # split_group initializes a composite backend (or gloo on CPU).
        timeout = (
            torch.distributed.default_pg_timeout
            if envs.VLLM_DISTRIBUTED_USE_SPLIT_GROUP
            else _get_default_timeout(backend)
        )
    deadline = time.monotonic() + timeout.total_seconds()
    # Desynchronize retries even when workers share the same model seed.
    rng = random.SystemRandom()
    last_error = None
    while (remaining := deadline - time.monotonic()) > 0:
        try:
            with socket.create_connection((host, port), timeout=min(1.0, remaining)):
                return
        except (
            socket.gaierror,
            ConnectionRefusedError,
            ConnectionResetError,
            TimeoutError,
        ) as error:
            if last_error is None:
                logger.info("Waiting for TCPStore at %s: %s", uri, error)
            last_error = error
            delay = rng.uniform(0.4, 0.6)
            time.sleep(max(0.0, min(delay, deadline - time.monotonic())))
        except OSError:
            # Leave other errors to c10d's normal connection handling.
            return
    raise torch.distributed.DistNetworkError(
        f"Timed out after {timeout} waiting for TCPStore at {uri}"
    ) from last_error


def create_tcp_store(
    host: str,
    port: int,
    listen_socket: socket.socket | None = None,
    **kwargs: Any,
) -> TCPStore:
    """Create a TCPStore, optionally taking ownership of `listen_socket`."""
    if listen_socket is None:
        return TCPStore(host_name=host, port=port, **kwargs)

    listen_fd = listen_socket.detach()
    try:
        return TCPStore(
            host_name=host,
            port=port,
            master_listen_fd=listen_fd,
            **kwargs,
        )
    except Exception:
        socket.close(listen_fd)
        raise


@dataclasses.dataclass(slots=True)
class StatelessProcessGroup:
    """A dataclass to hold a metadata store, and the rank, world_size of the
    group. Only use it to communicate metadata between processes.
    For data-plane communication, create NCCL-related objects.
    """

    rank: int
    world_size: int
    store: torch._C._distributed_c10d.Store

    data_expiration_seconds: int = 3600  # 1 hour

    # dst rank -> counter
    send_dst_counter: dict[int, int] = dataclasses.field(default_factory=dict)
    # src rank -> counter
    recv_src_counter: dict[int, int] = dataclasses.field(default_factory=dict)
    broadcast_send_counter: int = 0
    broadcast_recv_src_counter: dict[int, int] = dataclasses.field(default_factory=dict)

    # A deque to store the data entries, with key and timestamp.
    entries: deque[tuple[str, float]] = dataclasses.field(default_factory=deque)

    def __post_init__(self):
        assert self.rank < self.world_size
        self.send_dst_counter = {i: 0 for i in range(self.world_size)}
        self.recv_src_counter = {i: 0 for i in range(self.world_size)}
        self.broadcast_recv_src_counter = {i: 0 for i in range(self.world_size)}

    def send_obj(self, obj: Any, dst: int):
        """Send an object to a destination rank."""
        self.expire_data()
        key = f"send_to/{dst}/from/{self.rank}/{self.send_dst_counter[dst]}"
        self.store.set(key, pickle.dumps(obj))
        self.send_dst_counter[dst] += 1
        self.entries.append((key, time.time()))

    def expire_data(self):
        """Expire data that is older than `data_expiration_seconds` seconds."""
        while self.entries:
            # check the oldest entry
            key, timestamp = self.entries[0]
            if time.time() - timestamp > self.data_expiration_seconds:
                self.store.delete_key(key)
                self.entries.popleft()
            else:
                break

    def _recv_obj_key(self, src: int) -> str:
        return f"send_to/{self.rank}/from/{src}/{self.recv_src_counter[src]}"

    def has_pending_obj(self, src: int) -> bool:
        """Check whether the next object from this rank is ready to receive."""
        return self.store.check([self._recv_obj_key(src)])

    def recv_obj(self, src: int) -> Any:
        """Receive an object from a source rank."""
        obj = pickle.loads(self.store.get(self._recv_obj_key(src)))
        self.recv_src_counter[src] += 1
        return obj

    def broadcast_obj(self, obj: Any | None, src: int) -> Any:
        """Broadcast an object from a source rank to all other ranks.
        It does not clean up after all ranks have received the object.
        Use it for limited times, e.g., for initialization.
        """
        if self.rank == src:
            self.expire_data()
            key = f"broadcast_from/{src}/{self.broadcast_send_counter}"
            self.store.set(key, pickle.dumps(obj))
            self.broadcast_send_counter += 1
            self.entries.append((key, time.time()))
            return obj
        else:
            key = f"broadcast_from/{src}/{self.broadcast_recv_src_counter[src]}"
            recv_obj = pickle.loads(self.store.get(key))
            self.broadcast_recv_src_counter[src] += 1
            return recv_obj

    def all_gather_obj(self, obj: Any) -> list[Any]:
        """All gather an object from all ranks."""
        gathered_objs = []
        for i in range(self.world_size):
            if i == self.rank:
                gathered_objs.append(obj)
                self.broadcast_obj(obj, src=self.rank)
            else:
                recv_obj = self.broadcast_obj(None, src=i)
                gathered_objs.append(recv_obj)
        return gathered_objs

    def broadcast(self, tensor: torch.Tensor, src: int) -> torch.Tensor:
        """Broadcast a tensor from source rank to all other ranks."""
        if self.rank == src:
            tensor_bytes = pickle.dumps(tensor)
            self.expire_data()
            key = f"broadcast_tensor/{src}/{self.broadcast_send_counter}"
            self.store.set(key, tensor_bytes)
            self.broadcast_send_counter += 1
            self.entries.append((key, time.time()))
            return tensor
        else:
            key = f"broadcast_tensor/{src}/{self.broadcast_recv_src_counter[src]}"
            tensor = pickle.loads(self.store.get(key))
            self.broadcast_recv_src_counter[src] += 1
            return tensor

    def send(self, tensor: torch.Tensor, dst: int):
        """Send a tensor to a destination rank."""
        self.expire_data()
        key = f"send_tensor/{dst}/{self.send_dst_counter[dst]}"
        self.store.set(key, pickle.dumps(tensor))
        self.send_dst_counter[dst] += 1
        self.entries.append((key, time.time()))

    def recv(self, tensor: torch.Tensor, src: int) -> torch.Tensor:
        """Receive a tensor from a source rank."""
        key = f"send_tensor/{self.rank}/{self.recv_src_counter[src]}"
        received = pickle.loads(self.store.get(key))
        self.recv_src_counter[src] += 1
        tensor.copy_(received)
        return tensor

    def all_reduce(
        self, tensor: torch.Tensor, op=torch.distributed.ReduceOp.SUM
    ) -> torch.Tensor:
        """All-reduce a tensor across all ranks."""
        tensors = self.all_gather_obj(tensor)
        result = tensors[0].clone()
        for t in tensors[1:]:
            if op == torch.distributed.ReduceOp.SUM:
                result.add_(t)
            elif op == torch.distributed.ReduceOp.PRODUCT:
                result.mul_(t)
            elif op == torch.distributed.ReduceOp.MAX:
                result = torch.maximum(result, t)
            elif op == torch.distributed.ReduceOp.MIN:
                result = torch.minimum(result, t)
        return result

    def barrier(self, timeout: float = 30.0):
        """A robust barrier to synchronize all ranks.

        Uses a multi-phase approach to ensure all processes reach the barrier
        before proceeding:

        1. Each process signals it has reached the barrier

        2. Each process signals that it has confirmed the arrival of all other
        ranks.

        3. Rank 0 waits for all other ranks to signal their departure to ensure
        that all ranks have departed the barrier first.

        Args:
            timeout: Maximum time in seconds to wait for each phase (in seconds)


        Raises:
            RuntimeError: If coordination fails or times out

        """
        # Generate a barrier ID that is globally unique
        try:
            if self.rank == 0:
                barrier_id = f"barrier_{uuid.uuid4()}"
                self.broadcast_obj(barrier_id, src=0)
            else:
                barrier_id = self.broadcast_obj(None, src=0)
        except Exception as e:
            raise RuntimeError("Failed to broadcast barrier_id") from e

        # Phase 1: Signal arrival at barrier
        # Wait for all processes to arrive
        # We need all ranks to confirm the arrival of all other ranks.
        # This is the key synchronization point.
        arrival_key = f"arrival_{barrier_id}_{self.rank}"
        try:
            self.store.set(arrival_key, b"1")
        except Exception as e:
            raise RuntimeError("Failed to signal barrier arrival") from e

        start_time = time.time()
        processes_arrived: set[int] = set()

        while len(processes_arrived) < self.world_size:
            # Check for timeout
            cur_time = time.time()
            if cur_time - start_time > timeout:
                raise RuntimeError(f"Barrier timed out after {timeout:.2f} seconds")

            # Check for each process
            for i in range(self.world_size):
                if i in processes_arrived:
                    continue

                key = f"arrival_{barrier_id}_{i}"
                try:
                    # Try to get the key - if it exists, we'll get a value
                    # If it doesn't exist, it will throw an exception
                    self.store.get(key)
                    processes_arrived.add(i)
                except KeyError:
                    # Key doesn't exist yet
                    pass
                except Exception as check_e:
                    logger.debug("Error checking key existence: %s", check_e)
                    sched_yield()

            # Short sleep to avoid tight polling
            if len(processes_arrived) < self.world_size:
                sched_yield()

        # Phase 2: Signal departure from barrier
        # We only care to block at this stage in rank 0, which runs the
        # server side of the TCPStore. We want to make sure that all
        # clients have departed the barrier before rank 0 in case the
        # next thing after the barrier is a shutdown, including tearing
        # down the TCPStore. Other ranks can exit the barrier immediately
        # after signaling their departure.
        departure_key = f"departure_{barrier_id}_{self.rank}"
        try:
            self.store.set(departure_key, b"1")
        except Exception as e:
            raise RuntimeError("Failed to signal barrier departure") from e

        if self.rank != 0:
            return

        # Make rank 0 wait for all processes to signal departure
        start_time = time.time()
        processes_departed: set[int] = set()

        while len(processes_departed) < self.world_size:
            # Check for timeout
            if time.time() - start_time > timeout:
                raise RuntimeError(
                    f"Barrier departure timed out after {timeout:.2f} seconds"
                )

            # Check for each process
            for i in range(self.world_size):
                if i in processes_departed:
                    continue

                key = f"departure_{barrier_id}_{i}"
                try:
                    # Try to get the key - if it exists, we'll get a value
                    # If it doesn't exist, it will throw an exception
                    self.store.get(key)
                    processes_departed.add(i)
                except KeyError:
                    # Key doesn't exist yet
                    pass
                except Exception as check_e:
                    logger.debug("Error checking key existence: %s", check_e)
                    sched_yield()

            # Short sleep to avoid tight polling
            if len(processes_departed) < self.world_size:
                sched_yield()

        # Clean up keys to avoid leaking memory in the store
        for i in range(self.world_size):
            try:
                self.store.delete_key(f"arrival_{barrier_id}_{i}")
            except Exception:
                logger.debug("Error deleting key: %s", f"arrival_{barrier_id}_{i}")

            try:
                self.store.delete_key(f"departure_{barrier_id}_{i}")
            except Exception:
                logger.debug("Error deleting key: %s", f"departure_{barrier_id}_{i}")

    @staticmethod
    def create(
        host: str,
        port: int,
        rank: int,
        world_size: int,
        data_expiration_seconds: int = 3600,
        store_timeout: int = 300,
        listen_socket: socket.socket | None = None,
    ) -> "StatelessProcessGroup":
        """A replacement for `torch.distributed.init_process_group` that does not
        pollute the global state.

        If we have process A and process B called `torch.distributed.init_process_group`
        to form a group, and then we want to form another group with process A, B, C,
        D, it is not possible in PyTorch, because process A and process B have already
        formed a group, and process C and process D cannot join that group. This
        function is a workaround for this issue.

        `torch.distributed.init_process_group` is a global call, while this function
        is a stateless call. It will return a `StatelessProcessGroup` object that can be
        used for exchanging metadata. With this function, process A and process B
        can call `StatelessProcessGroup.create` to form a group, and then process A, B,
        C, and D can call `StatelessProcessGroup.create` to form another group.
        """  # noqa
        launch_server = rank == 0
        if launch_server and listen_socket is None:
            listen_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            listen_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listen_socket.bind((host, port))
            listen_socket.listen()
        store = create_tcp_store(
            host,
            port,
            listen_socket=listen_socket,
            world_size=world_size,
            is_master=launch_server,
            timeout=timedelta(seconds=store_timeout),
            use_libuv=False,  # for now: github.com/pytorch/pytorch/pull/150215
        )

        return StatelessProcessGroup(
            rank=rank,
            world_size=world_size,
            store=store,
            data_expiration_seconds=data_expiration_seconds,
        )


@functools.lru_cache(maxsize=1)
def get_cached_tcp_store_client(host: str, port: int) -> TCPStore:
    """Return a cached TCPStore client.

    Cached so that every call with the same `(host, port)` reuses the
    same connection.  A new `(host, port)` evicts the old entry.
    """
    return TCPStore(host, port, is_master=False, wait_for_workers=False)


def allocate_group_ports(
    store: Store, key: str, host: str, count: int
) -> tuple[list[int], list[socket.socket]]:
    """Bind sockets and publish the ports to *store*.

    Returns `(ports, sockets)` with the sockets still open.
    """
    socks: list[socket.socket] = []
    ports: list[int] = []
    for _ in range(count):
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.bind((host, 0))
        s.listen()
        socks.append(s)
        ports.append(s.getsockname()[1])
    store.set(key, struct.pack(f"!{count}I", *ports))
    return ports, socks


def fetch_group_ports(store: Store, key: str, count: int) -> list[int]:
    """Read ports published under *key* by func:`allocate_group_ports`. Blocks until
    the key is available.
    """
    return list(struct.unpack(f"!{count}I", store.get(key)))


# Per-process flag: startup (weight load, KV setup, graph capture) is done and
# the busy loop is about to start. Under FT, gloo groups created before this
# point are given no cpu timeout, because uneven rank startup would trip it;
# groups created later (recovery reinit) get the configured timeout.
_steady_state_entered = False


def enter_steady_state() -> None:
    global _steady_state_entered
    _steady_state_entered = True


def steady_state_entered() -> bool:
    return _steady_state_entered


def get_cpu_distributed_timeout_or_none() -> timedelta | None:
    from vllm.config import get_current_vllm_config_or_none

    vllm_config = get_current_vllm_config_or_none()
    if vllm_config is None:
        return None
    return vllm_config.parallel_config.effective_cpu_distributed_timeout


def set_gloo_backend_timeout(group: ProcessGroup, timeout: timedelta) -> None:
    group._get_backend(torch.device("cpu"))._set_default_timeout(timeout)


def get_distributed_timeout_or_none() -> timedelta | None:
    from vllm.config import get_current_vllm_config_or_none

    vllm_config = get_current_vllm_config_or_none()
    if vllm_config is None:
        return None
    timeout_seconds = vllm_config.parallel_config.distributed_timeout_seconds
    return timedelta(seconds=timeout_seconds) if timeout_seconds is not None else None


def init_gloo_process_group(
    prefix_store: PrefixStore,
    group_rank: int,
    group_size: int,
    timeout: timedelta,
) -> ProcessGroup:
    """Stateless init ProcessGroup with gloo backend compatible with
    different torch versions.
    """
    with suppress_stdout():
        pg = ProcessGroup(
            prefix_store,
            group_rank,
            group_size,
        )
        from torch.distributed.distributed_c10d import ProcessGroupGloo

        backend_class = ProcessGroupGloo(
            prefix_store, group_rank, group_size, timeout=timeout
        )
        backend_type = ProcessGroup.BackendType.GLOO
        device = torch.device("cpu")
        pg._set_default_backend(backend_type)
        backend_class._set_sequence_number_for_group()

        pg._register_backend(device, backend_type, backend_class)
    return pg


def stateless_init_torch_distributed_process_group(
    host: str,
    port: int,
    rank: int,
    world_size: int,
    backend: str,
    group_name: str | None = None,
    return_store: bool = False,
    listen_socket: socket.socket | None = None,
    timeout: timedelta | None = None,
) -> ProcessGroup | tuple[ProcessGroup, Store]:
    """A replacement for `torch.distributed.init_process_group` that does not
    pollute the global state. The created ProcessGroup object can be used for
    some operations such as `allreduce`, because it does not depend on the
    global rank. However, some operations such as `broadcast` cannot be used
    because it depends on the global rank.

    # TODO: ask for help from PyTorch team if we need the `broadcast` operation.

    This function is useful when we are not sure about the total number of
    processes in the process group. For example, we may have process
    1, 2, ..., 8 who want to communicate, and process 9 might be the same
    process as process 1, or it might be a different process; process 10
    might be the same process as process 5, or it might be a different process.
    In this case, how can we reliably form a communication channel within
    process 9 and 10, without affecting the communication channel within
    process 1, 2, ..., 8?

    One possible solution is to figure out if process 9 and 10 are the same
    as process 1 and 5 beforehand, and then form a communication channel
    based on the information, adjusting the ranks and world_size etc. However,
    figuring out the information is not always easy, and it will interfere
    with the main communication channel.

    Our solution is to always form a communication channel with process 1, 2,
    ..., 8, and then use this function to form another communication channel
    with process 9 and 10. This way, regardless of whether process 9 and 10
    are the same as process 1 and 5, the main communication channel is
    always formed with process 1, 2, ..., 8, and the additional communication
    channel is formed with process 9 and 10.

    When *listen_socket* is provided, the rendezvous step
    is skipped and a `TCPStore` server is created directly using the
    pre-bound socket.  This is useful for eliminating TOCTOU races
    between port allocation and binding.

    If *timeout* is None, use PyTorch's default for the backend.
    """
    init_method = get_tcp_uri(host, port)
    backend = Backend(backend)  # it is basically string
    if timeout is None:
        timeout = _get_default_timeout(backend)

    if listen_socket is not None:
        store = create_tcp_store(
            host,
            port,
            listen_socket=listen_socket,
            world_size=world_size,
            is_master=True,
            timeout=timeout,
            multi_tenant=True,
        )
    else:
        store, rank, world_size = next(
            rendezvous(init_method, rank, world_size, timeout=timeout)
        )
    store.set_timeout(timeout)

    group_rank = rank
    group_size = world_size

    # Use a PrefixStore to avoid accidental overrides of keys used by
    # different systems (e.g. RPC) in case the store is multi-tenant.
    prefix_store = PrefixStore(init_method, store)

    if backend == "gloo":
        pg = init_gloo_process_group(
            prefix_store=prefix_store,
            group_rank=group_rank,
            group_size=group_size,
            timeout=timeout,
        )
    else:
        from vllm.platforms import current_platform

        pg = current_platform.stateless_init_device_torch_dist_pg(
            backend=backend,
            prefix_store=prefix_store,
            group_rank=group_rank,
            group_size=group_size,
            timeout=timeout,
        )

    if group_name is not None:
        from torch._C._distributed_c10d import _register_process_group

        pg._set_group_name(group_name)
        _register_process_group(group_name, pg)

    if return_store:
        return pg, store
    else:
        return pg


def stateless_destroy_torch_distributed_process_group(pg: ProcessGroup) -> None:
    """Destroy ProcessGroup returned by
    stateless_init_torch_distributed_process_group().
    """
    pg.shutdown()
    _unregister_process_group(pg.group_name)


def get_worker_rank_suffix(global_rank: int | None = None) -> str:
    """Generate a descriptive rank suffix for worker identification.

    Returns a string like 'dp0_pp0_tp0_pcp0_dcp0_ep0_rank0' including all
    parallel dimensions: DP, PP, TP, PCP, DCP, EP.

    Args:
        global_rank: Optional global rank to append. If not provided,
                     only parallel dimension ranks are included.

    Returns:
        A string suffix identifying the worker's position in the
        distributed topology.

    """
    from vllm.distributed.parallel_state import (
        get_dcp_group,
        get_dp_group,
        get_ep_group,
        get_pcp_group,
        get_pp_group,
        get_tp_group,
    )

    try:
        dp_rank = get_dp_group().rank_in_group
        pp_rank = get_pp_group().rank_in_group
        tp_rank = get_tp_group().rank_in_group
        pcp_rank = get_pcp_group().rank_in_group
        dcp_rank = get_dcp_group().rank_in_group
        ep_rank = get_ep_group().rank_in_group

        suffix = (
            f"dp{dp_rank}_pp{pp_rank}_tp{tp_rank}"
            f"_pcp{pcp_rank}_dcp{dcp_rank}_ep{ep_rank}"
        )
        if global_rank is not None:
            suffix = f"{suffix}_rank{global_rank}"
        return suffix
    except Exception:
        # Fallback if parallel state not initialized
        if global_rank is not None:
            return f"rank{global_rank}"
        return ""
