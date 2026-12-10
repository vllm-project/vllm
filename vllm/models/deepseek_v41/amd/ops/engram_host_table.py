# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Engram host tables in HIP VMM host memory, shared across DP ranks by dmabuf FD.

The ROCm counterpart of `nvidia/ops/engram_fabric_table.py`, enabled by
VLLM_ROCM_ENGRAM_HIP_VMM. HIP cannot export host allocations as FABRIC handles,
so rank 0 sends POSIX FDs to its peers over a unix socket. Placing a table this
way is faster than filling /dev/shm.
"""

import functools
import os
import shutil
import socket
import tempfile
from typing import NamedTuple

import torch

import vllm.envs as envs
from vllm.distributed.device_communicators.shm_broadcast import SHM_PATH
from vllm.distributed.parallel_state import GroupCoordinator
from vllm.logger import init_logger
from vllm.models.deepseek_v41.common.engram import describe_error, gather_errors
from vllm.platforms import rocm_host_memory as hmem

logger = init_logger(__name__)

SOCKET_TIMEOUT_S = 120.0


class ExportedHostTable(NamedTuple):
    """What a peer needs to map a table; the FDs travel over `socket_path`."""

    padded_bytes: int
    socket_path: str


@functools.cache
def host_memory_supported() -> bool:
    """Whether HIP host allocations export POSIX FDs that the CPU can map."""
    if reason := hmem.host_memory_unavailable_reason():
        logger.info_once(
            "HIP VMM host memory is unavailable (%s); Engram DP replicas share "
            "tables through /dev/shm.",
            reason,
        )
        return False
    return True


def _receive_fds(path: str, count: int) -> list[int]:
    fds: list[int] = []
    with socket.socket(socket.AF_UNIX) as connection:
        connection.settimeout(SOCKET_TIMEOUT_S)
        connection.connect(path)
        try:
            for _ in range(count):
                _, received, _, _ = socket.recv_fds(connection, 1, 1)
                if not received:
                    raise ConnectionError("Engram rank 0 closed the FD socket")
                fds.extend(received)
        except BaseException:
            hmem.close(fds)
            raise
    return fds


def share_host_table(
    num_bytes: int, group: GroupCoordinator
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Map one table on every rank of a node-local group, or None on all of them.

    Rank 0 creates the table and sends its FDs to the others over a unix socket
    in a private directory. Returns CPU and GPU uint8 views of the table.
    """
    handles: list = []
    fds: list[int] = []
    table = error = server = directory = None
    # Rank 0 decides, so every rank agrees whatever its own environment.
    if (
        group.rank_in_group == 0
        and envs.VLLM_ROCM_ENGRAM_HIP_VMM
        and host_memory_supported()
    ):
        try:
            handles, fds, padded_bytes = hmem.create_host_memory(num_bytes)
            # The /dev/shm fallback needs SHM_PATH shared too, so both reach
            # the same ranks.
            directory = tempfile.mkdtemp(prefix="vllm_engram_", dir=SHM_PATH)
            server = socket.socket(socket.AF_UNIX)
            server.settimeout(SOCKET_TIMEOUT_S)
            server.bind(path := os.path.join(directory, "fds"))
            server.listen(group.world_size)
            table = ExportedHostTable(padded_bytes, path)
        except Exception as exc:
            error = describe_error(exc)
    table, error = group.broadcast_object((table, error))
    views = None
    try:
        if table is not None:
            if server is not None:
                for _ in range(group.world_size - 1):
                    connection, _ = server.accept()
                    with connection:
                        for fd in fds:
                            socket.send_fds(connection, [b"\0"], [fd])
            else:
                count = len(hmem.chunk_ranges(table.padded_bytes))
                fds = _receive_fds(table.socket_path, count)
            views = hmem.map_host_memory(table.padded_bytes, num_bytes, fds, handles)
    except Exception as exc:
        error = describe_error(exc)
    finally:
        hmem.close(fds)
        hmem.release(handles)
        if server is not None:
            server.close()
        if directory is not None:
            shutil.rmtree(directory, ignore_errors=True)
    if table is not None and not (error := gather_errors(group, error)):
        return views
    if error and group.rank_in_group == 0:
        logger.warning(
            "Engram host table cannot use HIP VMM host memory (%s); falling back "
            "to /dev/shm.",
            error,
        )
    return None
