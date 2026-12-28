# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run CPU EPLB planning over a trusted, inherited socket to a child interpreter."""

import io
import os
import pickle
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
import traceback
import weakref
from collections.abc import Sequence
from contextlib import suppress
from typing import Any

import cloudpickle
import torch

from .policy import AbstractEplbPolicy, EplbStats


class EplbPolicyProcessError(RuntimeError):
    """A planner failure that must be reported by every inference rank."""


def _shutdown(
    connection: socket.socket, process: subprocess.Popen, death_writer: int
) -> None:
    os.close(death_writer)
    try:
        try:
            process.wait(timeout=0.5)
        except subprocess.TimeoutExpired:
            process.terminate()
            try:
                process.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
    finally:
        with suppress(OSError):
            connection.shutdown(socket.SHUT_RDWR)
        connection.close()


def _set_timeout(connection: socket.socket, deadline: float | None) -> None:
    remaining = None if deadline is None else deadline - time.monotonic()
    if remaining is not None and remaining <= 0:
        raise TimeoutError("EPLB policy process timed out")
    connection.settimeout(remaining)


def _send(
    connection: socket.socket, payload: bytes | memoryview, deadline: float | None
) -> None:
    for part in (struct.pack("!Q", len(payload)), payload):
        _set_timeout(connection, deadline)
        connection.sendall(part)


def _recv_into(
    connection: socket.socket, view: memoryview, deadline: float | None
) -> None:
    while view:
        _set_timeout(connection, deadline)
        received = connection.recv_into(view)
        if not received:
            raise EOFError("EPLB policy process disconnected")
        view = view[received:]


def _tensor_byte_view(tensor: torch.Tensor) -> torch.Tensor:
    # Exporting a storage slice keeps the caller's storage resizable.
    tensor = tensor.contiguous()
    start = tensor.storage_offset() * tensor.element_size()
    part = tensor.untyped_storage()[start : start + tensor.nbytes]
    return torch.empty(0, dtype=torch.uint8, device="cpu").set_(part)


def _dumps_object(obj: object) -> tuple[bytes, list[torch.Tensor]]:
    tensors: list[torch.Tensor] = []
    seen: dict[torch.Tensor, int] = {}

    def persistent_id(value: Any) -> tuple[int, tuple[int, ...], torch.dtype] | None:
        if (
            type(value) is not torch.Tensor
            or value.device.type != "cpu"
            or value.layout != torch.strided
            or value.requires_grad
            or value.is_quantized
            or value.is_conj()
            or value.is_neg()
            or value.__dict__
        ):
            return None
        idx = seen.get(value)
        if idx is None:
            idx = len(tensors)
            seen[value] = idx
            tensors.append(_tensor_byte_view(value))
        return idx, tuple(value.shape), value.dtype

    buf = io.BytesIO()
    pickler = cloudpickle.CloudPickler(buf)
    pickler.persistent_id = persistent_id
    pickler.dump(obj)
    return buf.getvalue(), tensors


def _send_frames(
    connection: socket.socket,
    meta: bytes,
    tensors: Sequence[torch.Tensor],
    deadline: float | None,
) -> None:
    views = [memoryview(t.numpy()) for t in tensors]
    _send(connection, meta, deadline)
    _set_timeout(connection, deadline)
    connection.sendall(struct.pack("!Q", len(views)))
    for view in views:
        _send(connection, view, deadline)


@torch.inference_mode(False)
def _receive_object(connection: socket.socket, deadline: float | None) -> Any:
    header = memoryview(bytearray(8))

    def receive_size() -> int:
        _recv_into(connection, header, deadline)
        return struct.unpack("!Q", header)[0]

    meta = bytearray(receive_size())
    _recv_into(connection, memoryview(meta), deadline)
    raw = []
    for _ in range(receive_size()):
        buf = torch.empty(receive_size(), dtype=torch.uint8, device="cpu")
        _recv_into(connection, memoryview(buf.numpy()), deadline)
        raw.append(buf)

    cache: dict[int, torch.Tensor] = {}

    def persistent_load(pid: tuple[int, tuple[int, ...], torch.dtype]) -> torch.Tensor:
        idx, shape, dtype = pid
        if idx not in cache:
            cache[idx] = raw[idx].view(dtype).reshape(shape)
        return cache[idx]

    unpickler = pickle.Unpickler(io.BytesIO(meta))
    unpickler.persistent_load = persistent_load
    return unpickler.load()


class EplbPolicyProcess:
    """Own one CPU policy process, called serially by the async EPLB thread."""

    def __init__(self, policy: AbstractEplbPolicy, timeout: float = 60):
        try:
            payload = cloudpickle.dumps(policy)
        except Exception as exc:
            raise TypeError(
                f"Async EPLB policy {type(policy).__qualname__} must be serializable. "
                "Initialize private resources lazily or use "
                "__getstate__/__setstate__ or __reduce__ to recreate them in the "
                "policy subprocess."
            ) from exc
        self._timeout = timeout
        self._connection, child = socket.socketpair()
        death_reader, death_writer = os.pipe()
        env = os.environ.copy()
        paths = [p or os.getcwd() for p in sys.path]
        if paths:
            env["PYTHONPATH"] = os.pathsep.join(paths)
        else:
            env.pop("PYTHONPATH", None)
        env["VLLM_TARGET_DEVICE"] = "cpu"
        env["VLLM_PLUGINS"] = ""
        env["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
        for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            env[name] = "1"
        try:
            # Executor workers are daemonic multiprocessing processes.
            self._process = subprocess.Popen(
                [
                    sys.executable,
                    "-P",
                    "-m",
                    __name__,
                    str(child.fileno()),
                    str(death_reader),
                ],
                pass_fds=(child.fileno(), death_reader),
                env=env,
            )
        except BaseException:
            self._connection.close()
            os.close(death_writer)
            raise
        finally:
            child.close()
            os.close(death_reader)
        self._finalizer = weakref.finalize(
            self, _shutdown, self._connection, self._process, death_writer
        )
        try:
            self._request(payload, ())
        except BaseException:
            self.close()
            raise

    def _request(self, meta: bytes, tensors: Sequence[torch.Tensor]):
        deadline = time.monotonic() + self._timeout
        try:
            _send_frames(self._connection, meta, tensors, deadline)
            result, error = _receive_object(self._connection, deadline)
            if error is not None:
                raise RuntimeError(f"EPLB policy process failed:\n{error}")
            return result
        except TimeoutError as exc:
            raise TimeoutError("EPLB policy process timed out") from exc
        except (EOFError, OSError) as exc:
            raise RuntimeError("EPLB policy process disconnected") from exc

    def rebalance_experts(
        self,
        stats: EplbStats,
        old_global_expert_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return the CPU placement for this immutable planning snapshot."""
        try:
            return self._request(*_dumps_object((stats, old_global_expert_indices)))
        except Exception as exc:
            self.close()
            raise EplbPolicyProcessError(str(exc)) from exc

    def close(self) -> None:
        """Close IPC and reap the child, including an unresponsive policy."""
        self._finalizer()


def _main(fd: int, death_reader: int) -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)

    def monitor_parent() -> None:
        os.read(death_reader, 1)
        os._exit(0)

    threading.Thread(target=monitor_parent, daemon=True).start()
    torch.set_num_threads(1)
    with suppress(RuntimeError):
        torch.set_num_interop_threads(1)
    with socket.socket(fileno=fd) as connection:
        try:
            policy = _receive_object(connection, None)
            _send_frames(connection, *_dumps_object((None, None)), None)
            while True:
                stats, old_map = _receive_object(connection, None)
                result = policy.rebalance_experts(stats, old_map)
                if result.device.type != "cpu":
                    raise ValueError("EPLB policy must return a CPU tensor")
                _send_frames(connection, *_dumps_object((result, None)), None)
        except (EOFError, ConnectionError):
            return
        except Exception:
            with suppress(OSError):
                _send_frames(
                    connection, *_dumps_object((None, traceback.format_exc())), None
                )


if __name__ == "__main__":
    _main(int(sys.argv[1]), int(sys.argv[2]))
