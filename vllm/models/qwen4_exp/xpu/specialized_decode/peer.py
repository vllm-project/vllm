# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Local TP2 Level Zero IPC ownership and health checks."""

import os
import socket
import tempfile

import torch
import torch.distributed as dist


def agree(reasons: list[str], group, operation: str) -> None:
    errors: list[list[str]] = [[], []]
    dist.all_gather_object(errors, reasons, group=group)
    failures = [
        f"rank {rank}: {error}"
        for rank, local_errors in enumerate(errors)
        for error in local_errors
    ]
    if failures:
        raise RuntimeError(f"Qwen4 XPU mono {operation}: " + "; ".join(failures))


def exchange_fd(fd: int, rank: int, group) -> int:
    paths: list[str | None] = [None, None]
    server = None
    directory = None
    path = None
    reasons = []
    try:
        if rank == 0:
            try:
                directory = tempfile.TemporaryDirectory(prefix="vllm_qwen4_")
                path = os.path.join(directory.name, "peer.sock")
                server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                server.settimeout(30)
                server.bind(path)
                server.listen(1)
            except OSError as error:
                reasons.append(str(error))
        agree(reasons, group, "IPC socket setup")
        dist.all_gather_object(paths, path, group=group)
        if server is not None:
            connection, _ = server.accept()
        else:
            connection = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        with connection:
            connection.settimeout(30)
            if rank == 1:
                peer_path = paths[0]
                assert peer_path is not None
                connection.connect(peer_path)
            socket.send_fds(connection, [b"f"], [fd])
            _, received, _, _ = socket.recv_fds(connection, 1, 1)
        if len(received) != 1:
            raise RuntimeError("Qwen4 XPU mono expected one peer fd")
        return received[0]
    finally:
        if server is not None:
            server.close()
        if directory is not None:
            directory.cleanup()


def region(layers: int, tp_group):
    group = tp_group.cpu_group
    result = info = None
    reasons = []
    try:
        result = torch.classes.qwen4_mono.Region(
            layers * torch.ops.qwen4_mono.mailbox_bytes()
        )
        info = result.export_info()
    except RuntimeError as error:
        reasons.append(str(error))
    agree(reasons, group, "IPC allocation")
    assert result is not None and info is not None

    peers = [None, None]
    dist.all_gather_object(peers, info, group=group)
    fd = None
    reasons = []
    rank = tp_group.rank_in_group
    try:
        fd = exchange_fd(info[2], rank, group)
        result.open(peers[1 - rank], fd)
    except (RuntimeError, OSError) as error:
        if fd is not None:
            os.close(fd)
        reasons.append(str(error))
    agree(reasons, group, "IPC mapping")
    return result


class FailStop:
    """Check the sticky native health word after both eager and graph steps."""

    def __init__(self, word: torch.Tensor, group):
        self.word = word[:1]
        self.group = group
        self.host = torch.zeros(1, dtype=torch.int32, pin_memory=True)
        self.event = torch.xpu.Event()
        self.pending = False
        self.sticky = 0
        self.steps = 0

    def _check_sticky(self, operation: str) -> None:
        try:
            code, readback_failed = int(self.word.item()), False
        except RuntimeError:
            code, readback_failed = self.sticky, True
        ranks: list[tuple[int, bool]] = [(0, False), (0, False)]
        dist.all_gather_object(ranks, (code, readback_failed), group=self.group)
        if not any(raw or unavailable for raw, unavailable in ranks):
            return
        points = {
            100: "mixer-ar",
            101: "expert-ar",
            120: "moe-route",
            130: "hc0-norm",
            132: "hc1-norm",
        }
        details = []
        for rank, (raw, unavailable) in enumerate(ranks):
            word = raw & 0xFFFFFFFF
            point = word & 0xFF
            slot = (word >> 8) - 1
            layer = slot if slot >= 0 else "unknown"
            wait = points.get(point, f"grid-{point}" if point else "none")
            readback = " unavailable" if unavailable else ""
            details.append(
                f"rank={rank} sticky=0x{word:08x} layer={layer} "
                f"wait={wait} point={point}{readback}"
            )
        raise RuntimeError(
            f"Qwen4 XPU mono TP2 health at {operation}, step={self.steps}. "
            + ", ".join(details)
        )

    def check_startup(self) -> None:
        self._check_sticky("warm-up")

    @torch.inference_mode()
    def after_step(self) -> None:
        if not self.pending or self.event.query():
            if self.pending:
                self.sticky = int(self.host[0]) or self.sticky
            self.host.copy_(self.word, non_blocking=True)
            self.event.record()
            self.pending = True
        self.steps += 1
        if self.steps % 16 == 0:
            failed = torch.tensor([bool(self.sticky)], dtype=torch.int32)
            dist.all_reduce(failed, op=dist.ReduceOp.MAX, group=self.group)
            if failed.item():
                self._check_sticky("decode")
