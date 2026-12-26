# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Deadlines terminate blocked transfers and disarm after completion."""

import subprocess
import sys
import textwrap

import pytest

from vllm.distributed.weight_transfer.deadline import TransferDeadline


@pytest.mark.parametrize("timeout", [0, -1, float("inf"), float("nan")])
def test_transfer_deadline_rejects_unbounded_timeouts(timeout):
    with pytest.raises(ValueError, match="finite and greater than zero"):
        TransferDeadline(timeout, "test")


def test_nccl_trainer_preserves_existing_positional_init_arguments():
    from vllm.distributed.weight_transfer.nccl_engine import NCCLTrainerInitInfo

    info = NCCLTrainerInitInfo("localhost", 29500, 2, False, 64, 1, rank=0)
    assert (info.packed, info.packed_buffer_size_bytes, info.packed_num_buffers) == (
        False,
        64,
        1,
    )
    assert info.transfer_timeout_s is None


def test_disabled_transfer_deadline_does_not_create_timer(monkeypatch):
    import threading

    def unexpected_timer(*args, **kwargs):
        pytest.fail("a disabled deadline must not arm a timer")

    monkeypatch.setattr(threading, "Timer", unexpected_timer)
    with TransferDeadline(None, "disabled"):
        pass


@pytest.mark.parametrize("fail", [False, True], ids=["success", "exception"])
def test_finished_transfer_disarms_its_deadline(fail):
    code = f"""
from vllm.distributed.weight_transfer.deadline import TransferDeadline
import threading
try:
    with TransferDeadline(0.1, "finished"):
        if {fail!r}:
            raise ValueError("load failed")
except ValueError:
    pass
with TransferDeadline(0.3, "blocked"):
    threading.Event().wait()
"""
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=60
    )
    assert result.returncode == 70
    assert "deadline exceeded: blocked" in result.stderr
    assert "deadline exceeded: finished" not in result.stderr
    assert "restart_required=true" in result.stderr


def test_transfer_deadline_exits_even_if_stderr_is_full():
    code = """
import os
import threading
from vllm.distributed.weight_transfer.deadline import TransferDeadline
os.set_blocking(2, False)
try:
    while True:
        os.write(2, b"x")
except BlockingIOError:
    pass
os.set_blocking(2, True)
with TransferDeadline(0.1, "blocked with full stderr"):
    threading.Event().wait()
"""
    with subprocess.Popen(
        [sys.executable, "-c", code],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    ) as proc:
        try:
            assert proc.wait(timeout=60) == 70
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()


def test_nccl_receiver_exits_when_a_broadcast_never_finishes():
    # Only the external NCCL rendezvous/transport is replaced. The receiver
    # and its public update API, including the base synchronization, are real.
    code = textwrap.dedent("""
        import threading
        import torch
        from vllm.config import VllmConfig, WeightTransferConfig
        import vllm.distributed.weight_transfer.nccl_engine as nccl

        class Transport:
            def broadcast(self, *args, **kwargs):
                print("broadcast-entered", flush=True)
                threading.Event().wait()

        class Model(torch.nn.Linear):
            def load_weights(self, weights):
                self.load_state_dict(dict(weights), strict=False)

        nccl.worker_init_process_group = lambda *args: Transport()
        torch.accelerator.current_stream = lambda *args, **kwargs: None
        receiver = nccl.NCCLWeightTransferEngine(
            WeightTransferConfig(), VllmConfig(), torch.device("cpu"),
            Model(1, 1),
        )
        receiver.init_transfer_engine(nccl.NCCLWeightTransferInitInfo(
            master_address="127.0.0.1", master_port=29500,
            rank_offset=1, world_size=2, transfer_timeout_s=0.5,
        ))
        receiver.update_weights({
            "names": ["weight"], "dtype_names": ["float32"], "shapes": [[1, 1]],
        })
    """)
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=60
    )
    assert "broadcast-entered" in result.stdout, result.stderr
    assert result.returncode == 70, result.stderr
    assert "deadline exceeded: receiver update" in result.stderr


@pytest.mark.parametrize("timeout", [0, -1, float("inf"), float("nan")])
def test_nccl_init_rejects_an_unbounded_transfer_timeout(timeout):
    from vllm.distributed.weight_transfer.nccl_engine import (
        NCCLTrainerInitInfo,
        NCCLWeightTransferInitInfo,
    )

    with pytest.raises(ValueError, match="transfer_timeout_s"):
        NCCLTrainerInitInfo(
            master_address="127.0.0.1",
            master_port=29500,
            world_size=2,
            rank=0,
            transfer_timeout_s=timeout,
        )
    with pytest.raises(ValueError, match="transfer_timeout_s"):
        NCCLWeightTransferInitInfo(
            master_address="127.0.0.1",
            master_port=29500,
            world_size=2,
            rank_offset=1,
            transfer_timeout_s=timeout,
        )
