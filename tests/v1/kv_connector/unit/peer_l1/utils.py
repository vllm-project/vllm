# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import time
from dataclasses import dataclass

import pytest

from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.native import NativeOwner
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.session import (
    NativeOwnerChannel,
)


def wait_until(condition, timeout=5):
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() >= deadline:
            pytest.fail("Peer L1 condition did not become true before deadline")
        time.sleep(0.001)


def drain(cleanup):
    wait_until(lambda: not cleanup.pending)


@dataclass
class OwnerSession:
    owner: NativeOwner
    channel: NativeOwnerChannel
