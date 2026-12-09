# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import threading
import time
from uuid import uuid4

import pytest

from tests.v1.core.test_prefix_caching import make_request
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.data import (
    PeerWorkerMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.session import make_peer_key
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import init_none_hash, make_block_hash_with_group_id
from vllm.v1.outputs import KVConnectorOutput


def wait_until(condition, timeout=5):
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() >= deadline:
            pytest.fail("Peer L1 condition did not become true before deadline")
        threading.Event().wait(0.001)


def publish_blocks(peer, pool, count):

    init_none_hash(sha256)
    request = make_request(
        f"publish-{uuid4().hex}", list(range(count * 16 + 1)), 16, sha256
    )
    blocks = pool.get_new_blocks(count)
    pool.cache_full_blocks(request, blocks, 0, count, 16, 0)
    peer.build()
    peer.update(
        KVConnectorOutput(kv_connector_worker_meta=PeerWorkerMetadata(peer.step))
    )
    peer_keys = [
        make_peer_key(make_block_hash_with_group_id(request.block_hashes[i], 0))
        for i in range(count)
    ]
    return blocks, peer_keys
