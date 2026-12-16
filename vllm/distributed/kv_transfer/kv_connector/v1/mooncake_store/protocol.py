# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Wire-format constants for the LookupKey ZMQ admin channel.

This is the single source of truth shared by `LookupKeyClient` and
`LookupKeyServer` on the scheduler<->worker rank-0 admin channel.

Wire format (REQ/REP over IPC):

    Request: [msg_type: bytes] [payload_frames...]

      msg_type == PRESENCE_MSG: which store keys exist in every rank namespace.
          frame 1: mode, one of PRESENCE_MODES
          frame 2: hash_len (u16 big-endian) — byte length of each block hash
          frame 3: the request's block hashes, concatenated
          frame 4: the keys, u32 big-endian, per KV cache group: its id,
                   block size and number of keys, then the token each key
                   ends at, in increasing order (`KVKeys`); a key holds its
                   block up to its end and its hash is the one ending there
        Response: [RESP_OK] followed by one byte per key (1 present, 0 not),
                  or [RESP_ERR]

      msg_type == RESET_MSG:
          (no payload frames)
        Response: [RESP_OK] or [RESP_ERR]

The first frame of every request is a named bytes tag (not a numeric
sentinel that aliases the data field) so the protocol stays
self-describing and extensible: adding new admin commands requires
only a new tag and a new dispatch branch.

Mirrors the named-tag convention used by the NIXL connector (see
`vllm/distributed/kv_transfer/kv_connector/v1/nixl/metadata.py`).
"""

from collections.abc import Sequence
from typing import TypeVar

import numpy as np

from vllm.distributed.kv_transfer.kv_connector.store.interface import KVKeys
from vllm.v1.core.kv_cache_utils import BlockHash

# Request message-type tags. Frame 0 of every request.
PRESENCE_MSG: bytes = b"presence"
RESET_MSG: bytes = b"reset"

# Presence modes: a lookup that leases what it finds, a probe that leases
# nothing, and a lease of keys about to be loaded.
LOOKUP_MODE: bytes = b"lookup"
PROBE_MODE: bytes = b"probe"
LEASE_MODE: bytes = b"lease"
PRESENCE_MODES = (LOOKUP_MODE, PROBE_MODE, LEASE_MODE)

# Single-byte response status codes.
RESP_OK: bytes = b"\x01"
RESP_ERR: bytes = b"\x00"

_KEY_DTYPE = np.dtype(">u4")

_T = TypeVar("_T")


def encode_keys(keys: KVKeys) -> bytes:
    """`keys` without their hashes, which travel in their own frame."""
    return b"".join(
        np.array([group_id, block_size, len(ends), *ends], dtype=_KEY_DTYPE).tobytes()
        for group_id, block_size, ends in zip(
            keys.group_ids, keys.block_sizes, keys.ends
        )
    )


def decode_keys(
    payload: bytes | memoryview,
    block_hashes: Sequence[BlockHash],
    hash_block_size: int,
) -> KVKeys:
    """The keys `encode_keys` encoded, over the request's `block_hashes`."""
    values = np.frombuffer(payload, dtype=_KEY_DTYPE).tolist()
    group_ids: list[int] = []
    block_sizes: list[int] = []
    ends: list[list[int]] = []
    i = 0
    while i < len(values):
        group_id, block_size, num_keys = values[i : i + 3]
        group_ids.append(group_id)
        block_sizes.append(block_size)
        ends.append(values[i + 3 : i + 3 + num_keys])
        i += 3 + num_keys
    return KVKeys(
        tuple(group_ids), tuple(block_sizes), tuple(ends), block_hashes, hash_block_size
    )


def encode_presence(present: Sequence[bool]) -> bytes:
    return RESP_OK + bytes(present)


def decode_presence(payload: bytes, num_keys: int, answers: tuple[_T, _T]) -> list[_T]:
    """Per key, `answers[1]` if the store holds it, else `answers[0]`."""
    if len(payload) != 1 + num_keys or payload[:1] != RESP_OK:
        raise ValueError("Invalid Mooncake presence response")
    return list(map(answers.__getitem__, payload[1:]))
