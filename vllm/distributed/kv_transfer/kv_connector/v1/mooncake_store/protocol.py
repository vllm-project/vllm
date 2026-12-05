# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Wire-format constants for the LookupKey ZMQ admin channel.

This is the single source of truth shared by `LookupKeyClient` and
`LookupKeyServer` on the scheduler<->worker rank-0 admin channel.

Wire format (REQ/REP over IPC):

    Request: [msg_type: bytes] [payload_frames...]

      msg_type == LOOKUP_MSG:
          frame 1: num_tokens (u32 big-endian, 4 bytes); the worker derives
                   the aligned lookup length
          frame 2: hash_len (u16 big-endian, 2 bytes) — byte length of each
                   fixed-size block hash (0 when there are no hashes)
          frame 3: raw block hashes concatenated back-to-back (each hash_len
                   bytes); the server splits on hash_len
        Response: hit_length (u32 big-endian, first 4 bytes), followed by zero
                  or more 8-byte tail-key boundaries. Each entry is group_id
                  (u32), then boundary_tokens (u32).

      msg_type == LOOKUP_CHECKPOINT_MSG:
          Same request frames as LOOKUP_MSG. Responses with checkpoint targets
          start with MCPT, a u32 target count, and that many u32 save positions,
          followed by the legacy lookup response. These positions do not extend
          the restorable prefix. LOOKUP_MSG continues returning the legacy form.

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

from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.data import (
    MooncakeLookupResult,
    TailKeyBoundary,
)

# Request message-type tags. Frame 0 of every request.
LOOKUP_MSG: bytes = b"lookup"
LOOKUP_CHECKPOINT_MSG: bytes = b"lookup_checkpoints"
_CHECKPOINT_MAGIC: bytes = b"MCPT"
RESET_MSG: bytes = b"reset"

# Single-byte response status codes for admin commands.
RESP_OK: bytes = b"\x01"
RESP_ERR: bytes = b"\x00"

# group_id (u32), boundary_tokens (u32).
TAIL_KEY_BOUNDARY_ENTRY_SIZE: int = 8


def encode_lookup_response(result: MooncakeLookupResult) -> bytes:
    payload = bytearray(result.hit_length.to_bytes(4, "big"))
    for boundary in result.tail_key_boundaries:
        payload.extend(boundary.group_id.to_bytes(4, "big"))
        payload.extend(boundary.num_tokens.to_bytes(4, "big"))
    if not result.checkpoint_targets:
        return bytes(payload)
    header = bytearray(_CHECKPOINT_MAGIC)
    header.extend(len(result.checkpoint_targets).to_bytes(4, "big"))
    for target in result.checkpoint_targets:
        header.extend(target.to_bytes(4, "big"))
    return bytes(header + payload)


def decode_lookup_response(payload: bytes) -> MooncakeLookupResult:
    targets = ()
    if payload.startswith(_CHECKPOINT_MAGIC):
        if len(payload) < 12:
            raise ValueError("Invalid Mooncake checkpoint response")
        count = int.from_bytes(payload[4:8], "big")
        end = 8 + count * 4
        if count == 0 or len(payload) < end + 4:
            raise ValueError("Invalid Mooncake checkpoint response")
        targets = tuple(
            int.from_bytes(payload[i : i + 4], "big") for i in range(8, end, 4)
        )
        if not all(target > 0 for target in targets):
            raise ValueError("Invalid Mooncake checkpoint target")
        payload = payload[end:]
    if len(payload) < 4 or (len(payload) - 4) % TAIL_KEY_BOUNDARY_ENTRY_SIZE:
        raise ValueError("Invalid Mooncake lookup response")

    boundaries = tuple(
        TailKeyBoundary(
            group_id=int.from_bytes(payload[offset : offset + 4], "big"),
            num_tokens=int.from_bytes(payload[offset + 4 : offset + 8], "big"),
        )
        for offset in range(4, len(payload), TAIL_KEY_BOUNDARY_ENTRY_SIZE)
    )
    return MooncakeLookupResult(int.from_bytes(payload[:4], "big"), boundaries, targets)
