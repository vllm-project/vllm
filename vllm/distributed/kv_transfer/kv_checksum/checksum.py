# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Connector-agnostic checksums of KV cache blocks.

One checksum covers one logical block in one KV cache group. For attention,
a *slice* holds one KV head's keys and values for the block's valid tokens
in one layer. The checksum combines all slices in the group. For example,
8 layers with 4 KV heads each contribute 32 slices per block. Shared caches
count once and drafter layers are excluded.

For one layer and head, split each token's KV into 8-byte *pieces*.
`pieces_per_token` is the size of that KV in bytes divided by 8. For
example, if K and V each have 8 BF16 elements (2 bytes each), they occupy
`(8 + 8) * 2 = 32` bytes, or 4 pieces.

- `token_id` counts tokens from zero at the start of the request, regardless
  of block boundaries. It is independent of the token's vocabulary ID.
- `piece_id` counts pieces from zero within each token's KV. Piece 0 covers
  bytes 0–7, piece 1 covers bytes 8–15, and so on.

Start `checksum` at zero for each block. Read each piece in every slice as
an unsigned little-endian integer `value` and add its weighted contribution.

```python
position = token_id * pieces_per_token + piece_id
slice_id = layer * MAX_KV_HEADS_PER_LAYER + head
checksum += value * (2 * position + 1) * (2 * slice_id + 1)
checksum %= 2**64
```

In the example, bytes 16–23 of the 17th token have `token_id = 16` and
`piece_id = 2`, so their position is `16 * 4 + 2 = 66`.

`layer` is the number in the layer name. `head` is global across TP ranks.
`MAX_KV_HEADS_PER_LAYER` reserves a separate range of slice IDs for each
layer so every `(layer, head)` pair has a unique ID.
If a layer has several caches (e.g. attention and indexer), number their
heads consecutively in layer name order.

Both weights are odd, so changing any single piece changes the checksum.
The weights help detect swaps, but changes to multiple pieces can cancel.

Since positions carry across block boundaries, the checksums of two adjacent
16-token blocks sum to the checksum of one 32-token block covering the same
tokens. Global slice IDs and token positions let the scheduler sum partial
checksums across TP and PCP ranks and PP stages even when the producer
and consumer use different sharding or KV cache layouts.

For a DCP-sharded group, each block spans `block_size * dcp_size` tokens.
Each rank uses the global `token_id` for its interleaved tokens, so the shard
checksums sum to the checksum of the whole block.

Replicated KV (MLA, GQA with more TP ranks than KV heads, or replicated PCP)
is tracked per replica. A partial checksum is keyed by `(replicas, replica_index)`
of the layers it covers, so each consumer replica can be checked on its own.

For prefill/decode (P/D) transfers, the scheduler compares the full block
checksums described above. For rank-local offload, each worker tags its
partial checksum with the prefix hash and local layer fingerprint and
stores it with the KV. The scheduler verifies each rank separately on load.
In the 32-slice example with TP=4 and PP=1, it checks one sum over all
32 slices for P/D and four sums over 8 slices each for offload.

Mamba state is not per token: a group's block is the request's state slot, at
position 0. Each global head of each of a layer's `MambaSpec.components` is one
slice, with unsigned 2- or 4-byte elements as pieces. A state that the layer
does not declare how to split counts as one head per TP shard, so only equal TP
sizes can compare it.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON

if TYPE_CHECKING:
    from vllm.config import KVTransferConfig, VllmConfig
    from vllm.v1.request import Request

MAX_KV_HEADS_PER_LAYER = 1 << 16
"""The stride between layers' slice IDs (`H` in the slice factor).
Groups with more KV heads per layer are skipped."""

WorkerRank = tuple[int, int, int]
"""`(pp_rank, pcp_rank, tp_rank)` identifies a worker. DCP groups existing
workers, and the kernel uses `DCPLayout.rank` to map local token indices to
global positions."""

ReplicaKey = tuple[int, int]
"""`(replicas, replica_index)` of the layers a partial checksum covers."""

KVChecksumMismatchCallback = Callable[["Request", dict[int, list[int]]], None]
"""Request and mismatched block positions per KV cache group."""


@dataclass(frozen=True)
class KVStoreChecksumLoad:
    """Full blocks loaded from a store, with one prefix hash per block."""

    # Group ID -> first block position and physical IDs in position order.
    groups: dict[int, tuple[int, list[int]]]
    on_mismatch: KVChecksumMismatchCallback | None = None


@dataclass
class KVChecksumBlocks:
    """The blocks of one request to checksum."""

    # Tokens whose KV the blocks hold; slots of the last block at or past this
    # count are not checksummed.
    num_tokens: int
    # Per KV cache group id, the position of the first block and the ids of the
    # blocks at consecutive positions from there.
    groups: dict[int, tuple[int, list[int]]]
    # True when the connector loads each KV block and its checksum from the store.
    offloaded: bool = False


@dataclass
class KVChecksumScheduled:
    """The requests to checksum, by request id, set by the scheduler each step."""

    # Scheduled to be checksummed after this step's forward, when their KV is final.
    reqs_to_send: dict[str, KVChecksumBlocks] = field(default_factory=dict)
    # Scheduled to be checksummed once the KV load admitted this step finishes.
    reqs_to_recv: dict[str, KVChecksumBlocks] = field(default_factory=dict)


@dataclass
class KVChecksumGroup:
    """One worker's partial checksums of one request's blocks in one group."""

    # Position of the first row.
    start: int
    # Per-replica columns for P/D, or no keys for rank-local store loads.
    replica_keys: list[ReplicaKey]
    # uint64 partial checksums [positions, replicas], or recovered tags [positions].
    values: np.ndarray


@dataclass
class KVChecksumRecord:
    """One worker's checksums for one step."""

    rank: WorkerRank
    # Partial checksums per request and group. Every request the worker
    # processed this step has an entry, empty if none of its groups is here.
    checksums: dict[str, dict[int, KVChecksumGroup]]
    # Groups with layers on this worker that it cannot checksum.
    skipped_groups: frozenset[int]
    # Per transfer group, the sum of a hash (name, type, dtype) of each of this
    # worker's layers in it. Summed over PP stages it identifies the group's layers.
    fingerprints: dict[int, int]
    # Producer checksums of loads received in connectors' own messages, per
    # request; reported by the first worker only, as every worker receives them.
    received: dict[str, bytes] = field(default_factory=dict)


def num_valid_tokens(position: int, block_size: int, num_tokens: int) -> int:
    """How many of the first `num_tokens` tokens block `position` holds."""
    return min(block_size, max(0, num_tokens - position * block_size))


def kv_checksum_platform_supported() -> bool:
    """Whether this platform can run the KV checksum kernel."""
    return HAS_TRITON and (
        current_platform.is_cuda_alike() or current_platform.is_xpu()
    )


def kv_checksum_configs(vllm_config: "VllmConfig") -> list["KVTransferConfig"]:
    """Return the leaf connectors that enable KV checksums."""
    config = vllm_config.kv_transfer_config
    if config is None:
        return []
    if config.kv_connector != "MultiConnector":
        return [config] if config.enable_kv_checksum else []

    from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
        MultiConnector,
    )

    return [c for c in MultiConnector.iter_leaf_configs(config) if c.enable_kv_checksum]


def kv_checksum_enabled(vllm_config: "VllmConfig") -> bool:
    """Whether any connector needs the shared checksum scheduler and worker."""
    return bool(kv_checksum_configs(vllm_config))


def block_checksum_tags(block_hashes: Sequence[bytes], fingerprint: int) -> np.ndarray:
    """The uint64 each block's offloaded checksum is XORed with, so that it
    only matches the block it was stored for: its block hash and its group's
    layers (`KVChecksumRecord.fingerprints`). Another TP or PP shard's KV
    already checksums differently, as each worker weighs its own heads and
    layers."""
    tags = [int.from_bytes(h[:8], "little") for h in block_hashes]
    return np.array(tags, dtype=np.uint64) ^ np.uint64(fingerprint)
