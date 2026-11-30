# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The interface between the NIXL peer pin server and a CPU offload tier.

When a peer asks for a prefix that A holds only in its CPU offload cache, the
pin server (`NixlConnector`) asks an offloading connector to copy those chunks
into fresh GPU blocks so that the peer can read them over NIXL. This module is
the only thing the two connectors share; `MultiConnector` wires them together.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_utils import BlockHash


@dataclass(eq=False)
class StagePlan:
    """What `PeerStageSource.plan_peer_stage` decided and protected.

    The positions are those from `start_block` on, in order.
    """

    stage_id: str
    # Per position: True to copy it from the CPU tier into a fresh block, False
    # for a block already cached on GPU, which the server pins in place.
    stage: list[bool]
    # Copy size per worker in bytes, for the server's time estimate.
    staged_bytes: int
    # Why the walk ended: "end" (every position handled), "cap" (the next chunk
    # would exceed `max_staged_blocks`) or "miss" (a chunk is not in the CPU
    # tier, not ready, cannot be keyed, or follows the copied run).
    stop_reason: str = "end"
    # Owned by the source: the protected keys and the load it will queue.
    state: Any = None

    @property
    def num_staged(self) -> int:
        return sum(self.stage)


@runtime_checkable
class PeerStageSource(Protocol):
    @property
    def can_stage(self) -> bool:
        """False if `plan_peer_stage` can never return a plan (unsupported layout,
        or a tier that cannot read), so staging must not be advertised or tried."""

    def plan_peer_stage(
        self,
        stage_id: str,
        block_hashes: Sequence["BlockHash"],
        start_block: int,
        gpu_cached: Sequence[bool],
        max_staged_blocks: int,
    ) -> StagePlan | None:
        """Walk `block_hashes[start_block:]` in the CPU tier and protect the hits.

        `gpu_cached[i]` says whether the block at `start_block + i` is cached on
        GPU; the server computes it (it owns the GPU cache) and its length
        bounds the walk. A position cached on GPU is never copied, unless it
        sits inside a chunk that must be loaded whole. The walk stops at the
        first position that is in neither tier, at a lookup that is not ready
        (RETRY or HIT_PENDING), once `max_staged_blocks` would be exceeded, and
        at a second run of CPU chunks: one plan is one load, which can only
        fill one contiguous run of blocks.

        Holds the offload manager's lock from lookup through `prepare_load`,
        joining the scheduler step's region if one is open.

        Returns:
            None if nothing needs copying. Else the plan; its keys stay
            protected until `submit_peer_stage` is followed by a result, or
            `abandon_peer_stage`.

        """

    def submit_peer_stage(self, plan: StagePlan, dst_block_ids: list[int]) -> None:
        """Queue the CPU-to-GPU copy into `dst_block_ids`, one per staged position.

        The copy is an async load: it goes out in the next
        `build_connector_meta` and never blocks a step.
        """

    def abandon_peer_stage(self, plan: StagePlan) -> None:
        """The plan was never submitted (no blocks to copy into): unprotect it."""

    def take_peer_stage_results(self) -> dict[str, bool]:
        """`stage_id -> success`, once every worker reported the copy, then forgotten.

        A failure, and a copy flushed by a prefix cache reset, are reported as
        `False`. The destination blocks stay the server's until its result.
        """
