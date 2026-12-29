# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Scheduler-side KV checksums: the blocks workers checksum, and verification
of loads against the producer's checksums.

Requests are checksummed by their P/D role in their kv_transfer_params: a
producer request (`do_remote_decode`) when its prompt's KV is final, and a
consumer request (`do_remote_prefill`) once its KV load finishes. A
producer's checksums are added to the kv_transfer_params it returns, if any,
for the proxy to forward to the consumer with the request, and are given to
the connector (`SchedulerOutput.kv_checksums_to_send`) for connectors that
send them in their own messages. A consumer uses the checksums in its
request's kv_transfer_params, or those its connector received with the load.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import msgspec
import numpy as np
import pybase64 as base64

from vllm.distributed.kv_transfer.kv_checksum.checksum import (
    KVChecksumBlocks,
    KVChecksumGroup,
    KVChecksumRecord,
    KVChecksumScheduled,
    ReplicaKey,
    WorkerRank,
    kv_checksum_enabled,
    num_valid_tokens,
)
from vllm.distributed.kv_transfer.kv_connector.utils import (
    clip_ssm_state_blocks,
    sliding_window_transfer_blocks,
)
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorBase_V1
from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv
from vllm.v1.core.kv_cache_utils import resolve_dcp_kv_block_size
from vllm.v1.core.single_type_kv_cache_manager import (
    CircularBufferManager,
    MambaManager,
)
from vllm.v1.engine import FinishReason
from vllm.v1.metrics.cache_hit_source import CacheHitSource

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
    from vllm.v1.core.kv_cache_utils import KVCacheBlock
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.outputs import KVConnectorOutput
    from vllm.v1.request import Request

logger = init_logger(__name__)

KV_TRANSFER_PARAMS_KEY = "kv_checksums"

_PAYLOAD_VERSION = 1

# Workers compute token counts and positions in int64.
_INT64_END = 1 << 63

_SENT_FINISH_REASONS = (FinishReason.STOP, FinishReason.LENGTH)


@dataclass
class KVChecksumPayload:
    """A producer's checksums of one request, as sent to its consumer."""

    # The producer's TP size.
    tp_size: int
    # Tokens whose KV the checksummed blocks hold.
    num_tokens: int
    # Per KV cache group id: its fingerprint (``KVChecksumRecord.fingerprints``),
    # block size, first block position, and one uint64 checksum per position.
    groups: dict[int, tuple[int, int, int, np.ndarray]]

    def to_bytes(self) -> bytes:
        groups = [
            (
                group_id,
                fingerprint,
                block_size,
                start,
                # Encoded straight from the array's memory.
                np.ascontiguousarray(values, dtype="<u8").data,
            )
            for group_id, (fingerprint, block_size, start, values) in (
                self.groups.items()
            )
        ]
        return msgspec.msgpack.encode(
            (_PAYLOAD_VERSION, self.tp_size, self.num_tokens, groups)
        )

    @classmethod
    def from_bytes(cls, data: bytes) -> "KVChecksumPayload":
        """Decode a payload; its checksums are views of `data`.

        Raises:
            ValueError: If `data` is not a payload of this version.

        """
        try:
            msg_type = tuple[int, int, int, list[tuple[int, int, int, int, memoryview]]]
            version, tp_size, num_tokens, groups = msgspec.msgpack.decode(
                data, type=msg_type
            )
            if version != _PAYLOAD_VERSION:
                raise ValueError(f"unsupported version {version}")
            if tp_size <= 0:
                raise ValueError(f"invalid tp_size {tp_size}")
            if not 0 <= num_tokens < _INT64_END:
                raise ValueError(f"invalid num_tokens {num_tokens}")
            parsed_groups: dict[int, tuple[int, int, int, np.ndarray]] = {}
            for group_id, fingerprint, block_size, start, values in groups:
                if not 0 < block_size < _INT64_END:
                    raise ValueError(
                        f"invalid block_size {block_size} for group {group_id}"
                    )
                if not 0 <= start < _INT64_END:
                    raise ValueError(f"invalid start {start} for group {group_id}")
                parsed_groups[group_id] = (
                    fingerprint,
                    block_size,
                    start,
                    np.frombuffer(values, dtype="<u8"),
                )
            return cls(tp_size, num_tokens, parsed_groups)
        except ValueError as e:  # Includes msgspec's decode errors.
            raise ValueError(f"invalid KV checksums: {e}") from e


class _Unverified(Exception):
    """A load, or one of its groups, that cannot be compared.

    `reason` is one of a few fixed messages, logged once each; `detail`
    is logged per request at debug level.
    """

    def __init__(self, reason: str, detail: str = ""):
        super().__init__(reason)
        self.reason = reason
        self.detail = detail


@dataclass
class _Pending:
    """A request whose checksums are being collected from the workers."""

    blocks: KVChecksumBlocks
    # The producer's checksums; only for a load.
    expected: KVChecksumPayload | None = None
    # Why ``expected`` is None.
    missing_reason: str = "the producer sent no checksums"
    # Per worker, its checksums of the request per group and its record.
    reports: dict[WorkerRank, tuple[dict[int, KVChecksumGroup], KVChecksumRecord]] = (
        field(default_factory=dict)
    )

    def set_expected(self, req_id: str, data: bytes) -> None:
        try:
            self.expected = KVChecksumPayload.from_bytes(data)
        except ValueError as e:
            self.missing_reason = "the producer's checksums are invalid"
            logger.debug("Invalid KV checksums for request %s: %s", req_id, e)

    def check_complete(self, num_workers: int) -> None:
        """Check that every worker reported the request.

        Raises:
            _Unverified: If not.

        """
        if len(self.reports) < num_workers:
            raise _Unverified(
                "not every worker reported its checksums",
                f"{len(self.reports)} of {num_workers} workers reported",
            )

    def skipped_groups(self) -> frozenset[int]:
        return frozenset().union(*(r.skipped_groups for _, r in self.reports.values()))

    def fingerprint(self, group_id: int) -> int:
        """The group's fingerprint summed over one worker per PP stage."""
        total = sum(
            record.fingerprints.get(group_id, 0)
            for (_, pcp, tp), (_, record) in self.reports.items()
            if pcp == tp == 0
        )
        return total % 2**64

    def group_checksums(self, group_id: int) -> list[KVChecksumGroup]:
        """Every worker's checksums of the group's scheduled blocks.

        Raises:
            _Unverified: If a worker checksummed other blocks, e.g. those of
                an earlier prefill of a preempted request.

        """
        start, block_ids = self.blocks.groups[group_id]
        groups = [
            group
            for checksums, _ in self.reports.values()
            if (group := checksums.get(group_id)) is not None
        ]
        for group in groups:
            if group.start != start or len(group.values) != len(block_ids):
                raise _Unverified(
                    "a worker checksummed other blocks than scheduled",
                    f"group {group_id}",
                )
        return groups


class KVChecksumScheduler:
    """Schedules KV checksums and verifies loaded KV against the producer's."""

    def __init__(
        self,
        vllm_config: "VllmConfig",
        kv_cache_manager: "KVCacheManager",
        connector: KVConnectorBase_V1,
    ):
        kv_transfer_config = vllm_config.kv_transfer_config
        assert kv_transfer_config is not None
        parallel_config = vllm_config.parallel_config
        self._connector = connector
        self._kv_cache_manager = kv_cache_manager
        kv_cache_config = kv_cache_manager.kv_cache_config
        self._tp_size = parallel_config.tensor_parallel_size
        self._num_workers = (
            self._tp_size
            * parallel_config.prefill_context_parallel_size
            * parallel_config.pipeline_parallel_size
        )
        dcp_size = parallel_config.max_dcp_size
        # Transfer group ID -> (KV cache group, token span of one block under DCP).
        self._groups = {}
        for group_id in kv_cache_config.transfer_group_ids:
            group = kv_cache_config.kv_cache_groups[group_id]
            self._groups[group_id] = (group, resolve_dcp_kv_block_size(group, dcp_size))
        self._sends: dict[str, _Pending] = {}
        self._recvs: dict[str, _Pending] = {}
        # For the next step's output.
        self._reqs_to_recv: dict[str, KVChecksumBlocks] = {}
        self._to_send: dict[str, bytes] = {}

    @classmethod
    def create(
        cls,
        vllm_config: "VllmConfig",
        kv_cache_manager: "KVCacheManager",
        connector: KVConnectorBase_V1 | None,
    ) -> "KVChecksumScheduler | None":
        if connector is None or not kv_checksum_enabled(vllm_config):
            return None
        return cls(vllm_config, kv_cache_manager, connector)

    def add_recv(
        self, request: "Request", num_tokens: int, num_external_tokens: int
    ) -> None:
        """Checksum the blocks an async load of `request` writes, once it
        finishes, if it loads from the request's producer.

        Call this before the connector's `update_state_after_alloc`, which
        clears `do_remote_prefill`. A cache tier's load (e.g. by an offloading
        connector in a `MultiConnector`) is not planned yet then, so it does
        not count as `CacheHitSource.P2P` even if it comes from a peer.

        A request that also has `do_remote_decode` is a producer reloading
        its consumer's KV of an earlier turn (NIXL's bidirectional transfer):
        not checksummed.

        Args:
            request: The request, with its blocks allocated.
            num_tokens: Its computed tokens once loaded.
            num_external_tokens: How many of them, the last ones, are loaded.

        """
        params = request.kv_transfer_params
        if (
            not params
            or not params.get("do_remote_prefill")
            or params.get("do_remote_decode")
            or self._connector.get_external_cache_hit_sources(
                request, num_external_tokens
            ).keys()
            != {CacheHitSource.P2P}
        ):
            return
        pending = _Pending(KVChecksumBlocks(num_tokens, {}))
        if (encoded := params.get(KV_TRANSFER_PARAMS_KEY)) is not None:
            try:
                data = base64.b64decode(encoded)
            except (ValueError, TypeError):
                data = b""  # Not a payload either.
            pending.set_expected(request.request_id, data)
        pending.blocks = blocks = self._blocks(
            self._kv_cache_manager.get_blocks(request.request_id),
            num_tokens - num_external_tokens,
            num_tokens,
            pending.expected.num_tokens if pending.expected is not None else None,
        )
        self._recvs[request.request_id] = pending
        self._reqs_to_recv[request.request_id] = blocks

    def on_scheduled(
        self, scheduler_output: "SchedulerOutput", requests: Mapping[str, "Request"]
    ) -> None:
        """Set this step's blocks to checksum, and the checksums to send of
        producer requests finished since the last step.

        Call this before the connector's `build_connector_meta`, and before
        the scheduler advances `num_computed_tokens`.
        """
        reqs_to_send: dict[str, KVChecksumBlocks] = {}
        for req_id, num_scheduled in scheduler_output.num_scheduled_tokens.items():
            request = requests[req_id]
            num_computed = request.num_computed_tokens
            num_tokens = num_computed + num_scheduled
            # Only the step that finishes the prompt.
            if not num_computed < request.num_prompt_tokens <= num_tokens:
                continue
            params = request.kv_transfer_params
            if params and params.get("do_remote_decode"):
                # `num_tokens` can include draft padding past the prompt.
                blocks = self._blocks(
                    self._kv_cache_manager.get_blocks(req_id),
                    0,
                    request.num_prompt_tokens,
                )
                # A new prefill (after a preemption) replaces an earlier one.
                self._sends[req_id] = _Pending(blocks)
                reqs_to_send[req_id] = blocks
        if reqs_to_send or self._reqs_to_recv:
            scheduler_output.kv_checksum_scheduled = KVChecksumScheduled(
                reqs_to_send, self._reqs_to_recv
            )
            self._reqs_to_recv = {}
        scheduler_output.kv_checksums_to_send = self._to_send
        self._to_send = {}

    def update_from_output(self, kv_connector_output: "KVConnectorOutput") -> None:
        """Collect the workers' checksums and verify the finished loads, adding
        those that fail to `kv_connector_output.failed_recving`."""
        for record in kv_connector_output.kv_checksums or ():
            for req_id, groups in record.checksums.items():
                pending = self._sends.get(req_id) or self._recvs.get(req_id)
                if pending is not None:
                    pending.reports[record.rank] = (groups, record)
            for req_id, data in record.received.items():
                pending = self._recvs.get(req_id)
                if pending is not None and pending.expected is None:
                    pending.set_expected(req_id, data)

        # Loads known to have failed are not verified, whenever they finish.
        failed_req_ids = kv_connector_output.failed_recving
        for req_id in failed_req_ids:
            self._recvs.pop(req_id, None)
        if invalid_block_ids := kv_connector_output.invalid_block_ids:
            self._recvs = {
                req_id: pending
                for req_id, pending in self._recvs.items()
                if all(
                    invalid_block_ids.isdisjoint(block_ids)
                    for _, block_ids in pending.blocks.groups.values()
                )
            }
        for req_id in kv_connector_output.finished_recving or ():
            pending = self._recvs.pop(req_id, None)
            if pending is not None and not self._verify(req_id, pending):
                failed_req_ids.add(req_id)

    def request_finished(
        self, request: "Request", kv_transfer_params: dict[str, Any] | None
    ) -> None:
        """Send a producer request's checksums: added to the
        kv_transfer_params it returns, if any, and given to the connector
        (`SchedulerOutput.kv_checksums_to_send`).

        Called for every finished request, after the connector's
        `request_finished`; drops the request's state.
        """
        self._recvs.pop(request.request_id, None)
        pending = self._sends.pop(request.request_id, None)
        if (
            pending is None
            # Aborted or failed: its KV is not sent.
            or request.get_finished_reason() not in _SENT_FINISH_REASONS
            or (payload := self._payload(request.request_id, pending)) is None
        ):
            return
        data = payload.to_bytes()
        self._to_send[request.request_id] = data
        if kv_transfer_params is not None:
            encoded = base64.b64encode_as_string(data)
            kv_transfer_params[KV_TRANSFER_PARAMS_KEY] = encoded

    def _blocks(
        self,
        blocks: "KVCacheBlocks",
        start_token: int,
        end_token: int,
        sent_num_tokens: int | None = None,
    ) -> KVChecksumBlocks:
        """The blocks of each transfer group holding tokens in
        `[start_token, end_token)`.

        Leading null blocks (out of a sliding window) are left out, as is a
        group with a null block after a non-null one. Sliding-window groups
        keep only the blocks P/D connectors transfer
        (`sliding_window_transfer_blocks`).

        A Mamba group's state is not per token: its block is the request's
        running-state slot, the one connectors transfer, at position 0.

        A ring is the request's first block, loaded whole even after a local
        prefix hit. The consumer may load fewer tokens than the producer sent
        (e.g. with a deeper MTP), so it checks the ring as the producer did:
        for `sent_num_tokens`, if known.
        """
        groups: dict[int, tuple[int, list[int]]] = {}
        ring_num_tokens: dict[int, int] = {}
        for group_id, (group, block_size) in self._groups.items():
            params = group.manager_config.params
            if isinstance(params, MambaManager.Params):
                block_ids = [
                    b.block_id for b in blocks.blocks[group_id] if not b.is_null
                ]
                if state := clip_ssm_state_blocks(
                    block_ids, params.num_speculative_blocks
                ):
                    groups[group_id] = (0, state)
                continue
            if isinstance(params, CircularBufferManager.Params):
                if run := _non_null_run(blocks.blocks[group_id], 0, 1):
                    position, ring_num_tokens[group_id] = _ring_span(
                        params,
                        block_size,
                        end_token if sent_num_tokens is None else sent_num_tokens,
                    )
                    groups[group_id] = (position, run[1])
                continue
            first = start_token // block_size
            run = _non_null_run(
                blocks.blocks[group_id], first, cdiv(end_token, block_size)
            )
            if run is None:
                continue
            start, block_ids = run
            if keep := sliding_window_transfer_blocks(group):
                start += max(0, len(block_ids) - keep)
                block_ids = block_ids[-keep:]
            groups[group_id] = (start, block_ids)
        return KVChecksumBlocks(end_token, groups, ring_num_tokens)

    def _payload(self, req_id: str, pending: _Pending) -> KVChecksumPayload | None:
        """The sum of every worker's checksums, or None if some are missing."""
        try:
            pending.check_complete(self._num_workers)
            skipped = pending.skipped_groups()
            groups: dict[int, tuple[int, int, int, np.ndarray]] = {}
            for group_id, (start, block_ids) in pending.blocks.groups.items():
                if group_id in skipped:
                    continue
                checksums = pending.group_checksums(group_id)
                if not checksums:
                    # No worker checksums it, e.g. it holds only drafter layers.
                    continue
                values = np.zeros(len(block_ids), dtype=np.uint64)
                for group in checksums:
                    values += group.values.sum(axis=1, dtype=np.uint64)
                _, block_size = self._groups[group_id]
                groups[group_id] = (
                    pending.fingerprint(group_id),
                    block_size,
                    start,
                    values,
                )
        except _Unverified as e:
            logger.warning_once("KV checksums not sent: %s.", e.reason)
            logger.debug("KV checksums of request %s not sent: %s", req_id, e.detail)
            return None
        return KVChecksumPayload(self._tp_size, pending.blocks.num_tokens, groups)

    def _verify(self, req_id: str, pending: _Pending) -> bool:
        """Compare a finished load with the producer's checksums and log the
        outcome. Returns whether the load verified."""
        mismatches, unverified = self._compare(pending)
        if mismatches:
            logger.error(
                "KV checksum mismatch for request %s: %s.",
                req_id,
                "; ".join(
                    f"group {group_id} block positions {positions}"
                    for group_id, positions in mismatches.items()
                ),
            )
        elif unverified:
            for e in unverified:
                logger.warning_once("KV checksums not verified: %s.", e.reason)
            logger.debug(
                "KV checksums of request %s not verified: %s.",
                req_id,
                "; ".join(f"{e.reason} ({e.detail})" for e in unverified),
            )
        else:
            return True
        return False

    def _compare(
        self, pending: _Pending
    ) -> tuple[dict[int, list[int]], list[_Unverified]]:
        """The mismatching block positions per group, and why the load or some
        of its groups could not be compared."""
        try:
            pending.check_complete(self._num_workers)
            if pending.expected is None:
                raise _Unverified(pending.missing_reason)
        except _Unverified as e:
            return {}, [e]
        mismatches: dict[int, list[int]] = {}
        unverified: list[_Unverified] = []
        skipped = pending.skipped_groups()
        num_compared = 0
        for group_id in pending.blocks.groups:
            try:
                bad = self._compare_group(
                    pending, pending.expected, group_id, group_id in skipped
                )
            except _Unverified as e:
                unverified.append(e)
                continue
            if bad is None:
                continue
            num_compared += 1
            if bad:
                mismatches[group_id] = bad
        if not num_compared and not unverified:
            unverified.append(_Unverified("no loaded group can be checksummed"))
        return mismatches, unverified

    def _compare_group(
        self,
        pending: _Pending,
        expected: KVChecksumPayload,
        group_id: int,
        skipped: bool,
    ) -> list[int] | None:
        """The group's mismatching block positions, or None if the group is
        not compared (neither side checksums it).

        With different block sizes, sums of the smaller blocks are compared
        with the larger ones.

        Raises:
            _Unverified: If the group cannot be compared.

        """
        sent = expected.groups.get(group_id)
        # No worker checksums a group of only drafter layers, as if skipped.
        unchecked = skipped or not pending.group_checksums(group_id)
        if unchecked or sent is None:
            if unchecked != (sent is None):
                raise _Unverified(
                    "a group is checksummed by one side only",
                    f"group {group_id} on the "
                    f"{'producer' if unchecked else 'consumer'} only",
                )
            return None
        fingerprint, sent_block_size, sent_start, sent_values = sent
        if fingerprint != pending.fingerprint(group_id):
            raise _Unverified(
                "a group holds other layers, dtypes or states on the producer",
                f"group {group_id}",
            )
        start, block_ids = pending.blocks.groups[group_id]
        group, block_size = self._groups[group_id]
        params = group.manager_config.params
        is_mamba = isinstance(params, MambaManager.Params)
        if is_mamba:
            # One state per block, not per token.
            block_size = sent_block_size = 1
        if (
            isinstance(params, CircularBufferManager.Params)
            and block_size != sent_block_size
        ):
            # The capacity decides each token's row.
            raise _Unverified(
                "ring capacities differ",
                f"group {group_id}: {sent_block_size} on the producer, "
                f"{block_size} on the consumer",
            )
        chunk_size = max(block_size, sent_block_size)
        if chunk_size % min(block_size, sent_block_size):
            raise _Unverified(
                "block sizes are not multiples of each other",
                f"group {group_id}: {sent_block_size} on the producer, "
                f"{block_size} on the consumer",
            )
        blocks_per_chunk = chunk_size // block_size
        if start % blocks_per_chunk:
            # Its producer block also holds tokens the consumer did not load.
            raise _Unverified(
                "the first loaded block starts inside a producer block",
                f"group {group_id}",
            )
        num_tokens = pending.blocks.num_tokens
        sent_num_tokens = expected.num_tokens
        if not is_mamba and sent_num_tokens < num_tokens:
            raise _Unverified(
                "producer checksums do not cover all loaded blocks",
                f"group {group_id}: {sent_num_tokens} tokens on the producer, "
                f"{num_tokens} on the consumer",
            )
        if isinstance(params, CircularBufferManager.Params):
            ring_start, ring_sent_tokens = _ring_span(
                params, block_size, sent_num_tokens
            )
            if sent_start != ring_start or len(sent_values) != 1:
                raise _Unverified(
                    "invalid ring checksum span",
                    f"group {group_id}: {len(sent_values)} blocks from "
                    f"{sent_start}, expected one at {ring_start}",
                )
            # D checks the rows P sent. They miss rows D loaded if D's open
            # group is in an earlier turn than P's last.
            ratio = params.compress_ratio
            if (
                ratio is not None
                and block_size % ratio == 0
                and num_tokens % ratio != 0
                and num_tokens < ring_start * block_size
            ):
                raise _Unverified(
                    "producer checksums do not cover all loaded blocks",
                    f"group {group_id}: ring after {sent_num_tokens} tokens on "
                    f"the producer, {num_tokens} on the consumer",
                )
            num_tokens = pending.blocks.ring_num_tokens[group_id]
            sent_num_tokens = ring_sent_tokens
        sent_first, sent_sums = _chunk_sums(
            sent_values, sent_start, sent_block_size, chunk_size, sent_num_tokens
        )
        checks = [
            _chunk_sums(values, start, block_size, chunk_size, num_tokens)
            for values in _sum_replicas(
                pending.group_checksums(group_id), len(block_ids)
            )
        ]
        first, num_chunks = checks[0][0], len(checks[0][1])
        if sent_first > first or sent_first + len(sent_sums) < first + num_chunks:
            raise _Unverified(
                "producer checksums do not cover all loaded blocks",
                f"group {group_id}: producer chunks "
                f"[{sent_first}, {sent_first + len(sent_sums)}), "
                f"consumer chunks [{first}, {first + num_chunks})",
            )
        chunks = [
            chunk
            for chunk in range(first, first + num_chunks)
            # Only the last chunk can hold fewer tokens on one side.
            if is_mamba
            or num_valid_tokens(chunk, chunk_size, num_tokens)
            == num_valid_tokens(chunk, chunk_size, sent_num_tokens)
        ]
        if not chunks:
            raise _Unverified("a group has no block in common", f"group {group_id}")
        if len(chunks) != num_chunks:
            raise _Unverified(
                "producer checksums do not cover all loaded blocks",
                f"group {group_id}: the last block differs after "
                f"{sent_num_tokens} tokens on the producer, {num_tokens} on the "
                "consumer",
            )
        index = np.array(chunks)
        bad = np.zeros(len(chunks), dtype=bool)
        for _, sums in checks:
            bad |= sums[index - first] != sent_sums[index - sent_first]
        end = start + len(block_ids)
        return [
            pos
            for chunk in index[bad].tolist()
            for pos in range(
                max(start, chunk * blocks_per_chunk),
                min(end, (chunk + 1) * blocks_per_chunk),
            )
        ]


def _ring_span(
    params: CircularBufferManager.Params, block_size: int, num_tokens: int
) -> tuple[int, int]:
    """The block position to checksum a ring's page at, and the token count
    that limits its rows there, after `num_tokens` tokens.

    If a turn of the ring ends on a compression group boundary, every row a
    later step reads is of the last turn, so the rows after it, which may
    differ between TP replicas, are left out. Otherwise the open group can
    span two turns, or rows are not tokens: check every written row, or all.

    Prefill may write only the end of the last turn (GLM5Next, DeepSeek V4.1
    with PCP); the leftovers before it are still checksummed.
    """
    ratio = params.compress_ratio
    if ratio is None:
        return 0, block_size
    if block_size % ratio:
        return 0, num_tokens
    return max(0, cdiv(num_tokens, block_size) - 1), num_tokens


def _non_null_run(
    blocks: Sequence["KVCacheBlock"], first: int, end: int
) -> tuple[int, list[int]] | None:
    """The position and ids of the non-null blocks in `blocks[first:end]`,
    if they are consecutive and any."""
    block_ids = [block.block_id for block in blocks[first:end]]
    nulls = [block.is_null for block in blocks[first:end]]
    try:
        offset = nulls.index(False)
    except ValueError:
        return None
    return None if any(nulls[offset:]) else (first + offset, block_ids[offset:])


def _chunk_sums(
    values: np.ndarray,
    start: int,
    block_size: int,
    chunk_size: int,
    num_tokens: int,
) -> tuple[int, np.ndarray]:
    """Sums of the checksums of consecutive blocks over chunks of
    `chunk_size` tokens: the first chunk and one sum per chunk.

    Args:
        values: Checksums of consecutive blocks.
        start: Position of the first block.
        block_size: Tokens per block.
        chunk_size: A multiple of `block_size`.
        num_tokens: Tokens checksummed; blocks past them are zero.

    Returns:
        The first chunk the blocks cover whole and the sums of the chunks
        they cover whole.

    """
    blocks_per_chunk = chunk_size // block_size
    end = start + len(values)
    first = cdiv(start, blocks_per_chunk)
    offset = first * blocks_per_chunk - start
    if offset >= len(values):
        return first, np.empty(0, dtype=np.uint64)
    tail = values[offset:]
    num_full, rem_len = divmod(len(tail), blocks_per_chunk)
    has_partial = bool(rem_len and end >= cdiv(num_tokens, block_size))
    sums = np.empty(num_full + has_partial, dtype=np.uint64)
    if num_full:
        tail[: num_full * blocks_per_chunk].reshape(num_full, blocks_per_chunk).sum(
            axis=1, dtype=np.uint64, out=sums[:num_full]
        )
    if has_partial:
        sums[num_full] = tail[num_full * blocks_per_chunk :].sum(dtype=np.uint64)
    return first, sums


def _sum_replicas(
    groups: list[KVChecksumGroup], num_positions: int
) -> list[np.ndarray]:
    """The consumer's checksums of a group, one per check. Check `k` sums
    copy `k % R` of each layer replicated on `R` ranks, so every check
    covers each layer once and every copy is checked.

    Raises:
        _Unverified: If a check misses a copy.

    """
    totals: dict[ReplicaKey, np.ndarray] = {}
    for group in groups:
        for column, key in enumerate(group.replica_keys):
            total = totals.setdefault(key, np.zeros(num_positions, dtype=np.uint64))
            total += group.values[:, column]
    replica_counts = {replicas for replicas, _ in totals}
    checks = []
    for k in range(max(replica_counts, default=1)):
        check = np.zeros(num_positions, dtype=np.uint64)
        for replicas in replica_counts:
            if (total := totals.get((replicas, k % replicas))) is None:
                raise _Unverified(
                    "a replica was not checksummed",
                    f"replica {k % replicas} of {replicas}",
                )
            check += total
        checks.append(check)
    return checks
