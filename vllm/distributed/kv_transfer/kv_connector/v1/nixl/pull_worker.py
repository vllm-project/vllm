# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pull-specific (READ) worker-side logic for the NIXL connector."""

import math
import time
from collections import OrderedDict
from typing import TYPE_CHECKING, Any

import numpy as np

from vllm.distributed.kv_transfer.kv_connector.utils import BlockIds, EngineId
from vllm.distributed.kv_transfer.kv_connector.v1 import step_fence
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorTransferResults,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker import (
    NixlBaseConnectorWorker,
    _is_remote_disconnect,
    _RegionPairs,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.dcp_gather import GatherJob
from vllm.distributed.kv_transfer.kv_connector.v1.nixl import (
    k31_hdcp_check as _k31_hdcp,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
    HB_NOTIF_PREFIX,
    NixlConnectorMetadata,
    ReqId,
    ReqMeta,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.tp_mapping import (
    ReadSpec,
    TPMapping,
    _is_attention_spec,
)
from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.kv_cache_interface import KVCacheConfig

logger = init_logger(__name__)


class NixlPullConnectorWorker(NixlBaseConnectorWorker):
    """Pull-specific (READ) worker logic."""

    def __init__(
        self,
        vllm_config: "VllmConfig",
        engine_id: str,
        kv_cache_config: "KVCacheConfig",
    ):
        super().__init__(vllm_config, engine_id, kv_cache_config)
        # READs waiting for their step fence: (req_id, meta, event), in order.
        self._fenced_reads: list[tuple[str, ReqMeta, Any]] = []
        # VLLM_K31_PULL_EARLY_FENCE: pre-forward fences of recent steps by
        # SchedulerOutput.step_seq, in step order (see _k31_recv_fence).
        self._k31_step_fences: OrderedDict[int, Any] = OrderedDict()
        self._k31_early_fence_reads = 0
        self._k31_own_fence_reads = 0
        # Read a request again once, after its remote re-handshakes, when its read
        # failed because the connection was lost (kv_reread_on_disconnect).
        self._reread_on_disconnect = bool(
            self.kv_transfer_config.get_from_extra_config(
                "kv_reread_on_disconnect", False
            )
        )
        # Requests held for that re-read, and every request that has had one.
        self._reread_pending: dict[ReqId, ReqMeta] = {}
        self._reread_reqs: set[ReqId] = set()

    def start_load_kv(self, metadata: NixlConnectorMetadata):
        """Start loading by triggering non-blocking nixl_xfer.
        We check for these trnxs to complete in each step().
        """
        # Heartbeats keep P's blocks alive while requests wait on D. Sent first so
        # replicated-PCP ranks > 0 (which return early) and this step's reads see
        # this round's renewals.
        self._send_heartbeats(metadata)
        # DCP pair mode: stop on a peer the handshake found mismatched, and
        # before any READ wait for earlier steps' exchanges that may still be
        # rewriting blocks an abort freed and this step's pulls reuse.
        self._raise_peer_config_mismatch()
        self._drain_pair_events(metadata)
        if _k31_hdcp.CKSUM_DIR and metadata.k31_hdcp_cksum:
            self._k31_hdcp_p_cksum(metadata.k31_hdcp_cksum)
        # READs deferred by earlier steps go first (their fences are older).
        self._post_fenced_reads()
        fence = step_fence.current_event()
        step_seq = getattr(metadata, "k31_step_seq", None)
        if step_seq is not None:
            self._k31_step_fences[step_seq] = fence
            while len(self._k31_step_fences) > 64:
                self._k31_step_fences.popitem(last=False)
        recv_fence_seq = getattr(metadata, "k31_recv_fence_seq", None) or {}

        for req_id, meta in metadata.reqs_to_recv.items():
            meta.local_physical_block_ids = self._logical_to_kernel_block_ids(
                meta.local_block_ids, self._physical_blocks_per_logical_kv_block
            )
            assert meta.remote is not None
            if _k31_hdcp.CKSUM_DIR:
                if self._k31_hdcp_recv is None:
                    self._k31_hdcp_recv = {}
                self._k31_hdcp_recv[req_id] = (
                    meta.remote.request_id,
                    meta.remote.num_tokens,
                    meta.local_num_computed_blocks,
                )
            # Remote block IDs are kept logical here; expanded in
            # _read_blocks_for_req using the remote engine's phys ratio.
            remote_engine_id = meta.remote.engine_id
            logger.debug(
                "start_load_kv for request %s from remote engine %s. "
                "Num local_block_ids: %s. Num remote_block_ids: %s. ",
                req_id,
                remote_engine_id,
                len(meta.local_physical_block_ids),
                len(meta.remote.block_ids),
            )
            # Full local hits and aborted cleanup only notify P; no recv is awaited.
            # On a full local hit:
            # - Notification failure must not fail the request: its KV is local.
            # - Receive completion must not be reported: num_external_tokens == 0,
            #   so the scheduler never entered WAITING_FOR_REMOTE_KVS to begin with.
            # Aborted cleanup requests have already been removed from the scheduler.
            if meta.awaiting_kvs or any(meta.local_block_ids):
                self._recving_metadata[req_id] = meta
                self._k31h_recv_wd().track(req_id)  # [KV-harden]
            self._read_blocks_when_fenced(
                req_id, meta, self._k31_recv_fence(recv_fence_seq.get(req_id), fence)
            )

        # Start transfers for requests whose handshakes have now finished.
        while not self._ready_requests.empty():
            ready_id, ready_meta = self._ready_requests.get_nowait()
            # [KV-harden] A recv failed by the watchdog no longer owns its blocks.
            if self._k31h_recv_wd().was_failed(ready_id):
                continue
            self._read_blocks_when_fenced(ready_id, ready_meta, fence)
        # One zeroing launch for every pull posted above that leaves local
        # attention pages unwritten (none for pulls that write all of them).
        self._flush_unwritten_zeroing()

        if self.pcp_rank > 0 and not self.pcp_dcp_sharded:
            # Replicated-KV PCP: only PCP rank 0 serves the KV, so this rank
            # has nothing to send. Report the requests as sent right away so
            # the scheduler-side aggregation (world_size workers, and any
            # sibling connector inside a MultiConnector) still completes.
            self._replicated_pcp_done_sending.update(metadata.reqs_to_send)
            self._step_housekeeping()
            return

        # Keep around the requests that have been part of a batch. This is
        # needed because async scheduling pushes the misalignment between the
        # moment in which requests expiration is set (P side) and the moment in
        # which blocks are read from D. As P can now more easily lag behind D
        # while processing the next batch, we make sure to only set an
        # expiration for requests that have not been read from D yet.
        for req_id in metadata.reqs_in_batch:
            self._reqs_to_process.add(req_id)

        # Remove all requests that are not to be processed (eg aborted).
        for req_id in metadata.reqs_not_processed:
            self._reqs_to_process.discard(req_id)
            # We should never get an abort after setting an expiry timer
            assert req_id not in self._reqs_to_send

        # Add to requests that are waiting to be read and track expiration.
        # Deadlines are stamped with the scheduler process's perf_counter,
        # which is not comparable to ours when the worker runs in another
        # process on another node (perf_counter epochs differ by boot time).
        # Rebase the remaining TTL onto our clock; broadcast latency only
        # lengthens the lease, which is the safe direction. A cross-node
        # epoch gap larger than the TTL otherwise expires the lease on
        # arrival and the blocks are freed before D reads them.
        now_local = time.perf_counter()
        for req_id, expiration_time in metadata.reqs_to_send.items():
            if req_id in self._reqs_to_process:
                if metadata.scheduler_clock:
                    expiration_time = now_local + (
                        expiration_time - metadata.scheduler_clock
                    )
                self._reqs_to_send[req_id] = expiration_time

        self._step_housekeeping()

    def _k31_recv_fence(self, fence_seq: int | None, own_fence: Any) -> Any:
        """The fence of step `fence_seq` or of a later recorded step (a later
        pre-forward event covers all GPU work before it), else `own_fence`."""
        if fence_seq is not None:
            for seq, event in self._k31_step_fences.items():
                if seq >= fence_seq:
                    self._k31_early_fence_reads += 1
                    if self._k31_early_fence_reads in (1, 10, 100, 1000):
                        logger.info(
                            "K31 pull early fence: READ waits for step %d's fence "
                            "(this step %s); early %d, own %d so far.",
                            seq,
                            next(reversed(self._k31_step_fences)),
                            self._k31_early_fence_reads,
                            self._k31_own_fence_reads,
                        )
                    return event
        self._k31_own_fence_reads += 1
        return own_fence

    def _read_blocks_when_fenced(self, req_id: str, meta: ReqMeta, fence) -> None:
        # A READ into newly allocated blocks waits for the GPU work of the steps
        # before the one that allocated them (step_fence); it is posted by a
        # later start_load_kv or get_transfer_results.
        if any(meta.local_block_ids) and not step_fence.done(fence):
            self._fenced_reads.append((req_id, meta, fence))
        else:
            self._read_blocks_for_req(req_id, meta)

    def _post_fenced_reads(self) -> None:
        pending: list[tuple[str, ReqMeta, Any]] = []
        for req_id, meta, fence in self._fenced_reads:
            if req_id not in self._recving_metadata:
                continue  # Already failed or cleaned up: its blocks are not ours.
            if pending or not step_fence.done(fence):
                pending.append((req_id, meta, fence))
            else:
                self._read_blocks_for_req(req_id, meta)
        self._fenced_reads = pending

    def get_transfer_results(self) -> KVConnectorTransferResults:
        self._post_fenced_reads()
        results = super().get_transfer_results()
        if self._reread_reqs:
            self._reread_reqs &= self._recving_metadata.keys()
        return results

    def _step_housekeeping(self) -> None:
        super()._step_housekeeping()
        if self._reread_pending:
            self._post_rereads()

    def _hold_for_reread(self, req_id: str, error: BaseException) -> bool:
        meta = self._recving_metadata.get(req_id)
        if (
            not self._reread_on_disconnect
            or not _is_remote_disconnect(error)
            or req_id in self._reread_reqs
            or meta is None
            or meta.remote is None
            # Without an exported deadline the re-read could not be checked.
            or meta.remote.blocks_expiry_time is None
            or (
                self._dcp_gather is not None
                and meta.remote.engine_id in self._dcp_gather.regions
            )
        ):
            return False
        engine_id = meta.remote.engine_id
        self._reread_reqs.add(req_id)
        self._reread_pending[req_id] = meta
        # Its failed read was its only one: drop it, so the request is not
        # reported received, and the notification it would have sent.
        self._recving_transfers.pop(req_id, None)
        self._pending_recv_notifs.pop(req_id, None)
        # Heartbeats sent before the loss was seen may not have reached the
        # remote, so reads from it are checked against the exported deadlines.
        for key in [key for key in self._remote_leases if key[0] == engine_id]:
            del self._remote_leases[key]
        logger.warning(
            "Lost the connection to remote engine %s while reading request %s; "
            "reading it again once the engine re-handshakes.",
            engine_id,
            req_id,
        )
        return True

    def _post_rereads(self) -> None:
        """Read held requests again once their remote's NIXL state is released,
        which makes the read re-handshake, or replaced."""
        for req_id, meta in list(self._reread_pending.items()):
            assert meta.remote is not None
            engine_id = meta.remote.engine_id
            if req_id not in self._recving_metadata:
                del self._reread_pending[req_id]  # Aborted.
                continue
            if engine_id in (
                self._failed_remote_engines | self._disconnected_remote_engines
            ):
                continue  # Not invalidated yet.
            if engine_id in self._invalid_remote_engines:
                if not self._is_remote_read_expired(meta):
                    continue  # Released once its reads drain and any backoff ends.
                del self._reread_pending[req_id]
                logger.warning(
                    "Not reading request %s again: remote engine %s was not "
                    "released before the blocks' lease ran out.",
                    req_id,
                    engine_id,
                )
                self._handle_failed_transfer(
                    req_id, None, self._recv_failures, record_failed_transfer=False
                )
                continue
            del self._reread_pending[req_id]
            logger.info(
                "Reading request %s again from remote engine %s.", req_id, engine_id
            )
            self._read_blocks_for_req(req_id, meta)

    def _record_heartbeat_sent(
        self, key: tuple[EngineId, str], now: float, deadline: float, extension: int
    ) -> None:
        # Nor may heartbeats over a connection already seen lost.
        if self._reread_on_disconnect and (
            key[0] in self._disconnected_remote_engines
            or key[0] in self._invalid_remote_engines
        ):
            return
        super()._record_heartbeat_sent(key, now, deadline, extension)

    def _is_remote_read_expired(self, meta: ReqMeta) -> bool:
        """Whether the remote's lease on the blocks has (nearly) run out, after
        which they may hold other requests' KV. Uses the exported deadline, rebased
        by the clock offset and extended by our heartbeats' renewals."""
        remote = meta.remote
        assert remote is not None
        clock_offset = self._engine_clock_offset.get(remote.engine_id)
        # No read for a full local hit; no deadline (older peer): read as before.
        if (
            not meta.local_physical_block_ids
            or remote.blocks_expiry_time is None
            or clock_offset is None
        ):
            return False
        deadline = max(
            remote.blocks_expiry_time - clock_offset,
            self._remote_leases.get((remote.engine_id, remote.request_id), -math.inf),
        )
        return time.perf_counter() + self._lease_safety_margin >= deadline

    def _get_lease_lapsed_recvs(self, done_recving: set[ReqId]) -> set[ReqId]:
        """Completed reads that may have overlapped the remote's lease expiry,
        so the blocks could have been recycled while being read."""
        lapsed: set[ReqId] = set()
        for req_id in done_recving:
            meta = self._recving_metadata.get(req_id)
            if meta is None or meta.remote is None:
                continue
            # Completion is observed no earlier than it happened: conservative.
            if self._is_remote_read_expired(meta):
                logger.debug(
                    "Lease of %s (remote %s on engine %s) may have run out "
                    "before its read completed",
                    req_id,
                    meta.remote.request_id,
                    meta.remote.engine_id,
                )
                self.xfer_stats.record_declined_expired_read()
                lapsed.add(req_id)
        return lapsed

    def _read_blocks_for_req(self, req_id: str, meta: ReqMeta):
        assert meta.remote is not None and self.transfer_topo is not None
        engine_id = meta.remote.engine_id
        if engine_id in self._invalid_remote_engines:
            self._handle_failed_transfer(
                req_id, None, self._recv_failures, record_failed_transfer=False
            )
            return
        generation = meta.remote.registration_generation
        if self._remote_registration_generations.get(engine_id, 0) < generation:
            # The remote registered its KV cache again, eg after a sleep.
            if engine_id in self._remote_agents:
                self._cleanup_remote_engine(engine_id, log_eviction=False)
            self._remote_registration_generations[engine_id] = generation
        if engine_id not in self._remote_agents:
            # Also re-handshakes queued requests that outlived invalid-peer cleanup.
            self._background_nixl_handshake(req_id, engine_id, meta)
            return
        if self._is_remote_read_expired(meta):
            # Warn once per engine; each decline is counted and debug-logged.
            logger.warning_once(
                "Declining remote KV reads from engine %s whose lease ran out "
                "before the read (router held the request longer than "
                "kv_lease_duration?); kv_load_failure_policy applies. Counted "
                "in vllm:nixl_num_declined_expired_reads.",
                engine_id,
            )
            logger.debug(
                "Declined expired remote read for %s (remote %s on engine %s)",
                req_id,
                meta.remote.request_id,
                engine_id,
            )
            self.xfer_stats.record_declined_expired_read()
            # Reported separately from transport failures, so only the state
            # cleanup side of _handle_failed_transfer runs here.
            self._handle_failed_transfer(
                req_id, None, self._recv_failures, record_failed_transfer=False
            )
            return

        # DCP pair mode only: the scheduler expands no block ids otherwise.
        peer = self._sub_block_peers.get(engine_id)
        sub_blocks = peer.sub_blocks if peer is not None else 1
        if self._dcp_pair_exchange is True and self._sub_block_skew(meta, sub_blocks):
            error = RuntimeError(
                f"NIXL sub-block skew for {req_id}: the scheduler expanded P's "
                f"blocks x{meta.remote.sub_blocks}, the handshake with engine "
                f"{engine_id} found x{sub_blocks}"
            )
            self._log_failure(
                failure_type="sub_block_mismatch",
                req_id=req_id,
                msg=str(error),
                error=error,
                dst_engine_id=engine_id,
            )
            self._handle_failed_transfer(
                req_id, None, self._recv_failures, error=error
            )
            return

        # Update last activity from this remote. Mind that cleanup is done on main
        # thread (this one), so we don't race on this structure.
        self._engine_last_active[engine_id] = time.perf_counter()

        plan = self.tp_mappings[engine_id]
        remote_info = self.transfer_topo.get_engine_info(engine_id)
        tp_ratio = self.transfer_topo.tp_ratio(remote_info.remote_tp_size)

        if self._dcp_gather is not None and engine_id in self._dcp_gather.regions:
            self._read_blocks_for_req_gather(req_id, meta, plan)
            return

        dcp_active = self.dcp_size > 1 or remote_info.remote_dcp_size > 1
        different_block_sizes = (
            self.block_size != remote_info.remote_block_size
            or remote_info.remote_physical_blocks_per_logical
            != self._physical_blocks_per_logical_kv_block
        )
        block_size_ratio = self.transfer_topo.block_size_ratio(
            remote_info.remote_block_size
        )
        local_block_ids = meta.local_physical_block_ids
        if (
            local_block_ids
            and different_block_sizes
            and not dcp_active
            and meta.remote.num_tokens is None
        ):
            # P's block size is only known after the handshake, so this is the
            # earliest point to reject a pull the blocks can't be paired for.
            logger.error_once(
                "Declining remote reads from engine %s: different P/D block "
                "sizes require remote_num_tokens in kv_transfer_params. Make "
                "the proxy forward it.",
                engine_id,
            )
            self._handle_failed_transfer(
                req_id, None, self._recv_failures, record_failed_transfer=False
            )
            return

        if any(len(group) > 0 for group in meta.local_block_ids):
            # The scheduler waits for finished_recving from *every* worker.
            # Under DCP a rank's slice can legitimately come out empty when its
            # interleaved positions fall past the end of the sequence. _read_blocks
            # then takes the notify-only path without registering a transfer.
            # Seed the entry so this rank still reports completion.
            self._recving_transfers.setdefault(req_id, [])

        # One stage per PP rank of the remote; a PP=1 remote is a single stage.
        stages = self._remote_stages[engine_id]
        num_groups = len(meta.local_block_ids)

        def group_ids(block_ids: BlockIds, rank: int) -> list[list[int]]:
            return [
                list(block_ids[g]) if rank in plan.source_ranks_per_group[g] else []
                for g in range(num_groups)
            ]

        # Units each group's posted reads write (kernel blocks, or remote-sized
        # sub-blocks with a block size ratio); the rest are zeroed. Region-mapped
        # pulls keep their own plan (region_blocks_to_zero).
        written: list[set[int]] | None = None
        # Draft groups of a sub-block peer: (group, remote rank, local, remote).
        draft_reads: list[tuple[int, int, list[int], list[int]]] = []
        if not local_block_ids:
            # Region expansion cannot index empty groups. Pass empty specs to
            # _read_blocks so its existing cache-hit notification path runs.
            read_specs = [
                ReadSpec(remote_rank=rank, local_block_ids=[], remote_block_ids=[])
                for rank in plan.all_source_ranks
            ]
        elif not all(stage.pairs.groups_match for stage in stages.values()):
            # The two sides put some layer in different cache groups: read each
            # region at its own blocks. PP remotes must match cache groups.
            stage = self._single_remote_stage(engine_id)
            pairs = stage.pairs
            remote_region_groups = stage.region_group_ids
            local_region_groups = self.region_group_ids or remote_region_groups
            if pairs.remote != pairs.local or len(pairs.local) != self.num_regions:
                raise NotImplementedError(
                    "Different NIXL cache-group layouts need the same KV regions "
                    "on both sides"
                )
            if not self.use_mla or self._has_mamba:
                raise NotImplementedError(
                    "Different NIXL cache-group layouts are only supported for "
                    "pure MLA models"
                )
            if dcp_active and self._dcp_replicated_groups:
                raise NotImplementedError(
                    "Region-mapped NIXL pulls with DCP do not support "
                    "DCP-replicated MLA draft groups"
                )
            if self.block_size != remote_info.remote_block_size:
                raise NotImplementedError(
                    "Region-mapped NIXL transfers require matching physical block sizes"
                )
            remote_physical_block_ids = self._logical_to_kernel_block_ids(
                meta.remote.block_ids,
                remote_info.remote_physical_blocks_per_logical,
            )
            remote_by_region = self._block_ids_by_region(
                remote_physical_block_ids, remote_region_groups
            )
            local_by_region = self._block_ids_by_region(
                local_block_ids, local_region_groups
            )
            num_computed_blocks = None
            num_remote_blocks = None
            if (
                meta.remote.num_tokens is not None
                and meta.local_num_computed_blocks
                and all(group >= 0 for group in local_region_groups)
                and all(group >= 0 for group in remote_region_groups)
            ):
                transfer_groups = self.kv_cache_config.transfer_group_ids
                num_computed_blocks = [
                    meta.local_num_computed_blocks[transfer_groups[group]]
                    * self._physical_blocks_per_logical_kv_block
                    for group in local_region_groups
                ]
                num_remote_blocks = cdiv(
                    meta.remote.num_tokens, remote_info.remote_block_size
                )
            elif any(local_by_region) and (
                dcp_active
                or remote_info.remote_physical_blocks_per_logical
                != self._physical_blocks_per_logical_kv_block
            ):
                raise NotImplementedError(
                    "Region-mapped pulls with DCP or different logical block sizes "
                    "require remote_num_tokens, per-group prefix counts "
                    "and unshared regions"
                )
            read_specs = [
                ReadSpec(
                    rank,
                    *self._apply_prefix_caching_by_region(
                        local_by_region,
                        remote_by_region,
                        num_computed_blocks=num_computed_blocks,
                        num_remote_blocks=num_remote_blocks,
                        remote_rank=rank,
                        remote_dcp_size=remote_info.remote_dcp_size,
                    ),
                    block_ids_by_region=True,
                )
                for rank in plan.all_source_ranks
            ]
            meta.region_blocks_to_zero = [
                list(blocks[sum(len(spec.local_block_ids[r]) for spec in read_specs) :])
                for r, blocks in enumerate(local_by_region)
            ]
        elif not dcp_active and different_block_sizes:
            assert meta.remote.num_tokens is not None
            written = [set() for _ in local_block_ids]
            meta.remote.block_ids = self._logical_to_kernel_block_ids(
                meta.remote.block_ids,
                remote_info.remote_physical_blocks_per_logical,
            )
            local_ids, remote_ids, meta.covered_sub_blocks = (
                self._pair_blocks_by_last_token(
                    meta.local_physical_block_ids,
                    meta.remote.block_ids,
                    meta.remote.num_tokens,
                    block_size_ratio,
                    remote_info.remote_physical_blocks_per_logical,
                )
            )
            read_specs = [
                ReadSpec(
                    remote_rank=rank,
                    local_block_ids=group_ids(local_ids, rank),
                    remote_block_ids=group_ids(remote_ids, rank),
                )
                for rank in plan.all_source_ranks
            ]
        else:
            written = [set() for _ in local_block_ids]
            remote_logical_block_ids = meta.remote.block_ids
            meta.remote.block_ids = self._logical_to_kernel_block_ids(
                remote_logical_block_ids,
                remote_info.remote_physical_blocks_per_logical,
            )

            read_specs = []
            draft_head_handles = self._draft_head_dst_handles.get(engine_id)
            for rank in plan.all_source_ranks:
                if dcp_active:
                    local_ids = group_ids(meta.local_block_ids, rank)
                    remote_ids = group_ids(remote_logical_block_ids, rank)
                    for g in range(num_groups):
                        if not local_ids[g] or not _is_attention_spec(
                            self._group_spec_types[g]
                        ):
                            continue
                        if g in self._dcp_replicated_draft_groups:
                            # A head-sharded draft at DCP 1: every rank holds
                            # every token of its heads, read from their owners
                            # (the group's source ranks), paired from the end.
                            local_ids[g], remote_ids[g] = self._pair_blocks_from_end(
                                local_ids[g],
                                remote_ids[g],
                                self._num_unsharded_group_blocks(
                                    g, meta.remote.num_tokens
                                ),
                            )
                            if sub_blocks > 1 and local_ids[g]:
                                # A sub-block's heads are not contiguous: read
                                # them per head (_read_draft_heads).
                                assert draft_head_handles is not None
                                assert rank in draft_head_handles, (
                                    f"no draft-head dlists for remote rank {rank}"
                                )
                                draft_reads.append(
                                    (g, rank, local_ids[g], remote_ids[g])
                                )
                                written[g].update(local_ids[g])
                                local_ids[g], remote_ids[g] = [], []
                            continue
                        if g in self._dcp_replicated_groups:
                            # Every remote rank holds the whole group: read it
                            # from one rank, paired as a non-DCP read (end-trim
                            # the remote to the blocks D still needs).
                            ranks = plan.source_ranks_per_group[g]
                            if rank != ranks[self.tp_rank % len(ranks)]:
                                local_ids[g] = remote_ids[g] = []
                                continue
                            num_local = len(local_ids[g])
                            assert num_local <= len(remote_ids[g]), (
                                f"Group {g}: decode needs {num_local} blocks, "
                                f"prefill sent {len(remote_ids[g])}"
                            )
                            remote_ids[g] = remote_ids[g][-num_local:]
                            continue
                        local_ids[g], remote_ids[g] = self._apply_dcp_prefix_caching(
                            local_ids[g],
                            remote_ids[g],
                            remote_rank=rank,
                            local_dcp_size=self.dcp_size,
                            local_dcp_rank=self.dcp_rank,
                            remote_dcp_size=remote_info.remote_dcp_size,
                            local_num_computed_blocks=(
                                meta.local_num_computed_blocks[g]
                            ),
                        )
                    local_physical_ids = self._logical_to_kernel_block_ids(
                        local_ids, self._physical_blocks_per_logical_kv_block
                    )
                    remote_physical_ids = self._logical_to_kernel_block_ids(
                        remote_ids,
                        remote_info.remote_physical_blocks_per_logical,
                    )
                    # DCP requires equal logical block sizes, so the lists start
                    # and end at the same token and pair by position.
                    if block_size_ratio > 1:
                        local_physical_ids, remote_physical_ids = (
                            self._map_block_ids_for_block_size_ratio(
                                local_physical_ids,
                                remote_physical_ids,
                                block_size_ratio,
                            )
                        )
                else:
                    local_physical_ids = group_ids(meta.local_physical_block_ids, rank)
                    remote_physical_ids = group_ids(meta.remote.block_ids, rank)
                read_specs.append(
                    ReadSpec(
                        remote_rank=rank,
                        local_block_ids=local_physical_ids,
                        remote_block_ids=remote_physical_ids,
                    )
                )

        # Head reads first, so the main reads below defer P's notification
        # until every transfer of the request has finished.
        if draft_reads and not self._read_draft_heads(req_id, engine_id, draft_reads):
            return

        # D may have to perform multiple reads from different remote ranks.
        # Pure MLA reads once because its cache is replicated. Hybrid
        # MLA+SSM still needs one read per SSM source rank. With DCP, pure
        # MLA may also read from multiple ranks (disjoint token slices).
        if self.use_mla and tp_ratio < 0 and not self._has_mamba and not dcp_active:
            assert len(read_specs) == 1

        # Long PP4 -> DCP8 pulls can exhaust transport resources in a
        # single READ. Registration divides the peer's logical page into
        # eight physical sub-blocks. Restrict splitting to this layout.
        bound_read = (
            self.dcp_size == 8
            and len(stages) == 4
            and peer is not None
            and peer.block_size == 11264
            and sub_blocks == 8
            and remote_info.remote_block_size == 1408
            and sum(map(len, meta.remote.block_ids)) >= 560
        )
        for i, spec in enumerate(read_specs):
            remote_block_size = remote_info.remote_block_size
            logger.debug(
                "Remote agent %s available, calling _read_blocks"
                " on remote rank %s with remote block size %s for req %s",
                meta.remote.engine_id,
                spec.remote_rank,
                remote_block_size,
                req_id,
            )
            # Get side handles.
            if tp_ratio < 0 and (not self.use_mla or len(read_specs) > 1):
                # Remote tp_size > local tp_size: we must perform multiple
                # reads. Get the memory chunk onto which we will write to.
                split_key = (tp_ratio, remote_block_size)
                local_xfer_side_handle = self.src_xfer_handles_by_tp_ratio[split_key][i]
                local_dram_handle = (
                    self._dram_src_handles_by_tp_ratio[split_key][i]
                    if self._mixed_mem_types
                    else None
                )
            else:
                # Single read from remote, we write to the whole memory region.
                # Also handle remote block size different from local block size.
                local_xfer_side_handle = self.src_xfer_handles_by_block_size[
                    remote_block_size
                ]
                local_dram_handle = (
                    self._dram_src_handles_by_block_size[remote_block_size]
                    if self._mixed_mem_types
                    else None
                )

            # Read every stage of the remote rank; each holds a slice of the
            # layers when the remote is pipeline-parallel.
            for stage in stages.values():
                # Once a read routes the request to failure reporting, the
                # scheduler may free and reuse its blocks, so no sibling READs
                # may be posted (and P must not be notified).
                if not self._read_blocks(
                    read_spec=spec,
                    request_id=req_id,
                    dst_engine_id=engine_id,
                    remote_request_id=meta.remote.request_id,
                    local_xfer_side_handle=local_xfer_side_handle,
                    local_dram_handle=local_dram_handle,
                    remote_xfer_side_handle=stage.xfer_side_handles[spec.remote_rank],
                    expected_consumers=plan.consumers_for(spec.remote_rank),
                    awaiting_kvs=meta.awaiting_kvs,
                    region_pairs=stage.pairs,
                    remote_region_num_blocks=stage.region_num_blocks,
                    remote_agent=self._remote_agents[engine_id][
                        (stage.pp_rank, spec.remote_rank)
                    ],
                    written=written,
                    defer_notif=bool(draft_reads),
                    bound_read=bound_read,
                ):
                    return

        if written is not None:
            self._queue_unwritten_zeroing(req_id, meta, written, block_size_ratio)

        if self.use_mla and tp_ratio < 0 and len(read_specs) == 1:
            # ..but we still need to notify the other remote ranks that we
            # have the blocks we need so they can update the request state.
            # Same thing for DCP (tp_size == dcp_size), so the raw tp_ratio already
            # reflects whether any remote replica is left unchosen.
            remote_agents = self._remote_agents[meta.remote.engine_id]
            for rank_to_notify, agent in remote_agents.items():
                # Every PP stage of the chosen rank was read and notified.
                if rank_to_notify[1] != read_specs[0].remote_rank:
                    notif_id = (
                        f"{meta.remote.request_id}:"
                        f"{plan.consumers_for(rank_to_notify[1])}"
                    ).encode()
                    try:
                        self.nixl_wrapper.send_notif(agent, notif_msg=notif_id)
                    except Exception as e:
                        self._log_failure(
                            failure_type="notification_failed",
                            msg="Remote rank will not update request state. "
                            "This may indicate network issues.",
                            req_id=req_id,
                            error=e,
                            dst_engine_id=meta.remote.engine_id,
                            remote_rank=rank_to_notify[1],
                            remote_agent_name=agent,
                        )
                        self.xfer_stats.record_failed_notification()

    def _read_blocks_for_req_gather(
        self, req_id: str, meta: ReqMeta, plan: TPMapping
    ) -> None:
        """Read a request from a non-DCP prefill into this DCP rank.

        Attention pages go through the gather staging (dcp_gather.py), state
        pages through the regular hetero-TP read. The prefill is notified
        once every read and scatter is done.
        """
        assert meta.remote is not None
        gather = self._dcp_gather
        assert gather is not None
        engine_id = meta.remote.engine_id
        remote_rank = plan.all_source_ranks[0]
        local_ids = [list(group) for group in meta.local_block_ids]
        remote_ids = [list(group) for group in meta.remote.block_ids]
        computed = meta.local_num_computed_blocks
        pairs_by_group: dict[int, list[tuple[int, int]]] = {}
        direct_by_group: dict[int, list[tuple[int, int, int]]] = {}
        # A list that no window clipped holds every block of the prefill, also
        # one it allocated for lookahead tokens only.
        longest_remote = max(
            (
                len(remote_ids[g])
                for g, spec_type in enumerate(self._group_spec_types)
                if _is_attention_spec(spec_type)
            ),
            default=0,
        )
        for g in range(len(local_ids)):
            if not _is_attention_spec(self._group_spec_types[g]):
                continue
            # `local_ids` already skips locally cached blocks, the remote list
            # does not: local block i is remote block start + i.
            start = computed[g] if computed else 0
            transfer_group = self.kv_cache_config.transfer_groups[g]
            if not transfer_group.dcp_sharded:
                # A prefill block holds DCP local blocks of this group. A
                # sliding window clips both lists to their last blocks, so
                # neither starts at token 0: place each from its end.
                assert meta.remote.num_tokens is not None
                num_local = cdiv(meta.remote.num_tokens, transfer_group.block_size)
                first_local = num_local - len(local_ids[g])
                num_remote = max(longest_remote, cdiv(num_local, self.dcp_size))
                first_remote = num_remote - len(remote_ids[g])
                direct = []
                for i, local_block in enumerate(local_ids[g]):
                    prefill_index, sub_block = divmod(first_local + i, self.dcp_size)
                    prefill_index -= first_remote
                    if local_block == 0 or prefill_index < 0:
                        continue
                    remote_block = remote_ids[g][prefill_index]
                    # The prefill freed the blocks that left its window.
                    if remote_block != 0:
                        direct.append((local_block, sub_block, remote_block))
                direct_by_group[g] = direct
                local_ids[g] = []
                remote_ids[g] = []
                continue
            remote_group = remote_ids[g][start:]
            pairs_by_group[g] = [
                (local_block, remote_block)
                for local_block, remote_block in zip(local_ids[g], remote_group)
                # The null block of a sliding window group holds nothing.
                if local_block != 0
            ]
            if len(local_ids[g]) > len(remote_group):
                logger.warning_once(
                    "DCP gather: decode allocated %d blocks of group %d, the "
                    "prefill sent %d; the rest stays unwritten.",
                    len(local_ids[g]),
                    g,
                    len(remote_group),
                )
            local_ids[g] = []
            remote_ids[g] = []
        items = [
            [
                pair
                for g in gather.local_region_groups[region.local_region]
                for pair in pairs_by_group.get(g, ())
            ]
            for region in gather.regions[engine_id]
        ]
        direct_items = [
            [
                item
                for g in gather.local_region_groups[region.local_region]
                for item in direct_by_group.get(g, ())
            ]
            for region in gather.direct.get(engine_id, ())
        ]

        # The gather path requires a PP=1 prefill (DcpGather.pairs_with).
        stage = self._single_remote_stage(engine_id)
        remote_agent = self._remote_agents[engine_id][(stage.pp_rank, remote_rank)]
        remote_request_id = meta.remote.request_id

        def read(defer_notif: bool) -> bool:
            return self._read_blocks(
                read_spec=ReadSpec(remote_rank, local_ids, remote_ids),
                dst_engine_id=engine_id,
                request_id=req_id,
                remote_request_id=remote_request_id,
                local_xfer_side_handle=self.src_xfer_handles_by_block_size[
                    self.block_size
                ],
                local_dram_handle=None,
                remote_xfer_side_handle=stage.xfer_side_handles[remote_rank],
                expected_consumers=plan.local_consumers,
                awaiting_kvs=meta.awaiting_kvs,
                region_pairs=stage.pairs,
                remote_region_num_blocks=stage.region_num_blocks,
                remote_agent=remote_agent,
                defer_notif=defer_notif,
            )

        if not any(items) and not any(direct_items):
            # Nothing staged: the regular read, or a full-hit notification.
            read(defer_notif=False)
            return

        self._recving_transfers.setdefault(req_id, [])
        if any(local_ids):
            # The state read leaves the notification for the end of the gather.
            if not read(defer_notif=True):
                return
        else:
            notif_id = f"{meta.remote.request_id}:{plan.local_consumers}".encode()
            self._pending_recv_notifs.setdefault(req_id, []).append(
                (remote_agent, notif_id)
            )
        if any(direct_items) and not gather.post_direct(
            req_id, engine_id, remote_rank, direct_items
        ):
            return
        if any(items):
            job = GatherJob(
                req_id=req_id,
                engine_id=engine_id,
                remote_rank=remote_rank,
                items=items,
            )
            gather.jobs[req_id] = job
            if gather.owner:
                gather.start_owner_job(job)
            else:
                gather.post_round(job)

    def _read_draft_heads(
        self,
        request_id: str,
        engine_id: str,
        draft_reads: list[tuple[int, int, list[int], list[int]]],
    ) -> bool:
        """Post the per-head READs of a sub-block peer's draft groups (see
        `_draft_head_dlists`), without notifying P. Returns False when the
        request was routed to failure reporting. Port of VR 8f397367b8."""
        regions = sorted(self._head_sharded_draft_regions)
        local_offsets = self._draft_head_region_offsets
        remote_offsets = self._draft_head_dst_region_offsets[engine_id]
        handle = None
        try:
            for g, rank, local_ids, remote_ids in draft_reads:
                positions = [
                    regions.index(r) for r in self._group_region_indices[g] or ()
                ]
                local_desc_ids = np.concatenate(
                    [local_offsets[k] + np.asarray(local_ids) for k in positions]
                ).astype(np.int32)
                remote_desc_ids = np.concatenate(
                    [remote_offsets[k] + np.asarray(remote_ids) for k in positions]
                ).astype(np.int32)
                remote_handles = self._draft_head_dst_handles[engine_id][rank]
                for local_handle, remote_handle in zip(
                    self._draft_head_src_handles, remote_handles, strict=True
                ):
                    handle = self.nixl_wrapper.make_prepped_xfer(
                        "READ",
                        local_handle,
                        local_desc_ids,
                        remote_handle,
                        remote_desc_ids,
                    )
                    self.nixl_wrapper.transfer(handle)
                    self._recving_transfers.setdefault(request_id, []).append(
                        handle
                    )
                    handle = None
            return True
        except Exception as e:
            self._log_failure(
                failure_type="transfer_setup_failed",
                req_id=request_id,
                msg="Draft head read setup failed",
                error=e,
                dst_engine_id=engine_id,
            )
            if not self._handle_failed_transfer(
                request_id, handle, self._recv_failures, error=e
            ):
                assert handle is not None
                self._recving_transfers[request_id].append(handle)
            return False

    @staticmethod
    def _sub_block_skew(meta: ReqMeta, sub_blocks: int) -> bool:
        """Whether the scheduler expanded this request's P block ids for a
        different sub-block count than the handshake found (P/D skew, e.g. an
        older P that does not advertise its block size): reading would
        scramble KV. A request with no local blocks (aborted before it was
        scheduled) never went through the expansion and only notifies P to
        free its blocks, so it is never skewed."""
        assert meta.remote is not None
        return meta.remote.sub_blocks != sub_blocks and any(
            len(group) > 0 for group in meta.local_block_ids
        )

    def _read_blocks(
        self,
        read_spec: ReadSpec,
        dst_engine_id: str,
        request_id: str,
        remote_request_id: str,
        local_xfer_side_handle: int,
        local_dram_handle: int | None,
        remote_xfer_side_handle: int,
        expected_consumers: int,
        awaiting_kvs: bool,
        region_pairs: _RegionPairs,
        remote_region_num_blocks: list[int],
        remote_agent: str,
        defer_notif: bool = False,
        written: list[set[int]] | None = None,
        bound_read: bool = False,
    ) -> bool:
        """Post a READ point-to-point xfer request from a single local worker to
        a single remote worker.

        The caller resolves the remote region mapping, block counts and
        notification agent.

        Returns True when the read was posted (or was unnecessary), False
        when the request was routed to failure reporting — the caller must
        not post further transfers for it. `written` collects, per group, the
        local units the read writes: kernel blocks, or remote-sized sub-blocks
        when the remote block is smaller.
        """
        assert self.transfer_topo is not None
        remote_rank = read_spec.remote_rank
        local_block_ids = read_spec.local_block_ids
        remote_block_ids = read_spec.remote_block_ids

        remote_info = self.transfer_topo.get_engine_info(dst_engine_id)
        block_size_ratio = self.transfer_topo.block_size_ratio(
            remote_info.remote_block_size
        )
        # NOTE(rob): having the staging blocks be on the READER side is
        # not going to work well (since we will have to call rearrange tensors).
        # after we detect the txn is complete (which means we cannot make the
        # read trxn async easily). If we want to make "READ" happen cleanly,
        # then we will need to have the staging blocks on the remote side.

        # NOTE(rob): according to nvidia the staging blocks are used to
        # saturate IB with heterogeneous TP sizes.

        # Number of local workers that will notify this producer worker.
        # Propagate on notification so dst worker can wait before freeing.
        notif_id = f"{remote_request_id}:{expected_consumers}".encode()
        pairs = region_pairs
        by_region = read_spec.block_ids_by_region

        # Full prefix cache hit, or none of the blocks are in a cache group the
        # remote holds layers of: just notify P that we have the blocks we need.
        read_keys = (
            range(len(local_block_ids))
            if self._has_mamba
            else set(pairs.local if by_region else pairs.group)
        )
        if defer_notif and not any(
            len(ids) > 0 and key in read_keys for key, ids in enumerate(local_block_ids)
        ):
            # Only other transfers of the request read from P (draft heads):
            # notify P once they finish (get_transfer_results).
            self._pending_recv_notifs.setdefault(request_id, []).append(
                (remote_agent, notif_id)
            )
            self._recving_transfers.setdefault(request_id, [])
            return True
        if not any(
            len(ids) > 0 and key in read_keys for key, ids in enumerate(local_block_ids)
        ):
            # A full prefix cache hit is indicated with an empty list.
            try:
                self.nixl_wrapper.send_notif(remote_agent, notif_msg=notif_id)
            except Exception as e:
                self._log_failure(
                    failure_type="notification_failed",
                    msg="P worker blocks will be freed after timeout. "
                    "This may indicate network issues.",
                    req_id=request_id,
                    error=e,
                    dst_engine_id=dst_engine_id,
                    remote_rank=remote_rank,
                    remote_agent_name=remote_agent,
                )
                self.xfer_stats.record_failed_notification()
            # Report even on notification failure: the KV is already local, and
            # an unreported parked request would hold its blocks forever.
            # Notify-only recvs must stay unreported (scheduler asserts).
            if awaiting_kvs:
                self._recving_transfers.setdefault(request_id, [])
            return True

        if not read_spec.block_ids_by_region:
            assert (
                len(remote_block_ids)
                == len(local_block_ids)
                == len(self.kv_cache_config.transfer_groups)
            )
            if not (self.dcp_size > 1 or remote_info.remote_dcp_size > 1):
                local_block_ids, remote_block_ids = self._apply_prefix_caching(
                    decode_block_ids=local_block_ids,
                    prefill_block_ids=remote_block_ids,
                    decode_physical_per_logical=(
                        self._physical_blocks_per_logical_kv_block
                    ),
                    prefill_physical_per_logical=(
                        remote_info.remote_physical_blocks_per_logical
                    ),
                )
            if written is not None:
                for group_written, group_ids in zip(written, local_block_ids):
                    group_written.update(group_ids)

        # NOTE (nicolo) With homogeneous TP, each TP worker loads KV from
        # corresponding rank. With heterogeneous TP, fixing D>P, the D tp
        # workers will issue xfers to parts of the P worker remote kv caches.

        # Get descs ids. Pair k reads remote region pairs.remote[k] into local
        # region pairs.local[k], at its cache group's blocks (its own regions'
        # blocks for region-mapped reads).
        remote_block_descs_ids = self._compute_desc_ids(
            block_ids=remote_block_ids,
            dst_num_blocks=self.dst_num_blocks[dst_engine_id],
            block_size_ratio=None,
            physical_blocks_per_logical=remote_info.remote_physical_blocks_per_logical,
            region_num_blocks=remote_region_num_blocks,
            pairs=(pairs.remote, pairs.remote if by_region else pairs.group),
            ssm_regions=pairs.remote_ssm_regions,
        )
        local_block_descs_ids = self._compute_desc_ids(
            block_ids=local_block_ids,
            dst_num_blocks=self.dst_num_blocks[self.engine_id],
            block_size_ratio=block_size_ratio,
            physical_blocks_per_logical=self._physical_blocks_per_logical_kv_block,
            region_num_blocks=self.region_num_blocks or None,
            pairs=(pairs.local, pairs.local if by_region else pairs.group),
        )

        assert len(local_block_descs_ids) == len(remote_block_descs_ids)

        if len(local_block_descs_ids) == 0:
            # A PP stage may hold no layer of the groups this request reads
            # (e.g. only the last stage's draft group has new blocks): there is
            # nothing to read from it, but it must still be notified.
            if defer_notif:
                self._pending_recv_notifs.setdefault(request_id, []).append(
                    (remote_agent, notif_id)
                )
                self._recving_transfers.setdefault(request_id, [])
                return True
            try:
                self.nixl_wrapper.send_notif(remote_agent, notif_msg=notif_id)
            except Exception as e:
                self._log_failure(
                    failure_type="notification_failed",
                    msg="P worker blocks will be freed after timeout. "
                    "This may indicate network issues.",
                    req_id=request_id,
                    error=e,
                    dst_engine_id=dst_engine_id,
                    remote_rank=remote_rank,
                    remote_agent_name=remote_agent,
                )
                self.xfer_stats.record_failed_notification()
            if awaiting_kvs:
                self._recving_transfers.setdefault(request_id, [])
            return True

        # Prepare transfer with Nixl.
        handle = None
        try:
            if self._mixed_mem_types:
                self._read_blocks_mixed(
                    request_id=request_id,
                    local_block_size_key=remote_info.remote_block_size,
                    local_device_handle=local_xfer_side_handle,
                    local_dram_handle=local_dram_handle,
                    remote_xfer_side_handle=remote_xfer_side_handle,
                    local_block_descs_ids=local_block_descs_ids,
                    remote_block_descs_ids=remote_block_descs_ids,
                    notif_agent=remote_agent,
                    notif_id=notif_id,
                )
                return True
            limit = 512
            if bound_read and len(local_block_descs_ids) > limit:
                # Each part owns a handle. Notify the stage just once after
                # all parts (and any draft reads) have completed.
                for offset in range(0, len(local_block_descs_ids), limit):
                    # A preparation failure must not release a prior part.
                    handle = None
                    handle = self.nixl_wrapper.make_prepped_xfer(
                        "READ",
                        local_xfer_side_handle,
                        local_block_descs_ids[offset : offset + limit],
                        remote_xfer_side_handle,
                        remote_block_descs_ids[offset : offset + limit],
                    )
                    self.nixl_wrapper.transfer(handle)
                    self._recving_transfers[request_id].append(handle)
                self._pending_recv_notifs.setdefault(request_id, []).append(
                    (remote_agent, notif_id)
                )
                return True
            if defer_notif:
                # Sent by get_transfer_results once the request is done.
                handle = self.nixl_wrapper.make_prepped_xfer(
                    "READ",
                    local_xfer_side_handle,
                    local_block_descs_ids,
                    remote_xfer_side_handle,
                    remote_block_descs_ids,
                )
                self._pending_recv_notifs.setdefault(request_id, []).append(
                    (remote_agent, notif_id)
                )
            else:
                handle = self.nixl_wrapper.make_prepped_xfer(
                    "READ",
                    local_xfer_side_handle,
                    local_block_descs_ids,
                    remote_xfer_side_handle,
                    remote_block_descs_ids,
                    notif_msg=notif_id,
                )

            # Begin async xfer.
            self.nixl_wrapper.transfer(handle)

            # Use handle to check completion in future step().
            self._recving_transfers[request_id].append(handle)
            return True
        except Exception as e:
            self._log_failure(
                failure_type="transfer_setup_failed",
                req_id=request_id,
                msg="Deferring failure reporting until outstanding transfers finish",
                error=e,
                dst_engine_id=dst_engine_id,
                remote_rank=remote_rank,
            )
            released = self._handle_failed_transfer(request_id, handle, error=e)
            if not released:
                assert handle is not None
                self._recving_transfers[request_id].append(handle)
            # Only a request with no other read outstanding can be read again.
            if not (
                released
                and not self._recving_transfers.get(request_id)
                and self._hold_for_reread(request_id, e)
            ):
                self._recv_failures.add(request_id)
            return False

    def _read_blocks_mixed(
        self,
        request_id: str,
        local_block_size_key: int,
        local_device_handle: int,
        local_dram_handle: int | None,
        remote_xfer_side_handle: int,
        local_block_descs_ids: np.ndarray,
        remote_block_descs_ids: np.ndarray,
        notif_agent: str,
        notif_id: bytes,
    ) -> None:
        """Split a READ across the local DRAM and device descriptor lists."""
        desc_is_dram = self._desc_is_dram_by_block_size[local_block_size_key]
        desc_pos = self._desc_pos_by_block_size[local_block_size_key]
        local_ids = np.asarray(local_block_descs_ids)
        remote_ids = np.asarray(remote_block_descs_ids)
        is_dram = desc_is_dram[local_ids]

        if self._skip_dram_xfer:
            # The node's host leader reads the DRAM (shared host pool) part for
            # every local rank; keep only the device part. Register the request
            # even if nothing is left, so it still completes and notifies.
            keep = ~is_dram
            local_ids = local_ids[keep]
            remote_ids = remote_ids[keep]
            is_dram = is_dram[keep]
            self._recving_transfers.setdefault(request_id, [])
        assert local_dram_handle is not None or not is_dram.any()
        reads = (
            (is_dram, local_dram_handle),
            (~is_dram, local_device_handle),
        )
        handles: list[int] = []
        try:
            for mask, local_handle in reads:
                if mask.any():
                    handles.append(
                        self.nixl_wrapper.make_prepped_xfer(
                            "READ",
                            local_handle,
                            desc_pos[local_ids[mask]],
                            remote_xfer_side_handle,
                            remote_ids[mask],
                        )
                    )
        except Exception:
            for handle in handles:
                if not self._try_release_xfer_handle(request_id, handle):
                    self._recving_transfers[request_id].append(handle)
            raise

        self._pending_recv_notifs.setdefault(request_id, []).append(
            (notif_agent, notif_id)
        )
        for i, handle in enumerate(handles):
            try:
                self.nixl_wrapper.transfer(handle)
            except Exception:
                for unstarted in handles[i:]:
                    if not self._try_release_xfer_handle(request_id, unstarted):
                        self._recving_transfers[request_id].append(unstarted)
                raise
            self._recving_transfers[request_id].append(handle)

    def _get_new_notifs(self) -> set[str]:
        """Get req_ids which got a remote xfer message. When multiple consumers
        are reading from the same producer (heterogeneous TP or DCP
        scenario), wait for all consumers to be done pulling.

        Also handles heartbeat notifications (HB_NOTIF_PREFIX + "req1,req2") by
        extending the lease on the referenced requests.
        """
        assert self.transfer_topo is not None
        notified_req_ids: set[str] = set()
        for agent_name, notifs in self.nixl_wrapper.get_new_notifs().items():
            for notif in notifs:
                msg = notif.decode("utf-8")

                # DCP gather owner mode: a peer rank's pages landed / failed.
                if self._dcp_gather is not None and self._dcp_gather.on_peer_notif(
                    agent_name, msg
                ):
                    continue

                # Handle heartbeat messages from D-side.
                if msg.startswith(HB_NOTIF_PREFIX):
                    self._handle_heartbeat(msg[len(HB_NOTIF_PREFIX) :])
                    continue

                req_id, expected_consumers = msg.rsplit(":", 1)
                if (
                    req_id not in self._reqs_to_send
                    and req_id not in self._reqs_to_process
                ):
                    self.xfer_stats.record_notification_after_expiry()
                    logger.error(
                        "Potentially invalid KV blocks for "
                        "unrecognized request %s were retrieved by "
                        "a decode worker. They may have expired.",
                        req_id,
                    )
                    continue

                # Every reader of this req_id reports the same count (it's
                # derived from aggregate topology, not the specific rank),
                # so repeated notifications never disagree on it.
                self.expected_consumer_notifications_by_req[req_id] = int(
                    expected_consumers
                )

                self.consumer_notification_counts_by_req[req_id] += 1
                # Wait all consumers (D) to be done reading before freeing.
                if (
                    self.consumer_notification_counts_by_req[req_id]
                    == self.expected_consumer_notifications_by_req[req_id]
                ):
                    notified_req_ids.add(req_id)
                    del self.consumer_notification_counts_by_req[req_id]
                    del self.expected_consumer_notifications_by_req[req_id]
                    self._reqs_to_process.remove(req_id)
                    self._reqs_to_send.pop(req_id, None)
        return notified_req_ids
