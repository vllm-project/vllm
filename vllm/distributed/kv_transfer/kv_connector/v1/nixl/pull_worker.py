# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pull-specific (READ) worker-side logic for the NIXL connector."""

import time
from typing import TYPE_CHECKING

import numpy as np

from vllm.distributed.kv_transfer.kv_connector.utils import BlockIds, EngineId
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker import (
    NixlBaseConnectorWorker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
    NixlConnectorMetadata,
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

# Slack (seconds) subtracted from D's exported block-expiry deadline on the turn-2
# readback, absorbing clock-offset error and read latency.
_KV_BLOCKS_EXPIRY_SAFETY_MARGIN = 5.0


class NixlPullConnectorWorker(NixlBaseConnectorWorker):
    """Pull-specific (READ) worker logic."""

    def __init__(
        self,
        vllm_config: "VllmConfig",
        engine_id: str,
        kv_cache_config: "KVCacheConfig",
    ):
        super().__init__(vllm_config, engine_id, kv_cache_config)
        # Registration generation of each remote engine's loaded agent.
        self._remote_registration_generations: dict[EngineId, int] = {}

    def start_load_kv(self, metadata: NixlConnectorMetadata):
        """Start loading by triggering non-blocking nixl_xfer.
        We check for these trnxs to complete in each step().
        """
        self._raise_peer_config_mismatch()
        # Before any READ: earlier steps' pair exchanges may still be writing
        # blocks that an abort freed and this step's pulls reuse.
        self._drain_pair_events(metadata)
        for req_id, meta in metadata.reqs_to_recv.items():
            meta.local_physical_block_ids = self._logical_to_kernel_block_ids(
                self._dsa_dp_local_block_ids(meta.local_block_ids),
                self._physical_blocks_per_logical_kv_block,
            )
            assert meta.remote is not None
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
                if (stats := self._pull_retry_stats) is not None:
                    stats.pulls += 1
            self._read_blocks_for_req(req_id, meta)

        # Re-post the reads of requests parked after a remote disconnect, once
        # their peer has been released or re-handshaken.
        self._dispatch_pull_retries()
        # Start transfers for requests whose handshakes have now finished.
        while not self._ready_requests.empty():
            self._read_blocks_for_req(*self._ready_requests.get_nowait())
        # One zeroing launch for every pull posted above.
        self._flush_unwritten_zeroing()

        if self.pcp_rank > 0 and not self.pcp_dcp_sharded:
            # Replicated-KV PCP: only PCP rank 0 serves the KV, so this rank
            # has nothing to send. Report the requests as sent right away so
            # the scheduler-side aggregation (world_size workers, and any
            # sibling connector inside a MultiConnector) still completes.
            self._replicated_pcp_done_sending.update(metadata.reqs_to_send)
            return

        with self._send_lock:
            self._track_sends_locked(metadata)

        # Send heartbeats to P-side engines to keep KV blocks alive while
        # requests sit in the D scheduler WAITING queue.
        self._send_heartbeats(metadata)
        # P side: lease renewals that arrived on the side channel.
        if lease_renewals := getattr(metadata, "lease_renewals", None):
            self._handle_heartbeat(",".join(lease_renewals))
        # P side: D posted these reads; keep the leases until released.
        if lease_pins := getattr(metadata, "lease_pins", None):
            self._handle_lease_pins(lease_pins)

    def _track_sends_locked(self, metadata: NixlConnectorMetadata) -> None:
        """start_load_kv's send bookkeeping; caller holds _send_lock (the
        early-release poller updates the same maps)."""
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
                if self._emul_pd:
                    # P finish (scheduler request_finished) = deadline - TTL.
                    ttl = float(
                        self.kv_transfer_config.get_from_extra_config(
                            "kv_lease_duration", 30
                        )
                    )
                    self._emul_schedule_send(req_id, expiration_time - ttl)

    def _is_turn2_read_expired(self, meta: ReqMeta) -> bool:
        """Whether D's cached blocks for this turn-2 readback have (nearly) expired."""
        assert meta.remote is not None
        blocks_expiry_time = meta.remote.blocks_expiry_time
        # Deadline may be absent (router may not forward it) -> read as usual.
        if blocks_expiry_time is None or not meta.local_physical_block_ids:
            return False
        clock_offset = self._engine_clock_offset[meta.remote.engine_id]
        deadline = blocks_expiry_time - clock_offset
        return time.perf_counter() + _KV_BLOCKS_EXPIRY_SAFETY_MARGIN >= deadline

    def _read_blocks_for_req(self, req_id: str, meta: ReqMeta):
        assert meta.remote is not None and self.transfer_topo is not None
        engine_id = meta.remote.engine_id
        if engine_id in self._invalid_remote_engines:
            if (
                self._pull_retry_disconnect
                and req_id not in self._pull_retry_attempted
                and req_id in self._recving_metadata
            ):
                # Nothing was posted: wait for the peer's release and re-handshake
                # instead of failing the request (one retry).
                self._schedule_pull_retry(
                    req_id, generation=self._engine_generation.get(engine_id, 0)
                )
                return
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
        # Update last activity from this remote. Mind that cleanup is done on main
        # thread (this one), so we don't race on this structure.
        self._engine_last_active[engine_id] = time.perf_counter()

        if self._bidirectional_kv_xfer_enabled and self._is_turn2_read_expired(meta):
            logger.warning(
                "Declining expired remote read for %s from engine %s.",
                req_id,
                engine_id,
            )
            self.xfer_stats.record_kv_expired_req()
            # KV expiry is reported separately from transport failures, so only
            # the state cleanup side of _handle_failed_transfer runs here.
            self._handle_failed_transfer(
                req_id, None, self._recv_failures, record_failed_transfer=False
            )
            return

        peer = self._sub_block_peers.get(engine_id)
        sub_blocks = peer.sub_blocks if peer is not None else 1
        if self._sub_block_skew(meta, sub_blocks):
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

        self._pin_remote_lease(meta)
        if any(len(group) > 0 for group in meta.local_block_ids):
            # The scheduler waits for finished_recving from *every* worker.
            # Under DCP a rank's slice can legitimately come out empty when its
            # interleaved positions fall past the end of the sequence. _read_blocks
            # then takes the notify-only path without registering a transfer.
            # Seed the entry so this rank still reports completion.
            self._recving_transfers.setdefault(req_id, [])

        plan = self.tp_mappings[engine_id]
        remote_info = self.transfer_topo.get_engine_info(engine_id)
        tp_ratio = self.transfer_topo.tp_ratio(remote_info.remote_tp_size)

        dcp_active = self.dcp_size > 1 or remote_info.remote_dcp_size > 1
        local_block_ids = meta.local_physical_block_ids
        remote_region_groups = self.dst_region_group_ids[engine_id]
        local_region_groups = self.region_group_ids or remote_region_groups
        # Units each group's posted reads write. Region-mapped pulls keep
        # their own plan (region_blocks_to_zero).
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
        elif local_region_groups != remote_region_groups:
            if not self.use_mla or self._has_mamba:
                raise NotImplementedError(
                    "Different NIXL cache-group layouts are only supported for "
                    "pure MLA models"
                )
            if meta.remote.dsa_owner is not None or self._dsa_dp_groups:
                raise NotImplementedError(
                    "Region-mapped NIXL transfers do not support DSA-DP"
                )
            if self.block_size != remote_info.remote_block_size:
                raise NotImplementedError(
                    "Region-mapped NIXL transfers require matching physical block sizes"
                )
            remote_physical_block_ids = self._remote_kernel_block_ids(
                engine_id,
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
        else:
            source_ranks = plan.source_ranks_per_group
            if meta.remote.dsa_owner is not None or self._dsa_dp_groups:
                dsa_source_ranks = self._dsa_dp_source_ranks(req_id, meta, plan)
                if dsa_source_ranks is None:
                    return
                source_ranks = dsa_source_ranks
            written = [set() for _ in local_block_ids]
            remote_logical_block_ids = meta.remote.block_ids
            meta.remote.block_ids = self._remote_kernel_block_ids(
                engine_id,
                remote_logical_block_ids,
                remote_info.remote_physical_blocks_per_logical,
            )
            num_groups = len(meta.local_block_ids)
            aligned_local = meta.local_physical_block_ids
            aligned_remote = meta.remote.block_ids
            split, _ = self._remote_block_split.get(engine_id, (1, False))
            if (
                split > 1
                and not dcp_active
                and self.block_size == remote_info.remote_block_size
            ):
                aligned_local, aligned_remote = self._align_split_block_ids(
                    aligned_local,
                    aligned_remote,
                    meta.local_num_computed_blocks,
                    meta.remote.num_tokens,
                    self._remote_group_split.get(engine_id) or split,
                )

            def group_ids(block_ids: BlockIds, rank: int) -> list[list[int]]:
                return [
                    list(block_ids[g]) if rank in source_ranks[g] else []
                    for g in range(num_groups)
                ]

            read_specs = []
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
                            # Every rank holds every token of its heads.
                            num_blocks = self._num_unsharded_group_blocks(
                                g, meta.remote.num_tokens
                            )
                            local_ids[g], remote_ids[g] = self._pair_blocks_from_end(
                                local_ids[g], remote_ids[g], num_blocks
                            )
                            if (
                                sub_blocks > 1
                                and local_ids[g]
                                and g not in self._slot_groups
                            ):
                                # A sub-block's heads are not contiguous: read
                                # them per head (_read_draft_heads). Slot-packed
                                # drafts keep whole blocks (contiguous heads).
                                assert peer is not None
                                assert rank in peer.draft_dst_handles
                                draft_reads.append(
                                    (g, rank, local_ids[g], remote_ids[g])
                                )
                                written[g].update(local_ids[g])
                                local_ids[g], remote_ids[g] = [], []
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
                    remote_physical_ids = self._remote_kernel_block_ids(
                        engine_id,
                        remote_ids,
                        remote_info.remote_physical_blocks_per_logical,
                    )
                else:
                    local_physical_ids = group_ids(aligned_local, rank)
                    remote_physical_ids = group_ids(aligned_remote, rank)
                read_specs.append(
                    ReadSpec(
                        remote_rank=rank,
                        local_block_ids=local_physical_ids,
                        remote_block_ids=remote_physical_ids,
                    )
                )

        # Head reads first, so the main read below defers P's notification
        # until every transfer of the request has finished.
        if draft_reads and not self._read_draft_heads(req_id, engine_id, draft_reads):
            return

        # D may have to perform multiple reads from different remote ranks.
        # Pure MLA reads once because its cache is replicated. Hybrid
        # MLA+SSM still needs one read per SSM source rank. With DCP, pure
        # MLA may also read from multiple ranks (disjoint token slices).
        if self.use_mla and tp_ratio < 0 and not self._has_mamba and not dcp_active:
            assert len(read_specs) == 1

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
            elif (chunks := self._remote_region_chunks.get(engine_id)) is not None:
                # Padded remote rows cut into units with per-head draft ranges.
                local_xfer_side_handle = self._chunked_src_handles[chunks]
                local_dram_handle = None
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

            # Destination handle: remote_engine_id -> remote_rank -> handle.
            remote_xfer_side_handle = self.dst_xfer_side_handles[meta.remote.engine_id][
                spec.remote_rank
            ]

            # Once a read routes the request to failure reporting, the
            # scheduler may free and reuse its blocks, so no sibling READs
            # may be posted (and P must not be notified).
            if not self._read_blocks(
                read_spec=spec,
                request_id=req_id,
                dst_engine_id=meta.remote.engine_id,
                remote_request_id=meta.remote.request_id,
                local_xfer_side_handle=local_xfer_side_handle,
                local_dram_handle=local_dram_handle,
                remote_xfer_side_handle=remote_xfer_side_handle,
                expected_consumers=plan.consumers_for(spec.remote_rank),
                awaiting_kvs=meta.awaiting_kvs,
                num_tokens=meta.remote.num_tokens,
                written=written,
                defer_notif=bool(draft_reads),
            ):
                return

        if written is not None:
            self._queue_unwritten_zeroing(
                req_id,
                meta,
                written,
                self.transfer_topo.block_size_ratio(remote_info.remote_block_size),
            )

        if self.use_mla and tp_ratio < 0 and len(read_specs) == 1:
            # ..but we still need to notify the other remote ranks that we
            # have the blocks we need so they can update the request state.
            # Same thing for DCP (tp_size == dcp_size), so the raw tp_ratio already
            # reflects whether any remote replica is left unchosen.
            remote_agents = self._remote_agents[meta.remote.engine_id]
            for rank_to_notify, agent in remote_agents.items():
                if rank_to_notify != (0, read_specs[0].remote_rank):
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

    def _read_draft_heads(
        self,
        request_id: str,
        engine_id: str,
        draft_reads: list[tuple[int, int, list[int], list[int]]],
    ) -> bool:
        """Post the per-head READs of a sub-block peer's draft groups (see
        ``_draft_head_dlists``), without notifying P. Returns False when the
        request was routed to failure reporting."""
        regions = self._sub_block_draft_regions()
        local_offsets = self._draft_head_region_offsets
        peer = self._sub_block_peers[engine_id]
        remote_offsets = peer.draft_region_offsets
        handle = None
        try:
            for g, rank, local_ids, remote_ids in draft_reads:
                positions = [
                    regions.index(r) for r in self._group_region_indices[g] or ()
                ]
                local_desc_ids = np.concatenate(
                    [local_offsets[k] + np.asarray(local_ids) for k in positions]
                )
                remote_desc_ids = np.concatenate(
                    [remote_offsets[k] + np.asarray(remote_ids) for k in positions]
                )
                remote_handles = peer.draft_dst_handles[rank]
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
    def _dsa_dp_source_ranks(
        self, req_id: str, meta: ReqMeta, plan: TPMapping
    ) -> tuple[tuple[int, ...], ...] | None:
        """Per-group source ranks with DSA-DP (vllm/v1/core/dsa_dp_regions.py).

        A DSA-DP producer holds a request's DSA groups on its owner rank only, so
        they are read from that rank. Groups this rank does not back (a local
        DSA-DP group owned by another card) are not read. Every source rank is
        still read or notified once, as P expects.

        Returns None after failing the request when the owner is not a source of
        this rank. A DSA-DP decoder avoids that by binding the request to the
        owner ``remote_dsa_owner * tp_size // remote_tp_size``.
        """
        assert meta.remote is not None
        owner = meta.remote.dsa_owner
        remote_groups = meta.remote.dsa_groups if owner is not None else ()
        local = meta.local_physical_block_ids
        source_ranks = list(plan.source_ranks_per_group)
        for g in {*remote_groups, *self._dsa_dp_groups}:
            if not local[g]:
                source_ranks[g] = ()
            elif g in remote_groups:
                if owner not in plan.all_source_ranks:
                    logger.error(
                        "Request %s: its DSA-DP KV is on remote rank %d, which "
                        "TP rank %d does not read from (sources %s). The "
                        "decoder must place the request on the owner rank "
                        "matching remote_dsa_owner.",
                        req_id,
                        owner,
                        self.tp_rank,
                        plan.all_source_ranks,
                    )
                    self._handle_failed_transfer(
                        req_id, None, self._recv_failures, record_failed_transfer=False
                    )
                    return None
                source_ranks[g] = (owner,)
        return tuple(source_ranks)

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
        num_tokens: int | None = None,
        written: list[set[int]] | None = None,
        defer_notif: bool = False,
    ) -> bool:
        """Post a READ point-to-point xfer request from a single local worker to
        a single remote worker.

        Returns True when the read was posted (or was unnecessary), False
        when the request was routed to failure reporting — the caller must
        not post further transfers for it. ``written`` collects, per group, the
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
        if block_size_ratio > 1:
            if read_spec.block_ids_by_region:
                raise NotImplementedError(
                    "Region-mapped NIXL transfers require matching physical block sizes"
                )
            local_block_ids, remote_block_ids = (
                self._map_block_ids_for_block_size_ratio(
                    local_block_ids, remote_block_ids, block_size_ratio, num_tokens
                )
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

        # Full prefix cache hit: do not need to read remote blocks,
        # just notify P worker that we have the blocks we need.
        if not any(len(group) > 0 for group in local_block_ids) and defer_notif:
            # Only other transfers of the request read from P (draft heads):
            # notify P once they finish.
            self._pending_recv_notifs.setdefault(request_id, []).append(
                (self._remote_agents[dst_engine_id][(0, remote_rank)], notif_id)
            )
            return True
        if not any(len(group) > 0 for group in local_block_ids):
            # A full prefix cache hit is indicated with an empty list.
            agent_name = self._remote_agents[dst_engine_id][(0, remote_rank)]
            try:
                self.nixl_wrapper.send_notif(agent_name, notif_msg=notif_id)
            except Exception as e:
                self._log_failure(
                    failure_type="notification_failed",
                    msg="P worker blocks will be freed after timeout. "
                    "This may indicate network issues.",
                    req_id=request_id,
                    error=e,
                    dst_engine_id=dst_engine_id,
                    remote_rank=remote_rank,
                    remote_agent_name=agent_name,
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

        if written is not None and not read_spec.block_ids_by_region:
            for group_written, group_ids in zip(written, local_block_ids):
                group_written.update(group_ids)

        # NOTE (nicolo) With homogeneous TP, each TP worker loads KV from
        # corresponding rank. With heterogeneous TP, fixing D>P, the D tp
        # workers will issue xfers to parts of the P worker remote kv caches.

        # Get descs ids.
        region_chunks = self._remote_region_chunks.get(dst_engine_id)
        remote_block_descs_ids = self._compute_desc_ids(
            block_ids=remote_block_ids,
            dst_num_blocks=self.dst_num_blocks[dst_engine_id],
            block_size_ratio=None,
            physical_blocks_per_logical=remote_info.remote_physical_blocks_per_logical,
            region_num_blocks=(self.dst_region_num_blocks.get(dst_engine_id) or None),
            region_group_ids=(
                list(range(self.num_regions))
                if read_spec.block_ids_by_region
                else (self.dst_region_group_ids.get(dst_engine_id) or None)
            ),
            uses_region_group_mapping=(
                self.num_regions > 1
                if read_spec.block_ids_by_region
                else self.dst_uses_region_group_mapping[dst_engine_id]
            ),
            region_chunks=region_chunks,
        )
        local_block_descs_ids = self._compute_desc_ids(
            block_ids=local_block_ids,
            dst_num_blocks=self.dst_num_blocks[self.engine_id],
            block_size_ratio=block_size_ratio,
            physical_blocks_per_logical=self._physical_blocks_per_logical_kv_block,
            region_num_blocks=(self.dst_region_num_blocks.get(self.engine_id) or None),
            region_group_ids=(
                list(range(self.num_regions))
                if read_spec.block_ids_by_region
                else (self.region_group_ids or None)
            ),
            uses_region_group_mapping=(
                self.num_regions > 1
                if read_spec.block_ids_by_region
                else self._uses_region_group_mapping
            ),
            region_chunks=region_chunks,
        )

        assert len(local_block_descs_ids) == len(remote_block_descs_ids)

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
                    notif_agent=self._remote_agents[dst_engine_id][(0, remote_rank)],
                    notif_id=notif_id,
                )
                return True
            chunks = self._chunk_read_descs(
                local_block_descs_ids,
                remote_block_descs_ids,
                max((len(group) for group in local_block_ids), default=0),
            )
            # Several transfers (or a possible retry) must not each notify P:
            # P frees its blocks on the notification. Send it once every read of
            # the request has finished (get_transfer_results).
            # A lease check must run before P is told the read finished.
            defer_notif = (
                defer_notif
                or len(chunks) > 1
                or self._pull_retry_disconnect
                or self._needs_lease_check(self._recving_metadata.get(request_id))
            )
            for local_ids, remote_ids in chunks:
                if defer_notif:
                    handle = self.nixl_wrapper.make_prepped_xfer(
                        "READ",
                        local_xfer_side_handle,
                        local_ids,
                        remote_xfer_side_handle,
                        remote_ids,
                    )
                else:
                    handle = self.nixl_wrapper.make_prepped_xfer(
                        "READ",
                        local_xfer_side_handle,
                        local_ids,
                        remote_xfer_side_handle,
                        remote_ids,
                        notif_msg=notif_id,
                    )

                # Begin async xfer.
                self.nixl_wrapper.transfer(handle)

                # Use handle to check completion in future step().
                self._recving_transfers[request_id].append(handle)
                handle = None
            if defer_notif:
                self._pending_recv_notifs.setdefault(request_id, []).append(
                    (self._remote_agents[dst_engine_id][(0, remote_rank)], notif_id)
                )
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
            if not self._handle_failed_transfer(
                request_id, handle, self._recv_failures, error=e
            ):
                assert handle is not None
                self._recving_transfers[request_id].append(handle)
            return False

    def _dispatch_pull_retries(self) -> None:
        """Re-post parked requests whose peer is fresh again; fail those that
        could not re-post within half the KV lease (``kv_lease_duration``)."""
        if not self._pull_retry_disconnect or not self._pull_retry_pending:
            return
        now = time.perf_counter()
        for req_id, (scheduled_at, generation) in list(
            self._pull_retry_pending.items()
        ):
            meta = self._recving_metadata.get(req_id)
            if meta is None or meta.remote is None:
                # Aborted while parked.
                del self._pull_retry_pending[req_id]
                self._pull_retry_attempted.discard(req_id)
                continue
            engine_id = meta.remote.engine_id
            if self._pull_retry_ready(engine_id, generation):
                del self._pull_retry_pending[req_id]
                waited = now - scheduled_at
                if (stats := self._pull_retry_stats) is not None:
                    stats.reconnects += 1
                    stats.latency_sum_s += waited
                    stats.latency_max_s = max(stats.latency_max_s, waited)
                logger.info(
                    "Re-posting NIXL reads for request %s from remote engine %s.",
                    req_id,
                    engine_id,
                )
                logger.info(
                    "NIXL pull-retry: event=reposted req=%s engine=%s latency_ms=%.1f",
                    req_id,
                    engine_id,
                    waited * 1e3,
                )
                self._read_blocks_for_req(req_id, meta)
            elif now - scheduled_at > self._pull_retry_window_s:
                del self._pull_retry_pending[req_id]
                if (stats := self._pull_retry_stats) is not None:
                    stats.gave_up += 1
                logger.info(
                    "NIXL pull-retry: event=gave_up req=%s engine=%s", req_id, engine_id
                )
                logger.warning(
                    "NIXL pull retry for request %s gave up: remote engine %s was "
                    "not re-handshaken within %.0fs.",
                    req_id,
                    engine_id,
                    self._pull_retry_window_s,
                )
                self._handle_failed_transfer(
                    req_id, None, self._recv_failures, record_failed_transfer=False
                )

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
            # TP rank 0 reads the DRAM (shared host pool) part for every
            # local rank; keep only the device part. Register the request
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

        Also handles heartbeat notifications ("HB:req1,req2,...") by
        extending the lease on the referenced requests.
        """
        assert self.transfer_topo is not None
        notifs = self._emul_merge_notifs(self.nixl_wrapper.get_new_notifs())
        with self._send_lock:
            return self._process_notifs(notifs)

    def _process_notifs(self, notifs) -> set[str]:
        """Body of _get_new_notifs; also run by the early-release poller.
        Caller holds _send_lock."""
        notified_req_ids: set[str] = set()
        for notifs in notifs.values():
            for notif in notifs:
                msg = notif.decode("utf-8")

                # Handle heartbeat messages from D-side.
                if msg.startswith("HB:"):
                    self._handle_heartbeat(msg[3:])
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
