# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NIXL-backed data-plane transport for ECCPUConnector."""

import time
import uuid
from typing import Any

from vllm.distributed.ec_transfer.ec_connector.cpu.p2p.data.base import (
    DataTransport,
    PartialTransferError,
)
from vllm.distributed.ec_transfer.ec_connector.cpu.p2p.utils import (
    PeerAddr,
    build_block_descs_array,
    deserialize_region_layout,
    serialize_region_layout,
)
from vllm.distributed.nixl_utils import (
    NixlWrapper,
    nixl_agent_config,
    nixlRemoteDisconnectError,
)
from vllm.logger import init_logger

logger = init_logger(__name__)
_NIXL_DRAM = "DRAM"
_NIXL_DRAM_DEVICE_ID = 0
# Transports whose unreleased READs did not settle before deregister(). Kept
# alive until process exit so the underlying NIXL agent and registered memory
# outlive any in-flight RDMA writes.
_UNSETTLED: list["NixlDataTransport"] = []


def _is_remote_disconnect_error(exc: Exception) -> bool:
    """Return True if *exc* represents NIXL's NIXL_ERR_REMOTE_DISCONNECT.

    In NIXL 1.5.2/UCX (with UCP_ERR_HANDLING_MODE_PEER),
    nixlUcxBackendReqH::status() reports NIXL_ERR_REMOTE_DISCONNECT only once
    the endpoint's flush request has finished with error on a failed endpoint,
    and nixlAgent::getXferStatus() caches that negative status on the handle so
    subsequent check_xfer_state() calls keep throwing it.
    """
    if nixlRemoteDisconnectError is not None and isinstance(
        exc, nixlRemoteDisconnectError
    ):
        return True
    if any(cls.__name__ == "nixlRemoteDisconnectError" for cls in type(exc).__mro__):
        return True
    return (
        type(exc) is RuntimeError and str(exc).strip() == "NIXL_ERR_REMOTE_DISCONNECT"
    )


class NixlDataTransport(DataTransport):
    """Adapts NixlWrapper to the DataTransport interface.

    Dlist handles (prepped xfer descriptor lists for remote peers) are stored
    internally keyed by agent_name. Callers never touch raw NIXL handles —
    post_read() resolves the handle from agent_name internally.

    NixlWrapper is not thread-safe, and neither is this class. Every call site
    runs on the scheduler thread, which serializes the transport by
    construction; transfers are async inside NIXL and are drained from that
    same thread via get_new_notifs() / check_xfer_state().
    """

    def __init__(
        self,
        agent_name: str,
        base_ptr: int,
        num_blocks: int,
        block_size_bytes: int,
        total_size_bytes: int,
        num_threads: int = 1,
        region: Any = None,
    ) -> None:
        if NixlWrapper is None or nixl_agent_config is None:
            raise RuntimeError(
                "ECCPUConnector requires NIXL; "
                "install the `nixl` package or set ec_transport to another transport."
            )
        # Optional reference to the registered memory view (e.g. ECSharedRegion
        # blocks tensor). Held so that if this transport is retained in
        # _UNSETTLED at shutdown, the backing mmap stays alive until exit.
        self._region = region
        # agent_name → remote dlist handle and its descriptor count.
        self._peer_handles: dict[str, tuple[int, int]] = {}
        # Active/unsettled READ handle → remote agent_name. Used to defer
        # remove_remote_agent() while orphaned READs remain in flight so NIXL
        # does not fail check_xfer_state() with NOT_FOUND before UCX finishes.
        self._handle_peers: dict[Any, str] = {}
        self._handle_addrs: dict[Any, PeerAddr] = {}
        # Remote agents whose removal was deferred until their READs settle.
        self._deferred_peer_removals: set[str] = set()
        # Transfer handles that could not be safely released while still in
        # flight (or whose state could not be verified terminal). Kept so
        # xfer_in_flight() / region_in_use() hold their target blocks and
        # registered memory until each transfer reaches a confirmed terminal
        # state.
        self._parked: list[Any] = []
        # Handles whose transfer() submission itself raised. In NIXL 1.5.2/UCX,
        # sendXferRange() can fail mid-batch or on flushEp() after posting
        # earlier READs without completing a flush fence, and caches that error
        # (including REMOTE_DISCONNECT) on the handle. Do not treat cached
        # REMOTE_DISCONNECT as DMA quiescence for these handles.
        self._unconfirmed_post_handles: set[Any] = set()
        # None until the local region is registered, so deregister() is safe on
        # a transport whose registration failed part-way.
        self._reg_descs: Any = None
        self._deregister_deferred: bool = False

        # A restarted producer can register while the previous agent is still
        # retained for outstanding READs, even when its engine ID is reused.
        self._nixl = NixlWrapper(
            f"{agent_name}-{uuid.uuid4().hex}",
            nixl_agent_config(num_threads=num_threads, capture_telemetry=True),
        )
        self._register_local_memory(
            base_ptr, num_blocks, block_size_bytes, total_size_bytes
        )

    def _register_local_memory(
        self,
        base_ptr: int,
        num_blocks: int,
        block_size_bytes: int,
        total_size_bytes: int,
    ) -> None:
        """Register the local region with NIXL and prep its transfer dlist.

        Unwinds the registration if a later step fails: __init__ propagates the
        error, so the caller never receives an object it could deregister with.
        """
        # Peers rebuild this dlist from the layout alone (add_remote_peer), so
        # the local dlist must come from the same layout.
        layout = (base_ptr, num_blocks, block_size_bytes, _NIXL_DRAM_DEVICE_ID)
        block_descs = build_block_descs_array(*layout)
        self._reg_descs = self._nixl.get_reg_descs(
            [(base_ptr, total_size_bytes, _NIXL_DRAM_DEVICE_ID, "")], _NIXL_DRAM
        )
        self._nixl.register_memory(self._reg_descs, backends=["UCX"])
        try:
            xfer_descs = self._nixl.get_xfer_descs(block_descs, _NIXL_DRAM)
            self._local_xfer_handle = self._nixl.prep_xfer_dlist(
                "NIXL_INIT_AGENT", xfer_descs
            )
            self._agent_metadata = self._nixl.get_agent_metadata()
            self._mem_descriptor_bytes = serialize_region_layout(layout)
        except Exception:
            self.deregister()
            raise

    def get_agent_metadata(self) -> bytes:
        return self._agent_metadata

    def get_mem_descriptor(self) -> bytes:
        return self._mem_descriptor_bytes

    def add_remote_peer(self, metadata: bytes, mem_descriptor: bytes) -> str:
        """Register remote peer, prep its dlist, store handle internally.

        Returns agent_name for use in post_read() and remove_remote_peer().
        """
        # Drain any already-settled parked handles first so a peer that just
        # finished draining can be re-registered immediately.
        self._reap_parked()
        remote_blocks = build_block_descs_array(
            *deserialize_region_layout(mem_descriptor)
        )
        remote_xfer_descs = self._nixl.get_xfer_descs(remote_blocks, _NIXL_DRAM)
        agent_name = self._nixl.add_remote_agent(metadata)
        try:
            handle = self._nixl.prep_xfer_dlist(agent_name, remote_xfer_descs)
            self._peer_handles[agent_name] = (handle, len(remote_blocks))
        except Exception:
            if agent_name not in self._peer_handles:
                self.remove_remote_peer(agent_name)
            raise
        self._deferred_peer_removals.discard(agent_name)
        return agent_name

    def _has_active_handles(self, agent_name: str) -> bool:
        return any(peer == agent_name for peer in self._handle_peers.values())

    def _remove_remote_agent(self, agent_name: str) -> None:
        try:
            self._nixl.remove_remote_agent(agent_name)
        except Exception:
            logger.warning(
                "EC: remove_remote_peer failed for %s", agent_name, exc_info=True
            )

    def _clear_handle_peer(self, handle: Any) -> None:
        self._handle_addrs.pop(handle, None)
        agent_name = self._handle_peers.pop(handle, None)
        if (
            agent_name is not None
            and agent_name in self._deferred_peer_removals
            and not self._has_active_handles(agent_name)
        ):
            self._deferred_peer_removals.discard(agent_name)
            self._remove_remote_agent(agent_name)

    def remove_remote_peer(self, agent_name: str) -> None:
        self._peer_handles.pop(agent_name, None)
        if self._has_active_handles(agent_name):
            self._deferred_peer_removals.add(agent_name)
            logger.debug(
                "EC: deferring remove_remote_peer for %s while READ(s) remain "
                "in flight",
                agent_name,
            )
            return
        self._deferred_peer_removals.discard(agent_name)
        self._remove_remote_agent(agent_name)

    def can_submit_read(self, peer: PeerAddr) -> bool:
        return not any(
            self._handle_addrs.get(handle) == peer for handle in self._parked
        )

    def post_read(
        self,
        local_indices: list[int],
        agent_name: str,
        remote_indices: list[int],
        notif_msg: bytes,
        deadline: float | None = None,
        *,
        peer_addr: PeerAddr | None = None,
    ) -> Any:
        if (peer_addr is not None and not self.can_submit_read(peer_addr)) or any(
            self._handle_peers.get(handle) == agent_name for handle in self._parked
        ):
            raise RuntimeError("EC: NIXL READs suspended for this peer")
        if len(local_indices) != len(remote_indices):
            raise ValueError(
                f"EC: local/remote block count mismatch "
                f"({len(local_indices)} vs {len(remote_indices)})"
            )
        remote_handle, num_blocks = self._peer_handles[agent_name]
        if any(not 0 <= index < num_blocks for index in remote_indices):
            raise ValueError("EC: remote block index outside registered descriptors")
        handle = self._nixl.make_prepped_xfer(
            "READ",
            self._local_xfer_handle,
            local_indices,
            remote_handle,
            remote_indices,
            notif_msg=notif_msg,
        )
        if deadline is not None and time.monotonic() >= deadline:
            # The producer pin lease may have expired during descriptor prep;
            # release the unsubmitted handle instead of issuing the READ.
            try:
                self._nixl.release_xfer_handle(handle)
            except Exception:
                logger.warning(
                    "EC: release_xfer_handle failed for unsubmitted expired handle",
                    exc_info=True,
                )
            return None
        self._handle_peers[handle] = agent_name
        if peer_addr is not None:
            self._handle_addrs[handle] = peer_addr
        try:
            if self._nixl.transfer(handle) == "ERR":
                raise RuntimeError("EC: NIXL READ submission returned ERR")
        except Exception as exc:
            # NIXL/UCX transfer() can raise after posting part of the request
            # without issuing/completing an endpoint flush fence, and NIXL 1.5.2
            # caches that error (including REMOTE_DISCONNECT) on subsequent
            # check_xfer_state() calls. Mark the handle unconfirmed so
            # release_xfer_handle() / _poll_parked_handle() fail closed instead
            # of treating a cached disconnect as completion evidence.
            self._unconfirmed_post_handles.add(handle)
            self.release_xfer_handle(handle)
            if self.xfer_in_flight(handle):
                raise PartialTransferError(
                    f"EC: NIXL transfer() failed with READ still in flight "
                    f"for {agent_name}",
                    handle=handle,
                ) from exc
            raise
        return handle

    def get_new_notifs(self) -> dict[str, list[bytes]]:
        return self._nixl.get_new_notifs()

    def check_xfer_state(self, handle: Any) -> str:
        return self._nixl.check_xfer_state(handle)

    def _park_handle(self, handle: Any) -> None:
        if handle not in self._parked:
            self._parked.append(handle)

    def _unpark_handle(self, handle: Any) -> None:
        if handle in self._parked:
            self._parked.remove(handle)
        self._unconfirmed_post_handles.discard(handle)

    def _can_release_on_disconnect(self, handle: Any, exc: Exception) -> bool:
        return (
            handle not in self._unconfirmed_post_handles
            and _is_remote_disconnect_error(exc)
        )

    def _try_release_disconnected_handle(self, handle: Any) -> bool:
        """Release a handle whose state check raised NIXL_ERR_REMOTE_DISCONNECT.

        Only unparks the handle and clears peer tracking if NIXL accepts
        release_xfer_handle(). If the backend refuses release (e.g.
        nixlRepostActiveError on NIXL releases with active-handle retention
        while sub-requests are still draining), the handle stays parked.
        """
        try:
            self._nixl.release_xfer_handle(handle)
        except Exception:
            logger.warning(
                "EC: release_xfer_handle failed after REMOTE_DISCONNECT; "
                "keeping transfer quarantined",
                exc_info=True,
            )
            self._park_handle(handle)
            return False
        self._unpark_handle(handle)
        self._clear_handle_peer(handle)
        return True

    def release_xfer_handle(self, handle: Any) -> None:
        try:
            state = self._nixl.check_xfer_state(handle)
        except Exception as exc:
            if self._can_release_on_disconnect(handle, exc):
                logger.warning(
                    "EC: check_xfer_state reported REMOTE_DISCONNECT before "
                    "release_xfer_handle; releasing handle"
                )
                self._try_release_disconnected_handle(handle)
                return
            logger.warning(
                "EC: check_xfer_state failed before release_xfer_handle; "
                "keeping transfer quarantined",
                exc_info=True,
            )
            self._park_handle(handle)
            return
        if handle in self._unconfirmed_post_handles and state != "DONE":
            self._park_handle(handle)
            return
        if state == "PROC":
            # Do not call NIXL's release_xfer_handle() while the READ is still
            # in progress: NIXL/UCX <= 1.5.2 (before ai-dynamo/nixl#2540) can
            # return success while RDMA writes continue, and newer releases
            # refuse releasing an in-flight handle anyway. Park the handle and
            # defer release until it reaches a confirmed terminal state.
            logger.warning(
                "EC: deferring release_xfer_handle while NIXL READ is still in flight"
            )
            self._park_handle(handle)
            return
        try:
            self._nixl.release_xfer_handle(handle)
        except Exception:
            logger.warning("EC: release_xfer_handle failed", exc_info=True)
            try:
                retry_state = self._nixl.check_xfer_state(handle)
            except Exception:
                logger.warning(
                    "EC: check_xfer_state failed after release_xfer_handle error; "
                    "keeping transfer quarantined",
                    exc_info=True,
                )
                self._park_handle(handle)
                return
            if retry_state == "PROC" or handle in self._handle_peers:
                self._park_handle(handle)
            else:
                self._unpark_handle(handle)
                self._clear_handle_peer(handle)
            return
        self._unpark_handle(handle)
        self._clear_handle_peer(handle)

    def _poll_parked_handle(self, handle: Any) -> bool:
        """Return True while *handle* may still write into local memory.

        Fails closed on check_xfer_state() errors except
        NIXL_ERR_REMOTE_DISCONNECT: once NIXL reports a confirmed terminal
        state (anything other than 'PROC') or REMOTE_DISCONNECT, this retries
        release_xfer_handle() and removes *handle* from _parked. On
        REMOTE_DISCONNECT, release_xfer_handle() must succeed before the handle
        is unparked.
        """
        try:
            state = self._nixl.check_xfer_state(handle)
        except Exception as exc:
            if self._can_release_on_disconnect(handle, exc):
                logger.debug(
                    "EC: quarantined handle reported REMOTE_DISCONNECT; "
                    "attempting release"
                )
                return not self._try_release_disconnected_handle(handle)
            logger.warning_once(
                "EC: check_xfer_state failed for quarantined handle; "
                "keeping transfer quarantined",
            )
            return True
        if state == "PROC" or (
            handle in self._unconfirmed_post_handles and state != "DONE"
        ):
            return True
        try:
            self._nixl.release_xfer_handle(handle)
        except Exception:
            logger.warning_once("EC: deferred READ release failed")
            if handle in self._handle_peers:
                return True
        self._unpark_handle(handle)
        self._clear_handle_peer(handle)
        return False

    def xfer_in_flight(self, handle: Any) -> bool:
        if handle not in self._parked:
            return False
        return self._poll_parked_handle(handle)

    def _reap_parked(self) -> None:
        for handle in list(self._parked):
            self._poll_parked_handle(handle)

    def region_in_use(self) -> bool:
        self._reap_parked()
        # If deregister() previously deferred deregister_memory() because reads
        # were in flight, and those reads have since settled, finish
        # deregistering before telling the caller it is safe to unmap.
        if not self._parked and not self._handle_peers and self._deregister_deferred:
            self.deregister()
        return (
            bool(self._parked) or bool(self._handle_peers) or self._deregister_deferred
        )

    def deregister(self) -> None:
        if self._reg_descs is None:
            self._deregister_deferred = False
            return
        # Ensure any still-tracked unparked READs are either released or parked
        # before deciding whether local memory can be deregistered safely.
        for handle in list(self._handle_peers):
            if handle not in self._parked:
                self.release_xfer_handle(handle)
        self._reap_parked()
        if self._parked:
            self._deregister_deferred = True
            logger.warning(
                "EC: %d NIXL READ(s) still in flight at deregister; keeping "
                "memory registered and mapped until the process exits",
                len(self._parked),
            )
            if self not in _UNSETTLED:
                _UNSETTLED.append(self)
            return
        try:
            self._nixl.deregister_memory(self._reg_descs)
        except Exception:
            logger.warning("EC: deregister failed", exc_info=True)
        self._reg_descs = None
        self._deregister_deferred = False
        if self in _UNSETTLED:
            _UNSETTLED.remove(self)
