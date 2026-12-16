# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NIXL-backed data-plane transport for ECCPUConnector."""

from typing import Any

from vllm.distributed.ec_transfer.ec_connector.cpu.data.base import (
    DataTransport,
)
from vllm.distributed.ec_transfer.ec_connector.cpu.utils import (
    build_block_descs_array,
    deserialize_region_layout,
    serialize_region_layout,
)
from vllm.distributed.nixl_utils import NixlWrapper, nixl_agent_config
from vllm.logger import init_logger

logger = init_logger(__name__)
_NIXL_DRAM = "DRAM"
_NIXL_DRAM_DEVICE_ID = 0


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
    ) -> None:
        if NixlWrapper is None or nixl_agent_config is None:
            raise RuntimeError(
                "ECCPUConnector requires NIXL; "
                "install the `nixl` package or set ec_transport to another transport."
            )
        # Keep the descriptor count with the handle for the same registration.
        self._peer_handles: dict[str, tuple[int, int]] = {}
        self._failed_reads: set[Any] = set()
        # None until the local region is registered, so deregister() is safe on
        # a transport whose registration failed part-way.
        self._reg_descs: Any = None

        self._nixl = NixlWrapper(
            agent_name,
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
        agent_name = self._nixl.add_remote_agent(metadata)
        remote_blocks = build_block_descs_array(
            *deserialize_region_layout(mem_descriptor)
        )
        remote_xfer_descs = self._nixl.get_xfer_descs(remote_blocks, _NIXL_DRAM)
        handle = self._nixl.prep_xfer_dlist(agent_name, remote_xfer_descs)
        self._peer_handles[agent_name] = (handle, len(remote_blocks))
        return agent_name

    def remove_remote_peer(self, agent_name: str) -> None:
        self._peer_handles.pop(agent_name, None)
        try:
            self._nixl.remove_remote_agent(agent_name)
        except Exception:
            logger.warning(
                "EC: remove_remote_peer failed for %s", agent_name, exc_info=True
            )

    def post_read(
        self,
        local_indices: list[int],
        agent_name: str,
        remote_indices: list[int],
        notif_msg: bytes,
    ) -> Any:
        if len(local_indices) != len(remote_indices):
            raise ValueError(
                f"EC: local/remote block count mismatch "
                f"({len(local_indices)} vs {len(remote_indices)})"
            )
        remote_handle, num_blocks = self._peer_handles[agent_name]
        if any(not 0 <= i < num_blocks for i in remote_indices):
            raise ValueError("EC: remote block index outside registered descriptors")
        handle = self._nixl.make_prepped_xfer(
            "READ",
            self._local_xfer_handle,
            local_indices,
            remote_handle,
            remote_indices,
            notif_msg=notif_msg,
        )
        try:
            state = self._nixl.transfer(handle)
        except Exception:
            logger.exception("EC: NIXL READ submission failed")
            state = "ERR"
        if state == "ERR":
            # A partial submission can still write to the destination.
            self._failed_reads.add(handle)
        return handle

    def get_new_notifs(self) -> dict[str, list[bytes]]:
        return self._nixl.get_new_notifs()

    def check_xfer_state(self, handle: Any) -> str:
        if handle in self._failed_reads:
            return "ERR"
        return self._nixl.check_xfer_state(handle)

    def release_xfer_handle(self, handle: Any) -> None:
        if handle in self._failed_reads:
            return
        try:
            self._nixl.release_xfer_handle(handle)
        except Exception:
            logger.warning("EC: release_xfer_handle failed", exc_info=True)

    def xfer_in_flight(self, handle: Any) -> bool:
        if handle not in self._failed_reads:
            return False
        try:
            if self._nixl.check_xfer_state(handle) != "DONE":
                return True
        except Exception:
            return True
        self._failed_reads.remove(handle)
        self.release_xfer_handle(handle)
        return False

    def region_in_use(self) -> bool:
        return bool(self._failed_reads)

    def deregister(self) -> None:
        if self._reg_descs is None:
            return
        if any(self.xfer_in_flight(h) for h in tuple(self._failed_reads)):
            logger.warning("EC: keeping the NIXL region mapped for unsettled READs")
            return
        try:
            self._nixl.deregister_memory(self._reg_descs)
        except Exception:
            logger.warning("EC: deregister failed", exc_info=True)
        self._reg_descs = None
