# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import queue
import time
from typing import TYPE_CHECKING, Any

import msgspec

from vllm.distributed.kv_transfer.kv_connector.utils import EngineId
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorTransferResults,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
    HB_NOTIF_PREFIX,
    KV_CHECKSUM_NOTIF_PREFIX,
    NixlAgentMetadata,
    NixlConnectorMetadata,
    ReqId,
    ReqMeta,
    choose_transfer_direction,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.pull_worker import (
    NixlPullConnectorWorker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.push_worker import (
    NixlPushConnectorWorker,
)
from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.kv_cache_interface import KVCacheConfig

logger = init_logger(__name__)


class NixlAutoConnectorWorker(NixlPushConnectorWorker, NixlPullConnectorWorker):
    _TRANSFER_MODE: str = "auto"

    def __init__(
        self,
        vllm_config: "VllmConfig",
        engine_id: str,
        kv_cache_config: "KVCacheConfig",
    ):
        super().__init__(vllm_config, engine_id, kv_cache_config)
        self._hb_handshake_notif_only = False
        self._peer_gpu_uuids: dict[EngineId, tuple[list[str], list[str]]] = {}
        self._logged_directions: dict[EngineId, str] = {}
        self._auto_registrations: dict[ReqId, dict[str, Any]] = {}
        self._auto_push_recvs: set[ReqId] = set()

    def add_remote_agent(
        self,
        nixl_agent_meta: NixlAgentMetadata,
        remote_tp_rank: int = 0,
        remote_tp_size: int = 1,
        remote_dcp_size: int = 1,
        remote_pp_rank: int = 0,
        remote_pp_size: int = 1,
        receiving: bool | None = None,
    ) -> str:
        agent_name = super().add_remote_agent(
            nixl_agent_meta,
            remote_tp_rank,
            remote_tp_size,
            remote_dcp_size,
            remote_pp_rank=remote_pp_rank,
            remote_pp_size=remote_pp_size,
            receiving=receiving,
        )
        self._peer_gpu_uuids[nixl_agent_meta.engine_id] = (
            list(nixl_agent_meta.gpu_uuids),
            list(nixl_agent_meta.visible_gpu_uuids),
        )
        if receiving is not False:
            self._record_push_senders(nixl_agent_meta, remote_pp_rank, remote_tp_size)
        return agent_name

    def _cleanup_remote_engine(
        self, engine_id: EngineId, *, log_eviction: bool = True
    ) -> None:
        self._peer_gpu_uuids.pop(engine_id, None)
        self._logged_directions.pop(engine_id, None)
        super()._cleanup_remote_engine(engine_id, log_eviction=log_eviction)

    def _transfer_direction(self, engine_id: EngineId) -> str:
        producer_gpus, producer_visible = self._peer_gpu_uuids.get(engine_id, ([], []))
        direction, sees_producer, producer_sees = choose_transfer_direction(
            consumer_gpu_uuids=self._gpu_uuids,
            consumer_visible_gpu_uuids=self._visible_gpu_uuids,
            producer_gpu_uuids=producer_gpus,
            producer_visible_gpu_uuids=producer_visible,
        )
        if self._logged_directions.get(engine_id) != direction:
            self._logged_directions[engine_id] = direction
            logger.info(
                "NIXL auto transfer from engine %s: %s (this engine sees its GPU: "
                "%s, it sees this engine's GPU: %s)",
                engine_id,
                direction,
                sees_producer,
                producer_sees,
            )
        return direction

    def _read_blocks_for_req(self, req_id: str, meta: ReqMeta):
        assert meta.remote is not None
        engine_id = meta.remote.engine_id
        generation = meta.remote.registration_generation
        connected = (
            engine_id in self._remote_agents
            and self._remote_registration_generations.get(engine_id, 0) >= generation
        )
        invalid = engine_id in self._invalid_remote_engines
        registration = self._auto_registrations.get(req_id)
        if connected or invalid:
            self._auto_registrations.pop(req_id, None)
        if (
            registration is None
            or not connected
            or invalid
            or not any(len(group) > 0 for group in meta.local_block_ids)
            or self._transfer_direction(engine_id) != "push"
        ):
            super()._read_blocks_for_req(req_id, meta)
            return
        self._auto_push_recvs.add(req_id)
        self._engine_last_active[engine_id] = time.perf_counter()
        self._reg_send_inbox.put((req_id, registration))
        self._push_writer_wake.set()

    def start_load_kv(self, metadata: NixlConnectorMetadata):
        self._auto_registrations.update(metadata.push_registrations)
        NixlPullConnectorWorker.start_load_kv(self, metadata)
        if not metadata.push_finished_blocks:
            return
        if self.pcp_rank > 0 and not self.pcp_dcp_sharded:
            return
        for req_id, (blocks, transfer_id) in metadata.push_finished_blocks.items():
            checksums = metadata.push_finished_kv_checksums.get(req_id)
            self._finished_blocks_inbox.put((req_id, blocks, transfer_id, checksums))
        self._push_writer_wake.set()

    def _get_lease_lapsed_recvs(self, done_recving: set[ReqId]) -> set[ReqId]:
        return super()._get_lease_lapsed_recvs(done_recving - self._auto_push_recvs)

    def _get_new_notifs(self) -> set[str]:
        notified_req_ids: set[str] = set()
        while True:
            try:
                notif = self._pending_completion_notifs.get_nowait()
            except queue.Empty:
                break
            if notif.startswith(KV_CHECKSUM_NOTIF_PREFIX):
                try:
                    req_id, _tp_size, checksums = msgspec.msgpack.decode(
                        notif[len(KV_CHECKSUM_NOTIF_PREFIX) :],
                        type=tuple[str, int, bytes],
                    )
                except msgspec.DecodeError:
                    logger.exception("Failed to decode a KV checksum notif")
                    continue
                if req_id in self._recving_metadata:
                    self._received_kv_checksums[req_id] = checksums
                self._on_push_completion(req_id)
                continue
            msg = notif.decode("utf-8")
            if msg.startswith(HB_NOTIF_PREFIX):
                self._handle_heartbeat(msg[len(HB_NOTIF_PREFIX) :])
                continue
            req_id, count = msg.rsplit(":", 1)
            if req_id in self._auto_push_recvs:
                self._on_push_completion(req_id)
            elif self._on_read_completion(req_id, int(count)):
                notified_req_ids.add(req_id)
        return notified_req_ids

    def get_transfer_results(self) -> KVConnectorTransferResults:
        results = super().get_transfer_results()
        for req_id in results.finished_recving:
            self._auto_push_recvs.discard(req_id)
            self._auto_registrations.pop(req_id, None)
        return results
