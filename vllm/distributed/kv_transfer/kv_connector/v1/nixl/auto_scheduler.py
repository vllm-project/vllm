# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import time
from typing import TYPE_CHECKING, Any

from vllm.distributed.kv_transfer.kv_connector.utils import BlockIds
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.pull_scheduler import (
    NixlPullConnectorScheduler,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.push_scheduler import (
    NixlPushConnectorScheduler,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.utils import get_transfer_id

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.request import Request


class NixlAutoConnectorScheduler(
    NixlPullConnectorScheduler, NixlPushConnectorScheduler
):
    _TRANSFER_MODE: str = "auto"

    def update_state_after_alloc(
        self, request: "Request", blocks: "KVCacheBlocks", num_external_tokens: int
    ):
        params = request.kv_transfer_params
        req_id = request.request_id
        already_staged = req_id in self._reqs_need_recv
        super().update_state_after_alloc(request, blocks, num_external_tokens)
        staged = self._reqs_need_recv.get(req_id)
        if already_staged or staged is None or not params or num_external_tokens <= 0:
            return
        transfer_id = get_transfer_id(params)
        if transfer_id is None:
            return
        self._push_pending_registrations[req_id] = {
            "request_id": req_id,
            "transfer_id": transfer_id,
            "decode_engine_id": self.engine_id,
            "decode_host": self.side_channel_host,
            "decode_port": self.side_channel_port,
            "decode_tp_size": self.vllm_config.parallel_config.tensor_parallel_size,
            "local_block_ids": staged[1],
            "remote_engine_id": params["remote_engine_id"],
            "remote_host": params["remote_host"],
            "remote_port": params["remote_port"],
            "remote_tp_size": params.get("tp_size", 1),
            "remote_pp_size": params.get("pp_size", 1),
        }
        self._push_registration_deadlines[req_id] = (
            time.perf_counter() + self._push_registration_timeout
        )

    def request_finished(
        self,
        request: "Request",
        block_ids: BlockIds,
    ) -> tuple[bool, dict[str, Any] | None]:
        self._push_registration_deadlines.pop(request.request_id, None)
        delay_free_blocks, params = super().request_finished(request, block_ids)
        if not delay_free_blocks or params is None or not params["do_remote_prefill"]:
            return delay_free_blocks, params
        transfer_id = get_transfer_id(request.kv_transfer_params or {})
        if transfer_id is not None:
            blocks = params["remote_block_ids"]
            self._finished_request_blocks[request.request_id] = blocks
            self._newly_finished_push_blocks[request.request_id] = (
                blocks,
                transfer_id,
            )
        return delay_free_blocks, params
