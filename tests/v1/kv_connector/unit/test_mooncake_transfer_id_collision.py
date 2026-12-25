# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Request-mode Mooncake transfer IDs belong to one live handoff."""

import pytest

from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector import (
    MooncakeConnector,
    MooncakeConnectorMetadata,
)
from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import RequestStatus

from .test_mooncake_connector import (
    _far_mc_sched,
    _make_test_kv_cache_config,
    mooncake_register_worker,
)
from .utils import (
    create_model_runner_output,
    create_request,
    create_scheduler,
    create_vllm_config,
)

pytestmark = pytest.mark.cpu_test


def _request():
    request = create_request(do_remote_decode=True)
    assert request.kv_transfer_params is not None
    request.kv_transfer_params["transfer_id"] = "shared"
    return request


@pytest.mark.parametrize("release", ["abort", "finish", "no-blocks"])
def test_transfer_id_reusable_only_after_release(release):
    scheduler = create_scheduler(
        create_vllm_config(kv_connector="MooncakeConnector", kv_role="kv_producer")
    )
    connector = scheduler.get_kv_connector()
    assert isinstance(connector, MooncakeConnector)
    blocks = KVCacheBlocks(([],))

    def metadata():
        result = connector.build_connector_meta(SchedulerOutput.make_empty())
        assert isinstance(result, MooncakeConnectorMetadata)
        return result

    first, duplicate = _request(), _request()
    connector.update_state_after_alloc(first, blocks, 0)
    connector.update_state_after_alloc(duplicate, blocks, 0)
    assert metadata().reqs_to_send == {first.request_id: ("shared", [])}
    duplicate.status = RequestStatus.FINISHED_ABORTED
    assert connector.request_finished_all_groups(duplicate, ([1],)) == (False, None)
    unallocated = _request()
    unallocated.status = RequestStatus.FINISHED_ABORTED
    assert connector.request_finished_all_groups(unallocated, ([],)) == (False, None)
    assert not metadata().reqs_not_processed

    first.status = (
        RequestStatus.FINISHED_ABORTED
        if release == "abort"
        else RequestStatus.FINISHED_LENGTH_CAPPED
    )
    handoff = ([],) if release == "no-blocks" else ([2],)
    delay, _ = connector.request_finished_all_groups(first, handoff)
    result = metadata()
    if release == "finish":
        assert delay
        assert result.reqs_to_send == {first.request_id: ("shared", [[2]])}
        connector.update_state_after_alloc(_request(), blocks, 0)
        assert not metadata().reqs_to_send
        connector.update_connector_output(
            KVConnectorOutput(finished_sending={first.request_id})
        )
    else:
        assert not delay
        assert result.reqs_not_processed == {"shared"}

    next_request = _request()
    connector.update_state_after_alloc(next_request, blocks, 0)
    assert metadata().reqs_to_send == {next_request.request_id: ("shared", [])}
    scheduler.shutdown()


@pytest.mark.parametrize("abort", [False, True])
def test_armed_transfer_id_held_until_worker_completion(abort):
    scheduler = _far_mc_sched()
    first = _request()
    scheduler.add_request(first)
    output = scheduler.schedule()
    assert first.request_id in output.kv_connector_metadata.reqs_to_arm
    if abort:
        scheduler.finish_requests(first.request_id, RequestStatus.FINISHED_ABORTED)
    else:
        scheduler.update_from_output(output, create_model_runner_output([first]))
    scheduler.schedule()

    duplicate = _request()
    scheduler.add_request(duplicate)
    output = scheduler.schedule()
    assert not output.kv_connector_metadata.reqs_to_arm
    scheduler.update_from_output(
        output,
        create_model_runner_output([duplicate], finished_sending={first.request_id}),
    )
    successor = _request()
    scheduler.add_request(successor)
    output = scheduler.schedule()
    assert successor.request_id in output.kv_connector_metadata.reqs_to_arm
    scheduler.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("second", ["first", "duplicate"])
async def test_worker_preserves_owned_blocks(second):
    with mooncake_register_worker(
        _make_test_kv_cache_config(), kv_role="kv_producer"
    ) as (worker, _):
        try:
            meta = MooncakeConnectorMetadata()
            meta.reqs_to_send = {"first": ("shared", [[1]])}
            await worker.record_send_reqs(meta)
            meta.reqs_to_send = {second: ("shared", [[2]])}
            await worker.record_send_reqs(meta)
            active = worker.reqs_need_send["shared"]
            assert active.p_req_id == "first"
            assert active.local_block_ids == ([[2]] if second == "first" else [[1]])
            assert worker.get_finished()[0] == (None if second == "first" else {second})
        finally:
            worker.shutdown()
