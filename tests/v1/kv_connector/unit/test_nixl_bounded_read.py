# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tests for large pipeline-stage READs, including partial failures."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from vllm.distributed.kv_transfer.kv_connector.v1.nixl.pull_worker import (
    NixlPullConnectorWorker,
)


def _worker(n):
    worker = Mock(
        engine_id="D",
        dst_num_blocks={"D": n, "P": n},
        _mixed_mem_types=False,
        _has_mamba=True,
        _recving_transfers={"r": []},
        _pending_recv_notifs={},
        _recv_failures=set(),
    )
    worker._compute_desc_ids.side_effect = [list(range(n)), list(range(n, 2 * n))]
    worker.nixl_wrapper.make_prepped_xfer.side_effect = [1, 2, 3]
    return worker


def _read(worker, bound=True, defer=False):
    spec = SimpleNamespace(
        remote_rank=0,
        local_block_ids=[[1]],
        remote_block_ids=[[2]],
        block_ids_by_region=True,
    )
    return NixlPullConnectorWorker._read_blocks(
        worker,
        read_spec=spec,
        dst_engine_id="P",
        request_id="r",
        remote_request_id="p",
        local_xfer_side_handle=10,
        local_dram_handle=None,
        remote_xfer_side_handle=20,
        expected_consumers=8,
        awaiting_kvs=True,
        region_pairs=Mock(),
        remote_region_num_blocks=[10],
        remote_agent="stage",
        defer_notif=defer,
        bound_read=bound,
    )


@pytest.mark.parametrize("defer", [True, False])
@pytest.mark.parametrize(
    "n,bound,parts", [(512, True, 1), (1025, True, 3), (994, False, 1)]
)
def test_read_parts(n, bound, parts, defer):
    worker = _worker(n)
    assert _read(worker, bound, defer)
    calls = worker.nixl_wrapper.make_prepped_xfer.call_args_list
    assert len(calls) == parts
    assert [x for c in calls for x in c.args[2]] == list(range(n, 2 * n))
    assert [x for c in calls for x in c.args[4]] == list(range(n))
    assert worker._recving_transfers["r"] == list(range(1, parts + 1))
    if parts > 1 or defer:
        assert all(not c.kwargs for c in calls)
        assert worker._pending_recv_notifs == {"r": [("stage", b"p:8")]}
    else:
        assert calls[0].kwargs == {"notif_msg": b"p:8"}
        assert not worker._pending_recv_notifs


@pytest.mark.parametrize("post", [False, True])
def test_partial_failure(post):
    worker = _worker(1025)
    worker._handle_failed_transfer.return_value = not post
    if post:
        worker.nixl_wrapper.transfer.side_effect = [None, RuntimeError()]
    else:
        worker.nixl_wrapper.make_prepped_xfer.side_effect = [1, RuntimeError()]
    assert not _read(worker)
    assert worker._handle_failed_transfer.call_args.args == ("r", 2 if post else None)
    assert worker._recving_transfers["r"] == ([1, 2] if post else [1])
    assert not worker._pending_recv_notifs
    assert worker._recv_failures == {"r"}
    worker._hold_for_reread.assert_not_called()
