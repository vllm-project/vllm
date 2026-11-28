# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HBM fallback behavior for the OffloadingConnector.

Covers the graceful-degrade contract: when the connector reports a store or
load submission failure (or a transfer completes with failure) under the
``hbm_only`` store failure policy, the engine must not raise into
EngineCore. Instead the connector latches a degraded state, new requests skip
the offloaded store entirely (KV stays in HBM), and everything stays
observable through metrics and warnings.
"""

import dataclasses

import pytest

from tests.v1.kv_connector.unit.offloading_connector.test_scheduler import (
    _reduce_kv_connector_stats,
)
from tests.v1.kv_connector.unit.offloading_connector.test_worker import (
    BareExternalOffloadingSpec,
    _empty_metadata,
    _load_metadata,
    _make_worker,
    _offloading_config,
    _store_metadata,
)
from tests.v1.kv_connector.unit.offloading_connector.utils import (
    EOS_TOKEN_ID,
    generate_store_output,
)
from vllm import envs
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.metrics import (
    _ConnectorMetricName,
)
from vllm.v1.kv_cache_interface import KVCacheConfig

pytestmark = pytest.mark.cpu_test

_EMPTY_KV_CACHE_CONFIG = KVCacheConfig(
    num_blocks=0, kv_cache_tensors=[], kv_cache_groups=[]
)

_ENV_VAR = "VLLM_KV_CONNECTOR_GRACEFUL_DEGRADE"


@pytest.fixture(autouse=True)
def _clean_process_env(monkeypatch):
    """Keep the ambient environment out of policy resolution."""
    monkeypatch.delenv(_ENV_VAR, raising=False)
    # Resolve against os.environ directly, so the cached envs value does not
    # influence the process-environment cases.
    monkeypatch.setattr(envs, _ENV_VAR, True, raising=False)


def _spec_with_policy(extra_config: dict) -> BareExternalOffloadingSpec:
    config = dataclasses.replace(_offloading_config(), extra_config=extra_config)
    return BareExternalOffloadingSpec(config)


def _make_fallback_worker(hbm_on_failure: bool):
    """Worker whose mock I/O engine rejects every submission."""
    worker, spec = _make_worker(_EMPTY_KV_CACHE_CONFIG, replicated_layout=True)
    spec.hbm_on_failure = hbm_on_failure
    worker.worker.submit_store.return_value = False
    worker.worker.submit_load.return_value = False
    worker.worker.get_finished.return_value = []
    return worker


# ---------------------------------------------------------------------------
# Policy resolution (explicit extra_config > os.environ > vllm.envs > default)
# ---------------------------------------------------------------------------


def test_store_failure_policy_defaults_to_hbm_only():
    assert _spec_with_policy({}).hbm_on_failure is True


@pytest.mark.parametrize("value", ["0", "false", "FALSE", " 0 "])
def test_process_env_disable_selects_preserve(monkeypatch, value):
    monkeypatch.setenv(_ENV_VAR, value)
    assert _spec_with_policy({}).hbm_on_failure is False


@pytest.mark.parametrize("value", ["1", "true", " TRUE "])
def test_process_env_enable_selects_hbm_only(monkeypatch, value):
    monkeypatch.setenv(_ENV_VAR, value)
    assert _spec_with_policy({}).hbm_on_failure is True


@pytest.mark.parametrize("value", ["", "   "])
def test_blank_process_env_counts_as_unset(monkeypatch, value):
    monkeypatch.setenv(_ENV_VAR, value)
    assert _spec_with_policy({}).hbm_on_failure is True

    # A blank placeholder must not shadow a vllm.envs-level decision either.
    monkeypatch.setattr(envs, _ENV_VAR, False, raising=False)
    assert _spec_with_policy({}).hbm_on_failure is False


def test_invalid_process_env_value_is_rejected(monkeypatch):
    monkeypatch.setenv(_ENV_VAR, "maybe")
    with pytest.raises(ValueError, match=_ENV_VAR):
        _spec_with_policy({})


def test_explicit_extra_config_overrides_env(monkeypatch):
    monkeypatch.setenv(_ENV_VAR, "0")
    assert _spec_with_policy({"store_failure_policy": "hbm_only"}).hbm_on_failure

    monkeypatch.setenv(_ENV_VAR, "1")
    assert not _spec_with_policy({"store_failure_policy": "preserve"}).hbm_on_failure


def test_explicit_extra_config_invalid_value_is_rejected():
    with pytest.raises(ValueError, match="store_failure_policy"):
        _spec_with_policy({"store_failure_policy": "explode"})


def test_sync_load_budget_is_zeroed_under_hbm_fallback(request_runner):
    runner = request_runner(
        block_size=4,
        num_gpu_blocks=8,
        async_scheduling=False,
        extra_config_overrides={
            "store_failure_policy": "hbm_only",
            "sync_load_budget_bytes": 1 << 20,
        },
    )
    assert runner.connector_scheduler.config.sync_load_budget_bytes == 0


def test_sync_load_budget_is_kept_under_preserve(request_runner):
    runner = request_runner(
        block_size=4,
        num_gpu_blocks=8,
        async_scheduling=False,
        extra_config_overrides={
            "store_failure_policy": "preserve",
            "sync_load_budget_bytes": 1 << 20,
        },
    )
    assert runner.connector_scheduler.config.sync_load_budget_bytes == 1 << 20


# ---------------------------------------------------------------------------
# Worker side: rejected submissions never raise in hbm_only mode
# ---------------------------------------------------------------------------


def test_store_rejection_in_hbm_mode_records_failed_job_not_raise():
    """A rejected store gets a negative completion instead of an assert."""
    worker = _make_fallback_worker(hbm_on_failure=True)

    worker.prepare_store_kv(_store_metadata(42))
    worker.start_kv_transfers(_empty_metadata())

    meta = worker.build_connector_worker_meta()
    assert meta is not None
    # The scheduler sees a completed-and-failed job and trips its latch: no
    # exception ever escapes to EngineCore.
    assert meta.completed_jobs == {42: 1}
    assert meta.failed_jobs == {42}


def test_store_rejection_in_preserve_mode_still_raises():
    """Backwards compatibility: preserve keeps the fatal behavior."""
    worker = _make_fallback_worker(hbm_on_failure=False)

    worker.prepare_store_kv(_store_metadata(43))

    with pytest.raises(RuntimeError, match="store submission rejected"):
        worker.start_kv_transfers(_empty_metadata())


def test_async_load_rejection_surfaces_as_failed_recving():
    """A rejected async load finishes the request as failed recving so the
    scheduler recomputes its KV locally instead of waiting forever."""
    worker = _make_fallback_worker(hbm_on_failure=True)

    worker.start_kv_transfers(_load_metadata(7, sync=False))

    meta = worker.build_connector_worker_meta()
    assert meta is not None
    assert meta.completed_jobs == {7: 1}
    assert meta.failed_jobs == {7}

    _, finished_recving = worker.get_finished(set())
    assert "req" in finished_recving
    assert worker.take_failed_recving() == {"req"}


def test_sync_load_rejection_still_raises_even_in_hbm_mode():
    """Sync loads are on the step's critical path and cannot be degraded."""
    worker = _make_fallback_worker(hbm_on_failure=True)

    with pytest.raises(RuntimeError, match="load submission rejected"):
        worker.start_kv_transfers(_load_metadata(8, sync=True))


def test_rejected_store_is_not_submitted_again():
    """The rejected job leaves the deferred queue; only one negative
    completion is reported."""
    worker = _make_fallback_worker(hbm_on_failure=True)

    worker.prepare_store_kv(_store_metadata(44))
    worker.start_kv_transfers(_empty_metadata())
    worker.start_kv_transfers(_empty_metadata())

    meta = worker.build_connector_worker_meta()
    assert meta is not None
    assert meta.completed_jobs == {44: 1}
    assert worker.worker.submit_store.call_count == 1


# ---------------------------------------------------------------------------
# Scheduler side: degradation latch and HBM-only drain
# ---------------------------------------------------------------------------


def test_failed_store_latches_degraded_and_new_requests_stay_in_hbm(
    request_runner,
):
    block_size = 4
    runner = request_runner(
        block_size=block_size,
        num_gpu_blocks=8,
        async_scheduling=False,
        extra_config_overrides={"store_failure_policy": "hbm_only"},
    )
    runner.manager.prepare_store.side_effect = lambda keys, req_context, **_: (
        generate_store_output(keys)
    )
    handler = runner.offloading_spec.handler

    runner.new_request(token_ids=[0] * (block_size * 2))

    # Reject store submissions from the second engine step on: the deferred
    # store of the finishing request fails while the engine keeps stepping.
    def reject_stores():
        handler.reject_stores = True

    # (a) The run completes without the rejected store raising out of the
    # connector (any exception would fail the test here) and the connector
    # ends up degraded, with the request finished normally.
    runner.run(decoded_tokens=[EOS_TOKEN_ID], post_step_fn=reject_stores)

    assert runner.connector_scheduler._degraded
    assert not runner.scheduler.running
    assert handler.transfer_specs == {}

    reduced = _reduce_kv_connector_stats(runner)
    assert reduced[_ConnectorMetricName.DEGRADED_TRANSFERS] == 1

    # (b) A new request must not touch the offloaded store: the rejection
    # latch is cleared, so the skip can only come from the degraded state.
    handler.reject_stores = False
    runner.new_request(token_ids=[1] * (block_size * 2))
    runner.run(decoded_tokens=[EOS_TOKEN_ID])

    assert runner.connector_scheduler._degraded
    assert not runner.scheduler.running
    # No external lookups, no store preparations, no submissions.
    assert runner.manager.lookup.call_count == 0
    assert runner.manager.prepare_store.call_count == 0
    assert handler.transfer_specs == {}

    reduced = _reduce_kv_connector_stats(runner)
    assert reduced[_ConnectorMetricName.SKIPPED_STORES] >= 1


def test_degraded_latch_survives_cache_reset(request_runner):
    """A cache reset must not be able to clear the HBM-only latch."""
    block_size = 4
    runner = request_runner(
        block_size=block_size,
        num_gpu_blocks=8,
        async_scheduling=False,
        extra_config_overrides={"store_failure_policy": "hbm_only"},
    )
    runner.manager.prepare_store.side_effect = lambda keys, req_context, **_: (
        generate_store_output(keys)
    )
    handler = runner.offloading_spec.handler
    runner.new_request(token_ids=[0] * (block_size * 2))

    def reject_stores():
        handler.reject_stores = True

    runner.run(decoded_tokens=[EOS_TOKEN_ID], post_step_fn=reject_stores)
    assert runner.connector_scheduler._degraded

    runner.connector_scheduler.reset_cache()

    assert runner.connector_scheduler._degraded


def test_hbm_mode_without_failures_stores_normally(request_runner):
    """Enabling hbm_only must not change the happy path: stores are built,
    submitted and completed exactly as before."""
    block_size = 4
    runner = request_runner(
        block_size=block_size,
        num_gpu_blocks=8,
        async_scheduling=False,
        extra_config_overrides={"store_failure_policy": "hbm_only"},
    )
    runner.manager.prepare_store.side_effect = lambda keys, req_context, **_: (
        generate_store_output(keys)
    )

    runner.new_request(token_ids=[0] * (block_size * 2))
    runner.run(
        decoded_tokens=[1, EOS_TOKEN_ID],
        expected_stored=(0, 1),
    )

    assert not runner.connector_scheduler._degraded
    assert not runner.scheduler.running
    # The normal path still consults the external store on every schedule.
    assert runner.manager.lookup.call_count >= 1

    reduced = _reduce_kv_connector_stats(runner)
    assert reduced.get(_ConnectorMetricName.DEGRADED_TRANSFERS, 0) == 0
    assert reduced.get(_ConnectorMetricName.SKIPPED_STORES, 0) == 0
