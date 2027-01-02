# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for back-pressure detection in TieringOffloadingManager.

These tests use a DelayedSecondaryTierManager that holds completed jobs
until explicitly released, allowing precise control over when the manager
observes store completions and their apparent latency.
"""

import sys
import threading
import time
from collections.abc import Iterable
from unittest.mock import MagicMock, patch

import pytest
import torch

from tests.v1.kv_offload.conftest import flatten_stats, positions_for
from vllm.v1.kv_offload.base import (
    Locality,
    LookupResult,
    OffloadKey,
    OffloadPolicy,
    ReqContext,
    ScheduleEndContext,
    StoreTrigger,
    make_offload_key,
)
from vllm.v1.kv_offload.tiering.backpressure import (
    DropAccountingPolicy,
    DropStorePolicy,
    EMABackpressureDetector,
    ThrottledDropPolicy,
)
from vllm.v1.kv_offload.tiering.base import (
    JobResult,
    ParentContext,
    SecondaryTierManager,
    SecondaryTierRequestContext,
    TieringOffloadingMetrics,
    TransferJob,
)
from vllm.v1.kv_offload.tiering.io_errors import IOFailureKind
from vllm.v1.kv_offload.tiering.manager import (
    CPUPrimaryTierOffloadingManager,
    JobKind,
    TieringOffloadingManager,
)

_BP_EMA_ALPHA = EMABackpressureDetector.DEFAULT_ALPHA
_BP_WARMUP = EMABackpressureDetector.DEFAULT_WARMUP_COMPLETIONS
# Water marks in s/MiB, scaled for the test's tiny 16-byte blocks.
_BP_HIGH_WATER_S = 1000.0
_BP_LOW_WATER_S = 500.0
_BP_FAILURE_THRESHOLD = EMABackpressureDetector.DEFAULT_FAILURE_THRESHOLD
_BP_TRANSIENT_IGNORED = EMABackpressureDetector.DEFAULT_TRANSIENT_FAILURES_IGNORED

_CTX = ReqContext(req_id="test")
_MOCK_OFFLOADING_SPEC = MagicMock()


def _parent_ctx(view, lock=None):
    return ParentContext(lock or threading.Lock(), view)


def _mock_mmap_region(num_blocks: int, row_bytes: int = 16):
    mock = MagicMock()
    view = memoryview(torch.zeros((num_blocks, row_bytes), dtype=torch.int8).numpy())
    mock.create_kv_memoryview.return_value = view
    return mock


def to_keys(int_ids: Iterable[int]) -> list[OffloadKey]:
    return [make_offload_key(str(i).encode(), 0) for i in int_ids]


def _ema_detector(tier: SecondaryTierManager) -> EMABackpressureDetector:
    """Return the tier's detector, which TestBackpressure sets to an EMA one."""
    bp = tier.bp_detector
    assert isinstance(bp, EMABackpressureDetector)
    return bp


class DelayedSecondaryTierManager(SecondaryTierManager):
    """Secondary tier that holds completed store jobs until released.

    Jobs are stored immediately but their completion is not reported
    by get_finished_jobs() until release_jobs() is called. This lets
    tests control the apparent latency of store operations by adjusting
    submit_time on the JobMetadata before triggering the completion poll.
    """

    def __init__(
        self, offloading_spec, parent_ctx, tier_type, backpressure_detector=None
    ):
        super().__init__(
            offloading_spec,
            parent_ctx,
            tier_type,
            backpressure_detector=backpressure_detector,
        )
        self.blocks: dict[OffloadKey, bool] = {}
        self._held_jobs: list[JobResult] = []
        self._released_jobs: list[JobResult] = []
        self._request_policy: OffloadPolicy | None = None
        # When True, stores complete with success=False, like a tier whose
        # writes are rejected (e.g. ENOSPC on a full filesystem).
        self.fail_stores = False
        # Kind reported with failed stores; None means the tier doesn't know.
        self.fail_kind = IOFailureKind.UNKNOWN
        self.num_store_submissions = 0

    def lookup(self, keys, req_context):
        return [
            LookupResult.HIT if key in self.blocks else LookupResult.MISS
            for key in keys
        ]

    def submit_store(self, job_metadata: TransferJob) -> None:
        self.num_store_submissions += 1
        if not self.fail_stores:
            for key in job_metadata.keys:
                self.blocks[key] = True
        self._held_jobs.append(
            JobResult(
                job_id=job_metadata.job_id,
                success=not self.fail_stores,
                failure_kind=self.fail_kind,
            )
        )

    def submit_load(self, job_metadata: TransferJob) -> None:
        self._released_jobs.append(JobResult(job_id=job_metadata.job_id, success=True))

    def get_finished_jobs(self) -> Iterable[JobResult]:
        result = self._released_jobs
        self._released_jobs = []
        return result

    def release_jobs(self):
        self._released_jobs.extend(self._held_jobs)
        self._held_jobs.clear()

    def on_new_request(self, req_context):
        if self._request_policy is not None:
            return SecondaryTierRequestContext(policy=self._request_policy)
        return SecondaryTierRequestContext()

    def report_demand(self, parent):
        self._parent = parent

    def serve(self, keys, req_context, success=True):
        """Claim `keys` for a peer, and hold the claim until release_jobs()."""
        self._parent.on_new_request(req_context)
        claim = self._parent.claim_hits(keys, req_context, promote=False)
        self._parent.on_request_finished(req_context)
        assert claim.job is not None
        self._held_jobs.append(JobResult(job_id=claim.job.job_id, success=success))

    def drain_jobs(self):
        self.release_jobs()

    def has_pending_work(self):
        return bool(self._held_jobs)

    def get_num_blocks(self):
        return len(self.blocks)


class TestDefaultConfig:
    def test_fs_gets_local_watermarks(self):
        cfg = EMABackpressureDetector.default_config("fs")
        assert cfg["high_water_s"] == EMABackpressureDetector.LOCAL_HIGH_WATER_S
        assert cfg["low_water_s"] == EMABackpressureDetector.LOCAL_LOW_WATER_S

    def test_obj_gets_network_watermarks(self):
        cfg = EMABackpressureDetector.default_config("obj")
        assert cfg["high_water_s"] == EMABackpressureDetector.NETWORK_HIGH_WATER_S
        assert cfg["low_water_s"] == EMABackpressureDetector.NETWORK_LOW_WATER_S

    def test_p2p_gets_local_watermarks(self):
        cfg = EMABackpressureDetector.default_config("p2p")
        assert cfg["high_water_s"] == EMABackpressureDetector.LOCAL_HIGH_WATER_S
        assert cfg["low_water_s"] == EMABackpressureDetector.LOCAL_LOW_WATER_S

    def test_fs_with_remote_locality_gets_network_watermarks(self):
        cfg = EMABackpressureDetector.default_config("fs", locality=Locality.REMOTE)
        assert cfg["high_water_s"] == EMABackpressureDetector.NETWORK_HIGH_WATER_S
        assert cfg["low_water_s"] == EMABackpressureDetector.NETWORK_LOW_WATER_S

    def test_fs_with_local_locality_gets_local_watermarks(self):
        cfg = EMABackpressureDetector.default_config("fs", locality=Locality.LOCAL)
        assert cfg["high_water_s"] == EMABackpressureDetector.LOCAL_HIGH_WATER_S
        assert cfg["low_water_s"] == EMABackpressureDetector.LOCAL_LOW_WATER_S

    @pytest.mark.parametrize(
        "tier_type, expected",
        [
            ("fs", EMABackpressureDetector.DEFAULT_FAILURE_THRESHOLD),
            ("obj", EMABackpressureDetector.DEFAULT_FAILURE_THRESHOLD),
            ("p2p", None),
        ],
    )
    def test_failure_threshold_only_for_storage_tiers(self, tier_type, expected):
        cfg = EMABackpressureDetector.default_config(tier_type)
        assert cfg.get("failure_threshold") == expected


@pytest.mark.parametrize(
    "option",
    ["high_water_s", "low_water_s", "alpha", "decay_half_life_s", "cooldown_s"],
)
@pytest.mark.parametrize("value", ["0.01", None, True, False])
def test_ema_detector_float_options_must_be_numbers(option, value):
    options = {"high_water_s": 0.010, "low_water_s": 0.002, option: value}
    with pytest.raises(ValueError, match=f"{option} must be a number, got {value!r}"):
        EMABackpressureDetector(**options)


@pytest.mark.parametrize(
    "option",
    ["high_water_s", "low_water_s", "alpha", "decay_half_life_s", "cooldown_s"],
)
def test_ema_detector_float_options_must_fit_in_a_float(option):
    options = {"high_water_s": 0.010, "low_water_s": 0.002, option: 10**400}
    with pytest.raises(ValueError, match=f"{option} must fit in a float"):
        EMABackpressureDetector(**options)


@pytest.mark.parametrize(
    ("option", "minimum"), [("warmup_completions", 0), ("failure_threshold", 1)]
)
def test_ema_detector_count_options_reject_below_minimum(option, minimum):
    options = {"high_water_s": 0.010, "low_water_s": 0.002, option: minimum - 1}
    with pytest.raises(
        ValueError, match=f"{option} must be >= {minimum}, got {minimum - 1}"
    ):
        EMABackpressureDetector(**options)


@pytest.mark.parametrize("option", ["warmup_completions", "failure_threshold"])
@pytest.mark.parametrize("value", ["3", True, 2.5])
def test_ema_detector_count_options_must_be_integers(option, value):
    options = {"high_water_s": 0.010, "low_water_s": 0.002, option: value}
    with pytest.raises(ValueError, match=f"{option} must be an integer, got {value!r}"):
        EMABackpressureDetector(**options)


@pytest.mark.parametrize("option", ["high_water_s", "low_water_s"])
@pytest.mark.parametrize("value", [0.0, -1.0, float("nan"), float("inf")])
def test_ema_detector_water_marks_must_be_positive_and_finite(option, value):
    options = {"high_water_s": 0.010, "low_water_s": 0.002, option: value}
    with pytest.raises(
        ValueError, match=f"{option} must be > 0 and finite, got {value}"
    ):
        EMABackpressureDetector(**options)


@pytest.mark.parametrize("value", [0.0, -1.0, float("nan")])
def test_ema_detector_decay_half_life_must_be_positive(value):
    with pytest.raises(
        ValueError,
        match=(
            r"decay_half_life_s must be > 0 \(use inf to disable decay\), "
            rf"got {value}"
        ),
    ):
        EMABackpressureDetector(
            high_water_s=0.010, low_water_s=0.002, decay_half_life_s=value
        )


@pytest.mark.parametrize("value", [-1.0, float("nan"), float("inf")])
def test_ema_detector_cooldown_must_be_non_negative_and_finite(value):
    with pytest.raises(
        ValueError, match=f"cooldown_s must be >= 0 and finite, got {value}"
    ):
        EMABackpressureDetector(high_water_s=0.010, low_water_s=0.002, cooldown_s=value)


class TestIdleDecay:
    """Tests for EMA idle decay — recovery from pressure without completions."""

    def _make_detector(self, **kwargs):
        defaults = dict(
            high_water_s=_BP_HIGH_WATER_S,
            low_water_s=_BP_LOW_WATER_S,
            decay_half_life_s=2.0,
        )
        defaults.update(kwargs)
        return EMABackpressureDetector(**defaults)

    def test_ema_decays_while_under_pressure(self):
        bp = self._make_detector()
        bp._completions = _BP_WARMUP
        bp._ema = _BP_HIGH_WATER_S * 2
        bp._under_pressure = True
        bp._last_update = time.monotonic()

        with patch("time.monotonic", return_value=bp._last_update + 4.1):
            # ~2.05 half-lives → EMA * 0.24, well below low water (500)
            assert bp.is_under_pressure() is False
            assert bp.store_latency_ema < _BP_LOW_WATER_S

    def test_ema_stays_pressured_if_not_enough_decay(self):
        bp = self._make_detector()
        bp._completions = _BP_WARMUP
        bp._ema = _BP_HIGH_WATER_S * 4
        bp._under_pressure = True
        bp._last_update = time.monotonic()

        with patch("time.monotonic", return_value=bp._last_update + 2.0):
            # 2s = 1 half-life → EMA * 0.5 = HIGH * 2, still above LOW
            assert bp.is_under_pressure() is True
            assert bp.store_latency_ema == pytest.approx(_BP_HIGH_WATER_S * 2, rel=0.01)

    def test_no_decay_before_warmup(self):
        bp = self._make_detector()
        bp._ema = _BP_HIGH_WATER_S * 2
        bp._under_pressure = True
        bp._last_update = time.monotonic()

        with patch("time.monotonic", return_value=bp._last_update + 10.0):
            # Still in warmup (_completions=0 < _warmup_completions),
            # so decay should not be applied in is_under_pressure.
            assert bp.is_under_pressure() is True
            assert bp.store_latency_ema == _BP_HIGH_WATER_S * 2

    def test_no_decay_applied_during_new_sample(self):
        """on_store_completed applies the new sample directly without
        idle decay — decay only runs in is_under_pressure()."""
        bp = self._make_detector()
        bp._completions = _BP_WARMUP
        bp._ema = _BP_HIGH_WATER_S * 2
        bp._under_pressure = True
        t0 = time.monotonic()
        bp._last_update = t0

        block_bytes = 16
        with patch("time.monotonic", return_value=t0 + 4.0):
            bp.on_store_completed(0.0, block_bytes)
            # No decay in on_store_completed: EMA = alpha*0 + (1-alpha)*2000
            expected = (1 - _BP_EMA_ALPHA) * _BP_HIGH_WATER_S * 2
            assert bp.store_latency_ema == pytest.approx(expected, rel=0.01)

    def test_reset_clears_last_update(self):
        bp = self._make_detector()
        bp._last_update = time.monotonic()
        bp.reset()
        assert bp._last_update == 0.0

    def test_update_ignores_jobs_that_wrote_nothing(self):
        """A store that wrote nothing is not a latency sample."""
        bp = self._make_detector()
        bp.update(1.0, 0)
        assert bp._completions == 0
        assert bp.store_latency_ema == 0.0


class TestBackpressure:
    @pytest.fixture
    def setup(self, manager_lock):
        mock_region = _mock_mmap_region(20)
        self.primary = CPUPrimaryTierOffloadingManager(
            num_chunks=20, mmap_region=mock_region
        )
        mock_view = mock_region.create_kv_memoryview()
        self.tier = DelayedSecondaryTierManager(
            offloading_spec=_MOCK_OFFLOADING_SPEC,
            parent_ctx=_parent_ctx(mock_view, manager_lock),
            tier_type="delayed",
            backpressure_detector=EMABackpressureDetector(
                high_water_s=_BP_HIGH_WATER_S,
                low_water_s=_BP_LOW_WATER_S,
                failure_threshold=_BP_FAILURE_THRESHOLD,
            ),
        )
        self.manager = TieringOffloadingManager(
            lock=manager_lock,
            primary_tier=self.primary,
            secondary_tiers=[self.tier],
        )

    def _start_request(self, ctx=_CTX):
        if ctx.req_id not in self.manager._req_state:
            self.manager.on_new_request(ctx)

    def _store_blocks(self, keys, ctx=_CTX):
        self._start_request(ctx)
        result = self.manager.prepare_store(
            keys, positions_for(keys), ctx, trigger=StoreTrigger.ON_COMPUTE
        )
        assert result is not None
        self.manager.complete_store(
            keys,
            positions_for(keys),
            ctx,
            trigger=StoreTrigger.ON_COMPUTE,
            success=True,
        )

    def _simulate_on_schedule_end(self):
        ctx = ScheduleEndContext(
            new_req_ids=[], preempted_req_ids=(), live_plan_req_ids=()
        )
        self.manager.on_schedule_end(ctx)

    def _backdate_held_jobs(self, age_s: float):
        """Set submit_time on all in-flight store jobs so they appear
        to have taken `age_s` seconds when completed."""
        self.manager._processed_jobs_this_step = False
        now = time.monotonic()
        for meta in self.manager._jobs.values():
            tj = meta.transfer_job
            if not tj.is_promotion and tj.submit_time > 0:
                tj.submit_time = now - age_s

    def test_throttled_stores_update_metrics_and_release_pins(self, setup):
        """Eight stores at a 75% drop rate yield two submissions and six drops."""
        bp = self.tier.bp_detector
        assert isinstance(bp, EMABackpressureDetector)
        bp._decay_half_life_s = float("inf")
        bp._cooldown_s = 0.0
        bp._under_pressure = True
        bp.store_latency_ema = _BP_HIGH_WATER_S * 2.5

        all_keys = []
        next_id = 0
        for num_keys in [1, 2, 3, 1, 2, 3, 1, 2]:
            keys = to_keys(range(next_id, next_id + num_keys))
            next_id += num_keys
            all_keys.extend(keys)
            self._store_blocks(keys)

        assert len(self.tier._held_jobs) == 2
        assert all(
            self.primary._policy.get(key).ref_cnt == int(key in self.tier.blocks)  # type: ignore[union-attr]
            for key in all_keys
        )

        stats = self.manager.get_stats()
        assert stats is not None
        reduced = flatten_stats(stats)
        stores_key = TieringOffloadingMetrics.BACKPRESSURE_STORES_DROPPED
        blocks_key = TieringOffloadingMetrics.BACKPRESSURE_BLOCKS_DROPPED
        assert reduced[f"{stores_key}:('1:delayed',)"] == 6
        assert reduced[f"{blocks_key}:('1:delayed',)"] == 12

        self._backdate_held_jobs(0.001)
        self.tier.release_jobs()
        self._simulate_on_schedule_end()
        assert not self.manager._jobs
        assert all(self.primary._policy.get(key).ref_cnt == 0 for key in all_keys)  # type: ignore[union-attr]

    def test_ema_updates_on_store_completion(self, setup):
        bp = _ema_detector(self.tier)
        fast_latency = 0.01
        # EMA is in s/MiB; with 16-byte blocks, scale = MiB / block_bytes.
        scale = EMABackpressureDetector._MIB / self.tier.block_size_bytes

        # During warmup, EMA stays at 0.
        for i in range(_BP_WARMUP - 1):
            keys = to_keys([300 + i])
            self._store_blocks(keys)
            self._backdate_held_jobs(fast_latency)
            self.tier.release_jobs()
            self._simulate_on_schedule_end()
            assert bp.store_latency_ema == 0.0

        # Final warmup sample seeds EMA with the mean.
        keys = to_keys([400])
        self._store_blocks(keys)
        self._backdate_held_jobs(fast_latency)
        self.tier.release_jobs()
        self._simulate_on_schedule_end()
        fast_s_per_mib = fast_latency * scale
        assert bp.store_latency_ema == pytest.approx(fast_s_per_mib, rel=0.1)

        # After warmup, EMA updates normally.
        new_latency = 0.05
        keys = to_keys([401])
        self._store_blocks(keys)
        self._backdate_held_jobs(new_latency)
        self.tier.release_jobs()
        self._simulate_on_schedule_end()
        new_s_per_mib = new_latency * scale
        expected = _BP_EMA_ALPHA * new_s_per_mib + (1 - _BP_EMA_ALPHA) * fast_s_per_mib
        assert bp.store_latency_ema == pytest.approx(expected, rel=0.1)

    def test_pressure_activates_above_high_water(self, setup):
        bp = _ema_detector(self.tier)

        # Warm up the detector with fast completions first.
        for i in range(_BP_WARMUP):
            keys = to_keys([200 + i])
            self._store_blocks(keys)
            self._backdate_held_jobs(0.001)
            self.tier.release_jobs()
            self._simulate_on_schedule_end()

        keys = to_keys([100])
        self._store_blocks(keys)
        self._simulate_on_schedule_end()

        # 0.1s for a single 16-byte block → ~6553 s/MiB, well above high water.
        self._backdate_held_jobs(0.1)
        self.tier.release_jobs()
        self._simulate_on_schedule_end()

        assert bp.store_latency_ema > _BP_HIGH_WATER_S
        assert bp.is_under_pressure() is True

    @pytest.mark.parametrize("success", [True, False])
    def test_serve_claim_is_not_a_store_sample(self, setup, success):
        """A tier's serve claim pins chunks for a peer. How long the peer holds
        them, or a failed claim, says nothing about the tier's store path."""
        bp = _ema_detector(self.tier)
        for i in range(_BP_WARMUP):
            self._store_blocks(to_keys([200 + i]))
            self._backdate_held_jobs(0.001)
            self.tier.release_jobs()
            self._simulate_on_schedule_end()
        ema = bp.store_latency_ema

        for i in range(_BP_FAILURE_THRESHOLD):
            peer = ReqContext(req_id=f"peer-{i}")
            self.tier.serve(to_keys([200 + i]), peer, success)
            self._backdate_held_jobs(5.0)
            self.tier.release_jobs()
            self._simulate_on_schedule_end()

        assert not self.manager._jobs
        assert bp.store_latency_ema == ema
        assert bp.is_under_pressure() is False

    @pytest.mark.parametrize("finish_after_s, pressured", [(0.001, False), (0.1, True)])
    def test_latency_ends_when_the_tier_finished_not_when_polled(
        self, setup, finish_after_s, pressured
    ):
        """Latency is measured to when the tier finished the store, so a fast
        store collected late (e.g. one engine step later) is not pressure."""
        bp = _ema_detector(self.tier)
        for i in range(_BP_WARMUP):
            self._store_blocks(to_keys([200 + i]))
            self._backdate_held_jobs(0.001)
            self.tier.release_jobs()
            self._simulate_on_schedule_end()

        # Polled 0.1s after submit, which alone is above high water.
        self._store_blocks(to_keys([100]))
        self._backdate_held_jobs(0.1)
        for result in self.tier._held_jobs:
            submit_time = self.manager._jobs[result.job_id].transfer_job.submit_time
            result.finished_at = submit_time + finish_after_s
        self.tier.release_jobs()
        self._simulate_on_schedule_end()

        assert bp.is_under_pressure() is pressured

    def test_pressure_clears_below_low_water(self, setup):
        bp = _ema_detector(self.tier)
        bp.store_latency_ema = _BP_HIGH_WATER_S * 2
        bp._under_pressure = True
        bp._completions = _BP_WARMUP

        # Drive several fast completions to bring EMA below low water.
        block_id = 100
        for _ in range(50):
            if bp.store_latency_ema < _BP_LOW_WATER_S:
                break
            keys = to_keys([block_id])
            block_id += 1
            self._store_blocks(keys)
            # Pressure is on, so the cascade was skipped. Force-submit
            # a store job manually to get a completion to feed the EMA.
            job_meta = self.manager._claim(keys, {}, _CTX, 0, kind=JobKind.STORE).job
            assert job_meta is not None
            job_meta.submit_time = time.monotonic() - 0.001
            self.tier.submit_store(job_meta)
            self.tier.release_jobs()
            self._simulate_on_schedule_end()
        else:
            pytest.fail(f"EMA did not recover below low water: {bp.store_latency_ema}")

        assert bp.is_under_pressure() is False

    def test_hysteresis_prevents_oscillation(self, setup):
        bp = _ema_detector(self.tier)
        bp._completions = _BP_WARMUP
        block_bytes = self.tier.block_size_bytes

        # Set EMA between low and high water marks (in s/MiB).
        mid = (_BP_LOW_WATER_S + _BP_HIGH_WATER_S) / 2
        bp.store_latency_ema = mid
        bp._last_update = time.monotonic()

        # Raw seconds that produce `mid` s/MiB for a given number of blocks.
        def mid_latency_s(num_blocks: int) -> float:
            return mid * (num_blocks * block_bytes / EMABackpressureDetector._MIB)

        # When not under pressure, mid-range EMA should not activate.
        bp._under_pressure = False
        keys = to_keys(range(2))
        self._store_blocks(keys)
        self._backdate_held_jobs(mid_latency_s(len(keys)))
        self.tier.release_jobs()
        self._simulate_on_schedule_end()
        assert bp.is_under_pressure() is False

        # When under pressure, mid-range EMA should not deactivate.
        bp._under_pressure = True
        bp._last_update = time.monotonic()
        keys2 = to_keys(range(10, 12))
        # Force-submit since pressure is on (cascade would skip).
        for k in keys2:
            self.primary.prepare_store([k], [16], _CTX, trigger=StoreTrigger.ON_COMPUTE)
            self.primary.complete_store(
                [k], [16], _CTX, trigger=StoreTrigger.ON_COMPUTE
            )
        job_meta = self.manager._claim(keys2, {}, _CTX, 0, kind=JobKind.STORE).job
        assert job_meta is not None
        job_meta.submit_time = time.monotonic() - mid_latency_s(len(keys2))
        self.tier.submit_store(job_meta)
        self.tier.release_jobs()
        self._simulate_on_schedule_end()
        assert bp.is_under_pressure() is True

    def test_stores_skipped_under_pressure(self, setup):
        bp = _ema_detector(self.tier)
        bp._under_pressure = True
        bp.store_latency_ema = _BP_HIGH_WATER_S * 4
        initial_blocks = self.tier.get_num_blocks()

        keys = to_keys(range(50, 53))
        self._store_blocks(keys)

        # Blocks should be in primary but NOT in secondary.
        for k in keys:
            assert self.primary.lookup([k], _CTX)[0] is LookupResult.HIT
        assert self.tier.get_num_blocks() == initial_blocks

    def test_stores_resume_after_pressure_clears(self, setup):
        bp = _ema_detector(self.tier)

        # Start under pressure — stores skipped.
        bp._under_pressure = True
        bp.store_latency_ema = _BP_HIGH_WATER_S * 4
        keys1 = to_keys(range(60, 62))
        self._store_blocks(keys1)
        assert all(k not in self.tier.blocks for k in keys1)

        # Clear pressure — next store should cascade.
        bp._under_pressure = False
        keys2 = to_keys(range(70, 72))
        self._store_blocks(keys2)
        assert all(k in self.tier.blocks for k in keys2)

    def test_dropped_store_count_tracked(self, setup):
        bp = _ema_detector(self.tier)
        bp._under_pressure = True
        bp.store_latency_ema = _BP_HIGH_WATER_S * 4
        policy = bp.policy
        # the detector's default ThrottledDropPolicy keeps the drop counters
        assert isinstance(policy, DropAccountingPolicy)
        assert policy.pop_stores_dropped() == (0, 0)

        self._store_blocks(to_keys([80]))
        assert policy._stores_dropped == 1
        assert policy._blocks_dropped == 1

        self._store_blocks(to_keys([81, 82]))
        assert policy._stores_dropped == 2
        assert policy._blocks_dropped == 3

    def test_metrics_reported_via_get_stats(self, setup):
        bp = _ema_detector(self.tier)
        bp._under_pressure = True
        bp.store_latency_ema = 2.5
        policy = bp.policy
        assert isinstance(policy, DropAccountingPolicy)
        policy._stores_dropped = 5
        policy._blocks_dropped = 12

        stats = self.manager.get_stats()
        assert stats is not None
        reduced = flatten_stats(stats)

        ema_key = TieringOffloadingMetrics.BACKPRESSURE_STORE_LATENCY_EMA
        stores_key = TieringOffloadingMetrics.BACKPRESSURE_STORES_DROPPED
        blocks_key = TieringOffloadingMetrics.BACKPRESSURE_BLOCKS_DROPPED
        assert reduced[f"{ema_key}:('1:delayed',)"] == pytest.approx(2.5)
        assert reduced[f"{stores_key}:('1:delayed',)"] == 5
        assert reduced[f"{blocks_key}:('1:delayed',)"] == 12

        # Dropped counts reset after get_stats.
        assert policy._stores_dropped == 0
        assert policy._blocks_dropped == 0

    def test_reset_cache_clears_backpressure(self, setup):
        bp = _ema_detector(self.tier)
        bp.store_latency_ema = 5.0
        bp._under_pressure = True

        self.manager.reset_cache()

        assert bp.store_latency_ema == 0.0
        assert bp.is_under_pressure() is False

    def test_request_level_tier_respects_backpressure(self, setup):
        """Request-level cascade also skips pressured tiers."""
        # Store blocks in primary first.
        existing = to_keys(range(3))
        self._store_blocks(existing)
        self.tier.release_jobs()
        self._simulate_on_schedule_end()
        self._simulate_on_schedule_end()

        # Make tier request-level for a new request.
        self.tier._request_policy = OffloadPolicy.REQUEST_LEVEL
        ctx = ReqContext(req_id="req_rl_bp")
        self.manager.on_new_request(ctx)

        # Activate pressure.
        bp = _ema_detector(self.tier)
        bp._under_pressure = True
        bp.store_latency_ema = _BP_HIGH_WATER_S * 4
        initial_blocks = self.tier.get_num_blocks()

        # prepare_store with existing + new blocks.
        new = to_keys(range(10, 12))
        all_keys = existing + new
        result = self.manager.prepare_store(
            all_keys, positions_for(all_keys), ctx, trigger=StoreTrigger.ON_COMPUTE
        )
        assert result is not None

        # Existing blocks would normally cascade to request-level tier,
        # but should be skipped under pressure.
        assert self.tier.get_num_blocks() == initial_blocks

    def test_loads_continue_under_pressure(self, setup):
        """Loads from a pressured tier still work."""
        blocks = to_keys(range(3))
        for b in blocks:
            self.tier.blocks[b] = True

        bp = _ema_detector(self.tier)
        bp._under_pressure = True
        bp.store_latency_ema = _BP_HIGH_WATER_S * 4

        # Lookups still find the blocks and the commit still promotes them.
        self.manager.on_new_request(_CTX)
        for b in blocks:
            result = self.manager.lookup([b], _CTX)[0]
            assert result is LookupResult.HIT_PENDING
        assert self.manager.commit_hits(blocks, positions_for(blocks), _CTX) is not None
        assert self.manager._inflight_promotion_keys == set(blocks)

    def _store_and_complete(self, keys):
        self._store_blocks(keys)
        self.manager._processed_jobs_this_step = False
        self.tier.release_jobs()
        self._simulate_on_schedule_end()

    def test_failed_stores_activate_pressure(self, setup):
        """A tier whose stores fail fast is put under pressure, so later
        stores are dropped instead of being submitted to it."""
        bp = self.tier.bp_detector
        assert isinstance(bp, EMABackpressureDetector)
        bp._decay_half_life_s = float("inf")
        # A healthy tier that starts failing must not keep bypassing the policy.
        bp._completions = _BP_WARMUP
        bp._healthy_streak = EMABackpressureDetector._HEALTHY_THRESHOLD
        self.tier.fail_stores = True

        for i in range(_BP_FAILURE_THRESHOLD):
            assert bp.is_under_pressure() is False
            self._store_and_complete(to_keys([900 + i]))
        assert bp.is_under_pressure() is True
        assert bp.is_healthy() is False

        keys = to_keys(range(910, 913))
        self._store_blocks(keys)
        assert self.tier.num_store_submissions == _BP_FAILURE_THRESHOLD
        statuses = [self.primary._policy.get(k) for k in keys]
        assert all(s is not None and s.ref_cnt == 0 for s in statuses)

    def _fail_stores_with(self, fail_kind, num_stores, first_key=920):
        bp = _ema_detector(self.tier)
        bp._decay_half_life_s = float("inf")
        bp._completions = _BP_WARMUP
        self.tier.fail_stores = True
        self.tier.fail_kind = fail_kind
        for i in range(num_stores):
            self._store_and_complete(to_keys([first_key + i]))
        return bp

    def test_non_transient_failures_activate_pressure(self, setup):
        """Failures that aren't transient are throttled after the failure
        threshold, as before."""
        bp = self._fail_stores_with(IOFailureKind.UNKNOWN, _BP_FAILURE_THRESHOLD)
        assert bp.is_under_pressure() is True

    def test_transient_failures_activate_pressure_only_when_lasting(self, setup):
        """A run of transient failures (e.g. the process ran out of file
        descriptors) doesn't throttle a healthy tier until it outlasts the
        tolerated burst; then stores stop failing one by one."""
        n = _BP_TRANSIENT_IGNORED + _BP_FAILURE_THRESHOLD
        bp = self._fail_stores_with(IOFailureKind.TRANSIENT, n - 1)
        assert bp.is_under_pressure() is False
        assert self.tier.num_store_submissions == n - 1
        self._store_and_complete(to_keys([999]))
        assert bp.is_under_pressure() is True

    def test_transient_allowance_restarts_after_a_successful_store(self, setup):
        n = _BP_TRANSIENT_IGNORED
        self._fail_stores_with(IOFailureKind.TRANSIENT, n)
        self.tier.fail_stores = False
        self._store_and_complete(to_keys([950]))
        bp = self._fail_stores_with(IOFailureKind.TRANSIENT, n, first_key=960)
        assert bp.is_under_pressure() is False

    def test_other_failures_do_not_restart_transient_allowance(self, setup):
        """Transient failures around a failure of another kind still use up
        one allowance, so a long run of mostly transient failures is
        throttled."""
        n = _BP_TRANSIENT_IGNORED - 1
        self._fail_stores_with(IOFailureKind.TRANSIENT, n)
        self._fail_stores_with(IOFailureKind.UNKNOWN, 1, first_key=950)
        bp = self._fail_stores_with(IOFailureKind.TRANSIENT, n, first_key=960)
        assert bp.is_under_pressure() is True


class TestStoreFailures:
    """Detector behaviour for failed stores."""

    def _make_detector(self, **kwargs):
        defaults = dict(
            high_water_s=_BP_HIGH_WATER_S,
            low_water_s=_BP_LOW_WATER_S,
            cooldown_s=0.0,
            failure_threshold=_BP_FAILURE_THRESHOLD,
        )
        defaults.update(kwargs)
        return EMABackpressureDetector(**defaults)

    def _complete_fast_store(self, bp):
        block_bytes = 16
        fast_s_per_mib = _BP_LOW_WATER_S * 0.5
        bp.on_store_completed(
            fast_s_per_mib * (block_bytes / EMABackpressureDetector._MIB),
            block_bytes,
        )

    def test_failures_ignored_without_threshold(self):
        bp = self._make_detector(failure_threshold=None)
        bp._healthy_streak = EMABackpressureDetector._HEALTHY_THRESHOLD
        for _ in range(10):
            bp.on_store_failed()
        assert bp.is_under_pressure() is False
        assert bp.is_healthy() is True

    def test_success_resets_failure_streak(self):
        bp = self._make_detector()
        bp._completions = _BP_WARMUP
        bp._last_update = time.monotonic()
        for _ in range(_BP_FAILURE_THRESHOLD - 1):
            bp.on_store_failed()
        self._complete_fast_store(bp)
        for _ in range(_BP_FAILURE_THRESHOLD - 1):
            bp.on_store_failed()
        assert bp.is_under_pressure() is False

    def test_store_without_bytes_restarts_transient_allowance(self):
        """A successful store that wrote nothing (every block already
        present) still resets both failure counts."""
        bp = self._make_detector()
        bp._completions = _BP_WARMUP
        bp._last_update = time.monotonic()
        n = EMABackpressureDetector.DEFAULT_TRANSIENT_FAILURES_IGNORED
        for _ in range(n):
            bp.on_store_failed(IOFailureKind.TRANSIENT)
        bp.on_store_failed()
        bp.update(0.001, 0)
        assert bp._consecutive_failures == 0
        for _ in range(n):
            bp.on_store_failed(IOFailureKind.TRANSIENT)
        assert bp.is_under_pressure() is False

    def test_failure_pressure_drops_all_stores(self):
        bp = self._make_detector(failure_threshold=1, decay_half_life_s=float("inf"))
        bp._completions = _BP_WARMUP
        bp.on_store_failed()
        assert isinstance(bp.policy, ThrottledDropPolicy)
        assert not any(bp.should_store(1) for _ in range(20))

    def test_failure_pressure_decays_before_warmup(self):
        """A tier that never succeeds never finishes warmup; its pressure
        must still decay so it gets probed again."""
        bp = self._make_detector(failure_threshold=1)
        bp.on_store_failed()
        assert bp.is_under_pressure() is True
        with patch("time.monotonic") as mock_time:
            mock_time.return_value = bp._last_update + 60.0
            assert bp.is_under_pressure() is False

    def test_failure_pressure_with_huge_high_water_mark_decays(self):
        """A huge but finite high-water mark must not push the EMA to inf,
        which idle decay could never bring back below the low-water mark."""
        bp = self._make_detector(
            high_water_s=1e308, low_water_s=1.0, failure_threshold=1
        )
        bp.on_store_failed()
        assert bp._ema <= sys.float_info.max
        assert bp.is_under_pressure() is True
        with patch("time.monotonic") as mock_time:
            mock_time.return_value = bp._last_update + 1e6
            assert bp.is_under_pressure() is False

    @pytest.mark.parametrize("probe_succeeds", [False, True])
    def test_probe_after_decay(self, probe_succeeds):
        bp = self._make_detector()
        bp._completions = _BP_WARMUP
        for _ in range(_BP_FAILURE_THRESHOLD):
            bp.on_store_failed()
        with patch("time.monotonic") as mock_time:
            mock_time.return_value = bp._last_update + 60.0
            assert bp.is_under_pressure() is False
            if probe_succeeds:
                self._complete_fast_store(bp)
                bp.on_store_failed()
                assert bp.is_under_pressure() is False
            else:
                bp.on_store_failed()
                assert bp.is_under_pressure() is True


class TestThrottledDropPolicy:
    """Tests for proportional throttling under pressure."""

    def _make_detector(self, **kwargs):
        """Build a detector with cooldown and idle decay disabled."""
        defaults = dict(
            high_water_s=_BP_HIGH_WATER_S,
            low_water_s=_BP_LOW_WATER_S,
            cooldown_s=0.0,
            decay_half_life_s=float("inf"),
        )
        defaults.update(kwargs)
        return EMABackpressureDetector(**defaults)

    def _make_detector_at_rate(self, drop_rate: float):
        """Build a pressured detector with the given drop rate."""
        bp = self._make_detector()
        bp._under_pressure = True
        bp.store_latency_ema = _BP_HIGH_WATER_S * (1.0 + 2.0 * drop_rate)
        return bp

    def test_no_drop_when_not_under_pressure(self):
        bp = self._make_detector()
        for _ in range(20):
            assert bp.should_store(1) is True

    def test_no_drop_at_exactly_high_water(self):
        bp = self._make_detector()
        bp._under_pressure = True
        bp.store_latency_ema = _BP_HIGH_WATER_S
        for _ in range(20):
            assert bp.should_store(1) is True

    def test_partial_drop_at_moderate_pressure(self):
        bp = self._make_detector()
        bp._under_pressure = True
        bp.store_latency_ema = _BP_HIGH_WATER_S * 2
        results = [bp.should_store(1) for _ in range(20)]
        assert any(results), "some stores should be allowed"
        assert not all(results), "some stores should be dropped"

    def test_full_drop_at_severe_pressure(self):
        bp = self._make_detector()
        bp._under_pressure = True
        bp.store_latency_ema = _BP_HIGH_WATER_S * 4
        for _ in range(20):
            assert bp.should_store(1) is False

    def test_drop_rate_increases_with_severity(self):
        """Higher EMA → higher drop rate."""
        drop_counts = []
        for multiplier in [1.5, 2.0, 2.5, 3.5]:
            bp = self._make_detector()
            bp._under_pressure = True
            bp.store_latency_ema = _BP_HIGH_WATER_S * multiplier
            drops = sum(1 for _ in range(100) if not bp.should_store(1))
            drop_counts.append(drops)
        for i in range(len(drop_counts) - 1):
            assert drop_counts[i] <= drop_counts[i + 1]

    def test_explicit_drop_store_policy_still_drops_all(self):
        """DropStorePolicy (explicit) still drops everything under pressure."""
        bp = EMABackpressureDetector(
            high_water_s=_BP_HIGH_WATER_S,
            low_water_s=_BP_LOW_WATER_S,
            policy=DropStorePolicy(),
            cooldown_s=0.0,
        )
        bp._under_pressure = True
        bp.store_latency_ema = _BP_HIGH_WATER_S * 1.5
        for _ in range(20):
            assert bp.should_store(1) is False

    @pytest.mark.parametrize("drop_rate", [0.0, 0.4, 0.75, 1.0])
    def test_drop_count_tracks_rate(self, drop_rate):
        """After each decision, the drop count is within one store of the target."""
        bp = self._make_detector_at_rate(drop_rate)
        drops = 0
        for num_stores in range(1, 21):
            if not bp.should_store(1):
                drops += 1
            expected_drops = num_stores * drop_rate
            assert abs(drops - expected_drops) <= 1.0 + 1e-8

    def test_drop_count_tracks_changing_rates(self):
        """Dropped stores track the cumulative expected count as rates change."""
        bp = self._make_detector()
        rates = [0.25] * 7 + [0.75] * 13 + [0.1] * 11
        drops = 0
        expected_drops = 0.0
        bp._under_pressure = True
        for rate in rates:
            bp.store_latency_ema = _BP_HIGH_WATER_S * (1.0 + 2.0 * rate)
            drops += not bp.should_store(1)
            expected_drops += rate
            assert abs(drops - expected_drops) <= 1.0 + 1e-8

    def test_fractional_state_survives_healthy_endpoints_and_metrics(self):
        """Preserve the accumulated fraction until it contributes to a later drop."""
        bp = self._make_detector_at_rate(0.75)
        assert bp.should_store(1) is True
        bp.policy.pop_stores_dropped()

        bp._under_pressure = False
        bp._healthy_streak = EMABackpressureDetector._HEALTHY_THRESHOLD
        assert bp.is_healthy()
        assert bp.should_store(1) is True

        bp._healthy_streak = 0
        assert not bp.is_healthy()
        assert bp.should_store(1) is True

        bp._under_pressure = True
        bp.store_latency_ema = _BP_HIGH_WATER_S * 3.0
        assert bp.should_store(1) is False

        bp.store_latency_ema = _BP_HIGH_WATER_S
        assert bp.should_store(1) is True

        bp.store_latency_ema = _BP_HIGH_WATER_S * 2.5
        assert bp.should_store(1) is False


class TestSharedDropAccounting:
    """Both policies share drop accounting via DropAccountingPolicy."""

    @pytest.mark.parametrize("policy_cls", [DropStorePolicy, ThrottledDropPolicy])
    def test_shared_base(self, policy_cls):
        assert issubclass(policy_cls, DropAccountingPolicy)

    @pytest.mark.parametrize("policy_cls", [DropStorePolicy, ThrottledDropPolicy])
    def test_pop_returns_and_resets(self, policy_cls):
        policy = policy_cls()
        policy.on_store_skipped(3)
        policy.on_store_skipped(2)
        assert policy.pop_stores_dropped() == (2, 5)
        assert policy.pop_stores_dropped() == (0, 0)

    @pytest.mark.parametrize("policy_cls", [DropStorePolicy, ThrottledDropPolicy])
    def test_reset_clears_counters(self, policy_cls):
        policy = policy_cls()
        policy.on_store_skipped(4)
        policy.reset()
        assert policy.pop_stores_dropped() == (0, 0)

    def test_throttled_reset_restarts_decisions(self):
        """Reset restarts the same deterministic sequence under steady pressure."""
        bp = EMABackpressureDetector(
            high_water_s=_BP_HIGH_WATER_S,
            low_water_s=_BP_LOW_WATER_S,
            cooldown_s=0.0,
            decay_half_life_s=float("inf"),
        )
        bp._under_pressure = True
        bp.store_latency_ema = _BP_HIGH_WATER_S * 2.5
        first = [bp.should_store(1) for _ in range(7)]
        bp.policy.reset()
        assert [bp.should_store(1) for _ in range(7)] == first


class TestHealthyBypass:
    """Tests for the fast-path bypass when a tier is consistently healthy."""

    def _make_detector(self, **kwargs):
        defaults = dict(
            high_water_s=_BP_HIGH_WATER_S,
            low_water_s=_BP_LOW_WATER_S,
            cooldown_s=0.0,
        )
        defaults.update(kwargs)
        return EMABackpressureDetector(**defaults)

    def test_not_healthy_initially(self):
        bp = self._make_detector()
        assert bp.is_healthy() is False

    def test_healthy_after_streak(self):
        bp = self._make_detector()
        bp._completions = _BP_WARMUP
        bp._last_update = time.monotonic()
        block_bytes = 16
        fast_s_per_mib = _BP_LOW_WATER_S * 0.5
        fast_elapsed = fast_s_per_mib * (block_bytes / EMABackpressureDetector._MIB)
        for _ in range(EMABackpressureDetector._HEALTHY_THRESHOLD + _BP_WARMUP):
            bp.on_store_completed(fast_elapsed, block_bytes)
        assert bp.is_healthy() is True

    def test_healthy_resets_on_high_latency(self):
        bp = self._make_detector()
        bp._completions = _BP_WARMUP
        bp._healthy_streak = EMABackpressureDetector._HEALTHY_THRESHOLD
        bp._ema = _BP_LOW_WATER_S
        bp._last_update = time.monotonic()
        block_bytes = 16
        slow_s_per_mib = _BP_HIGH_WATER_S * 2
        slow_elapsed = slow_s_per_mib * (block_bytes / EMABackpressureDetector._MIB)
        bp.on_store_completed(slow_elapsed, block_bytes)
        assert bp.is_healthy() is False

    def test_healthy_bypasses_policy(self):
        bp = self._make_detector()
        bp._completions = _BP_WARMUP
        bp._healthy_streak = EMABackpressureDetector._HEALTHY_THRESHOLD
        assert bp.should_store(1) is True

    def test_reset_clears_healthy_streak(self):
        bp = self._make_detector()
        bp._healthy_streak = EMABackpressureDetector._HEALTHY_THRESHOLD
        bp.reset()
        assert bp._healthy_streak == 0
        assert bp.is_healthy() is False


class TestCooldown:
    """Tests for the post-pressure cooldown period."""

    def _make_detector(self, **kwargs):
        defaults = dict(
            high_water_s=_BP_HIGH_WATER_S,
            low_water_s=_BP_LOW_WATER_S,
            cooldown_s=1.0,
        )
        defaults.update(kwargs)
        return EMABackpressureDetector(**defaults)

    def test_cooldown_throttles_stores(self):
        bp = self._make_detector()
        bp._completions = _BP_WARMUP
        bp._under_pressure = True
        bp._ema = _BP_HIGH_WATER_S * 2
        bp._last_update = time.monotonic()

        with patch("time.monotonic") as mock_time:
            t0 = bp._last_update + 10.0
            mock_time.return_value = t0
            assert bp.is_under_pressure() is False
            assert bp._pressure_cleared_at > 0

            mock_time.return_value = t0 + 0.1
            results = [bp.should_store(1) for _ in range(10)]
            assert sum(results) == 5, "cooldown should allow ~50%"

    def test_no_cooldown_when_never_pressured(self):
        bp = self._make_detector()
        for _ in range(20):
            assert bp.should_store(1) is True

    def test_no_cooldown_after_window_expires(self):
        bp = self._make_detector()
        bp._pressure_cleared_at = time.monotonic() - 2.0
        for _ in range(20):
            assert bp.should_store(1) is True

    def test_reset_clears_cooldown(self):
        bp = self._make_detector()
        bp._pressure_cleared_at = time.monotonic()
        bp._cooldown_count = 5
        bp.reset()
        assert bp._pressure_cleared_at == 0.0
        assert bp._cooldown_count == 0
