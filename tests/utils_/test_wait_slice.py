# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for vllm.utils.wait_slice: the switch, the deadline slice and the slice
policy, which is NIQL's (vllm._shm_wait)."""

import importlib.abc
import importlib.util
import sys
from unittest import mock

import pytest

import vllm.envs as envs
from vllm.utils import wait_slice
from vllm.utils.wait_slice import DeadlineSlice, slice_seconds

NAME = "VLLM_TEST_WAIT_SLICE"  # a stand-in site switch
needs_niql = pytest.mark.skipif(
    importlib.util.find_spec("vllm._shm_wait") is None,
    reason="the slice policy is NIQL's, through vllm._shm_wait",
)


def test_off_switch_is_no_slice(monkeypatch):
    monkeypatch.setattr(envs, NAME, "off", raising=False)
    assert slice_seconds(NAME) == 0.0


def test_off_returns_the_deadline_without_reading_the_clock():
    off = DeadlineSlice(0.0, slice_for_s=0.05)
    with mock.patch.object(wait_slice.time, "monotonic", side_effect=AssertionError):
        off.begin()
        assert off.park_deadline(101.0) == 101.0
    assert not off


@pytest.mark.parametrize(
    ("deadline", "expect"), [(100.5, 100.02), (100.01, 100.01), (100.02, 100.02)]
)
def test_park_deadline_is_the_earlier_of_the_two(deadline, expect):
    """A caller deadline within one slice is kept as is: the plain, final park."""
    with mock.patch.object(wait_slice.time, "monotonic", return_value=100.0):
        assert DeadlineSlice(0.02).park_deadline(deadline) == pytest.approx(expect)


def parks_until(slicer: DeadlineSlice, event_at: float, deadline: float) -> list:
    """Parks as a caller does, each until the event or the park's deadline,
    starting at t=100; returns each park's deadline."""
    clock = [100.0]
    parks = []
    with mock.patch.object(wait_slice.time, "monotonic", side_effect=lambda: clock[0]):
        slicer.begin()
        while clock[0] < deadline:
            until = slicer.park_deadline(deadline)
            parks.append(until)
            if event_at <= until:
                return parks
            clock[0] = until
    return parks


def test_event_within_the_first_slice_is_one_park():
    assert len(parks_until(DeadlineSlice(0.02), event_at=100.015, deadline=101.0)) == 1


@pytest.mark.parametrize("k", [1, 2, 5])
def test_event_after_k_slices_is_k_reparks(k):
    event_at = 100.0 + 0.02 * k + 0.005
    assert len(parks_until(DeadlineSlice(0.02), event_at, deadline=101.0)) == k + 1


def test_off_is_one_park_until_the_event():
    assert parks_until(DeadlineSlice(0.0), event_at=100.5, deadline=101.0) == [101.0]


# The slice policy: one process's step and linger slices from the deepest
# idle state of its CPUs (cpuN/cpuidle/stateM/{residency,latency,disable}). NIQL's
# own slice-equivalence gate seeds from these cases.


CPU_DIR = "sys/devices/system/cpu"  # NIQL reads <sys_root>/sys/devices/system/cpu


def idle_table(root, cpu, states):
    """A fake cpuidle table: states as (residency_us, latency_us, disabled)."""
    for index, (residency, latency, disabled) in enumerate(states):
        state = root / CPU_DIR / f"cpu{cpu}" / "cpuidle" / f"state{index}"
        state.mkdir(parents=True)
        (state / "residency").write_text(f"{residency}\n")
        (state / "latency").write_text(f"{latency}\n")
        (state / "disable").write_text(f"{int(disabled)}\n")


# Two idle states: a shallow one, and a deep one with a 32 ms target residency.
DEEP_32MS = [(1, 1, False), (32000, 300, False)]
# An x86 server with intel_idle: POLL, C1, C1E, C6.
X86 = [(0, 0, False), (2, 2, False), (20, 10, False), (600, 170, False)]


def bounds_ms(bounds):
    return (bounds.step_s * 1000, bounds.linger_s * 1000)


@needs_niql
def test_policy_derives_the_bounds_from_the_deepest_state(tmp_path):
    for cpu in (0, 1):
        idle_table(tmp_path, cpu, DEEP_32MS)
    state = wait_slice.deepest_idle_state([0, 1], sys_root=str(tmp_path))
    assert state == (32000, 300)
    bounds = wait_slice.slice_bounds(state)
    assert bounds_ms(bounds) == pytest.approx((16.0, 28.0))
    assert bounds.source.startswith("deepest idle state")


@needs_niql
def test_policy_keeps_the_constants_on_a_short_residency_host(tmp_path):
    """A 600 us deepest state: fractions would be tens of microseconds, polling in
    all but name, so the constants stay."""
    idle_table(tmp_path, 0, X86)
    bounds = wait_slice.slice_bounds(wait_slice.deepest_idle_state([0], str(tmp_path)))
    assert bounds_ms(bounds) == pytest.approx((20.0, 35.0))
    assert bounds.source.startswith("constants: deepest idle state 600 us")


@pytest.mark.parametrize(
    ("state", "expected"),
    [
        ((16000, 200), (8.0, 14.0)),  # fractions of a 16 ms state
        ((8000, 100), (4.0, 7.0)),  # at both thresholds
        ((12500, 200), (6.0, 10.0)),  # whole milliseconds of R = 12 ms
        ((9000, 200), (4.0, 7.0)),  # 4.5 and 7.875 ms, floored
        ((7999, 500), (20.0, 35.0)),  # residency below 8 ms: constants
        ((32000, 99), (20.0, 35.0)),  # a cheap exit: constants
        (None, (20.0, 35.0)),  # no table: constants
    ],
    ids=[
        "16ms",
        "thresholds",
        "12.5ms",
        "9ms",
        "short-residency",
        "cheap-exit",
        "no-table",
    ],
)
@needs_niql
def test_policy_bounds(state, expected):
    assert bounds_ms(wait_slice.slice_bounds(state)) == pytest.approx(expected)


@needs_niql
def test_each_cpu_number_is_read_once(tmp_path):
    """An int-like whose value changes on a second read cannot set a bit past
    the mask: each CPU number is converted once, then checked and used."""
    from vllm._shm_wait import idle_deepest

    class Drifting:
        reads = 0

        def __index__(self):
            Drifting.reads += 1
            return 0 if Drifting.reads == 1 else 60000

    idle_table(tmp_path, 0, DEEP_32MS)
    assert idle_deepest([Drifting()], str(tmp_path)) == (32000, 300)
    assert Drifting.reads == 1


@needs_niql
def test_a_disabled_deepest_state_does_not_count(tmp_path):
    idle_table(tmp_path, 0, [(1, 1, False), (32000, 300, True)])
    assert wait_slice.deepest_idle_state([0], str(tmp_path)) == (1, 1)


@needs_niql
def test_a_state_one_cpu_disables_does_not_count(tmp_path):
    """The deepest state is one that every CPU has enabled."""
    idle_table(tmp_path, 0, DEEP_32MS)
    idle_table(tmp_path, 1, [(1, 1, False), (32000, 300, True)])
    assert wait_slice.deepest_idle_state([0, 1], str(tmp_path)) == (1, 1)


@needs_niql
def test_a_state_with_an_unreadable_disable_does_not_count(tmp_path):
    """A disable that does not parse may hide a disabled state."""
    idle_table(tmp_path, 0, DEEP_32MS)
    (tmp_path / CPU_DIR / "cpu0" / "cpuidle" / "state1" / "disable").write_text("x\n")
    assert wait_slice.deepest_idle_state([0], str(tmp_path)) == (1, 1)


@needs_niql
def test_the_smallest_residency_and_largest_exit_over_the_cpus_decide(tmp_path):
    """With mixed tables, the deepest state enabled on every CPU decides: state1,
    which is C1 on the x86 CPU. A slice must stay below that state's residency
    on every CPU, so the constants stay; the exit is the largest of theirs, since
    the waiter can land on any of them."""
    idle_table(tmp_path, 0, DEEP_32MS)
    idle_table(tmp_path, 1, X86)
    state = wait_slice.deepest_idle_state([0, 1], str(tmp_path))
    assert state == (2, 300)
    assert wait_slice.slice_bounds(state).source.startswith("constants")


@needs_niql
def test_only_the_allowed_cpus_are_read(tmp_path):
    idle_table(tmp_path, 0, DEEP_32MS)
    idle_table(tmp_path, 1, X86)
    assert wait_slice.deepest_idle_state([0], str(tmp_path)) == (32000, 300)


@pytest.mark.parametrize("broken", ["missing-cpu", "no-states"])
@needs_niql
def test_a_missing_table_gives_no_state(tmp_path, broken):
    idle_table(tmp_path, 0, DEEP_32MS)
    if broken == "no-states":
        (tmp_path / CPU_DIR / "cpu1" / "cpuidle").mkdir(parents=True)
    assert wait_slice.deepest_idle_state([0, 1], str(tmp_path)) is None


@needs_niql
def test_no_state_enabled_on_every_cpu_gives_the_constants(tmp_path):
    idle_table(tmp_path, 0, [(1, 1, False), (32000, 300, True)])
    idle_table(tmp_path, 1, [(1, 1, True), (32000, 300, False)])
    state = wait_slice.deepest_idle_state([0, 1], str(tmp_path))
    assert state is None
    assert wait_slice.slice_bounds(state).source.startswith("constants: no idle")


@needs_niql
def test_an_unreadable_state_is_skipped_on_that_cpu(tmp_path):
    """A state whose value does not parse is unknown on that CPU and not
    counted; the table goes on, so the deeper state after it still decides."""
    for cpu in (0, 1):
        idle_table(tmp_path, cpu, DEEP_32MS + [(64000, 600, False)])
    (tmp_path / CPU_DIR / "cpu1" / "cpuidle" / "state1" / "residency").write_text("x\n")
    state = wait_slice.deepest_idle_state([0, 1], str(tmp_path))
    assert state == (64000, 600)  # ending the table there would give (1, 1)
    assert wait_slice.slice_bounds(state).source.startswith("deepest idle state")


def test_auto_switch_takes_the_step_slice_from_the_policy(monkeypatch):
    monkeypatch.setattr(envs, NAME, "auto", raising=False)
    monkeypatch.setattr(
        wait_slice,
        "default_slice_bounds",
        lambda: wait_slice.SliceBounds(0.008, 0.014, "a 16 ms state"),
    )
    assert slice_seconds(NAME) == pytest.approx(0.008)


class _RefuseNative(importlib.abc.MetaPathFinder):
    """Counts, and refuses, every import of vllm._shm_wait."""

    def __init__(self) -> None:
        self.imports = 0

    def find_spec(self, name, path=None, target=None):
        if name == "vllm._shm_wait":
            self.imports += 1
            raise ImportError("vllm._shm_wait imported")
        return None


def test_the_stock_backend_reads_no_policy_and_loads_no_native_code(monkeypatch):
    """VLLM_SHM_WAIT_BACKEND=stock restores stock: no wait parks on a futex, so
    the policy is not read and vllm._shm_wait is not imported. The bounds are
    the constants, and an auto switch takes their step slice."""
    refuse = _RefuseNative()
    monkeypatch.setenv("VLLM_SHM_WAIT_BACKEND", "stock")
    envs.disable_envs_cache()
    monkeypatch.setattr(envs, NAME, "auto", raising=False)
    monkeypatch.delitem(sys.modules, "vllm._shm_wait", raising=False)
    monkeypatch.setattr(sys, "meta_path", [refuse, *sys.meta_path])
    wait_slice.default_slice_bounds.cache_clear()
    try:
        bounds = wait_slice.default_slice_bounds()
        step = slice_seconds(NAME)
    finally:
        wait_slice.default_slice_bounds.cache_clear()
    assert refuse.imports == 0
    assert bounds_ms(bounds) == pytest.approx((20.0, 35.0))
    assert step == pytest.approx(0.020)


@pytest.mark.parametrize("backend", ["auto", "futex"])
@needs_niql
def test_the_futex_backend_takes_the_bounds_from_the_policy(monkeypatch, backend):
    """The futex backend reads the policy, and so does auto, which selects futex
    where vllm._shm_wait is installed."""
    monkeypatch.setenv("VLLM_SHM_WAIT_BACKEND", backend)
    envs.disable_envs_cache()
    monkeypatch.setattr(wait_slice, "deepest_idle_state", lambda: (16000, 200))
    wait_slice.default_slice_bounds.cache_clear()
    try:
        bounds = wait_slice.default_slice_bounds()
    finally:
        wait_slice.default_slice_bounds.cache_clear()
    assert bounds_ms(bounds) == pytest.approx((8.0, 14.0))
    assert bounds.source.startswith("deepest idle state")
