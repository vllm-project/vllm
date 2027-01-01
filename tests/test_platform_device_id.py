# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the `Platform` device-ID mapping helpers.

Regression coverage for the `ValueError` raised when the device-control env
var (e.g. `CUDA_VISIBLE_DEVICES`) contains a GPU or MIG instance UUID rather
than an integer index.
"""

import os

import pytest

from vllm.platforms.interface import (
    Platform,
    PlatformEnum,
    remap_assigned_physical_gpu_ids,
    set_assigned_physical_gpu_ids,
)

from .utils import create_new_process_for_each_test


class _StubPlatform(Platform):
    _enum = PlatformEnum.CUDA
    device_control_env_var = "CUDA_VISIBLE_DEVICES"
    device_name = "stub"


def test_integer_indices_unchanged(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,3")
    assert _StubPlatform.device_id_to_physical_device_id(0) == 2
    assert _StubPlatform.device_id_to_physical_device_id(1) == 3


def test_mig_uuid_does_not_crash(monkeypatch):
    # Single MIG instance pinned by UUID -- CUDA exposes it as logical device 0.
    monkeypatch.setenv(
        "CUDA_VISIBLE_DEVICES", "MIG-377e0049-554c-540b-93c6-d0976f8426cb"
    )
    assert _StubPlatform.device_id_to_physical_device_id(0) == 0


def test_gpu_uuid_list(monkeypatch):
    monkeypatch.setenv(
        "CUDA_VISIBLE_DEVICES",
        "GPU-16d07083-ab1d-cd47-d8bb-9e7f83104985,"
        "GPU-aa11bb22-cc33-dd44-ee55-ff6677889900",
    )
    assert _StubPlatform.device_id_to_physical_device_id(0) == 0
    assert _StubPlatform.device_id_to_physical_device_id(1) == 1


def test_empty_env_returns_logical_id(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    assert _StubPlatform.device_id_to_physical_device_id(3) == 3


def test_visible_ordinal_with_integer_indices(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,3")
    assert _StubPlatform.logical_device_id_to_visible_device_id(1) == 1
    assert _StubPlatform.visible_device_id_to_physical_device_id(1) == 3


def test_visible_ordinal_with_uuids_does_not_crash(monkeypatch):
    # Without NVML the UUIDs cannot be resolved to indices; the runtime
    # exposes them as ordinals in order, so logical == visible == ordinal.
    monkeypatch.setenv(
        "CUDA_VISIBLE_DEVICES",
        "GPU-16d07083-ab1d-cd47-d8bb-9e7f83104985,"
        "MIG-377e0049-554c-540b-93c6-d0976f8426cb",
    )
    assert _StubPlatform.logical_device_id_to_visible_device_id(0) == 0
    assert _StubPlatform.logical_device_id_to_visible_device_id(1) == 1
    assert _StubPlatform.visible_device_id_to_physical_device_id(0) == 0
    assert _StubPlatform.visible_device_id_to_physical_device_id(1) == 1


def test_visible_ordinal_out_of_range_still_raises(monkeypatch):
    monkeypatch.setenv(
        "CUDA_VISIBLE_DEVICES", "GPU-16d07083-ab1d-cd47-d8bb-9e7f83104985"
    )
    with pytest.raises(IndexError):
        _StubPlatform.visible_device_id_to_physical_device_id(1)


@pytest.mark.parametrize("entry", ["not-a-device", "GPU-not-a-uuid", "MIG-"])
def test_invalid_device_id_is_not_an_ordinal(monkeypatch, entry):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", entry)
    with pytest.raises(ValueError, match="Non-integer device ID"):
        _StubPlatform.device_id_to_physical_device_id(0)
    with pytest.raises(ValueError, match="Non-integer device ID"):
        _StubPlatform.visible_device_id_to_physical_device_id(0)


def test_non_cuda_resolver_still_rejects_uuid(monkeypatch):
    class _NonCudaPlatform(_StubPlatform):
        _enum = PlatformEnum.ROCM

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-16d07083")
    with pytest.raises(ValueError, match="Non-integer device ID"):
        _NonCudaPlatform.device_id_to_physical_device_id(0)
    with pytest.raises(ValueError, match="Non-integer device ID"):
        _NonCudaPlatform.visible_device_id_to_physical_device_id(0)


@pytest.mark.parametrize(
    "entry",
    ["GPU-16d07083", "MIG-GPU-16d07083-ab1d-cd47-d8bb-9e7f83104985/1/0"],
)
def test_supported_uuid_forms(monkeypatch, entry):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", entry)
    assert _StubPlatform.device_id_to_physical_device_id(0) == 0
    assert _StubPlatform.visible_device_id_to_physical_device_id(0) == 0


@create_new_process_for_each_test("spawn")
def test_unresolvable_assignment_does_not_guess_an_ordinal():
    os.environ["CUDA_VISIBLE_DEVICES"] = "GPU-16d07083"
    set_assigned_physical_gpu_ids([7])
    assert _StubPlatform.device_id_to_physical_device_id(0) == 7
    with pytest.raises(ValueError, match="Non-integer device ID"):
        _StubPlatform.logical_device_id_to_visible_device_id(0)
    with pytest.raises(ValueError, match="Non-integer device ID"):
        _StubPlatform.visible_device_id_to_physical_device_id(0)


@create_new_process_for_each_test("spawn")
def test_explicit_assignments_and_remap_keep_priority():
    os.environ["CUDA_VISIBLE_DEVICES"] = "GPU-16d07083,GPU-aa11bb22"
    set_assigned_physical_gpu_ids([7], [1])
    assert _StubPlatform.device_id_to_physical_device_id(0) == 7
    assert _StubPlatform.logical_device_id_to_visible_device_id(0) == 1

    remap_assigned_physical_gpu_ids([8], [1])
    assert _StubPlatform.device_id_to_physical_device_id(0) == 8
    assert _StubPlatform.logical_device_id_to_visible_device_id(0) == 1
    assert _StubPlatform.visible_device_id_to_physical_device_id(1) == 8
