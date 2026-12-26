# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the ``Platform`` device-ID mapping helpers.

Regression coverage for the ``ValueError`` raised when the device-control env
var (e.g. ``CUDA_VISIBLE_DEVICES``) contains a GPU or MIG instance UUID rather
than an integer index.
"""

import pytest

from vllm.platforms.interface import Platform


class _StubPlatform(Platform):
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
